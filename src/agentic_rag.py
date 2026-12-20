import argparse
import json
import os
import re
from typing import Annotated, List, TypedDict

import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    BaseMessage = object
    add_messages = lambda a, b: b

from llm_factory import get_chat_llm
from retriever import InstitutionalVectorRetriever
from tools import build_portal_tools

SYSTEM_PROMPT = """You are the Agentic AI Institutional Query Assistant for Bihar Government Engineering Colleges, Polytechnics, and DSTTE portals (developed at Polytropic Services Pvt. Ltd., Patna).

Follow this strict Agentic RAG workflow:
1. PLAN & RETRIEVE: Always call `search_institutional_circulars` first to check official circulars. If the user asks a multi-part question (e.g., about both attendance AND exam fees), run separate tool searches for each topic.
2. SELF-REFLECT & REFORMULATE: If `passed_threshold` is false or top_score < 0.18, call `expand_academic_acronyms` to translate student abbreviations (BSCC, PMS, CLC, TC, CIA, UFM, LE, back paper) and call `search_institutional_circulars` a second time with the expanded query.
3. GROUNDED SYNTHESIS: Answer strictly using facts returned by `search_institutional_circulars`. Always cite the exact Document ID and Title (e.g., [BEU-ACAD-2026-01]). Never invent fees, percentages, or dates.
4. ESCALATION vs. GUARDRAIL:
   - If a genuine institutional/academic question still has no matching circular after query expansion, call `raise_nodal_officer_ticket` and share the generated Ticket ID with the student.
   - If the question is completely unrelated to college/education/portal administration (e.g., weather, sports, train tickets, general coding), politely decline without raising a ticket.
"""


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]


class LangGraphInstitutionalAgent:
    """
    LangGraph ReAct Tool-Calling Agent for Institutional RAG.
    Supports Gemini, OpenAI, Ollama, plus an automatic Offline Deterministic State-Machine fallback
    when no LLM API key or local Ollama server is active.
    """

    def __init__(self, docs_df, provider="auto", model=None, threshold=0.18):
        self.retriever = InstitutionalVectorRetriever(chunk_size=140, overlap=30, threshold=threshold)
        self.num_chunks = self.retriever.build_index(docs_df)
        self.tools = build_portal_tools(self.retriever)
        self.tool_map = {t.name: t for t in self.tools}
        self.llm, self.active_backend = get_chat_llm(provider=provider, model=model)
        self.graph = self._compile_langgraph() if (self.llm is not None and LANGGRAPH_AVAILABLE) else None

    def _compile_langgraph(self):
        llm_with_tools = self.llm.bind_tools(self.tools)

        def agent_node(state: AgentState):
            msgs = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
            response = llm_with_tools.invoke(msgs)
            return {"messages": [response]}

        def should_continue(state: AgentState):
            last_msg = state["messages"][-1]
            if isinstance(last_msg, AIMessage) and getattr(last_msg, "tool_calls", None):
                return "tools"
            return END

        workflow = StateGraph(AgentState)
        workflow.add_node("agent", agent_node)
        workflow.add_node("tools", ToolNode(self.tools))
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
        workflow.add_edge("tools", "agent")
        return workflow.compile()

    def _run_offline_state_machine(self, user_query: str):
        """Deterministic Plan -> Retrieve -> Reformulate -> Verify -> Escalate fallback."""
        trace = []
        parts = re.split(r"\b(?:and|also|plus|\?)\b", user_query, flags=re.IGNORECASE)
        sub_queries = [p.strip() for p in parts if len(p.strip().split()) >= 3]
        if len(sub_queries) <= 1:
            sub_queries = [user_query.strip()]

        trace.append({"step": "PLAN", "detail": f"Decomposed into {len(sub_queries)} sub-query(ies): {sub_queries}"})

        verified_hits = []
        seen_docs = set()

        for sq in sub_queries:
            res = json.loads(self.tool_map["search_institutional_circulars"].invoke({"query": sq, "category": "ALL"}))
            trace.append({
                "step": "TOOL: search_institutional_circulars",
                "detail": f"query='{sq}' -> top_score={res['top_score']}, passed={res['passed_threshold']}"
            })

            if not res["passed_threshold"]:
                exp = json.loads(self.tool_map["expand_academic_acronyms"].invoke({"query": sq}))
                if exp["expanded_query"] != sq:
                    trace.append({
                        "step": "TOOL: expand_academic_acronyms",
                        "detail": f"Reformulated to: '{exp['expanded_query']}'"
                    })
                    res = json.loads(
                        self.tool_map["search_institutional_circulars"].invoke(
                            {"query": exp["expanded_query"], "category": "ALL"}
                        )
                    )
                    trace.append({
                        "step": "TOOL: search_institutional_circulars (Retry)",
                        "detail": f"top_score={res['top_score']}, passed={res['passed_threshold']}"
                    })

            if res["passed_threshold"] and res["hits"]:
                top_hit = res["hits"][0]
                if top_hit["doc_id"] not in seen_docs:
                    seen_docs.add(top_hit["doc_id"])
                    verified_hits.append(top_hit)

        if verified_hits:
            trace.append({"step": "VERIFY & SYNTHESIZE", "detail": f"Confirmed {len(verified_hits)} grounded citation(s)."})
            blocks = []
            for h in verified_hits:
                body = h["excerpt"]
                prefix = f"{h['title']}. "
                if body.startswith(prefix):
                    body = body[len(prefix):]
                blocks.append(f"**[{h['doc_id']}] {h['title']}** *(Dated {h['date']})*:\n{body}")
            return {
                "backend": "offline-state-machine",
                "status": "ANSWERED",
                "answer": "\n\n".join(blocks),
                "citations": verified_hits,
                "trace": trace,
            }

        domain_hints = {
            "exam", "fee", "hostel", "scholarship", "attendance", "beu",
            "admission", "certificate", "library", "syllabus", "semester", "college", "dean", "convocation"
        }
        if any(tok in user_query.lower() for tok in domain_hints):
            tkt = json.loads(
                self.tool_map["raise_nodal_officer_ticket"].invoke(
                    {
                        "student_query": user_query,
                        "target_cell": "Admission & Academic Cell",
                        "reason": "No matching circular exceeded confidence threshold after acronym expansion.",
                    }
                )
            )
            tid = tkt["ticket"]["ticket_id"]
            trace.append({"step": "TOOL: raise_nodal_officer_ticket", "detail": f"Created ticket {tid}"})
            return {
                "backend": "offline-state-machine",
                "status": "ESCALATED",
                "answer": (
                    f"No verified circular currently covers this query. I have raised helpdesk ticket "
                    f"**{tid}** for the **Admission & Academic Cell** nodal officer."
                ),
                "citations": [],
                "trace": trace,
            }

        trace.append({"step": "GUARDRAIL", "detail": "Rejected non-institutional out-of-scope query."})
        return {
            "backend": "offline-state-machine",
            "status": "OUT_OF_SCOPE",
            "answer": (
                "I can only assist with official Bihar Government Engineering & Polytechnic circulars "
                "(academics, BEU exams, UGEAC admissions, scholarships, library, and hostel rules)."
            ),
            "citations": [],
            "trace": trace,
        }

    def ask(self, user_query: str):
        if self.graph is None:
            return self._run_offline_state_machine(user_query)

        final_state = self.graph.invoke({"messages": [HumanMessage(content=user_query)]})
        trace = []
        citations = []
        status = "ANSWERED"

        for msg in final_state["messages"]:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    trace.append({"step": f"TOOL CALL: {tc['name']}", "detail": json.dumps(tc["args"])})
            elif msg.type == "tool":
                trace.append({"step": f"TOOL OUTPUT: {msg.name}", "detail": msg.content[:260] + "..."})
                try:
                    payload = json.loads(msg.content)
                    if msg.name == "search_institutional_circulars" and payload.get("passed_threshold"):
                        for h in payload.get("hits", []):
                            if h["doc_id"] not in {c["doc_id"] for c in citations}:
                                citations.append(h)
                    elif msg.name == "raise_nodal_officer_ticket" and payload.get("ticket_created"):
                        status = "ESCALATED"
                except Exception:
                    pass

        final_text = final_state["messages"][-1].content
        if isinstance(final_text, list):
            final_text = "\n".join(
                block.get("text", "") for block in final_text if isinstance(block, dict)
            )

        if not citations and status != "ESCALATED":
            status = "OUT_OF_SCOPE"

        return {
            "backend": self.active_backend,
            "status": status,
            "answer": final_text,
            "citations": citations,
            "trace": trace,
        }


def main():
    parser = argparse.ArgumentParser(description="LangGraph Agentic RAG Institutional Query Assistant")
    parser.add_argument("--data", default="data/institutional_notices.csv", help="Path to notices CSV")
    parser.add_argument("--provider", default="auto", choices=["auto", "gemini", "openai", "ollama", "offline"])
    parser.add_argument("--model", default=None, help="Optional model override (e.g., gemini-2.5-flash, gpt-4o-mini, qwen2.5:7b)")
    parser.add_argument("--query", type=str, default=None, help="Single question to run")
    args = parser.parse_args()

    docs_df = pd.read_csv(args.data)
    agent = LangGraphInstitutionalAgent(docs_df, provider=args.provider, model=args.model)
    print(f"[INFO] Loaded {len(docs_df)} circulars ({agent.num_chunks} chunks) | Backend: {agent.active_backend}")

    if args.query:
        res = agent.ask(args.query)
        print("\n--- AGENT EXECUTION TRACE ---")
        for step in res["trace"]:
            print(f"  * {step['step']}: {step['detail']}")
        print(f"\n--- FINAL ANSWER [{res['status']}] ---")
        print(res["answer"])
        return

    print("\nInteractive LangGraph Portal Agent (type 'exit' to quit)\n")
    while True:
        q = input("Student / Faculty Query > ").strip()
        if q.lower() in {"exit", "quit", "q"}:
            break
        if not q:
            continue
        res = agent.ask(q)
        print("\n[Agent Trace]")
        for step in res["trace"]:
            print(f"  -> {step['step']}: {step['detail']}")
        print(f"\n[{res['status']}]\n{res['answer']}\n")


if __name__ == "__main__":
    main()
