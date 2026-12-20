import os
import pandas as pd
import streamlit as st
from agentic_rag import LangGraphInstitutionalAgent

st.set_page_config(page_title="Agentic RAG Institutional Assistant", page_icon="🤖", layout="wide")

st.title("🤖 LangGraph Agentic RAG — Institutional Portal Assistant")
st.caption(
    "Multi-Step Tool-Calling RAG Agent (Plan → Retrieve → Reformulate → Verify → Escalate) "
    "| Polytropic Services Pvt. Ltd. AI Internship Project"
)

with st.sidebar:
    st.header("Agent & LLM Configuration")
    provider = st.selectbox(
        "LLM Reasoning Backend",
        options=["auto", "gemini", "openai", "ollama", "offline"],
        index=0,
        help="'auto' uses GOOGLE_API_KEY, OPENAI_API_KEY, or OLLAMA_MODEL if set; otherwise runs the deterministic offline state-machine.",
    )
    model_name = st.text_input("Model Name (optional)", value="", placeholder="e.g. gemini-2.5-flash / gpt-4o-mini / qwen2.5:7b")
    threshold = st.slider("Retrieval Confidence Threshold (tau)", 0.05, 0.35, 0.18, 0.01)

    st.markdown("---")
    st.subheader("Test Agentic Scenarios")
    presets = [
        "How do I apply for BSCC bonafide and what is the CLC no-dues process?",
        "What is the minimum attendance for BEU exams and can I get medical relaxation?",
        "What are the carry-over back paper fees and year-back promotion rules?",
        "When is the annual tech-fest convocation guest list released?",
        "What is the weather forecast for Patna tomorrow?",
    ]
    for p in presets:
        if st.button(p, use_container_width=True):
            st.session_state["selected_q"] = p


@st.cache_resource
def init_agent(prov, mod, thresh):
    df = pd.read_csv("data/institutional_notices.csv")
    return LangGraphInstitutionalAgent(df, provider=prov, model=mod or None, threshold=thresh), df


try:
    agent, docs_df = init_agent(provider, model_name.strip(), threshold)
    st.sidebar.success(f"Active Backend: **{agent.active_backend}**")
except Exception as exc:
    st.sidebar.error(str(exc))
    st.stop()

tab_chat, tab_docs = st.tabs(["💬 Agentic Assistant", "📚 Knowledge Base & Tickets"])

with tab_chat:
    prefill = st.session_state.pop("selected_q", "")
    query = st.text_input(
        "Enter a single or multi-part institutional query:",
        value=prefill,
        placeholder="e.g., How do I get BSCC bonafide and what is the hostel curfew timing?",
    )
    if st.button("Run Agent", type="primary") and query.strip():
        with st.spinner("Agent planning and invoking retrieval tools..."):
            output = agent.ask(query.strip())

        col_ans, col_trace = st.columns([3, 2])
        with col_ans:
            if output["status"] == "ANSWERED":
                st.success("Grounded Response Verified")
            elif output["status"] == "ESCALATED":
                st.warning("Escalated to College Nodal Officer")
            else:
                st.info("Out-of-Scope Guardrail Triggered")

            st.markdown(output["answer"])

            if output["citations"]:
                st.subheader("Retrieved Source Circulars")
                for c in output["citations"]:
                    with st.expander(f"[{c['doc_id']}] {c['title']} (Score: {c['score']})"):
                        st.write(f"**Category:** {c['category']} | **Date:** {c['date']}")
                        st.write(c["excerpt"])

        with col_trace:
            st.subheader("Agent Reasoning & Tool Trace")
            for idx, step in enumerate(output["trace"], start=1):
                st.markdown(f"**Step {idx} — `{step['step']}`**")
                st.caption(step["detail"])

with tab_docs:
    st.subheader(f"Indexed Institutional Circulars ({len(docs_df)} Documents)")
    st.dataframe(docs_df[["doc_id", "category", "date", "title"]], use_container_width=True)
    if os.path.exists("outputs/escalated_tickets.json"):
        st.subheader("Nodal Officer Escalation Tickets")
        st.json(pd.read_json("outputs/escalated_tickets.json").to_dict(orient="records"))
