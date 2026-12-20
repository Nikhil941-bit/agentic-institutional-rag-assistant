# LangGraph Agentic RAG — Institutional Portal Query Assistant

An **Agentic Retrieval-Augmented Generation (Agentic RAG)** system built with **LangGraph**, **LangChain Tool Calling**, **Scikit-Learn TF-IDF Retrieval**, and **Streamlit** for **Bihar Government Engineering College & Polytechnic Web Portals**.

> **Internship Project:** Developed by **Nikhil Kumar** (B.Tech CSE — AI & ML, Government Engineering College, Khagaria) during an AI Internship at **Polytropic Services Pvt. Ltd., Patna**.

---

## Why Agentic RAG Over Standard RAG?
Standard single-pass RAG fails when students ask multi-part questions, use regional acronyms (*BSCC*, *PMS*, *CLC*, *CIA*, *UFM*, *back paper*), or ask about rules not yet published on the portal. This **LangGraph ReAct Agent** orchestrates four specialized tools in a reasoning loop:

1. **`search_institutional_circulars`** — Searches overlapping sliding-window chunks of official BEU/DSTTE/GEC notices using sublinear TF-IDF cosine similarity.
2. **`expand_academic_acronyms`** — Self-reflects on low-confidence hits and reformulates student slang/abbreviations into formal administrative terminology for a second retrieval pass.
3. **`raise_nodal_officer_ticket`** — Automatically logs structured escalation tickets (`outputs/escalated_tickets.json`) when a legitimate institutional question lacks a published circular.
4. **Out-of-Scope Guardrail** — Rejects unrelated general queries (weather, sports, train booking) without hallucinating or spamming nodal officers.

*(Supports **Google Gemini**, **OpenAI**, and local **Ollama** models out of the box—and includes an **Offline State-Machine Fallback** so the full agent trace runs even without an API key.)*

---

## Repository Structure
```text
agentic-institutional-rag-assistant/
├── data/
│   └── institutional_notices.csv   # 18 structured BEU, DSTTE, UGEAC, BSCC & Hostel SOPs
├── src/
│   ├── generate_corpus.py          # Generates the institutional circulars dataset
│   ├── retriever.py                # Sliding-window chunker + sublinear TF-IDF vector search
│   ├── tools.py                    # @tool definitions (search, acronym expander, ticket router)
│   ├── llm_factory.py              # Multi-provider LLM loader (Gemini / OpenAI / Ollama / Offline)
│   ├── agentic_rag.py              # LangGraph StateGraph orchestrator + CLI runner
│   └── app.py                      # Streamlit UI with live Agent Tool-Execution Trace
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure LLM Provider (Optional)
Copy `.env.example` to `.env` and set your preferred backend:
* **Google Gemini:** `GOOGLE_API_KEY=...`
* **OpenAI:** `OPENAI_API_KEY=...`
* **Local Ollama (Free):** `OLLAMA_MODEL=qwen2.5:7b`
* **No API Key:** Leave `.env` unset—the agent automatically runs in `offline-state-machine` mode.

### 3. Run via CLI
```bash
python src/agentic_rag.py --query "How do I apply for BSCC bonafide and what is the CLC no-dues process?"
```

### 4. Launch Streamlit Chat UI (with Live Agent Trace)
```bash
streamlit run src/app.py
```
