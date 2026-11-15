import os
from dataclasses import asdict

import pandas as pd
import streamlit as st
from dotenv import set_key

from agent.config import API_KEY_ENV, DEFAULT_MODELS, ROOT, get_settings
from agent.rag import get_index
from app_lib.common import api_get, settings

st.title("System")
st.caption("LLM provider, guardrails, architecture and requirement traceability.")

s = settings()
c1, c2 = st.columns([1, 1.2], gap="large")
with c1, st.container(border=True):
    st.markdown("**:material/psychology: Language model**")
    providers = ["groq", "google_genai", "anthropic", "openai", "ollama", "heuristic"]
    names = {"groq": "Groq (free tier)", "google_genai": "Google Gemini (free tier)", "anthropic": "Anthropic Claude",
             "openai": "OpenAI", "ollama": "Ollama (local)", "heuristic": "Offline fixed workflow (no LLM)"}
    prov = st.selectbox("Provider", providers, index=providers.index(s.provider), format_func=names.get)
    model = st.text_input("Model", s.model if prov == s.provider else DEFAULT_MODELS[prov])
    env = API_KEY_ENV.get(prov)
    if env:
        has = bool(os.getenv(env))
        st.caption(f"`{env}`: " + (":green[set]" if has else ":orange[not set]"))
        key = st.text_input("API key", type="password", placeholder="paste to save into the local .env file",
                            help="Stored only in maintenance_agent/.env on this computer.")
    else:
        key = ""
    if st.button("Apply", type="primary", icon=":material/check:"):
        envf = ROOT / ".env"
        envf.touch(exist_ok=True)
        set_key(str(envf), "LLM_PROVIDER", prov)
        set_key(str(envf), "LLM_MODEL", model)
        os.environ["LLM_PROVIDER"], os.environ["LLM_MODEL"] = prov, model
        if key and env:
            set_key(str(envf), env, key.strip())
            os.environ[env] = key.strip()
        st.session_state.provider_override = prov
        st.session_state.model_override = model
        st.toast(f"Using {names[prov]} · {model}", icon=":material/check_circle:")
        st.rerun()
    st.caption("Free keys: Groq → console.groq.com/keys · Gemini → aistudio.google.com/apikey")

with c2, st.container(border=True):
    st.markdown("**:material/monitor_heart: Status**")
    idx = get_index()
    api = api_get("/health")
    st.dataframe(pd.DataFrame([
        {"Component": "LLM", "Status": f"{s.provider} / {s.model}", "OK": s.has_credentials()},
        {"Component": "Telemetry API", "Status": s.api_base, "OK": api is not None},
        {"Component": "RAG index", "Status": f"{len(idx.chunks)} chunks · {idx.mode}", "OK": bool(idx.chunks)},
        {"Component": "Memory DB", "Status": "data/maintenance.db (SQLite)", "OK": True},
    ]), hide_index=True, alt="System status", column_config={"OK": st.column_config.CheckboxColumn()})
    st.markdown("**:material/shield: Agent guardrails (loop-failure resistance)**")
    lim = asdict(get_settings().limits)
    desc = {"max_steps": "LLM reasoning turns per case", "max_tool_calls": "tool executions per case",
            "tool_timeout_s": "per-tool timeout (s)", "max_tool_retries": "automatic retries of transient errors",
            "max_duplicate_calls": "identical successful calls allowed", "max_blocked_calls": "blocked duplicates before abort",
            "max_consecutive_errors": "consecutive tool errors before abort",
            "observation_char_limit": "max characters of tool output returned to the LLM"}
    st.dataframe(pd.DataFrame([{"Limit": k, "Value": v, "Meaning": desc.get(k, "")} for k, v in lim.items()]),
                 hide_index=True, alt="Guardrail limits")

st.markdown("#### Architecture")
st.markdown("""
```mermaid
flowchart LR
  U[Technician / dashboard] -->|asset + error code| A
  subgraph A[ReAct agent - LangChain tool calling]
    direction TB
    T[Thought] --> C[Tool call] --> O[Observation] --> T
  end
  A --> L1[Live API caller] --> API[(Telemetry API)]
  A --> L2[CSV log parser] --> CSV[(CSV logs)]
  A --> S1[Telemetry stats + failure-physics rules]
  A --> R[RAG manual search] --> IDX[(PDF manuals index)]
  A --> M[Entity / incident memory] --> DB[(SQLite)]
  A -->|submit_diagnosis| V{Verification gate}
  V -->|accept| WO[Draft work order]
  V -->|escalate| ESC[Escalated work order]
  WO --> H[Technician approve / edit / reject]
  ESC --> H
  H -->|confirmed outcome| DB
  CB[Conversation buffer] -.-> A
```
""")

st.markdown("#### Requirement traceability")
st.dataframe(pd.DataFrame([
    ("Brief", "ReAct agent using LangChain", "agent/react_agent.py — explicit Thought→Action→Observation loop on LangChain chat models + StructuredTools"),
    ("Brief", "CSV log parser tool", "parse_telemetry_csv (agent/tools.py, agent/telemetry.py)"),
    ("Brief", "Live API caller tool", "get_asset_status, fetch_live_telemetry → sim/api_server.py (FastAPI)"),
    ("Brief", "PDF manual search (RAG)", "search_manual → agent/rag.py (section chunks, page refs, BM25 + dense, model filter)"),
    ("Brief", "Conversational buffer memory", "ConversationBufferMemory (agent/memory.py) → prompt + follow-up chat"),
    ("Brief", "Entity memory of failures", "EntityMemory SQLite incidents/facts → get_asset_history, find_similar_incidents"),
    ("Brief", "Execution efficiency", "latency, LLM/tool calls, tokens, cost per case (Evaluation page)"),
    ("Brief", "Tool-selection accuracy", "tool recall / precision / F1 / first-action accuracy vs gold tool groups"),
    ("Brief", "Loop-failure resistance", "guardrails above + failure-injection cases; completion & loop-failure rate"),
    ("Brief", "Dashboard: error code → RAG → structured work order", "Diagnose page → WorkOrder schema, PDF/JSON export"),
    ("Viva", "Deterministic numbers", "telemetry tools compute all values; verifier checks quoted numbers"),
    ("Viva", "Verification + escalation", "agent/verifier.py — 8 checks, ACCEPT / WARN / ESCALATE"),
    ("Viva", "Human approval (L0–L3, no L4)", "Work orders page; no machine-control tools exist"),
    ("Viva", "Audit trail", "audit_runs table, trace ID on every work order"),
    ("Viva", "Baselines B0–B5 + ablations", "eval/harness.py, Evaluation page"),
], columns=["Source", "Requirement", "Implementation"]), hide_index=True, alt="Requirement traceability")
