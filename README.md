# Autonomous Manufacturing Equipment Maintenance Agent with Tool Integration

Topic 7 · Product-oriented AI agent system. This is a LangChain **ReAct agent** with custom execution tools: a CSV log parser, a live API caller, PDF manual search (RAG), deterministic telemetry analytics, and entity and incident memory. It diagnoses CNC machine telemetry anomalies and drafts **structured work orders**. It runs behind an interactive dashboard and is evaluated for **execution efficiency, tool-selection accuracy and loop-failure resistance**.

## Quick start (Windows)

```bat
git clone https://github.com/Nami-181/autonomous-maintenance-agent.git
cd autonomous-maintenance-agent
run.bat
```

`run.bat` creates the virtual environment, generates the data on first run and opens the dashboard at http://localhost:8501.

Manual setup:

```bash
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m sim.make_data          # manuals, seed memory, CSV logs, eval cases
.venv\Scripts\streamlit run streamlit_app.py
```

**LLM key (free).** Create a Groq key at https://console.groq.com/keys. Paste it on the dashboard's **System** page, or copy `.env.example` to `.env` and fill in `GROQ_API_KEY`. Gemini, Claude, OpenAI and local Ollama also work.

**Without a key**, the app runs in **offline fixed-workflow mode**. A scripted planner drives the same tools, so every page works for a demo.

Reset memory to the seed state with `python -m sim.make_data --reset-db`.

## What's inside

| Layer | File(s) | Notes |
|---|---|---|
| ReAct agent loop | `agent/react_agent.py` | Explicit Thought → tool call → Observation loop on LangChain chat models and `StructuredTool`s |
| Guardrails | `agent/config.py` (`AgentLimits`) | Max steps and tool calls, per-tool timeout, bounded retry, duplicate-call blocking, error-limit abort, escalation |
| Tools | `agent/tools.py` | `get_asset_status`, `fetch_live_telemetry` (live API), `parse_telemetry_csv`, `analyze_telemetry`, `check_failure_rules`, `search_manual` (RAG), `get_asset_history`, `find_similar_incidents`, `submit_diagnosis` |
| Telemetry analytics | `agent/telemetry.py` | Validation (units, timestamps, flat-line and spike detection), stats and trends, AI4I 2020 failure physics |
| RAG | `agent/rag.py` | Section-aware PDF chunks with page refs, BM25 + bge-small dense hybrid (RRF), machine-model filter |
| Memory | `agent/memory.py` | `ConversationBufferMemory` (session window) and `EntityMemory` (SQLite incidents, facts, work orders, audit runs) |
| Verification | `agent/verifier.py` | Grounding, support, manual/model match, numeric consistency, rule cross-check, data quality, policy and completeness checks; decides ACCEPT / WARN / ESCALATE |
| Work orders | `agent/workorder.py`, `agent/schemas.py` | Pydantic schema, PDF export, technician approve/edit/reject that writes back to memory |
| Live API | `sim/api_server.py` | FastAPI mock IIoT gateway with switchable fault scenarios and failure injection (timeout / 500 / malformed) |
| Data | `sim/simulator.py`, `sim/make_manuals.py`, `sim/make_data.py` | Synthetic telemetry calibrated to the AI4I 2020 dataset; synthetic VMC-850 and HMC-500 manuals and the SOP-PM-07 policy |
| Evaluation | `eval/harness.py`, `eval/run_eval.py` | Variants B0, B1, B2, FW, B3, B4, B5 and B5U on 51 labelled cases, including 16 failure-injection cases |
| Dashboard | `streamlit_app.py`, `app_pages/*` | Control room, Diagnose, Work orders, Asset memory, Manuals, Evaluation, System |
| Tests | `tests/test_system.py` | 16 tests, including fake LLMs that loop, hallucinate tools or never submit |

## Evaluation

```bash
python -m eval.run_eval --variants B0,FW                                     # offline
python -m eval.run_eval --variants B1,B2,B3,B4,B5 --limit 15 --sleep 4       # with an LLM (free-tier friendly)
python -m eval.run_eval --variants B5,B5U --tags robustness                  # guardrail ablation
```

Results are written to `eval/results/<timestamp>/`: `runs.jsonl`, `summary.csv` and `report.md`. They also appear on the Evaluation page.

| Variant | Meaning |
|---|---|
| B0 | Rules + retrieval only (no LLM) |
| B1 | LLM only (raw rows in the prompt) |
| B2 | RAG only (one LLM call with manual passages) |
| FW | Fixed workflow in the agent loop (no LLM), the RQ4 comparison |
| B3 | ReAct agent without memory |
| B4 | + entity/incident memory |
| B5 | + verification gate (full system) |
| B5U | B5 without guardrails (ablation) |

The metrics are diagnosis accuracy and macro-F1, outcome correctness, coverage, false and missed escalations, priority accuracy, tool recall/precision/F1 and first-action accuracy, manual Recall@3 and citation accuracy, work-order completeness, completion rate, loop-failure rate, robustness on injected failures, API recovery, latency (median and p95), LLM and tool calls, tokens and cost.

**Honest caveat for the viva.** The telemetry is synthetic and was generated with the same AI4I failure physics that the deterministic rules encode, so B0 is close to an oracle on clean cases *by construction*. Make the agent's case through evidence grounding, work-order quality, robustness and ambiguous cases, and by comparing B3/B4/B5 against B1/B2. Don't rest it on raw accuracy against B0. This is the lesson of Paper 4 (retrieval-only can beat RAG).

**Free-tier note.** A full LLM evaluation (51 cases × 5 LLM variants, about 6 calls per agent run) exceeds Groq's and Gemini's free daily token limits. Use `--limit` and `--tags`, spread runs over days, or use a cheap paid key (Claude Haiku or GPT-4.1-mini costs roughly $1–3 for the full set).

## Safety scope

The agent covers autonomy levels L0–L2: retrieve, recommend and run read-only diagnostic tools. Work orders are created as DRAFT or ESCALATED and need technician approval (L3 only after approval). There are no machine-control tools (L4 is out of scope).

## Data sources

Telemetry channels and failure modes follow the **AI4I 2020 Predictive Maintenance Dataset** (S. Matzka, UCI Machine Learning Repository, CC BY 4.0). The manuals are synthetic, because OEM manuals are copyrighted. You can add any real PDF manual on the Manuals page, for example the publicly downloadable Haas mill operator's manual.
