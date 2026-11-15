# Autonomous Manufacturing Equipment Maintenance Agent — Requirements Baseline

Sources: `topic.jpeg` (official brief, Topic #7), `Autonomous_Maintenance_Agent_Viva.pptx` (34 slides), `Autonomous_Maintenance_Agent_Viva_Guide.docx` (13 sections), plus an online search for similar projects (15 Nov 2026).
Tags: **[BRIEF]** = required by the official topic. **[PPT]/[DOC]** = something we committed to in our own viva material. Examiners will check both.

---

## 1. Topic (verbatim from the brief)

- **Type:** Product-oriented / AI agent system
- **Objective:** Build an autonomous maintenance agent with memory and custom execution tools. It diagnoses machine telemetry anomalies and issues work orders.
- **Technical approach:**
  1. A ReAct (Reasoning + Acting) agent built with **LangChain**, with tools for **CSV log parsing**, **live API calls** and **PDF manual search**.
  2. Agent memory (**Conversational Buffer / Entity Memory**) that tracks historical equipment failures.
  3. Evaluation of **execution efficiency**, **tool-selection accuracy** and **loop-failure resistance**.
- **Expected outcome:** An end-to-end **interactive agent dashboard**. It takes **equipment error codes**, queries maintenance manuals through **RAG**, and outputs **structured work orders**.

## 2. Formal problem statement ([PPT] slide 4, [DOC] §1.2)

> Given an equipment identifier, an error code or anomalous telemetry, the relevant technical documentation, and available historical incidents, how can a tool-using AI agent produce a reliable, evidence-grounded diagnosis and structured maintenance work order while controlling hallucination, tool failure, and unsafe autonomy?

**Research question (slide 11):** Does adding memory and evidence verification to a tool-using baseline improve diagnostic correctness and work-order quality, without unacceptable latency or unnecessary tool use?

| RQ | Question | How to test |
|---|---|---|
| RQ1 | Is the full agent more accurate, or better supported by evidence, than LLM-only? | Diagnosis metrics and citation support on held-out cases |
| RQ2 | Does incident memory help beyond manual RAG? | Memory ablation: recurrence recognition, false analogies |
| RQ3 | Does a verification gate make work orders more trustworthy? | Unsupported claims, conflicts caught, escalation behaviour |
| RQ4 | Can bounded tool routing keep quality while cutting failures and cost? | Full agent vs fixed workflow: success, tool calls, latency, recovery |

**Hypothesis (slide 29):** Against LLM-only, the full agent improves evidence coverage and work-order completeness. Against rules/retrieval, any accuracy gain has to be demonstrated, not assumed.

---

## 3. Deliverables (DoD = definition of done)

| ID | Deliverable | Source | DoD |
|---|---|---|---|
| D1 | Interactive agent dashboard | BRIEF, PPT s5 | Accepts asset ID, error code and CSV upload. Shows diagnosis, evidence, tool trace and work order. Has approve, edit and reject controls. |
| D2 | ReAct agent with custom tools (LangChain) | BRIEF | The agent calls the CSV parser, live API caller and PDF manual search on its own decision |
| D3 | Agent memory for failure history | BRIEF | Buffer memory (session) and entity/incident memory (per asset, across sessions) both work |
| D4 | RAG over maintenance manuals (PDF) | BRIEF | Retrieved passages come back with document, page and section references |
| D5 | Structured work-order output | BRIEF | Schema-validated JSON, with PDF export as an optional extra |
| D6 | Auditable tool trace / audit log | PPT s5, s7 | Each run stores the input snapshot, tools and arguments, outputs, sources and final human edits |
| D7 | Evaluation report | BRIEF, PPT s5, s12, s30 | Efficiency, tool-selection accuracy, loop-failure resistance, plus baselines and ablations |
| D8 | Reproducible test-case set | PPT s30, DOC §8.2 | Labelled cases with reference diagnosis, manual section and expected WO fields. Held out from memory. |
| D9 | Viva deck and guide (already done) | — | Update with real results once evaluation is complete |

---

## 4. Functional requirements

### 4.1 Input and validation
- **FR-01** Accept an equipment ID and an equipment error code as input. [BRIEF]
- **FR-02** Accept telemetry as a CSV upload/log file. [BRIEF]
- **FR-03** Accept telemetry from a live or simulated API. [BRIEF] (A mock REST service is enough; no real plant is needed. DOC §1.3)
- **FR-04** Validate inputs: asset identity, required columns, timestamp order, units, missing values and freshness. If validation fails, report a clear error and do not analyse. [DOC §4.3]

### 4.2 Tools (deterministic, typed, read-only first) [BRIEF + DOC §8.3]
| ID | Tool | Input → Output |
|---|---|---|
| FR-10 | `parse_telemetry_csv` | path/file ID, allowed columns/units → row count, time range, missingness, validation errors |
| FR-11 | `summarize_sensor_window` | asset, sensor, interval → min/max/mean, trend, percentiles, threshold breaches, quality flags |
| FR-12 | `call_live_api` (telemetry/asset status) | asset ID → latest readings and status. Needs timeout, retry and rate limit. |
| FR-13 | `search_manual` (PDF RAG) | model, error code, query → ranked passages, page/section, doc version, score |
| FR-14 | `find_similar_incidents` | asset/component, symptoms, code → incident IDs, similarity basis, action taken, outcome |
| FR-15 | `create_draft_work_order` | validated diagnosis and references → ticket ID with status DRAFT. Never writes for real without approval. |
| FR-16 | `record_review_outcome` | ticket ID, disposition, repair outcome → audit event and controlled memory update |
| FR-17 | Optional: `detect_anomaly` (z-score, IsolationForest, etc.) | window → anomaly flags and scores |

- **FR-18** All numerical calculations happen in tools. The LLM never does the arithmetic. [PPT s5, s7]
- **FR-19** Tool inputs and outputs are typed (Pydantic/JSON schema) and validated. [DOC §4.2]

### 4.3 Agent orchestration [BRIEF]
- **FR-20** The agent runs a ReAct loop (thought → action → observation) in LangChain. [BRIEF]
- **FR-21** A finite allow-list of tools is used, with a max-step limit, per-tool timeouts, bounded retries and an explicit stop/exit state. [PPT s7, DOC §10.1]
- **FR-22** The agent detects loops (the same call repeated with no progress) and stops or escalates. [BRIEF: loop-failure resistance]
- **FR-23** When information is missing, the agent asks the operator for context rather than guessing. [PPT s2]

### 4.4 Knowledge: RAG and memory
- **FR-30** Ingest PDF manuals: extract, chunk by section/procedure (one chunk per error code where possible), embed and index them in FAISS or Chroma. [BRIEF, PPT s9]
- **FR-31** Filter retrieval by equipment model/version, and always return a page/section reference. [PPT s9]
- **FR-32** **Conversational Buffer Memory** keeps context within a session. [BRIEF]
- **FR-33** **Entity Memory** is keyed by asset/component/fault and stores fault, cause, action, part, downtime and outcome. It persists across sessions in SQLite/Postgres. [BRIEF, PPT s9]
- **FR-34** Live telemetry, document knowledge and incident memory stay separate stores, each with its own provenance. [PPT s9, DOC §4.4]
- **FR-35** Memory updates happen only after technician review, and evaluation cases are never stored in memory (to prevent leakage). [DOC §4.3, §9.3]

### 4.5 Diagnosis, verification and output
- **FR-40** Output ranked fault hypotheses with confidence labels, plus supporting and contradicting evidence. [PPT s7, DOC §4.5]
- **FR-41** A verification step checks that cited passages exist, numbers match tool outputs and mandatory fields are filled. Conflicting or weak cases are escalated. [PPT s7, s29]
- **FR-42** If evidence is insufficient, the output says "possible cause" and does not claim certainty. [PPT s8]
- **FR-43** The work-order schema includes: WO ID, asset ID, reported issue, diagnostic status, ranked hypotheses (confidence plus evidence), recommended checks, safety notes, priority, manual page refs, incident IDs, approval status and audit-trace ID. [DOC §4.5]
- **FR-44** Every work order starts as a DRAFT. A human approves, edits or rejects it, and the feedback is stored as an incident. [PPT s7]

### 4.6 Dashboard [BRIEF]
- **FR-50** Input panel: asset, error code, CSV upload or "fetch live".
- **FR-51** Live agent trace showing each thought, tool call and observation.
- **FR-52** Evidence panel with telemetry charts, manual passages (with page) and similar incidents.
- **FR-53** Work-order view with approve/edit/reject and JSON/PDF export.
- **FR-54** Asset history view, showing what entity memory holds.
- Suggested stack: Streamlit (the precedent paper and most similar repos use it).

---

## 5. Non-functional and safety requirements
- **NFR-01** Autonomy covers levels L0–L2. L3 (ticket write) happens only after explicit human approval. **L4 (machine control) is out of scope.** [PPT s10]
- **NFR-02** Each key claim traces to a telemetry result, a manual page or an incident ID. [DOC §10.1]
- **NFR-03** Every run is reproducible: fixed seeds/temperature 0 for evaluation, logged model version, saved traces.
- **NFR-04** A latency budget per case is reported (median and p95).
- **NFR-05** Data hygiene: proprietary manuals are not sent to unapproved services, and the choice of LLM host is documented. [DOC §10.1]
- **NFR-06** The system can run locally with synthetic or public data. No factory access is needed. [PPT s5]

**Out of scope** [PPT s5]: unsupervised machine control, guaranteed root cause, safety-critical automated repair, plant-wide deployment, and RUL prediction (that would need a separately validated model).

---

## 6. Evaluation requirements [BRIEF + PPT s12, s30 + DOC §9]

**The three metrics the brief names (all mandatory):**
- **EV-01 Execution efficiency:** latency (median/p95), steps per case, tokens, cost per case, completion rate within the time budget.
- **EV-02 Tool-selection accuracy:** agent tool choices compared with a gold expected-tool sequence per case. Also successful-call rate and unnecessary calls.
- **EV-03 Loop-failure resistance:** loop/step-limit-exceeded rate, retry counts, and recovery success after injected failures.

**Further metrics we committed to:**
- **EV-04 Diagnosis:** top-1/top-k accuracy, macro-F1, confusion matrix.
- **EV-05 RAG:** Recall@k, Precision@k, source/page correctness, claim support (faithfulness).
- **EV-06 Work order:** field completeness, action relevance, priority accuracy, expert rubric.
- **EV-07 Memory usefulness:** with vs without memory, recurrence recognition, misapplied past cases.
- **EV-08 Escalation:** auto-accepted %, escalated %, error among accepted cases, missed escalations and false escalations.

**Baselines and ablations (same cases for all):**
- B0 rules/retrieval-only
- B1 LLM-only
- B2 RAG-only
- B3 agent without memory
- B4 full agent with memory
- B5 full agent with memory and verification
- Ablations remove one component at a time: RAG, memory, verification, bounded retries.

**Failure-injection test set (EV-03):** [PPT s30, DOC §9.3]
- Missing column or malformed CSV
- Unit mismatch or bad timestamps
- Unknown error code
- Manual for the wrong model version
- Irrelevant or contradictory RAG chunk, or a synonym mismatch
- API timeout, rate limit or malformed response
- Repeated-call loop
- Misleading similar incident
- Wrong numeric claim
- Conflicting indicators (noisy sensor)

---

## 7. Similar existing work (keep handy)

### Open-source repos (closest first)
| Repo | What it does | Overlap | What we do differently |
|---|---|---|---|
| [sermengi/industrial-maintenance-agent](https://github.com/sermengi/industrial-maintenance-agent) | LangGraph + FastAPI + Streamlit, 7 typed tools, pgvector RAG, human-approved WO drafts, 8 golden scenarios | Very high: tool contracts, HITL work orders, Streamlit | It has **no memory across requests** and only qualitative evaluation. We add entity memory, CSV/API telemetry tools and a quantitative tool-selection and loop evaluation. |
| [alpermana14/sufficiency-gated-maintenance-agent](https://github.com/alpermana14/sufficiency-gated-maintenance-agent) | Real conveyor CSV (temperature, vibration, noise), LightGBM forecasts, PDF manual tool, WO history vector store, retrieval-sufficiency gate, operator approval, React UI | High: telemetry → manual → WO and gating | It focuses on forecasting and a sufficiency gate. Ours centres on ReAct tool-selection and loop-robustness evaluation. Its sufficiency gate is a good idea to cite next to our verification gate. |
| [SaiVenkataGaneshBandaluppi/iot-sensor-anomaly-intelligence](https://github.com/SaiVenkataGaneshBandaluppi/iot-sensor-anomaly-intelligence) | 5-agent LangGraph: anomaly detection (z-score), failure analysis, maintenance-order generation, Streamlit | Medium | It has no PDF manual RAG |
| [Ameer-pasha/agentic-rag-predictive-maintenance](https://github.com/Ameer-pasha/agentic-rag-predictive-maintenance) | LangGraph agentic RAG over maintenance logs (Chroma) plus sensor CSV, with auto-escalation | Medium | It has no manual PDF and no WO schema |
| [nikhilpy/IOT---AGENT-RAG-FOR-FAULT-DETECTION](https://github.com/nikhilpy/IOT---AGENT-RAG-FOR-FAULT-DETECTION) | Retrieve → Detect → Validate → Explain over a manual PDF | Medium | A fixed pipeline, not a ReAct agent |
| [IBM/AssetOpsBench](https://github.com/IBM/AssetOpsBench) ([paper](https://arxiv.org/abs/2506.03828)) | Benchmark: 140+ industrial queries, IoT/FMSR/TSFM/Work-Order agents, simulated CouchDB IoT env | Evaluation methodology | **A strong candidate for borrowing evaluation tasks or design.** It found that the Tool-as-Agent approach beats Plan-Execute. |
| [IBM/ReActXen](https://github.com/IBM/ReActXen) ([EMNLP'25 industry](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-industry.24.pdf)) | ReAct-centred industrial multi-agent framework | ReAct in industrial settings | A reference implementation of ReAct for assets |

### Industry reference architectures
- [MongoDB multi-agent predictive maintenance](https://www.mongodb.com/docs/atlas/architecture/current/solutions-library/multi-agent-predictive-maintenance): LangGraph, with agents for anomaly, root cause, work order and scheduling. The WO agent reuses past work orders.
- [AWS: PdM with generative AI agents](https://aws.amazon.com/blogs/industries/enhance-predictive-maintenance-with-generative-ai-agents-on-aws): Bedrock Agents, using RAG over the motor manual to compare sensor readings against manual specifications.
- [Snowflake RAG equipment-maintenance quickstart](https://quickstarts.snowflake.com/guide/build_rag_based_equipment_maintenance_app_using_snowflake_cortex/index.html): a Streamlit RAG app for maintenance.
- [Intel: RAG for equipment maintenance](https://www.intel.com/content/www/us/en/developer/articles/technical/rag-delivering-nextgen-equipment-maintenance.html): a LangChain RAG code sample.

### Papers not yet in our literature review (consider adding)
- **AssetOpsBench** (IBM, arXiv 2506.03828, 2025): a benchmark for industrial maintenance agents.
- **CodeReAct** (IBM, [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/41453)): ReAct with executable code for event analysis and **work-order automation**, deployed in production.
- **MECHA** ([AHFE 2025](https://openaccess.cms-conferences.org/publications/book/978-1-964867-75-5/article/978-1-964867-75-5_140)): a multi-agent maintenance chat helper. It chunks manuals as **one chunk per error code**, which suits FR-30, and automates work-order completion.

### Positioning for the viva
Similar systems already exist, so **"nobody has built this" is not a defensible claim.** Our contribution is the one the PPT already states: a measured evaluation of reliability (tool-selection accuracy, loop-failure resistance, memory ablation, verification gate) with baselines. None of the repos above publishes that combination quantitatively.

---

## 8. Decisions still open / risks
1. **LangChain memory API:** the legacy `ConversationBufferMemory` / `ConversationEntityMemory` classes are deprecated in current LangChain (moved to `langchain-classic` in v1). The options are:
   - (a) use the legacy classes so the code literally matches the brief, or
   - (b) use LangChain v1 `create_agent` (LangGraph-backed) with a checkpointer for buffer memory and a custom SQLite entity store.

   Recommendation: (b), and in the report map it explicitly to "Conversational Buffer / Entity Memory".
2. **Equipment family and data:** pick one. Candidates are:
   - the AI4I 2020 PdM dataset (UCI; tabular, includes failure types)
   - CWRU bearing (vibration)
   - NASA C-MAPSS (used in a paper we cite)
   - a synthetic CNC/pump set with our own error codes

   We need one or two PDF manuals that match the chosen assets.
3. **LLM choice:** a hosted API or a local model (Ollama). This affects NFR-05 and cost metrics.
4. **Labelled case-set size:** target roughly 50–100 cases including failure injections, with gold tool sequences for EV-02.
5. **Live API:** a FastAPI mock that streams simulated readings and can inject timeouts or errors for EV-03.

---

## 9. Implementation status (15 Nov 2026)
The system is built in `maintenance_agent/`; see its README.md. The dashboard's **System** page has a requirement-to-file traceability table.
- D1–D8 are implemented. The offline evaluation (B0, FW) has run. LLM variants (B1–B5) need an API key: run `python -m eval.run_eval --variants B1,B2,B3,B4,B5`.
- Decisions from §8:
  1. Memory: custom ConversationBuffer + SQLite EntityMemory, mapped to the brief's wording.
  2. Data: AI4I-2020-calibrated synthetic CNC telemetry, with synthetic VMC-850 and HMC-500 manuals and the SOP-PM-07 policy.
  3. LLM: Groq free tier by default, switchable.
  4. Test set: 51 eval cases, 16 of them failure injections.
