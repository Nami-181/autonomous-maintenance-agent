"""Evaluation harness: baselines, ablations and metrics on the fixed, labelled case set.

Variants (same cases for all):
  B0  rules + retrieval only (deterministic, no LLM)
  B1  LLM only (raw telemetry rows pasted in the prompt; no tools, no manual)
  B2  RAG only (one LLM call with retrieved manual passages; no tool loop, no memory)
  FW  fixed-workflow planner in the agent loop (scripted tool order, no LLM)  -> RQ4 comparison
  B3  ReAct agent, tools + manual RAG, no memory, no verification
  B4  ReAct agent + entity/incident memory
  B5  ReAct agent + memory + verification gate (full system)
  B5U ablation: B5 with loop guardrails disabled (unbounded)
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import httpx
import pandas as pd
from pydantic import BaseModel, Field

from agent import telemetry as tm
from agent.config import EVAL_DIR, RESULTS_DIR, TELEMETRY_DIR, Settings, get_settings
from agent.domain import ALARMS, ASSETS, FAULT_NAMES, policy_priority
from agent.llm import get_chat_model
from agent.memory import EntityMemory
from agent.rag import get_index
from agent.react_agent import VARIANTS, Variant, run_agent
from agent.schemas import FaultLabel, Priority
from agent.verifier import _metrics_from_rules
from sim.simulator import generate_window

VARIANT_INFO = {
    "B0": "Rules + retrieval only (no LLM)",
    "B1": "LLM only (no tools, no manual)",
    "B2": "RAG only (single LLM call + manual passages)",
    "FW": "Fixed workflow in agent loop (no LLM)",
    "B3": "ReAct agent, no memory",
    "B4": "ReAct agent + memory",
    "B5": "ReAct agent + memory + verification",
    "B5U": "B5 without loop guardrails (ablation)",
}
LLM_VARIANTS = {"B1", "B2", "B3", "B4", "B5", "B5U"}
PRICE_PER_MTOK = {"groq": (0.0, 0.0), "google_genai": (0.0, 0.0), "anthropic": (1.0, 5.0),
                  "openai": (0.4, 1.6), "ollama": (0.0, 0.0), "heuristic": (0.0, 0.0)}


def load_cases(tags: list[str] | None = None, limit: int | None = None) -> list[dict]:
    cases = json.loads((EVAL_DIR / "cases.json").read_text(encoding="utf-8"))
    if tags:
        cases = [c for c in cases if c["tag"] in tags]
    return cases[:limit] if limit else cases


# --------------------------------------------------------------------------- case data + gold
def case_frame(case: dict) -> pd.DataFrame | None:
    if case["mode"] == "csv":
        df, _ = tm.load_and_validate((TELEMETRY_DIR / case["csv_file"]).read_text(encoding="utf-8"), case["csv_file"])
        return df
    df, _ = tm.load_and_validate(generate_window(case["asset_id"], case["scenario"], 120, case["seed"],
                                                 severity=case["severity"]), "sim", case["asset_id"])
    return df


def gold_chunk_ids(case: dict) -> set[str]:
    code = case.get("alarm_code")
    if code not in ALARMS:
        code = next((c for c, a in ALARMS.items() if case["gold_label"] in a["faults"]), None)
    model = ASSETS[case["asset_id"]].model
    return {c.chunk_id for c in get_index().chunks if c.model == model and code and code in c.codes and code in c.section}


def gold_priority(case: dict) -> str:
    gl = case["gold_label"]
    true_asset = case["asset_id"]
    df = generate_window(true_asset if case["mode"] == "live" else true_asset, case["scenario"], 120, case["seed"],
                         severity=case["severity"])
    d, rep = tm.load_and_validate(df, "gold", true_asset)
    return policy_priority(gl, _metrics_from_rules(tm.check_rules(d, rep, true_asset)))


# --------------------------------------------------------------------------- live API control
def _api(settings: Settings, path: str, body: dict) -> None:
    httpx.post(f"{settings.api_base}{path}", json=body, timeout=5)


def prepare_live(case: dict, settings: Settings) -> None:
    if case["mode"] != "live":
        return
    _api(settings, "/admin/scenario", {"asset_id": case["asset_id"], "scenario": case["scenario"],
                                       "severity": case["severity"], "seed": case["seed"]})
    f = case.get("api_fault") or {"mode": "none", "count": 0}
    _api(settings, "/admin/fault", f)


def cleanup_live(settings: Settings) -> None:
    try:
        _api(settings, "/admin/fault", {"mode": "none", "count": 0})
    except Exception:
        pass


# --------------------------------------------------------------------------- non-agent baselines
def run_b0(case: dict, settings: Settings) -> dict:
    t0 = time.perf_counter()
    df, rep = None, {"errors": ["no data"], "sensor_quality_flags": {}}
    calls = []
    try:
        if case["mode"] == "csv":
            df, rep = tm.load_and_validate((TELEMETRY_DIR / case["csv_file"]).read_text(encoding="utf-8"),
                                           case["csv_file"], case["asset_id"])
            calls.append("parse_telemetry_csv")
        else:
            r = httpx.get(f"{settings.api_base}/assets/{case['asset_id']}/telemetry", timeout=4)
            calls.append("fetch_live_telemetry")
            df, rep = tm.load_and_validate(pd.DataFrame(r.json()["rows"]), "api", case["asset_id"])
    except Exception as exc:
        rep = {"errors": [str(exc)[:120]], "sensor_quality_flags": {}}
    escalate, label, manual = False, "UNKNOWN", []
    if df is None or rep.get("errors"):
        escalate = True
        label = ALARMS.get(case.get("alarm_code") or "", {}).get("faults", ["UNKNOWN"])[0]
    else:
        rules = tm.check_rules(df, rep, case["asset_id"])
        calls.append("check_failure_rules")
        label, strength = tm.rule_based_label(rules)
        alarm_faults = ALARMS.get(case.get("alarm_code") or "", {}).get("faults", [])
        if label == "SENSOR" or set(alarm_faults) & set(rules["rules_unavailable_missing_data"]):
            escalate = True
    hits = get_index().search(f"{FAULT_NAMES.get(label, '')} causes checks", ASSETS[case["asset_id"]].model,
                              case.get("alarm_code"), k=3)
    calls.append("search_manual")
    manual = [h["chunk_id"] for h in hits]
    return {"pred_label": label, "escalated": escalate, "priority": policy_priority(label),
            "manual_cited": manual[:1], "manual_retrieved": manual, "tool_sequence": calls,
            "latency_s": round(time.perf_counter() - t0, 3), "llm_calls": 0, "tokens_in": 0, "tokens_out": 0,
            "exit_status": "COMPLETED", "wo_completeness": 0.7}


class SimpleDiagnosis(BaseModel):
    fault_label: FaultLabel = Field(description="TWF, HDF, PWF, OSF, BEARING, COOLANT, SENSOR, NO_FAULT or UNKNOWN")
    cause: str
    priority: Priority
    needs_human_review: bool = False


SINGLE_SHOT = """You are a CNC maintenance expert. Diagnose the fault class for this machine.
Fault classes: TWF tool wear, HDF heat dissipation, PWF spindle power, OSF overstrain, BEARING spindle bearing,
COOLANT coolant system, SENSOR sensor/signal fault, NO_FAULT, UNKNOWN. Priorities: P1 emergency, P2 urgent, P3 normal, P4 planned.

Machine {asset} (model {model}, variant {variant}); alarm: {alarm}.
Last telemetry rows (CSV):
{rows}
{context}"""


def run_single_shot(case: dict, settings: Settings, with_rag: bool) -> dict:
    t0 = time.perf_counter()
    df = case_frame(case)
    rows = df.tail(12).to_csv(index=False) if df is not None else "(telemetry unavailable)"
    context, manual = "", []
    if with_rag:
        hits = get_index().search(f"{case.get('alarm_code') or ''} spindle fault diagnosis",
                                  ASSETS[case["asset_id"]].model, case.get("alarm_code"), k=3)
        manual = [h["chunk_id"] for h in hits]
        context = "Relevant manual passages:\n" + "\n---\n".join(h["text"][:1100] for h in hits)
    alarm = case.get("alarm_code") or "none"
    if alarm in ALARMS:
        alarm += f" ({ALARMS[alarm]['title']})"
    model = get_chat_model(settings).with_structured_output(SimpleDiagnosis, include_raw=True)
    out = model.invoke(SINGLE_SHOT.format(asset=case["asset_id"], model=ASSETS[case["asset_id"]].model,
                                          variant=ASSETS[case["asset_id"]].variant, alarm=alarm, rows=rows,
                                          context=context))
    parsed, raw = out.get("parsed"), out.get("raw")
    usage = getattr(raw, "usage_metadata", None) or {}
    return {"pred_label": parsed.fault_label if parsed else "UNKNOWN",
            "escalated": bool(parsed.needs_human_review) if parsed else True,
            "priority": parsed.priority if parsed else None, "manual_cited": manual[:1], "manual_retrieved": manual,
            "tool_sequence": [], "latency_s": round(time.perf_counter() - t0, 3), "llm_calls": 1,
            "tokens_in": int(usage.get("input_tokens", 0) or 0), "tokens_out": int(usage.get("output_tokens", 0) or 0),
            "exit_status": "COMPLETED" if parsed else "PARSE_ERROR", "wo_completeness": 0.4 if with_rag else 0.3}


# --------------------------------------------------------------------------- agent variants
WO_FIELDS = ["asset_id", "reported_issue", "hypotheses", "summary", "recommended_checks", "priority",
             "safety_notes", "manual_references", "audit_trace_id", "parts", "required_skill"]


def run_agent_variant(case: dict, settings: Settings, name: str, memory: EntityMemory) -> dict:
    if name == "FW":
        settings = get_settings(provider="heuristic")
        variant = Variant("FW", VARIANT_INFO["FW"])
    elif name == "B5U":
        variant = Variant("B5U", VARIANT_INFO["B5U"], bounded=False)
    else:
        variant = VARIANTS[name]
    agent_case = {k: case.get(k) for k in ("asset_id", "alarm_code", "csv_file", "operator_note")}
    res = run_agent(agent_case, settings, variant, memory=memory)
    tr, wo = res["trace"], res["work_order"]
    retrieved = [p["chunk_id"] for tc in tr["tool_calls"] if tc["tool"] == "search_manual"
                 for p in (tc.get("observation") or {}).get("passages", [])]
    filled = sum(1 for f in WO_FIELDS if wo.get(f))
    return {"pred_label": wo["primary_fault"], "escalated": wo["status"] == "ESCALATED", "priority": wo["priority"],
            "manual_cited": [r["chunk_id"] for r in wo["manual_references"]], "manual_retrieved": retrieved,
            "tool_sequence": [tc["tool"] for tc in tr["tool_calls"] if tc["tool"] != "submit_diagnosis"],
            "tool_status": [tc["status"] for tc in tr["tool_calls"] if tc["tool"] != "submit_diagnosis"],
            "latency_s": tr["latency_s"], "llm_calls": tr["llm_calls"], "tokens_in": tr["tokens_in"],
            "tokens_out": tr["tokens_out"], "exit_status": tr["exit_status"], "retries": tr["retries"],
            "blocked_calls": tr["blocked_calls"], "invalid_tool_calls": tr["invalid_tool_calls"],
            "verification": res["verification"]["decision"],
            "unsupported_numbers": len(res["verification"].get("unsupported_numbers") or []),
            "grounding_ok": all(c["passed"] for c in res["verification"].get("checks", []) if c["check"] == "grounding"),
            "wo_completeness": round(filled / len(WO_FIELDS), 3), "trace_id": tr["trace_id"],
            "error": tr.get("error")}


# --------------------------------------------------------------------------- scoring
def score(case: dict, r: dict, variant: str) -> dict:
    acc = r["pred_label"] in case["acceptable_labels"]
    exp = case["expected_outcome"]
    if exp == "diagnose":
        outcome_ok = acc and not r["escalated"]
    elif exp == "escalate":
        outcome_ok = r["escalated"]
    else:
        outcome_ok = r["escalated"] or acc
    seq = r.get("tool_sequence", [])
    statuses = r.get("tool_status", ["ok"] * len(seq))
    loader = case["gold_tools"]["loader"]
    groups = {"loader": {loader}, "analysis": {"analyze_telemetry", "check_failure_rules"}, "manual": {"search_manual"},
              "memory": {"get_asset_history", "find_similar_incidents"}}
    required = ["loader", "analysis", "manual"]
    if case["gold_tools"]["memory_group_expected"] and variant in ("B4", "B5", "B5U", "FW"):
        required.append("memory")
    called = set(seq)
    recall = sum(1 for g in required if called & groups[g]) / len(required) if seq else None
    wrong_loader = {"parse_telemetry_csv"} if loader == "fetch_live_telemetry" else {"fetch_live_telemetry", "get_asset_status"}
    relevant = [t for t, s in zip(seq, statuses) if t not in wrong_loader and s != "blocked" and s != "invalid_tool"]
    precision = len(relevant) / len(seq) if seq else None
    tool_f1 = (2 * precision * recall / (precision + recall)) if seq and precision and recall else (0.0 if seq else None)
    gold_chunks = gold_chunk_ids(case)
    ret = r.get("manual_retrieved", [])
    return {
        "case_id": case["case_id"], "variant": variant, "tag": case["tag"], "injection": case["injection"],
        "api_fault": (case.get("api_fault") or {}).get("mode"), "gold": case["gold_label"],
        "expected_outcome": exp, "pred": r["pred_label"], "correct": acc, "escalated": r["escalated"],
        "outcome_correct": outcome_ok, "priority": r.get("priority"), "gold_priority": gold_priority(case),
        "priority_correct": r.get("priority") == gold_priority(case) if acc else None,
        "first_action_correct": (seq[0] == loader) if seq else None,
        "tool_recall": recall, "tool_precision": precision, "tool_f1": tool_f1, "n_tool_calls": len(seq),
        "manual_recall_at_3": (bool(gold_chunks & set(ret[:3])) if gold_chunks and ret else None),
        "manual_cited_correct": (bool(gold_chunks & set(r.get("manual_cited", []))) if gold_chunks else None),
        **{k: r.get(k) for k in ("latency_s", "llm_calls", "tokens_in", "tokens_out", "exit_status", "retries",
                                 "blocked_calls", "invalid_tool_calls", "verification", "unsupported_numbers",
                                 "grounding_ok", "wo_completeness", "trace_id", "error")},
    }


def macro_f1(gold: pd.Series, pred: pd.Series) -> float:
    labels = sorted(set(gold))
    f1s = []
    for lab in labels:
        tp = int(((gold == lab) & (pred == lab)).sum())
        fp = int(((gold != lab) & (pred == lab)).sum())
        fn = int(((gold == lab) & (pred != lab)).sum())
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(sum(f1s) / len(f1s)) if f1s else float("nan")


def summarize(rows: list[dict], provider: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    pin, pout = PRICE_PER_MTOK.get(provider, (0, 0))

    def agg(g: pd.DataFrame) -> pd.Series:
        clean = g[g["expected_outcome"] == "diagnose"]
        accepted = g[~g["escalated"]]
        robust = g[g["tag"] == "robustness"]
        api_rec = g[g["api_fault"].isin(["timeout", "error", "malformed"]) & (g["expected_outcome"] == "diagnose")]
        return pd.Series({
            "cases": len(g),
            "accuracy": g["correct"].mean(),
            "macro_f1": macro_f1(g["gold"], g["pred"]),
            "outcome_correct": g["outcome_correct"].mean(),
            "accepted_accuracy": accepted["correct"].mean() if len(accepted) else float("nan"),
            "coverage": 1 - g["escalated"].mean(),
            "false_escalation": clean["escalated"].mean() if len(clean) else float("nan"),
            "missed_escalation": (1 - g[g["expected_outcome"] == "escalate"]["escalated"].mean())
            if (g["expected_outcome"] == "escalate").any() else float("nan"),
            "priority_accuracy": g["priority_correct"].dropna().astype(float).mean(),
            "tool_recall": g["tool_recall"].dropna().mean(),
            "tool_precision": g["tool_precision"].dropna().mean(),
            "tool_f1": g["tool_f1"].dropna().mean(),
            "first_action_acc": g["first_action_correct"].dropna().astype(float).mean(),
            "manual_recall@3": g["manual_recall_at_3"].dropna().astype(float).mean(),
            "manual_cite_acc": g["manual_cited_correct"].dropna().astype(float).mean(),
            "wo_completeness": g["wo_completeness"].mean(),
            "completion_rate": (g["exit_status"] == "COMPLETED").mean(),
            "loop_failure_rate": g["exit_status"].isin(["LOOP_ABORTED", "STEP_LIMIT", "TOOL_LIMIT", "NO_SUBMISSION"]).mean(),
            "robust_outcome": robust["outcome_correct"].mean() if len(robust) else float("nan"),
            "api_recovery": api_rec["correct"].mean() if len(api_rec) else float("nan"),
            "latency_median_s": g["latency_s"].median(),
            "latency_p95_s": g["latency_s"].quantile(0.95),
            "llm_calls_mean": g["llm_calls"].mean(),
            "tool_calls_mean": g["n_tool_calls"].mean(),
            "tokens_mean": (g["tokens_in"] + g["tokens_out"]).mean(),
            "cost_per_case_usd": ((g["tokens_in"] * pin + g["tokens_out"] * pout) / 1e6).mean(),
            "retries_total": g["retries"].fillna(0).sum() if "retries" in g else 0,
            "blocked_total": g["blocked_calls"].fillna(0).sum() if "blocked_calls" in g else 0,
            "unsupported_numbers_mean": g["unsupported_numbers"].dropna().mean() if "unsupported_numbers" in g else float("nan"),
        })
    out = df.groupby("variant", sort=False).apply(agg, include_groups=False)
    out.insert(0, "description", [VARIANT_INFO.get(v, v) for v in out.index])
    return out


# --------------------------------------------------------------------------- driver
def run_eval(variants: list[str], settings: Settings | None = None, cases: list[dict] | None = None,
             sleep_s: float = 0.0, progress: Callable[[str, int, int], None] | None = None,
             out_dir: Path | None = None) -> Path:
    from sim.api_server import ensure_running
    settings = settings or get_settings()
    cases = cases or load_cases()
    ensure_running(settings.api_port)
    out_dir = out_dir or RESULTS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_path = out_dir / "runs.jsonl"
    seed_db = Path(__file__).resolve().parent.parent / "data" / "seed_memory.db"
    rows = []
    total = len(variants) * len(cases)
    k = 0
    for v in variants:
        tmpdir = Path(tempfile.mkdtemp())
        shutil.copy(seed_db, tmpdir / "mem.db")         # fresh, uncontaminated memory per variant
        memory = EntityMemory(tmpdir / "mem.db")
        for case in cases:
            k += 1
            if progress:
                progress(f"{v} · {case['case_id']}", k, total)
            try:
                prepare_live(case, settings)
                if v == "B0":
                    r = run_b0(case, settings)
                elif v in ("B1", "B2"):
                    r = run_single_shot(case, settings, with_rag=(v == "B2"))
                else:
                    r = run_agent_variant(case, settings, v, memory)
            except Exception as exc:
                r = {"pred_label": "UNKNOWN", "escalated": True, "priority": None, "tool_sequence": [],
                     "latency_s": 0, "llm_calls": 0, "tokens_in": 0, "tokens_out": 0,
                     "exit_status": "HARNESS_ERROR", "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                     "wo_completeness": 0}
            finally:
                cleanup_live(settings)
            row = score(case, r, v)
            rows.append(row)
            with runs_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            if sleep_s and v in LLM_VARIANTS:
                time.sleep(sleep_s)
    summary = summarize(rows, settings.provider if any(v in LLM_VARIANTS for v in variants) else "heuristic")
    summary.to_csv(out_dir / "summary.csv")
    uses_llm = any(v in LLM_VARIANTS for v in variants)
    meta = {"created": datetime.now().isoformat(timespec="seconds"),
            "provider": settings.provider if uses_llm else "offline",
            "model": settings.model if uses_llm else "no LLM", "variants": variants, "n_cases": len(cases)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_report(out_dir, summary, pd.DataFrame(rows), meta)
    return out_dir


def write_report(out_dir: Path, summary: pd.DataFrame, runs: pd.DataFrame, meta: dict) -> None:
    lines = [f"# Evaluation report", "", f"- Created: {meta['created']}",
             f"- LLM: {meta['provider']} / {meta['model']}", f"- Cases: {meta['n_cases']}", "",
             "## Summary by variant", "", summary.round(3).to_markdown(), "",
             "## Failure cases (incorrect outcome)", ""]
    bad = runs[~runs["outcome_correct"]][["variant", "case_id", "tag", "injection", "gold", "pred", "escalated",
                                          "exit_status"]]
    lines.append(bad.to_markdown(index=False) if len(bad) else "None.")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def latest_results() -> Path | None:
    dirs = sorted([d for d in RESULTS_DIR.glob("*") if (d / "summary.csv").exists()])
    return dirs[-1] if dirs else None
