"""ReAct (Reasoning + Acting) maintenance agent built on LangChain primitives.

The loop is implemented explicitly (rather than hidden inside a prebuilt executor) so that every
guardrail is visible, configurable and measurable:

    Thought -> Action (tool call) -> Observation -> ... -> submit_diagnosis

Guardrails (loop-failure resistance): max reasoning steps, max tool calls, per-tool timeout,
bounded automatic retry for transient errors, duplicate-call blocking, abort after repeated
blocked or failing calls, and graceful escalation when no valid diagnosis is produced.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import ValidationError

from agent.config import Settings, get_settings
from agent.domain import ALARMS, ASSETS
from agent.llm import get_chat_model
from agent.memory import ConversationBufferMemory, EntityMemory
from agent.schemas import DiagnosisSubmission
from agent.tools import ALL_TOOLS, MEMORY_TOOLS, ToolContext, ToolError, build_tools
from agent.verifier import verify
from agent.workorder import build_work_order

SYSTEM_PROMPT = """You are an autonomous maintenance-diagnostics agent for CNC machining centers.
You work in a ReAct loop: think, call a tool, read the observation, repeat.

Rules:
1. Before each tool call write ONE short line starting with "Thought:" saying what you need and why.
2. Gather evidence with tools. Never invent or calculate numbers yourself; quote numbers only as returned by tools.
3. Typical investigation: load telemetry (fetch_live_telemetry for live data, or parse_telemetry_csv when a CSV log file is given)
   -> check_failure_rules and analyze_telemetry -> search_manual for the alarm/fault -> history tools if available -> submit_diagnosis.
4. Read the data-quality report. Do not base a mechanical diagnosis on a flat-lined, spiky or missing channel; consider SENSOR instead.
   If a channel needed for a fault is missing, say so and request human review.
5. If a tool fails you may retry once or use an alternative; never repeat an identical call.
6. Past incidents are analogies, not proof of the current cause.
7. Priority follows plant policy SOP-PM-07: P1 emergency, P2 urgent, P3 normal, P4 planned.
8. In submit_diagnosis cite evidence IDs (E1, E2, ...) shown in observations, manual chunk_ids and incident_ids.
9. If evidence is conflicting or insufficient, set needs_human_review=true and ask the technician a question.
10. Finish by calling submit_diagnosis exactly once. Never answer in plain text only. Never issue machine-control commands."""


@dataclass
class Variant:
    """Configuration of one system variant (used for baselines/ablations)."""
    name: str = "B5"
    label: str = "Full agent + memory + verification"
    use_memory: bool = True
    use_verification: bool = True
    tools: set[str] = field(default_factory=lambda: set(ALL_TOOLS))
    bounded: bool = True          # guardrails on (ablation: off = very loose limits)


VARIANTS = {
    "B3": Variant("B3", "Agent without memory", use_memory=False, use_verification=False,
                  tools=set(ALL_TOOLS) - MEMORY_TOOLS),
    "B4": Variant("B4", "Agent with memory", use_memory=True, use_verification=False),
    "B5": Variant("B5", "Agent + memory + verification", use_memory=True, use_verification=True),
}


def case_prompt(case: dict, buffer: ConversationBufferMemory | None, entity_hint: str | None) -> str:
    asset = ASSETS.get(case.get("asset_id", ""))
    lines = ["New maintenance request."]
    lines.append(f"Machine: {case.get('asset_id')} ({asset.model + ', variant ' + asset.variant if asset else 'unknown model'})")
    code = case.get("alarm_code")
    if code:
        lines.append(f"Reported alarm: {code} - {ALARMS.get(code, {}).get('title', 'not in alarm list')}")
    else:
        lines.append("Reported alarm: none (operator report / scheduled check)")
    if case.get("csv_file"):
        lines.append(f"Telemetry: CSV log file '{case['csv_file']}' (use parse_telemetry_csv).")
    else:
        lines.append("Telemetry: use the live telemetry API.")
    if case.get("operator_note"):
        lines.append(f"Operator note: {case['operator_note']}")
    if entity_hint:
        lines.append(f"Entity memory summary: {entity_hint}")
    if buffer and buffer.turns:
        lines.append("Earlier in this conversation:\n" + buffer.as_text())
    payload = {k: case.get(k) for k in ("asset_id", "alarm_code", "csv_file")}
    lines.append(f"CASE_JSON: {json.dumps(payload)}")
    return "\n".join(lines)


def _sig(name: str, args: dict) -> str:
    return name + json.dumps(args, sort_keys=True, default=str)


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [truncated {len(text) - limit} chars]"


def run_agent(
    case: dict,
    settings: Settings | None = None,
    variant: Variant | None = None,
    memory: EntityMemory | None = None,
    buffer: ConversationBufferMemory | None = None,
    on_event: Callable[[dict], None] | None = None,
    model=None,
) -> dict:
    settings = settings or get_settings()
    variant = variant or VARIANTS["B5"]
    memory = memory or EntityMemory()
    lim = settings.limits
    if not variant.bounded:
        lim = type(lim)(max_steps=25, max_tool_calls=40, tool_timeout_s=30, max_tool_retries=0,
                        max_duplicate_calls=99, max_blocked_calls=99, max_consecutive_errors=99,
                        observation_char_limit=lim.observation_char_limit)
    emit = on_event or (lambda e: None)

    ctx = ToolContext(settings=settings, memory=memory, asset_id=case.get("asset_id"))
    tools = build_tools(ctx, variant.tools)
    tool_map = {t.name: t for t in tools}

    trace: dict = {
        "trace_id": "TR-" + uuid.uuid4().hex[:8].upper(), "started_at": datetime.now().isoformat(timespec="seconds"),
        "case": case, "asset_id": case.get("asset_id"), "variant": variant.name, "variant_label": variant.label,
        "provider": settings.provider, "model": settings.model, "steps": [], "tool_calls": [],
        "llm_calls": 0, "tokens_in": 0, "tokens_out": 0, "retries": 0, "blocked_calls": 0,
        "invalid_tool_calls": 0, "nudges": 0, "exit_status": None, "error": None,
    }
    t_start = time.perf_counter()

    entity_hint = None
    if variant.use_memory and case.get("asset_id") in ASSETS:
        prof = memory.asset_profile(case["asset_id"])
        if prof.get("recurring_faults") or prof.get("entity_facts"):
            entity_hint = (f"recurring faults on this machine: {', '.join(prof['recurring_faults']) or 'none'}; "
                           f"{prof['incident_count']} past incidents (use get_asset_history for details).")

    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(case_prompt(case, buffer, entity_hint))]
    try:
        llm = (model or get_chat_model(settings)).bind_tools(tools)
    except Exception as exc:
        trace.update(exit_status="CONFIG_ERROR", error=str(exc))
        emit({"type": "error", "message": str(exc)})
        return _finish(trace, None, None, ctx, case, memory, variant, t_start, emit)

    submission: DiagnosisSubmission | None = None
    sig_counts: Counter = Counter()
    sig_last_ok: dict[str, str] = {}
    consecutive_errors = 0
    evidence_n = 0
    executor = cf.ThreadPoolExecutor(max_workers=2)

    for step in range(1, lim.max_steps + 1):
        t0 = time.perf_counter()
        try:
            ai: AIMessage = llm.invoke(messages)
        except Exception as exc:  # provider/network/rate-limit after internal retries
            trace.update(exit_status="LLM_ERROR", error=f"{type(exc).__name__}: {str(exc)[:300]}")
            emit({"type": "error", "message": trace["error"]})
            break
        trace["llm_calls"] += 1
        usage = getattr(ai, "usage_metadata", None) or {}
        trace["tokens_in"] += int(usage.get("input_tokens", 0) or 0)
        trace["tokens_out"] += int(usage.get("output_tokens", 0) or 0)
        thought = ai.content if isinstance(ai.content, str) else " ".join(
            p.get("text", "") for p in ai.content if isinstance(p, dict))
        thought = thought.strip()
        step_rec = {"step": step, "thought": thought, "llm_latency_s": round(time.perf_counter() - t0, 2), "actions": []}
        trace["steps"].append(step_rec)
        emit({"type": "thought", "step": step, "text": thought})

        if not ai.tool_calls:
            trace["nudges"] += 1
            if trace["nudges"] > 2:
                trace["exit_status"] = "NO_SUBMISSION"
                break
            messages.append(ai)
            messages.append(HumanMessage("You must call a tool. When the investigation is complete call submit_diagnosis."))
            continue
        messages.append(ai)

        stop_reason = None
        for call in ai.tool_calls:
            name, args, call_id = call["name"], call.get("args") or {}, call.get("id") or uuid.uuid4().hex[:8]
            rec = {"step": step, "tool": name, "args": args, "status": None, "latency_s": 0.0,
                   "evidence_id": None, "error": None, "retries": 0}
            emit({"type": "tool_start", "step": step, "tool": name, "args": args})

            # ---- final answer
            if name == "submit_diagnosis":
                try:
                    submission = DiagnosisSubmission.model_validate(args)
                    rec["status"] = "ok"
                    content = "Diagnosis received."
                except ValidationError as exc:
                    rec.update(status="error", error="schema validation failed")
                    content = f"ERROR: submit_diagnosis arguments invalid: {str(exc)[:600]}. Fix and call again."
                    consecutive_errors += 1
                messages.append(ToolMessage(content, tool_call_id=call_id, name=name))
                trace["tool_calls"].append(rec)
                emit({"type": "tool_end", **rec})
                if submission is None and consecutive_errors >= lim.max_consecutive_errors:
                    stop_reason = "ERROR_LIMIT"
                    break
                continue

            # ---- unknown tool (tool-selection error)
            if name not in tool_map:
                trace["invalid_tool_calls"] += 1
                consecutive_errors += 1
                rec.update(status="invalid_tool", error=f"Tool '{name}' does not exist")
                messages.append(ToolMessage(f"ERROR: tool '{name}' does not exist. Available: {', '.join(tool_map)}",
                                            tool_call_id=call_id, name=name))
                trace["tool_calls"].append(rec)
                emit({"type": "tool_end", **rec})
                if consecutive_errors >= lim.max_consecutive_errors:
                    stop_reason = "ERROR_LIMIT"
                    break
                continue

            # ---- duplicate-call guard (loop detection)
            sig = _sig(name, args)
            if sig in sig_last_ok and sig_counts[sig] >= lim.max_duplicate_calls:
                trace["blocked_calls"] += 1
                rec.update(status="blocked", error="duplicate call blocked")
                messages.append(ToolMessage(
                    f"BLOCKED: identical call already succeeded (see {sig_last_ok[sig]}). Use that result or try a different action.",
                    tool_call_id=call_id, name=name))
                trace["tool_calls"].append(rec)
                emit({"type": "tool_end", **rec})
                if trace["blocked_calls"] >= lim.max_blocked_calls:
                    stop_reason = "LOOP_ABORTED"
                continue
            if len(trace["tool_calls"]) >= lim.max_tool_calls:
                stop_reason = "TOOL_LIMIT"
                messages.append(ToolMessage("ERROR: tool-call budget exhausted.", tool_call_id=call_id, name=name))
                break

            # ---- execute with timeout + bounded retry
            attempt, result, t1 = 0, None, time.perf_counter()
            while True:
                fut = executor.submit(tool_map[name].func, **args)
                try:
                    result = fut.result(timeout=lim.tool_timeout_s)
                    break
                except cf.TimeoutError:
                    err, retryable = f"Tool timed out after {lim.tool_timeout_s:.0f}s", True
                except ToolError as exc:
                    err, retryable = str(exc), exc.retryable
                except TypeError as exc:   # bad/missing arguments from the LLM
                    err, retryable = f"Invalid arguments: {exc}", False
                except Exception as exc:
                    err, retryable = f"{type(exc).__name__}: {exc}", False
                if retryable and attempt < lim.max_tool_retries:
                    attempt += 1
                    trace["retries"] += 1
                    emit({"type": "retry", "tool": name, "error": err, "attempt": attempt})
                    time.sleep(0.5 * attempt)
                    continue
                result = {"status": "error", "error": err, "retryable": retryable}
                break
            rec["latency_s"] = round(time.perf_counter() - t1, 3)
            rec["retries"] = attempt
            sig_counts[sig] += 1

            if result.get("status") == "ok":
                evidence_n += 1
                ev = f"E{evidence_n}"
                rec.update(status="ok", evidence_id=ev)
                sig_last_ok[sig] = ev
                consecutive_errors = 0
                limit = lim.observation_char_limit * (2 if name == "search_manual" else 1)
                content = f"evidence_id: {ev}\n" + _truncate(json.dumps(result, default=str), limit)
                rec["observation"] = result
            else:
                consecutive_errors += 1
                rec.update(status="error", error=result.get("error"))
                hint = " You may retry once or use another tool." if result.get("retryable") else ""
                content = "ERROR: " + str(result.get("error")) + hint
                rec["observation"] = result
            messages.append(ToolMessage(content, tool_call_id=call_id, name=name))
            trace["tool_calls"].append(rec)
            step_rec["actions"].append(name)
            emit({"type": "tool_end", **{k: v for k, v in rec.items() if k != "observation"},
                  "observation": rec.get("observation")})

            if consecutive_errors >= lim.max_consecutive_errors:
                stop_reason = "ERROR_LIMIT"
                break

        if submission is not None:
            trace["exit_status"] = "COMPLETED"
            break
        if stop_reason:
            trace["exit_status"] = stop_reason
            break
    else:
        trace["exit_status"] = "STEP_LIMIT"

    executor.shutdown(wait=False, cancel_futures=True)
    if trace["exit_status"] is None:
        trace["exit_status"] = "STEP_LIMIT"
    return _finish(trace, submission, variant, ctx, case, memory, variant, t_start, emit)


def _finish(trace, submission, _v, ctx, case, memory, variant, t_start, emit) -> dict:
    trace["latency_s"] = round(time.perf_counter() - t_start, 2)
    verification = verify(submission, ctx, trace, enabled=bool(variant and variant.use_verification))
    trace["verification"] = verification
    trace["submission"] = submission.model_dump() if submission else None
    wo = build_work_order(case, submission, verification, trace, ctx)
    trace["wo_id"] = wo["wo_id"]
    # drop bulky observations before persisting the audit record
    persisted = dict(trace)
    persisted["tool_calls"] = [{k: v for k, v in tc.items() if k != "observation"} for tc in trace["tool_calls"]]
    try:
        memory.save_run(persisted)
        memory.save_work_order(wo)
    except Exception:
        pass
    emit({"type": "final", "exit_status": trace["exit_status"], "decision": verification["decision"]})
    return {"trace": trace, "submission": trace["submission"], "verification": verification, "work_order": wo}
