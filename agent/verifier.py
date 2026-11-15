"""Verification gate (RQ3): independent checks on the agent's diagnosis before a work order is drafted.

Inspired by selective-prediction / verification work (CoT-FD6, Kiangala & Wang 2026): the LLM's
answer is not trusted on its own. Checks:
  1. Grounding     - every cited evidence/manual/incident ID was actually produced in this run.
  2. Support       - each hypothesis has at least one supporting reference.
  3. Manual match  - cited manual passages belong to the asset's machine model.
  4. Numbers       - numeric claims in the text match values returned by tools.
  5. Rule cross-check - top hypothesis agrees with the deterministic failure-physics rules.
  6. Data quality  - no reliance on a channel flagged as invalid / missing.
  7. Policy        - priority matches SOP-PM-07 for the diagnosed fault.
  8. Completeness  - checks, safety notes present.
Decision: ACCEPT, ACCEPT_WITH_WARNINGS or ESCALATE (human review required).
"""
from __future__ import annotations

import json
import re

from agent import telemetry as tm
from agent.domain import ASSETS, policy_priority

NUM = re.compile(r"(?<![A-Za-z\-])(\d+(?:\.\d+)?)")
FAULT_CHANNELS = {
    "BEARING": ["vibration_mm_s"], "COOLANT": ["coolant_flow_lpm"], "HDF": ["process_temp_k", "air_temp_k", "rpm"],
    "PWF": ["torque_nm", "rpm"], "OSF": ["torque_nm", "tool_wear_min"], "TWF": ["tool_wear_min"],
}


def _numbers_in_obs(trace: dict) -> list[float]:
    vals: list[float] = []

    def walk(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            vals.append(float(o))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, str):
            for m in NUM.findall(o):
                vals.append(float(m))
    for tc in trace.get("tool_calls", []):
        walk(tc.get("observation"))
    return vals


def _metrics_from_rules(rules: dict | None) -> dict:
    m: dict = {}
    for c in (rules or {}).get("conditions_met", []):
        e = c.get("evidence", {})
        if "vibration_recent_max" in e:
            m["vibration_max"] = e["vibration_recent_max"]
        if "strain_recent_max" in e:
            m["strain_ratio"] = e["strain_recent_max"] / e["limit"]
        if "power_recent_max_w" in e:
            m["power_max"] = e["power_recent_max_w"]
    return m


def verify(sub, ctx, trace: dict, enabled: bool = True) -> dict:
    checks: list[dict] = []

    def add(name, passed, detail, severity="fail"):
        checks.append({"check": name, "passed": bool(passed), "severity": "ok" if passed else severity, "detail": detail})

    # deterministic reference result from the last loaded dataset (independent of the LLM)
    rules, rule_label, rule_strength, ds_report = None, None, 0.0, None
    if ctx.datasets:
        ds_id = list(ctx.datasets)[-1]
        ds = tm.STORE.get(ds_id)
        if ds:
            ds_report = ds["report"]
            rules = tm.check_rules(ds["df"], ds["report"], ds["asset_id"])
            rule_label, rule_strength = tm.rule_based_label(rules)
    metrics = _metrics_from_rules(rules)

    if sub is None:
        return {"enabled": enabled, "decision": "ESCALATE", "reasons": ["Agent did not produce a valid diagnosis "
                f"(exit status {trace.get('exit_status')})."], "checks": [], "rule_label": rule_label,
                "rule_strength": rule_strength, "policy_priority": None, "unsupported_numbers": []}

    top = sub.hypotheses[0] if sub.hypotheses else None
    top_label = top.fault_label if top else "UNKNOWN"
    policy = policy_priority(top_label, metrics)

    if not enabled:
        return {"enabled": False, "decision": "ESCALATE" if sub.needs_human_review else "ACCEPT",
                "reasons": ["Verification disabled for this variant."], "checks": [], "rule_label": rule_label,
                "rule_strength": rule_strength, "policy_priority": policy, "unsupported_numbers": []}

    # 1 grounding
    ev_ids = {tc["evidence_id"] for tc in trace.get("tool_calls", []) if tc.get("evidence_id")}
    known = ev_ids | set(ctx.manual_chunks) | set(ctx.incidents_seen)
    cited = {r for h in sub.hypotheses for r in h.supporting_evidence + h.contradicting_evidence}
    cited |= set(sub.manual_refs) | set(sub.incident_refs)
    unknown = sorted(r for r in cited if r not in known)
    add("grounding", not unknown, "All cited references exist in this run." if not unknown
        else f"Cited references not produced in this run: {', '.join(unknown)}")

    # 2 support
    unsupported = [h.fault_label for h in sub.hypotheses if not h.supporting_evidence]
    add("support", not unsupported, "Every hypothesis cites supporting evidence." if not unsupported
        else f"No supporting evidence for: {', '.join(unsupported)}", "warn")

    # 3 manual match
    model = ASSETS[ctx.asset_id].model if ctx.asset_id in ASSETS else None
    refs = [ctx.manual_chunks[r] for r in sub.manual_refs if r in ctx.manual_chunks]
    wrong = [r["chunk_id"] for r in refs if r.get("model") not in (model, None)]
    if not sub.manual_refs:
        add("manual_citation", False, "No manual passage cited.", "warn")
    else:
        add("manual_citation", not wrong, f"Manual passages match model {model}." if not wrong
            else f"Passages from a different machine model: {', '.join(wrong)}")

    # 4 numbers
    obs_nums = _numbers_in_obs(trace)
    text = " ".join([sub.summary] + [h.cause for h in sub.hypotheses])
    text = re.sub(r"\b(ALM|CNC|VMC|HMC|SOP|PM|E|P|BK|CF|CP|SF|SD|DS|INC|TR|WO|AF|DB|SG|AC|FM)-?\w*", " ", text)
    claimed = [float(x) for x in NUM.findall(text)]
    bad = []
    for v in claimed:
        if v <= 10 and float(v).is_integer():
            continue
        if not any(abs(v - o) <= max(0.02 * abs(o), 0.06) for o in obs_nums):
            bad.append(v)
    add("numeric_consistency", not bad, "All quoted numbers match tool outputs." if not bad
        else f"Numbers not found in any tool output: {', '.join(f'{b:g}' for b in bad[:6])}", "warn")

    # 5 rule cross-check
    if rules is None:
        add("telemetry_available", False, "No telemetry was successfully loaded - diagnosis is not evidence-based.")
    else:
        unavailable = rules.get("rules_unavailable_missing_data", [])
        from agent.domain import ALARMS
        alarm_faults = ALARMS.get((trace.get("case") or {}).get("alarm_code") or "", {}).get("faults", [])
        blind = sorted({top_label, *alarm_faults} & set(unavailable))
        if blind:
            add("required_channels", False, f"Cannot confirm or rule out {', '.join(blind)}: required sensor "
                                            f"channels are missing from the data.")
        agree = top_label == rule_label or (rule_label == "NO_FAULT" and top_label in ("SENSOR", "NO_FAULT"))
        strong = rule_strength >= 0.5
        if agree:
            add("rule_crosscheck", True, f"Agrees with deterministic rules ({rule_label}, strength {rule_strength:.2f}).")
        elif not strong and rule_label != "SENSOR":
            add("rule_crosscheck", False, f"Rules weakly indicate {rule_label} (strength {rule_strength:.2f}); "
                                          f"agent says {top_label}.", "warn")
        else:
            add("rule_crosscheck", False, f"Conflict: rules indicate {rule_label} (strength {rule_strength:.2f}) "
                                          f"but agent's top hypothesis is {top_label}.")

    # 6 data quality on channels relevant to the diagnosis
    if ds_report:
        q = ds_report.get("sensor_quality_flags", {})
        rel = [c for c in FAULT_CHANNELS.get(top_label, []) if c in q]
        add("data_quality", not rel, "Channels used for the diagnosis passed quality checks." if not rel
            else f"Diagnosis relies on flagged channels: {', '.join(f'{c} ({q[c][0]})' for c in rel)}")

    # 7 policy
    add("priority_policy", sub.priority == policy, f"Priority {sub.priority} matches SOP-PM-07." if sub.priority == policy
        else f"Priority {sub.priority} differs from SOP-PM-07 ({policy}); policy value will be used.", "warn")

    # 8 completeness
    missing = [n for n, ok in (("recommended_checks", sub.recommended_checks), ("safety_notes", sub.safety_notes)) if not ok]
    add("completeness", not missing, "Required work-order content present." if not missing
        else f"Missing: {', '.join(missing)}", "warn")

    if sub.needs_human_review:
        add("agent_self_assessment", False, "Agent itself requested human review"
            + (f": {sub.question_for_technician}" if sub.question_for_technician else "."))

    fails = [c for c in checks if c["severity"] == "fail"]
    warns = [c for c in checks if c["severity"] == "warn"]
    decision = "ESCALATE" if fails else "ACCEPT_WITH_WARNINGS" if warns else "ACCEPT"
    return {"enabled": True, "decision": decision, "reasons": [c["detail"] for c in fails + warns],
            "checks": checks, "rule_label": rule_label, "rule_strength": rule_strength,
            "policy_priority": policy, "unsupported_numbers": bad}


def dumps(v: dict) -> str:
    return json.dumps(v, indent=2, default=str)
