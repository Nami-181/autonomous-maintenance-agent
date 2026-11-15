"""LLM factory + a deterministic fixed-workflow planner.

`get_chat_model` returns a LangChain chat model for the configured provider (Groq by default).
`FixedWorkflowPlanner` is a LangChain-compatible chat model that emits tool calls from a hard-coded
procedure instead of an LLM. It serves two purposes:
  * the "fixed workflow" comparison for RQ4 (adaptive LLM routing vs a scripted pipeline), and
  * an offline demo mode so the dashboard works before an API key is configured.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.config import API_KEY_ENV, Settings
from agent.domain import ALARMS, ASSETS, FAULT_NAMES, policy_priority

CASE_RX = re.compile(r"CASE_JSON:\s*(\{.*?\})\s*$", re.S | re.M)


class LLMConfigError(RuntimeError):
    pass


def get_chat_model(settings: Settings) -> BaseChatModel:
    if settings.provider == "heuristic":
        return FixedWorkflowPlanner()
    if not settings.has_credentials():
        raise LLMConfigError(
            f"No API key for provider '{settings.provider}'. Set {API_KEY_ENV.get(settings.provider)} in the .env file "
            "(see README), or choose the offline 'heuristic' planner.")
    from langchain.chat_models import init_chat_model
    kwargs: dict[str, Any] = {"temperature": settings.temperature, "max_retries": 6}
    if settings.provider in ("groq", "openai", "anthropic"):
        kwargs["timeout"] = 60
    return init_chat_model(settings.model, model_provider=settings.provider, **kwargs)


# =========================================================================== fixed workflow
def _obs(messages: list[BaseMessage]) -> list[tuple[str, str, dict]]:
    """(tool_name, evidence_id, payload) for every tool observation so far."""
    out = []
    for m in messages:
        if isinstance(m, ToolMessage):
            txt = m.content if isinstance(m.content, str) else json.dumps(m.content)
            ev = re.search(r"evidence_id:\s*(E\d+)", txt)
            body = txt.split("\n", 1)[1] if "\n" in txt else txt
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                if ev:   # successful but truncated observation
                    ds = re.search(r'"dataset_id":\s*"([^"]+)"', body)
                    payload = {"status": "ok", "truncated": True, **({"dataset_id": ds.group(1)} if ds else {})}
                else:
                    payload = {"status": "error", "raw": body[:200]}
            out.append((m.name or "", ev.group(1) if ev else "", payload))
    return out


class FixedWorkflowPlanner(BaseChatModel):
    """Scripted procedure: load data -> rules -> stats -> manual -> memory -> submit."""

    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "fixed-workflow-planner"

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return FixedWorkflowPlanner(tool_names=[t.name for t in tools])

    def _call(self, name: str, args: dict, thought: str) -> AIMessage:
        return AIMessage(content=f"Thought: {thought}",
                         tool_calls=[{"name": name, "args": args, "id": "call_" + uuid.uuid4().hex[:8]}])

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _next(self, messages: list[BaseMessage]) -> AIMessage:
        case: dict = {}
        for m in messages:
            if isinstance(m, HumanMessage):
                mm = CASE_RX.search(str(m.content))
                if mm:
                    case = json.loads(mm.group(1))
        asset, alarm = case.get("asset_id"), case.get("alarm_code")
        obs = _obs(messages)
        done = {n for n, _, p in obs if p.get("status") == "ok"}
        failed = [n for n, _, p in obs if p.get("status") != "ok"]
        avail = set(self.tool_names)

        ds = next((p["dataset_id"] for n, _, p in obs if p.get("dataset_id") and p.get("status") == "ok"), None)
        loader = "parse_telemetry_csv" if case.get("csv_file") else "fetch_live_telemetry"
        if ds is None and failed.count(loader) < 2 and loader in avail:
            args = {"file_name": case["csv_file"], "asset_id": asset} if loader == "parse_telemetry_csv" \
                else {"asset_id": asset, "minutes": 120}
            return self._call(loader, args, "Load and validate the telemetry window first.")
        if ds and "check_failure_rules" not in done and "check_failure_rules" in avail:
            return self._call("check_failure_rules", {"dataset_id": ds}, "Evaluate deterministic failure-physics rules.")
        if ds and "analyze_telemetry" not in done and "analyze_telemetry" in avail:
            return self._call("analyze_telemetry", {"dataset_id": ds}, "Quantify trends and derived features.")

        label, strength, rules_ev = self._label(obs, alarm)
        if "search_manual" not in done and "search_manual" in avail:
            q = f"{ALARMS.get(alarm, {}).get('title', '')} {FAULT_NAMES.get(label, '')} causes diagnostic checks corrective action"
            return self._call("search_manual", {"query": q.strip(), "alarm_code": alarm, "asset_id": asset},
                              "Retrieve the manual procedure for this alarm/fault.")
        if "get_asset_history" not in done and "get_asset_history" in avail and asset:
            return self._call("get_asset_history", {"asset_id": asset}, "Check this machine's failure history.")
        return self._submit(obs, label, strength, rules_ev, ds is None)

    @staticmethod
    def _label(obs, alarm):
        from agent.telemetry import rule_based_label
        for n, ev, p in obs:
            if n == "check_failure_rules" and p.get("status") == "ok":
                label, strength = rule_based_label(p)
                return label, strength, ev
        if alarm in ALARMS:
            return ALARMS[alarm]["faults"][0], 0.0, ""
        return "UNKNOWN", 0.0, ""

    def _submit(self, obs, label, strength, rules_ev, no_data) -> AIMessage:
        manual = [c["chunk_id"] for n, _, p in obs if n == "search_manual" for c in p.get("passages", [])][:2]
        incidents = [i["incident_id"] for n, _, p in obs if n == "get_asset_history"
                     for i in p.get("recent_incidents", []) if i.get("fault_label") == label][:2]
        ev = [e for n, e, p in obs if p.get("status") == "ok" and n in ("check_failure_rules", "analyze_telemetry") and e]
        metrics = {}
        for n, _, p in obs:
            if n == "check_failure_rules":
                for c in p.get("conditions_met", []):
                    e = c.get("evidence", {})
                    metrics["vibration_max"] = max(metrics.get("vibration_max", 0), e.get("vibration_recent_max", 0))
                    if "strain_recent_max" in e:
                        metrics["strain_ratio"] = e["strain_recent_max"] / e["limit"]
                    metrics["power_max"] = max(metrics.get("power_max", 0), e.get("power_recent_max_w", 0))
        conf = "high" if strength >= 0.5 else "medium" if strength >= 0.15 or label == "NO_FAULT" else "low"
        review = no_data or label in ("UNKNOWN", "SENSOR") or conf == "low"
        args = {
            "summary": (f"Fixed-workflow assessment: rule engine indicates {FAULT_NAMES.get(label, label)} "
                        f"(rule strength {strength:.2f})." if not no_data else
                        "Telemetry could not be obtained; diagnosis is based on the alarm code only."),
            "hypotheses": [{"fault_label": label, "cause": f"Possible {FAULT_NAMES.get(label, label).lower()}.",
                            "confidence": conf if not no_data else "low",
                            "supporting_evidence": ev + manual[:1], "contradicting_evidence": []}],
            "recommended_checks": ["Follow the diagnostic checks in the referenced manual section."],
            "priority": policy_priority(label, metrics),
            "safety_notes": ["Apply lockout/tagout per SOP-PM-07 before inspection."],
            "parts": [], "manual_refs": manual, "incident_refs": incidents,
            "needs_human_review": review,
            "question_for_technician": "Please verify telemetry availability." if no_data else None,
        }
        return self._call("submit_diagnosis", args, "Evidence gathered; submit the structured diagnosis.")
