"""Follow-up questions about the latest diagnosis, answered with the conversation buffer as context.

Demonstrates Conversational Buffer Memory: the technician can ask "which parts do I need?" or
"why not the bearing?" and the answer uses the previous turns plus the last work order/evidence.
"""
from __future__ import annotations

import json

from langchain_core.messages import HumanMessage, SystemMessage

from agent.config import Settings
from agent.llm import get_chat_model
from agent.memory import ConversationBufferMemory

FOLLOWUP_SYSTEM = """You are the maintenance agent answering a technician's follow-up question about the diagnosis
you just produced. Use ONLY the work order, evidence and conversation provided. Quote numbers exactly as given.
If the answer is not in the context, say so and suggest which check or tool would answer it. Be concise (max 120 words).
Never instruct anyone to bypass safety interlocks or to control the machine remotely."""


def _context(result: dict) -> str:
    wo = result["work_order"]
    tr = result["trace"]
    obs = []
    for tc in tr["tool_calls"]:
        o = tc.get("observation")
        if tc["status"] == "ok" and o and tc["tool"] in ("check_failure_rules", "analyze_telemetry", "get_asset_history"):
            obs.append(f"{tc['evidence_id']} {tc['tool']}: {json.dumps(o, default=str)[:1200]}")
    slim = {k: wo[k] for k in ("asset_id", "machine_model", "reported_issue", "status", "primary_fault", "summary",
                               "hypotheses", "recommended_checks", "priority", "safety_notes", "parts",
                               "required_skill", "manual_references", "incident_references", "verification")}
    return "WORK ORDER:\n" + json.dumps(slim, default=str)[:3500] + "\n\nEVIDENCE:\n" + "\n".join(obs)[:3500]


def answer_followup(question: str, result: dict, buffer: ConversationBufferMemory, settings: Settings) -> str:
    if settings.provider == "heuristic":
        wo = result["work_order"]
        q = question.lower()
        if "part" in q:
            ans = "Parts: " + (", ".join(wo["parts"]) or "none listed in the manual section.")
        elif "safe" in q or "lockout" in q:
            ans = "Safety: " + " ".join(wo["safety_notes"])
        elif "priority" in q or "urgent" in q:
            ans = f"Priority {wo['priority']}: {wo['priority_rationale']}."
        elif "why" in q or "evidence" in q:
            ans = wo["summary"] + " Verification: " + "; ".join(wo["verification"].get("reasons") or ["all checks passed"])
        else:
            ans = ("Offline planner mode answers only template questions (parts, safety, priority, why). "
                   "Configure an LLM provider for free-form follow-ups.")
    else:
        llm = get_chat_model(settings)
        msgs = [SystemMessage(FOLLOWUP_SYSTEM),
                HumanMessage(f"{_context(result)}\n\nCONVERSATION SO FAR:\n{buffer.as_text()}\n\nQUESTION: {question}")]
        out = llm.invoke(msgs)
        ans = out.content if isinstance(out.content, str) else " ".join(
            p.get("text", "") for p in out.content if isinstance(p, dict))
    buffer.add("user", question)
    buffer.add("assistant", ans)
    return ans
