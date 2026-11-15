"""Structured work-order builder, PDF export and governed review (approve / edit / reject)."""
from __future__ import annotations

import io
import re
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from agent.domain import ALARMS, ASSETS, FAULT_NAMES, PRIORITY_TEXT
from agent.memory import EntityMemory
from agent.schemas import Hypothesis, WorkOrder

SKILL_RX = re.compile(r"Skill and time\.\s*(.+)")
PARTS_RX = re.compile(r"Parts\.\s*(.+)")


def _new_id() -> str:
    return f"WO-{datetime.now():%y%m%d-%H%M%S}-{datetime.now().microsecond // 1000:03d}"


def build_work_order(case: dict, sub, verification: dict, trace: dict, ctx) -> dict:
    asset = ASSETS.get(case.get("asset_id", ""))
    code = case.get("alarm_code")
    issue = f"{code} - {ALARMS.get(code, {}).get('title', 'unlisted alarm')}" if code else "No alarm - condition check"
    if case.get("operator_note"):
        issue += f". Operator: {case['operator_note']}"

    manual_refs = []
    skill, manual_parts = None, []
    for cid in (sub.manual_refs if sub else []):
        ch = ctx.manual_chunks.get(cid)
        if ch:
            manual_refs.append({"chunk_id": cid, "doc": ch["doc"], "page": ch["page"], "section": ch["section"]})
            if skill is None and (m := SKILL_RX.search(ch["text"])):
                skill = m.group(1).strip()
            if (m := PARTS_RX.search(ch["text"])):
                manual_parts.append(m.group(1).strip())

    decision = verification.get("decision", "ESCALATE")
    escalate = decision == "ESCALATE" or sub is None
    if sub is not None:
        hyps = sub.hypotheses
        primary = hyps[0].fault_label if hyps else "UNKNOWN"
        policy = verification.get("policy_priority") or sub.priority
        priority = policy if verification.get("enabled") else sub.priority
        rationale = PRIORITY_TEXT[priority] + (" (set by SOP-PM-07 policy check)" if priority != sub.priority else "")
        summary, checks = sub.summary, sub.recommended_checks
        safety = sub.safety_notes or ["Apply lockout/tagout per SOP-PM-07 before any inspection."]
        parts = sub.parts or manual_parts
        incidents = sub.incident_refs
    else:
        hyps = [Hypothesis(fault_label="UNKNOWN", cause="Automatic diagnosis did not complete.", confidence="low")]
        primary, priority = "UNKNOWN", "P2"
        rationale = "Default P2 pending technician assessment (agent could not complete diagnosis)"
        summary = f"Automatic diagnosis stopped ({trace.get('exit_status')}). {trace.get('error') or ''}".strip()
        checks = ["Technician to inspect the machine and the alarm history manually."]
        safety = ["Apply lockout/tagout per SOP-PM-07 before any inspection."]
        parts, incidents = [], []

    wo = WorkOrder(
        wo_id=_new_id(),
        created_at=datetime.now().isoformat(timespec="seconds"),
        status="ESCALATED" if escalate else "DRAFT",
        asset_id=case.get("asset_id", "?"),
        machine_model=asset.model if asset else "?",
        reported_issue=issue,
        diagnostic_status={"ACCEPT": "Diagnosis verified", "ACCEPT_WITH_WARNINGS": "Diagnosis verified with warnings",
                           "ESCALATE": "Needs human review"}[decision] if verification.get("enabled")
        else ("Needs human review" if escalate else "Unverified (verification disabled)"),
        primary_fault=primary,
        hypotheses=hyps,
        summary=summary,
        recommended_checks=checks,
        priority=priority,
        priority_rationale=rationale,
        safety_notes=safety,
        parts=parts,
        required_skill=skill,
        manual_references=manual_refs,
        incident_references=incidents,
        verification={k: verification.get(k) for k in ("decision", "reasons", "rule_label", "rule_strength")},
        audit_trace_id=trace["trace_id"],
    )
    return wo.model_dump()


def review_work_order(memory: EntityMemory, wo: dict, decision: str, reviewer: str, confirmed_fault: str | None,
                      notes: str = "", action_taken: str = "", downtime_h: float | None = None,
                      edits: dict | None = None) -> dict:
    """Technician review. Approved/rejected outcomes are written back to incident (entity) memory."""
    wo = dict(wo)
    if edits:
        wo.update({k: v for k, v in edits.items() if v not in (None, "")})
    wo["status"] = "APPROVED" if decision == "approve" else "REJECTED"
    wo["approval"] = {"decision": wo["status"], "reviewer": reviewer or "technician", "notes": notes,
                      "confirmed_fault": confirmed_fault, "reviewed_at": datetime.now().isoformat(timespec="seconds")}
    memory.save_work_order(wo)
    if confirmed_fault:
        alarm = wo["reported_issue"].split(" - ")[0] if wo["reported_issue"].startswith("ALM-") else None
        inc_id = memory.add_incident({
            "incident_id": "INC-" + wo["wo_id"][3:],
            "asset_id": wo["asset_id"], "date": datetime.now().strftime("%Y-%m-%d"), "alarm_code": alarm,
            "symptoms": wo["summary"][:300], "fault_label": confirmed_fault,
            "root_cause": notes or FAULT_NAMES.get(confirmed_fault, confirmed_fault),
            "action_taken": action_taken or "; ".join(wo["recommended_checks"][:2]),
            "parts": ", ".join(wo.get("parts", [])), "downtime_h": downtime_h,
            "outcome": "agent diagnosis confirmed" if confirmed_fault == wo["primary_fault"]
            else f"agent suggested {wo['primary_fault']}, technician confirmed {confirmed_fault}",
            "source": f"review of {wo['wo_id']}",
        })
        memory.add_fact(wo["asset_id"], f"{datetime.now():%Y-%m-%d}: {FAULT_NAMES.get(confirmed_fault, confirmed_fault)} "
                                        f"confirmed ({wo['reported_issue'][:40]}); action: {(action_taken or 'see WO')[:80]}",
                        source=wo["wo_id"])
        wo["approval"]["incident_id"] = inc_id
        memory.save_work_order(wo)
    return wo


# --------------------------------------------------------------------------- PDF
def work_order_pdf(wo: dict) -> bytes:
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12)
    h = ParagraphStyle("h", parent=ss["Heading2"], fontSize=11, spaceBefore=8, spaceAfter=4,
                       textColor=colors.HexColor("#1E3A8A"))
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=wo["wo_id"])
    s = [Paragraph(f"Maintenance work order {wo['wo_id']}", ss["Title"]),
         Paragraph(f"Status: <b>{wo['status']}</b> &nbsp; Priority: <b>{wo['priority']}</b> - {wo['priority_rationale']}", body),
         Spacer(1, 4)]
    meta = [["Asset", f"{wo['asset_id']} ({wo['machine_model']})"], ["Reported issue", wo["reported_issue"]],
            ["Diagnostic status", wo["diagnostic_status"]],
            ["Primary fault", f"{wo['primary_fault']} - {FAULT_NAMES.get(wo['primary_fault'], '')}"],
            ["Required skill", wo.get("required_skill") or "-"], ["Created", wo["created_at"]],
            ["Audit trace", wo["audit_trace_id"]]]
    t = Table([[Paragraph(a, body), Paragraph(str(b), body)] for a, b in meta], colWidths=[38 * mm, 140 * mm])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9"))]))
    s += [t, Paragraph("Summary", h), Paragraph(wo["summary"], body), Paragraph("Ranked hypotheses", h)]
    for i, hy in enumerate(wo["hypotheses"], 1):
        s.append(Paragraph(f"{i}. <b>{hy['fault_label']}</b> ({hy['confidence']}) - {hy['cause']} "
                           f"<font color='#64748B'>[evidence: {', '.join(hy['supporting_evidence']) or '-'}]</font>", body))
    for title, items in (("Recommended checks and actions", wo["recommended_checks"]),
                         ("Safety", wo["safety_notes"]), ("Parts", wo["parts"] or ["-"])):
        s.append(Paragraph(title, h))
        s += [Paragraph(f"{j}. {x}", body) for j, x in enumerate(items, 1)]
    s.append(Paragraph("References", h))
    for r in wo["manual_references"]:
        s.append(Paragraph(f"Manual: {r['doc']}, page {r['page']}, {r['section']} ({r['chunk_id']})", body))
    for r in wo["incident_references"]:
        s.append(Paragraph(f"Incident: {r}", body))
    v = wo.get("verification") or {}
    s.append(Paragraph("Verification", h))
    s.append(Paragraph(f"Decision: {v.get('decision')}; rule engine: {v.get('rule_label')} "
                       f"(strength {v.get('rule_strength')})", body))
    for r in v.get("reasons") or []:
        s.append(Paragraph(f"- {r}", body))
    if wo.get("approval"):
        a = wo["approval"]
        s += [Paragraph("Approval", h), Paragraph(f"{a.get('decision')} by {a.get('reviewer')} at {a.get('reviewed_at')}. "
                                                  f"{a.get('notes') or ''}", body)]
    else:
        s += [Spacer(1, 10), Paragraph("DRAFT - requires technician approval before release (SOP-PM-07 s.5). "
                                       "This document is not a machine-control instruction.", body)]
    doc.build(s)
    return buf.getvalue()
