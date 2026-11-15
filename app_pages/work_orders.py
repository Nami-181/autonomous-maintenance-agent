import json

import pandas as pd
import streamlit as st

from agent.domain import FAULT_LABELS, PRIORITY_TEXT
from agent.workorder import review_work_order, work_order_pdf
from app_lib.common import (
    DECISION_TEXT, fault_name, get_memory, priority_badge, status_badge,
)

mem = get_memory()

st.title("Work orders")
st.caption("Agent-drafted work orders stay DRAFT/ESCALATED until a technician approves or rejects them (SOP-PM-07 §5). "
           "Approved outcomes are written back to entity memory.")

wos = mem.work_orders()
counts = pd.Series([w["status"] for w in wos]).value_counts().to_dict() if wos else {}
with st.container(horizontal=True):
    for s_, icon in (("DRAFT", ":material/edit_note:"), ("ESCALATED", ":material/support_agent:"),
                     ("APPROVED", ":material/task_alt:"), ("REJECTED", ":material/block:")):
        st.metric(s_.title(), counts.get(s_, 0), border=True, icon=icon)

if not wos:
    st.info("No work orders yet. Run a diagnosis first.", icon=":material/inbox:")
    st.stop()

flt = st.pills("Status", ["DRAFT", "ESCALATED", "APPROVED", "REJECTED"], selection_mode="multi",
               default=["DRAFT", "ESCALATED"], key="wo_filter")
rows = [w for w in wos if not flt or w["status"] in flt]
table = pd.DataFrame([{"Work order": w["wo_id"], "Created": w["created_at"].replace("T", " "), "Asset": w["asset_id"],
                       "Issue": w["reported_issue"][:60], "Fault": w["primary_fault"], "Priority": w["priority"],
                       "Status": w["status"], "Verification": DECISION_TEXT.get(w["verification"].get("decision"), "")}
                      for w in rows])
if table.empty:
    st.caption("No work orders match the filter.")
    st.stop()

sel = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row", key="wo_table",
                   alt="Work order list",
                   column_config={"Priority": st.column_config.TextColumn(width="small"),
                                  "Status": st.column_config.TextColumn(width="small")})
focus = st.session_state.pop("wo_focus", None)
idx = sel.selection.rows[0] if sel.selection.rows else (
    next((i for i, w in enumerate(rows) if w["wo_id"] == focus), 0))
wo = rows[idx]

st.space("small")
c1, c2 = st.columns([1.55, 1], gap="large")
with c1, st.container(border=True):
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader(wo["wo_id"], anchor=False)
        st.markdown(f"{status_badge(wo['status'])} {priority_badge(wo['priority'])}")
    st.markdown(f"**{wo['asset_id']}** ({wo['machine_model']}) · {wo['reported_issue']}")
    st.markdown(f"**{fault_name(wo['primary_fault'])}** — {wo['diagnostic_status']}")
    st.markdown(wo["summary"])
    st.dataframe(pd.DataFrame(wo["hypotheses"])[["fault_label", "confidence", "cause", "supporting_evidence"]],
                 hide_index=True, alt="Hypotheses")
    st.markdown("**Recommended checks**")
    st.markdown("\n".join(f"{i}. {c}" for i, c in enumerate(wo["recommended_checks"], 1)))
    st.markdown("**Safety** · " + " ".join(wo["safety_notes"]))
    if wo["parts"]:
        st.markdown("**Parts** · " + ", ".join(wo["parts"]))
    if wo["manual_references"]:
        st.markdown("**Manual** · " + "; ".join(f"{r['doc']} p.{r['page']}" for r in wo["manual_references"]))
    if wo["verification"].get("reasons"):
        with st.expander("Verification notes", icon=":material/verified_user:"):
            for r in wo["verification"]["reasons"]:
                st.caption(f"• {r}")
    with st.container(horizontal=True):
        st.download_button("PDF", work_order_pdf(wo), f"{wo['wo_id']}.pdf", "application/pdf",
                           icon=":material/picture_as_pdf:")
        st.download_button("JSON", json.dumps(wo, indent=2, default=str), f"{wo['wo_id']}.json", "application/json",
                           icon=":material/data_object:")
    run = mem.get_run(wo["audit_trace_id"])
    if run:
        with st.expander(f"Audit trace {wo['audit_trace_id']}", icon=":material/fact_check:"):
            st.dataframe(pd.DataFrame(run["tool_calls"])[["step", "tool", "status", "latency_s", "evidence_id", "error"]],
                         hide_index=True, alt="Tool calls")
            st.caption(f"{run['provider']}/{run['model']} · {run['llm_calls']} LLM calls · exit {run['exit_status']}")

with c2, st.container(border=True):
    st.markdown("**:material/approval: Technician review**")
    if wo["status"] in ("APPROVED", "REJECTED"):
        a = wo.get("approval", {})
        st.success(f"{a.get('decision')} by {a.get('reviewer')} on {a.get('reviewed_at', '')[:16]}",
                   icon=":material/how_to_reg:")
        if a.get("confirmed_fault"):
            st.caption(f"Confirmed fault: {fault_name(a['confirmed_fault'])} → stored as {a.get('incident_id')}")
        if a.get("notes"):
            st.caption(a["notes"])
    else:
        with st.form(f"review_{wo['wo_id']}"):
            decision = st.segmented_control("Decision", ["approve", "reject"], default="approve", required=True,
                                            format_func=str.title)
            reviewer = st.text_input("Reviewer", "Technician")
            prio = st.selectbox("Priority", list(PRIORITY_TEXT), index=list(PRIORITY_TEXT).index(wo["priority"]),
                                format_func=lambda p: f"{p} · {PRIORITY_TEXT[p]}")
            opts = [l for l in FAULT_LABELS] + ["(not confirmed)"]
            default = wo["primary_fault"] if wo["primary_fault"] in FAULT_LABELS else "(not confirmed)"
            confirmed = st.selectbox("Confirmed fault after inspection", opts, index=opts.index(default),
                                     format_func=lambda l: l if l.startswith("(") else f"{l} · {fault_name(l)}")
            action = st.text_input("Action taken", placeholder="e.g. replaced bearing set BK-850-07")
            downtime = st.number_input("Downtime (h)", 0.0, 200.0, 0.0, 0.5)
            notes = st.text_area("Notes / root cause", height=80)
            if st.form_submit_button("Submit review", type="primary", icon=":material/send:", width="stretch"):
                new = review_work_order(mem, wo, decision, reviewer,
                                        None if confirmed.startswith("(") else confirmed, notes, action,
                                        downtime or None, edits={"priority": prio})
                st.toast(f"{new['wo_id']} {new['status'].lower()}" +
                         (" · saved to entity memory" if new["approval"].get("incident_id") else ""),
                         icon=":material/task_alt:")
                st.rerun()
        st.caption("Approving with a confirmed fault adds an incident and an entity fact to long-term memory, "
                   "so the agent can use it in future diagnoses.")
