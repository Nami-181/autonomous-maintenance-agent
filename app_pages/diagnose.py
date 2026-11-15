import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import telemetry as tm
from agent.config import RUNTIME_DIR, TELEMETRY_DIR, get_settings
from agent.domain import ALARMS, ASSETS
from agent.followup import answer_followup
from agent.react_agent import VARIANTS, run_agent
from agent.workorder import work_order_pdf
from app_lib.common import (
    DECISION_COLOR, DECISION_TEXT, FAULT_CHANNELS, TOOL_ICON, TOOL_LABEL, api_get, buffer, fault_name,
    get_memory, priority_badge, settings, show_chart, status_badge, telemetry_chart,
)

mem = get_memory()
s = settings()
buf = buffer()

st.title("Diagnose")
st.caption("ReAct agent · LangChain tool calling · RAG over manuals · entity + conversation memory · verification gate")

left, right = st.columns([1, 2.15], gap="large")

# =========================================================================== request panel
with left:
    with st.container(border=True):
        st.markdown("**:material/build: Maintenance request**")
        assets = list(ASSETS)
        if st.session_state.get("diag_asset") not in assets:
            st.session_state.diag_asset = assets[0]
        asset = st.selectbox("Machine", assets, key="diag_asset",
                             format_func=lambda a: f"{a} · {ASSETS[a].model} ({ASSETS[a].line})")
        live = api_get(f"/assets/{asset}/status")
        with st.container(horizontal=True):
            if live:
                st.badge(live["state"].title(), color="red" if live["state"] == "ALARM" else "green",
                         icon=":material/sensors:")
                if live.get("active_alarm"):
                    st.badge(live["active_alarm"], color="orange", icon=":material/warning:")
            else:
                st.badge("API offline", color="gray", icon=":material/cloud_off:")

        options = ["(none)", *ALARMS, "Other code..."]
        passed = st.session_state.pop("diag_alarm", "__unset__")
        if passed != "__unset__" or st.session_state.get("_alarm_asset") != asset:
            default = passed if passed != "__unset__" else (live or {}).get("active_alarm")
            st.session_state.diag_alarm_sel = default if default in ALARMS else "(none)"
            st.session_state._alarm_asset = asset
        alarm_sel = st.selectbox("Equipment error code", options, key="diag_alarm_sel",
                                 format_func=lambda c: f"{c} — {ALARMS[c]['title']}" if c in ALARMS else c)
        alarm = None if alarm_sel == "(none)" else alarm_sel
        if alarm_sel == "Other code...":
            alarm = st.text_input("Error code", "ALM-7777", help="Unknown codes are allowed; the agent must cope.").strip().upper()

        if "diag_source" not in st.session_state:
            st.session_state.diag_source = "Live API"
        source = st.segmented_control("Telemetry source", ["Live API", "CSV log"], key="diag_source", required=True)
        csv_file = None
        if source == "CSV log":
            files = sorted({p.name for p in [*TELEMETRY_DIR.glob("*.csv"), *RUNTIME_DIR.glob("*.csv")]
                            if not p.name.startswith("live_")})
            own = [f for f in files if f.startswith(asset)] + [f for f in files if not f.startswith(asset)]
            csv_file = st.selectbox("Log file", own, help="Files in data/telemetry or uploaded files.")
            up = st.file_uploader("…or upload a CSV log", type=["csv"], key="csv_up")
            if up is not None:
                dest = RUNTIME_DIR / Path(up.name).name
                dest.write_bytes(up.getvalue())
                csv_file = dest.name
                st.caption(f":material/upload_file: Using uploaded `{csv_file}`")
        note = st.text_area("Operator note (optional)", placeholder="e.g. grinding noise at high speed", height=78)

        with st.expander("Agent configuration", icon=":material/tune:"):
            vname = st.segmented_control("System variant", ["B5", "B4", "B3"], default="B5", required=True,
                                         format_func=lambda v: {"B5": "Full", "B4": "No verification",
                                                                "B3": "No memory"}[v], key="variant")
            st.caption(VARIANTS[vname].label)
            offline_default = not s.has_credentials()
            offline = st.toggle("Offline fixed-workflow planner (no LLM)", value=offline_default,
                                help="Scripted tool sequence instead of LLM reasoning. Used automatically when no API key is set.")
            st.caption(f"LLM: `{s.provider}` · `{s.model}`" + ("" if s.has_credentials() else " — :orange[no API key]"))
        run = st.button("Run diagnosis", type="primary", icon=":material/play_arrow:", width="stretch", key="run_btn")
        if not s.has_credentials() and not offline:
            st.warning("No API key configured. Add one on the **System** page or enable the offline planner.",
                       icon=":material/key_off:")
            run = False

    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**:material/forum: Conversation memory**")
            if st.button("Clear", icon=":material/delete_sweep:", type="tertiary"):
                buf.clear()
                st.session_state.pop("chat", None)
                st.session_state.pop("last_result", None)
                st.rerun()
        if buf.turns:
            for t in buf.turns[-6:]:
                st.caption(f"**{t['role']}** · {t['content'][:160]}")
        else:
            st.caption("Empty. Requests and answers in this session are kept (last 6 exchanges) and passed to the agent.")


# =========================================================================== rendering helpers
def timeline(trace: dict, live: bool = False) -> None:
    for st_ in trace["steps"]:
        if st_["thought"]:
            with st.status(f"Thought · step {st_['step']}", type="step", state="complete"):
                st.markdown(st_["thought"].replace("Thought:", "").strip())
        for tc in [t for t in trace["tool_calls"] if t["step"] == st_["step"]]:
            state = "complete" if tc["status"] == "ok" else "error"
            extra = f" · {tc['evidence_id']}" if tc.get("evidence_id") else f" · {tc['status']}"
            with st.status(f"{TOOL_ICON.get(tc['tool'], '')} {TOOL_LABEL.get(tc['tool'], tc['tool'])}"
                           f" · {tc['latency_s']:.2f}s{extra}", type="step", state=state):
                st.code(json.dumps(tc["args"], indent=1, default=str)[:900], language="json")
                if tc.get("error"):
                    st.error(tc["error"], icon=":material/error:")
                if tc.get("retries"):
                    st.caption(f":material/replay: {tc['retries']} automatic retr{'y' if tc['retries'] == 1 else 'ies'}")


def evidence_tab(result: dict) -> None:
    tr, wo = result["trace"], result["work_order"]
    ds_ids = [tc["observation"]["dataset_id"] for tc in tr["tool_calls"]
              if tc.get("observation") and tc["observation"].get("dataset_id")
              and tc["tool"] in ("fetch_live_telemetry", "parse_telemetry_csv")]
    if ds_ids and (ds := tm.STORE.get(ds_ids[-1])):
        df = ds["df"]
        rep = ds["report"]
        st.markdown(f"**:material/show_chart: Telemetry** · {rep['source']} · {rep['rows']} rows · "
                    f"{rep['time_range'][0][11:16]}–{rep['time_range'][1][11:16]}")
        for w in rep.get("warnings", []) + rep.get("errors", []):
            st.caption(f":orange[:material/warning:] {w}")
        for c, flags in rep.get("sensor_quality_flags", {}).items():
            st.caption(f":red[:material/sensors_off:] **{c}**: {'; '.join(flags)}")
        chans = [c for c in FAULT_CHANNELS.get(wo["primary_fault"], ["vibration_mm_s"]) if c in df.columns]
        extra = [c for c in ("vibration_mm_s", "process_temp_k", "coolant_flow_lpm", "torque_nm") if c in df.columns
                 and c not in chans]
        cols = st.columns(2)
        for i, c in enumerate((chans + extra)[:4]):
            with cols[i % 2], st.container(border=True):
                show_chart(telemetry_chart(df, c, ASSETS.get(wo["asset_id"]).model if wo["asset_id"] in ASSETS else None),
                           alt=f"{c} over the analysed window", key=f"ch_{tr['trace_id']}_{c}")
    else:
        st.info("No telemetry was loaded in this run.", icon=":material/cloud_off:")

    rules = next((tc["observation"] for tc in tr["tool_calls"]
                  if tc["tool"] == "check_failure_rules" and tc["status"] == "ok"), None)
    if rules:
        st.markdown("**:material/rule: Failure-physics rule findings**")
        rows = [{"Fault": c["fault"], "Name": fault_name(c["fault"]), "Rule strength": c["rule_strength"],
                 "Evidence": json.dumps(c["evidence"])[:160]} for c in rules["conditions_met"]]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Rule findings",
                         column_config={"Rule strength": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                         format="%.2f")})
        else:
            st.caption("No failure condition met.")
        if rules.get("rules_unavailable_missing_data"):
            st.caption(f":orange[Rules not evaluable (missing channels): {', '.join(rules['rules_unavailable_missing_data'])}]")

    cited = {r["chunk_id"] for r in wo["manual_references"]}
    passages = [p for tc in tr["tool_calls"] if tc["tool"] == "search_manual" and tc.get("observation")
                for p in tc["observation"].get("passages", [])]
    if passages:
        st.markdown("**:material/menu_book: Retrieved manual passages**")
        seen = set()
        for p in passages:
            if p["chunk_id"] in seen:
                continue
            seen.add(p["chunk_id"])
            mark = " · :green-badge[cited]" if p["chunk_id"] in cited else ""
            with st.expander(f"{p['doc']} · p.{p['page']} · {p['section']}{mark}"):
                st.markdown(p["text"])
                st.caption(p["chunk_id"])
    inc = [i for tc in tr["tool_calls"] if tc.get("observation") for i in
           (tc["observation"].get("recent_incidents") or tc["observation"].get("matches") or [])]
    if inc:
        st.markdown("**:material/history: Incidents from memory**")
        st.dataframe(pd.DataFrame(inc).drop_duplicates("incident_id"), hide_index=True, alt="Incidents")


def result_view(result: dict) -> None:
    tr, wo, v = result["trace"], result["work_order"], result["verification"]
    top = wo["hypotheses"][0] if wo["hypotheses"] else {"confidence": "low"}
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f"{fault_name(wo['primary_fault'])}", anchor=False)
            st.markdown(f"{priority_badge(wo['priority'])} {status_badge(wo['status'])} "
                        f":{DECISION_COLOR.get(v['decision'], 'gray')}-badge[{DECISION_TEXT.get(v['decision'], v['decision'])}]")
        st.markdown(wo["summary"])
        with st.container(horizontal=True):
            st.metric("Confidence", top["confidence"].title(), border=True)
            st.metric("Tool calls", len([t for t in tr["tool_calls"] if t["tool"] != "submit_diagnosis"]), border=True)
            st.metric("Reasoning steps", tr["llm_calls"], border=True)
            st.metric("Latency", f"{tr['latency_s']:.1f} s", border=True)
            st.metric("Exit", tr["exit_status"].replace("_", " ").title(), border=True)
        if wo["status"] == "ESCALATED":
            st.warning("; ".join(v.get("reasons") or ["Escalated"]), title="Routed to a technician",
                       icon=":material/support_agent:")

    t_wo, t_ev, t_ver, t_tr = st.tabs([":material/assignment: Work order", ":material/insights: Evidence",
                                       ":material/verified: Verification", ":material/account_tree: Agent trace"])
    with t_wo:
        c1, c2 = st.columns([1.6, 1], gap="medium")
        with c1:
            st.markdown(f"**{wo['wo_id']}** · {wo['reported_issue']}")
            st.markdown("**Ranked hypotheses**")
            st.dataframe(pd.DataFrame([{"#": i + 1, "Fault": h["fault_label"], "Cause": h["cause"],
                                        "Confidence": h["confidence"],
                                        "Evidence": ", ".join(h["supporting_evidence"])}
                                       for i, h in enumerate(wo["hypotheses"])]), hide_index=True, alt="Hypotheses")
            st.markdown("**Recommended checks and actions**")
            st.markdown("\n".join(f"{i}. {c}" for i, c in enumerate(wo["recommended_checks"], 1)))
        with c2:
            with st.container(border=True):
                st.markdown(f"**Priority** {priority_badge(wo['priority'])}")
                st.caption(wo["priority_rationale"])
                st.markdown("**Safety**")
                for n in wo["safety_notes"]:
                    st.markdown(f":orange[:material/health_and_safety:] {n}")
                if wo["parts"]:
                    st.markdown("**Parts** · " + ", ".join(wo["parts"]))
                if wo.get("required_skill"):
                    st.markdown(f"**Skill** · {wo['required_skill']}")
                st.markdown("**References**")
                for r in wo["manual_references"]:
                    st.caption(f":material/menu_book: {r['doc']} p.{r['page']} — {r['section']}")
                for r in wo["incident_references"]:
                    st.caption(f":material/history: {r}")
        with st.container(horizontal=True):
            st.download_button("Download PDF", work_order_pdf(wo), f"{wo['wo_id']}.pdf", "application/pdf",
                               icon=":material/picture_as_pdf:", key=f"pdf_{wo['wo_id']}")
            st.download_button("Download JSON", json.dumps(wo, indent=2, default=str), f"{wo['wo_id']}.json",
                               "application/json", icon=":material/data_object:", key=f"json_{wo['wo_id']}")
            if st.button("Review in work orders", icon=":material/arrow_forward:", key=f"go_{wo['wo_id']}"):
                st.session_state.wo_focus = wo["wo_id"]
                st.switch_page("app_pages/work_orders.py")
    with t_ev:
        evidence_tab(result)
    with t_ver:
        dec = v["decision"]
        fn = {"ACCEPT": st.success, "ACCEPT_WITH_WARNINGS": st.warning, "ESCALATE": st.error}.get(dec, st.info)
        fn(f"Rule engine reference: {v.get('rule_label')} (strength {v.get('rule_strength') or 0:.2f}) · "
           f"policy priority {v.get('policy_priority')}", title=DECISION_TEXT.get(dec, dec), icon=":material/verified_user:")
        if v.get("checks"):
            st.dataframe(pd.DataFrame([{"": {"ok": "✅", "warn": "⚠️", "fail": "⛔"}[c["severity"]],
                                        "Check": c["check"].replace("_", " "), "Detail": c["detail"]}
                                       for c in v["checks"]]), hide_index=True, alt="Verification checks")
        else:
            st.caption(v["reasons"][0] if v.get("reasons") else "")
    with t_tr:
        st.caption(f"Trace {tr['trace_id']} · {tr['provider']}/{tr['model']} · variant {tr['variant']} · "
                   f"tokens in/out {tr['tokens_in']}/{tr['tokens_out']} · retries {tr['retries']} · "
                   f"blocked duplicates {tr['blocked_calls']}")
        timeline(tr)


# =========================================================================== run + results
with right:
    if run:
        case = {"asset_id": asset, "alarm_code": alarm, "csv_file": csv_file if source == "CSV log" else None,
                "operator_note": note or None}
        run_settings = get_settings(provider="heuristic") if offline else s
        req = f"Diagnose {asset}" + (f" alarm {alarm}" if alarm else "") + (f" ({note})" if note else "")
        with st.chat_message("user", avatar=":material/engineering:"):
            st.markdown(req)
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            box = st.status(":shimmer[Agent investigating]", type="compact", expanded=True)
            handles: dict = {}

            def on_event(e: dict) -> None:
                with box:
                    if e["type"] == "thought" and e.get("text"):
                        with st.status(f"Thought · step {e['step']}", type="step", state="complete"):
                            st.markdown(e["text"].replace("Thought:", "").strip())
                    elif e["type"] == "tool_start":
                        handles["cur"] = st.status(f"{TOOL_ICON.get(e['tool'], '')} {TOOL_LABEL.get(e['tool'], e['tool'])}",
                                                   type="step", state="running")
                        with handles["cur"]:
                            st.code(json.dumps(e["args"], default=str)[:600], language="json")
                    elif e["type"] == "retry" and handles.get("cur"):
                        with handles["cur"]:
                            st.caption(f":orange[:material/replay: retry {e['attempt']} after: {e['error']}]")
                    elif e["type"] == "tool_end" and handles.get("cur"):
                        ok = e["status"] == "ok"
                        handles["cur"].update(label=f"{TOOL_ICON.get(e['tool'], '')} {TOOL_LABEL.get(e['tool'], e['tool'])}"
                                                    f" · {e['latency_s']:.2f}s" + (f" · {e['evidence_id']}" if ok else f" · {e['status']}"),
                                              state="complete" if ok else "error")
                        if not ok:
                            with handles["cur"]:
                                st.caption(f":red[{e.get('error')}]")
                    elif e["type"] == "error":
                        st.error(e["message"], icon=":material/error:")

            result = run_agent(case, run_settings, VARIANTS[vname], memory=mem, buffer=buf, on_event=on_event)
            tr = result["trace"]
            box.update(label=f"Investigated with {len(tr['tool_calls'])} tool calls in {tr['latency_s']:.1f} s "
                             f"· {tr['exit_status'].replace('_', ' ').lower()}", state="complete", expanded=False)
        buf.add("user", req)
        buf.add("assistant", f"{result['work_order']['wo_id']}: {fault_name(result['work_order']['primary_fault'])}, "
                             f"priority {result['work_order']['priority']}, status {result['work_order']['status']}. "
                             f"{result['work_order']['summary'][:200]}")
        st.session_state.last_result = result
        st.session_state.last_settings_offline = offline
        st.session_state.chat = []
        st.rerun()

    result = st.session_state.get("last_result")
    if result is None:
        with st.container(border=True, height=420, horizontal_alignment="center", vertical_alignment="center"):
            st.markdown("### :material/smart_toy: Ready")
            st.caption("Pick a machine and an error code, then run the agent. It will load telemetry, apply "
                       "failure-physics tools, search the manuals, consult the machine's history and draft a "
                       "structured work order for technician approval.")
    else:
        result_view(result)
        st.markdown("**:material/chat: Follow-up questions**")
        for m in st.session_state.get("chat", []):
            with st.chat_message(m["role"], avatar=":material/engineering:" if m["role"] == "user" else ":material/smart_toy:"):
                st.markdown(m["content"])
        q = st.chat_input("Ask about this diagnosis — e.g. which parts do I need? why not the bearing?", key="followup")
        if q:
            st.session_state.chat.append({"role": "user", "content": q})
            fs = get_settings(provider="heuristic") if st.session_state.get("last_settings_offline") else s
            try:
                ans = answer_followup(q, result, buf, fs)
            except Exception as exc:
                ans = f"Follow-up failed: {exc}"
            st.session_state.chat.append({"role": "assistant", "content": ans})
            st.rerun()
