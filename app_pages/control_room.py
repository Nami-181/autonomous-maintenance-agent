import pandas as pd
import streamlit as st

from agent.domain import ALARMS, ASSETS
from app_lib.common import (
    SENSOR_LABEL, api_get, api_post, fault_name, get_memory,
)
from sim.simulator import SCENARIOS

mem = get_memory()

with st.container(horizontal=True, vertical_alignment="bottom"):
    with st.container():
        st.title("Control room")
        st.caption("Live CNC fleet status from the plant telemetry API · refreshes every 10 s")
    with st.popover("Simulation controls", icon=":material/tune:"):
        st.markdown("**Machine fault scenarios** (mock telemetry API)")
        state = api_get("/admin/state") or {"scenarios": {}, "fault": {}}
        for aid in ASSETS:
            cur = state["scenarios"].get(aid, {}).get("scenario", "NO_FAULT")
            new = st.selectbox(aid, SCENARIOS, index=SCENARIOS.index(cur), key=f"sc_{aid}",
                               format_func=lambda s: f"{s} · {fault_name(s)}")
            if new != cur:
                api_post("/admin/scenario", {"asset_id": aid, "scenario": new})
                st.toast(f"{aid} → {fault_name(new)}", icon=":material/sync:")
        st.markdown("**API failure injection** (tests retries / loop resistance)")
        fmode = st.segmented_control("Next request", ["none", "timeout", "error", "malformed"],
                                     default=state.get("fault", {}).get("mode", "none"), key="fault_mode")
        fcount = st.number_input("Affected requests (-1 = until reset)", -1, 10, 1, key="fault_count")
        c1, c2 = st.columns(2)
        if c1.button("Apply", icon=":material/bolt:", width="stretch"):
            api_post("/admin/fault", {"mode": fmode or "none", "count": int(fcount)})
            st.toast(f"API fault mode: {fmode}")
        if c2.button("Reset all", icon=":material/restart_alt:", width="stretch"):
            api_post("/admin/reset", {})
            st.rerun()


@st.fragment(run_every="10s")
def fleet() -> None:
    fleet = api_get("/assets")
    if fleet is None:
        st.error("Telemetry API unreachable.", icon=":material/cloud_off:")
        return
    wos = mem.work_orders()
    runs = mem.runs(200)
    in_alarm = sum(1 for a in fleet if a["state"] == "ALARM")
    drafts = sum(1 for w in wos if w["status"] == "DRAFT")
    esc = sum(1 for w in wos if w["status"] == "ESCALATED")
    lat = pd.Series([r.get("latency_s") for r in runs if r.get("latency_s")]).median() if runs else None

    with st.container(horizontal=True):
        st.metric("Machines online", len(fleet), border=True, icon=":material/precision_manufacturing:")
        st.metric("In alarm", in_alarm, border=True, icon=":material/notifications_active:")
        st.metric("Drafts awaiting approval", drafts, border=True, icon=":material/pending_actions:")
        st.metric("Escalated to technician", esc, border=True, icon=":material/support_agent:")
        st.metric("Median diagnosis time", f"{lat:.1f} s" if lat else "–", border=True, icon=":material/timer:")

    st.space("small")
    with st.grid(3, gap="medium", min_column_width=320):
        for a in fleet:
            aid = a["asset_id"]
            tel = api_get(f"/assets/{aid}/telemetry?minutes=30")
            df = pd.DataFrame(tel["rows"]) if tel else pd.DataFrame()
            with st.container(border=True, height="stretch"):
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.subheader(aid, anchor=False)
                    if a["state"] == "ALARM":
                        st.badge("Alarm", icon=":material/warning:", color="red")
                    else:
                        st.badge("Running", icon=":material/check_circle:", color="green")
                st.caption(f"{a['model']} · variant {a['variant']} · {a['line']} — {a['description']}")
                if a["active_alarm"]:
                    st.markdown(f":red[:material/error:] **{a['active_alarm']}** — {ALARMS[a['active_alarm']]['title']}")
                else:
                    st.markdown(":green[:material/task_alt:] No active alarm")
                if not df.empty:
                    mcols = st.columns(3, gap="small")
                    for mc, (col, fmt) in zip(mcols, (("vibration_mm_s", "{:.2f}"), ("process_temp_k", "{:.1f}"),
                                                       ("coolant_flow_lpm", "{:.1f}"))):
                        with mc:
                            s = df[col].where(df[col] < 400)
                            st.metric(SENSOR_LABEL[col], fmt.format(s.dropna().iloc[-1]) if s.notna().any() else "–",
                                      chart_data=s.ffill().tail(40).tolist(), chart_type="area",
                                      border=False)
                if st.button("Diagnose with agent", key=f"diag_{aid}", icon=":material/smart_toy:",
                             type="primary" if a["state"] == "ALARM" else "secondary", width="stretch"):
                    st.session_state.diag_asset = aid
                    st.session_state.diag_alarm = a["active_alarm"]
                    st.session_state.diag_source = "Live API"
                    st.switch_page("app_pages/diagnose.py")


fleet()
