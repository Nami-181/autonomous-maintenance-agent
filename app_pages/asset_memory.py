from datetime import date

import pandas as pd
import streamlit as st

from agent.domain import ALARMS, ASSETS, FAULT_LABELS
from app_lib.common import buffer, fault_name, get_memory, show_chart

mem = get_memory()

st.title("Asset memory")
st.caption("Long-term entity memory (incidents, recurring faults, facts) per machine, plus this session's "
           "conversation buffer. The agent reads it through the get_asset_history and find_similar_incidents tools.")

asset = st.segmented_control("Machine", list(ASSETS), default=st.session_state.get("diag_asset", "CNC-104"),
                             required=True, key="mem_asset")
prof = mem.asset_profile(asset)
incs = mem.incidents(asset)

with st.container(horizontal=True):
    st.metric("Model", f"{prof['model']} · {prof['variant']}", border=True, icon=":material/precision_manufacturing:")
    st.metric("Incidents recorded", prof["incident_count"], border=True, icon=":material/history:")
    st.metric("Recurring faults", ", ".join(prof["recurring_faults"]) or "none", border=True, icon=":material/repeat:")
    st.metric("Downtime logged", f"{sum((i['downtime_h'] or 0) for i in incs):.1f} h", border=True,
              icon=":material/timer_off:")

c1, c2 = st.columns([1.5, 1], gap="large")
with c1:
    with st.container(border=True):
        st.markdown("**:material/timeline: Incident history**")
        if incs:
            df = pd.DataFrame(incs)[["incident_id", "date", "alarm_code", "fault_label", "root_cause",
                                     "action_taken", "downtime_h", "outcome", "source"]]
            st.dataframe(df, hide_index=True, alt="Incident history",
                         column_config={"downtime_h": st.column_config.NumberColumn("Downtime h", format="%.1f")})
        else:
            st.caption("No incidents recorded for this machine.")
    with st.container(border=True):
        st.markdown("**:material/smart_toy: Agent runs on this machine**")
        runs = [r for r in mem.runs(300) if r.get("asset_id") == asset]
        if runs:
            st.dataframe(pd.DataFrame([{"Trace": r["trace_id"], "Time": r["started_at"].replace("T", " "),
                                        "Variant": r["variant"], "Model": r["model"], "Exit": r["exit_status"],
                                        "Decision": (r.get("verification") or {}).get("decision"),
                                        "Latency s": r.get("latency_s"), "WO": r.get("wo_id")} for r in runs]),
                         hide_index=True, alt="Agent runs")
        else:
            st.caption("No agent runs yet.")
with c2:
    with st.container(border=True):
        st.markdown("**:material/lightbulb: Entity facts**")
        for f in mem.facts(asset):
            st.markdown(f"• {f['fact']}")
            st.caption(f"{f['source']} · {f['updated_at'][:10]}")
        if not mem.facts(asset):
            st.caption("No facts stored.")
    with st.container(border=True):
        st.markdown("**:material/donut_large: Fault distribution**")
        if prof["fault_counts"]:
            data = [{"name": fault_name(k), "value": v} for k, v in prof["fault_counts"].items()]
            show_chart({"tooltip": {"trigger": "item"}, "series": [{
                "type": "pie", "radius": ["48%", "75%"], "data": data, "itemStyle": {"borderRadius": 6,
                                                                                      "borderColor": "#0A0F1E", "borderWidth": 2},
                "label": {"color": "#CBD5E1", "fontSize": 11}}], "_height": 250}, alt="Fault distribution")
        else:
            st.caption("–")

with st.expander("Add a historical incident manually", icon=":material/add_circle:"):
    with st.form("add_inc"):
        a, b, c = st.columns(3)
        d = a.date_input("Date", date.today())
        code = b.selectbox("Alarm", ["(none)", *ALARMS])
        lab = c.selectbox("Confirmed fault", FAULT_LABELS, format_func=lambda l: f"{l} · {fault_name(l)}")
        sym = st.text_input("Symptoms")
        cause = st.text_input("Root cause")
        act = st.text_input("Action taken")
        if st.form_submit_button("Save to memory", icon=":material/save:"):
            iid = mem.add_incident({"asset_id": asset, "date": d.isoformat(), "alarm_code": None if code == "(none)" else code,
                                    "symptoms": sym, "fault_label": lab, "root_cause": cause, "action_taken": act,
                                    "outcome": "resolved", "source": "manual entry"})
            st.toast(f"Saved {iid}", icon=":material/save:")
            st.rerun()

with st.container(border=True):
    st.markdown("**:material/forum: Conversation buffer (short-term memory, this session)**")
    turns = buffer().turns
    if turns:
        st.dataframe(pd.DataFrame(turns)[["at", "role", "content"]], hide_index=True, alt="Conversation buffer")
    else:
        st.caption("Empty — it fills as you run diagnoses and ask follow-up questions.")
