"""Autonomous Maintenance Agent - interactive dashboard (entry point).

    streamlit run streamlit_app.py
"""
import warnings

import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="MaintAgent · CNC fleet", page_icon="assets/icon.svg", layout="wide")
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")

from app_lib.common import boot  # noqa: E402

status = boot()

page = st.navigation(
    [
        st.Page("app_pages/control_room.py", title="Control room", icon=":material/monitoring:", default=True,
                help="Live status of every CNC machine from the telemetry API, with alarms and quick diagnosis."),
        st.Page("app_pages/diagnose.py", title="Diagnose", icon=":material/smart_toy:",
                help="Run the ReAct maintenance agent on an error code and telemetry; watch its tool calls live."),
        st.Page("app_pages/work_orders.py", title="Work orders", icon=":material/assignment:",
                help="Review, approve, edit or reject agent-drafted work orders; export PDF/JSON."),
        st.Page("app_pages/asset_memory.py", title="Asset memory", icon=":material/neurology:",
                help="Entity memory per machine: incident history, recurring faults, facts and agent runs."),
        st.Page("app_pages/knowledge.py", title="Manuals", icon=":material/menu_book:",
                help="PDF manuals indexed for RAG: search playground, page preview and upload."),
        st.Page("app_pages/evaluation.py", title="Evaluation", icon=":material/science:",
                help="Baselines, ablations and metrics: accuracy, tool selection, loop-failure resistance, efficiency."),
        st.Page("app_pages/system.py", title="System", icon=":material/settings:",
                help="LLM provider, guardrail limits, architecture and requirement traceability."),
    ],
    position="top",
)

if not status["api_ok"]:
    st.warning("The telemetry API could not be started. Live tools will fail; CSV logs still work.",
               icon=":material/cloud_off:")

page.run()
