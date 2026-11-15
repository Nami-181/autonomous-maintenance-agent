"""Shared helpers for the Streamlit dashboard: cached resources, settings, badges and charts."""
from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st

from agent.config import DEFAULT_MODELS, get_settings
from agent.domain import (
    COOLANT_LOW_BY_MODEL, FAULT_NAMES, HDF_TEMP_DIFF_K, SENSORS, VIB_ALARM, VIB_CRITICAL,
)
from agent.memory import ConversationBufferMemory, EntityMemory

PRIORITY_COLOR = {"P1": "red", "P2": "orange", "P3": "blue", "P4": "gray"}
STATUS_COLOR = {"DRAFT": "blue", "ESCALATED": "orange", "APPROVED": "green", "REJECTED": "gray",
                "ALARM": "red", "RUNNING": "green"}
DECISION_COLOR = {"ACCEPT": "green", "ACCEPT_WITH_WARNINGS": "yellow", "ESCALATE": "orange"}
DECISION_TEXT = {"ACCEPT": "Verified", "ACCEPT_WITH_WARNINGS": "Verified with warnings", "ESCALATE": "Human review needed"}
TOOL_ICON = {
    "get_asset_status": ":material/sensors:", "fetch_live_telemetry": ":material/cloud_download:",
    "parse_telemetry_csv": ":material/table_view:", "analyze_telemetry": ":material/query_stats:",
    "check_failure_rules": ":material/rule:", "search_manual": ":material/menu_book:",
    "get_asset_history": ":material/history:", "find_similar_incidents": ":material/manage_search:",
    "submit_diagnosis": ":material/assignment_turned_in:",
}
TOOL_LABEL = {
    "get_asset_status": "Live API · machine status", "fetch_live_telemetry": "Live API · telemetry window",
    "parse_telemetry_csv": "CSV log parser", "analyze_telemetry": "Telemetry statistics",
    "check_failure_rules": "Failure-physics rules", "search_manual": "Manual search (RAG)",
    "get_asset_history": "Entity memory · asset history", "find_similar_incidents": "Incident memory · similar cases",
    "submit_diagnosis": "Submit structured diagnosis",
}
SENSOR_LABEL = {"air_temp_k": "Air temp", "process_temp_k": "Process temp", "rpm": "Spindle speed",
                "torque_nm": "Torque", "tool_wear_min": "Tool wear", "vibration_mm_s": "Vibration",
                "coolant_flow_lpm": "Coolant flow"}
FAULT_CHANNELS = {
    "BEARING": ["vibration_mm_s", "process_temp_k"], "COOLANT": ["coolant_flow_lpm", "process_temp_k"],
    "HDF": ["process_temp_k", "air_temp_k", "rpm"], "PWF": ["torque_nm", "rpm"],
    "OSF": ["torque_nm", "tool_wear_min"], "TWF": ["tool_wear_min", "torque_nm"],
    "SENSOR": ["vibration_mm_s", "process_temp_k"], "NO_FAULT": ["vibration_mm_s", "process_temp_k"],
    "UNKNOWN": ["vibration_mm_s", "process_temp_k"],
}


# --------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Starting telemetry API and indexing manuals...")
def boot() -> dict:
    from agent.rag import get_index
    from sim.api_server import ensure_running
    s = get_settings()
    api_ok = ensure_running(s.api_port)
    idx = get_index()
    return {"api_ok": api_ok, "index_mode": idx.mode, "chunks": len(idx.chunks)}


@st.cache_resource
def get_memory() -> EntityMemory:
    return EntityMemory()


def settings():
    """Settings with the provider chosen on the System page (session override)."""
    prov = st.session_state.get("provider_override")
    model = st.session_state.get("model_override")
    if prov:
        return get_settings(provider=prov, model=model or DEFAULT_MODELS.get(prov))
    return get_settings()


def buffer() -> ConversationBufferMemory:
    if "buffer" not in st.session_state:
        st.session_state.buffer = ConversationBufferMemory(k=6)
    return st.session_state.buffer


def api_get(path: str, timeout: float = 3.0):
    try:
        r = httpx.get(settings().api_base + path, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def api_post(path: str, body: dict):
    try:
        return httpx.post(settings().api_base + path, json=body, timeout=5).json()
    except Exception:
        return None


# --------------------------------------------------------------------------- formatting
def fault_name(label: str) -> str:
    return FAULT_NAMES.get(label, label)


def badge_md(text: str, color: str) -> str:
    return f":{color}-badge[{text}]"


def priority_badge(p: str) -> str:
    return badge_md(p, PRIORITY_COLOR.get(p, "gray"))


def status_badge(s: str) -> str:
    return badge_md(s, STATUS_COLOR.get(s, "gray"))


# --------------------------------------------------------------------------- charts
def _thresholds(sensor: str, model: str | None) -> list[dict]:
    lines = []
    _, lo, hi, _ = SENSORS[sensor]
    if sensor == "vibration_mm_s":
        lines += [{"yAxis": VIB_ALARM, "name": "alarm 4.5", "lineStyle": {"color": "#FBBF24"}},
                  {"yAxis": VIB_CRITICAL, "name": "critical 7.1", "lineStyle": {"color": "#F87171"}}]
    elif sensor == "coolant_flow_lpm":
        low = COOLANT_LOW_BY_MODEL.get(model or "", 8.0)
        lines += [{"yAxis": low, "name": f"low {low:g}", "lineStyle": {"color": "#F87171"}}]
    elif sensor == "tool_wear_min":
        lines += [{"yAxis": 200, "name": "limit 200", "lineStyle": {"color": "#F87171"}}]
    elif sensor == "process_temp_k":
        lines += [{"yAxis": hi, "name": f"normal max {hi:g}", "lineStyle": {"color": "#FBBF24"}}]
    return lines


def telemetry_chart(df: pd.DataFrame, sensor: str, model: str | None = None, height: int = 230) -> dict:
    unit = SENSORS[sensor][0]
    data = df[["timestamp", sensor]].copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    if sensor in ("process_temp_k", "air_temp_k"):
        data.loc[data[sensor] > 400, sensor] = None
    marks = _thresholds(sensor, model)
    return {
        "title": {"text": f"{SENSOR_LABEL[sensor]} ({unit})", "left": 4, "top": 2,
                  "textStyle": {"fontSize": 12, "fontWeight": 500, "color": "#CBD5E1"}},
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 48, "right": 16, "top": 34, "bottom": 28},
        "dataset": {"source": data},
        "xAxis": {"type": "time", "axisLabel": {"color": "#94A3B8", "fontSize": 10}},
        "yAxis": {"type": "value", "scale": True, "splitLine": {"lineStyle": {"color": "#1E2A45"}},
                  "axisLabel": {"color": "#94A3B8", "fontSize": 10}},
        "dataZoom": [{"type": "inside"}],
        "series": [{
            "type": "line", "showSymbol": False, "smooth": 0.2, "encode": {"x": "timestamp", "y": sensor},
            "lineStyle": {"width": 1.8}, "areaStyle": {"opacity": 0.08},
            "markLine": {"symbol": "none", "silent": True, "label": {"color": "#CBD5E1", "fontSize": 10,
                                                                      "formatter": "{b}"}, "data": marks}
            if marks else None,
        }],
        "_height": height,
    }


def show_chart(spec: dict, alt: str, key: str | None = None) -> None:
    h = spec.pop("_height", 260)
    for s in spec.get("series", []):
        if "markLine" in s and s["markLine"] is None:
            del s["markLine"]
    st.echarts_chart(spec, height=h, alt=alt, key=key)


def bar_chart_spec(df: pd.DataFrame, x: str, ys: list[str], percent: bool = True, height: int = 300) -> dict:
    return {
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0, "textStyle": {"color": "#CBD5E1"}},
        "grid": {"left": 48, "right": 12, "top": 36, "bottom": 30},
        "dataset": {"source": df[[x, *ys]]},
        "xAxis": {"type": "category", "axisLabel": {"color": "#94A3B8"}},
        "yAxis": {"type": "value", "max": 1 if percent else None,
                  "axisLabel": {"color": "#94A3B8", "formatter": "{value}"},
                  "splitLine": {"lineStyle": {"color": "#1E2A45"}}},
        "series": [{"type": "bar", "encode": {"x": x, "y": y}, "name": y, "barMaxWidth": 22,
                    "itemStyle": {"borderRadius": [4, 4, 0, 0]}} for y in ys],
        "_height": height,
    }


HDF_NOTE = f"Heat-dissipation rule: process − air < {HDF_TEMP_DIFF_K} K and speed < 1380 rpm"
