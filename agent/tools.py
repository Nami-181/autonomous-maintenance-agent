"""Custom execution tools exposed to the ReAct agent (LangChain StructuredTools).

Each tool has a typed input schema, is read-only, and returns a JSON-serialisable dict with a
`status` field. Errors are returned (not raised) with a `retryable` flag so the agent loop can
apply bounded retries and the LLM can choose an alternative tool.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx
import pandas as pd
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent import telemetry as tm
from agent.config import RUNTIME_DIR, Settings
from agent.domain import ALARMS, ASSETS
from agent.memory import EntityMemory
from agent.rag import get_index
from agent.schemas import DiagnosisSubmission


class ToolError(Exception):
    def __init__(self, msg: str, retryable: bool = False):
        super().__init__(msg)
        self.retryable = retryable


@dataclass
class ToolContext:
    settings: Settings
    memory: EntityMemory
    asset_id: str | None = None
    datasets: dict[str, dict] = field(default_factory=dict)        # dataset_id -> report
    manual_chunks: dict[str, dict] = field(default_factory=dict)   # chunk_id -> chunk (retrieved this run)
    incidents_seen: set[str] = field(default_factory=set)
    api_timeout_s: float = 4.0


# --------------------------------------------------------------------------- input schemas
class AssetIn(BaseModel):
    asset_id: str = Field(description="Machine ID, e.g. CNC-104")


class FetchIn(BaseModel):
    asset_id: str = Field(description="Machine ID, e.g. CNC-104")
    minutes: int = Field(default=120, description="Length of the telemetry window in minutes (10-720)")


class CsvIn(BaseModel):
    file_name: str = Field(description="Name of a telemetry CSV log file, e.g. CNC-104_2026-11-14.csv")
    asset_id: str | None = Field(default=None, description="Machine ID the log should belong to")


class AnalyzeIn(BaseModel):
    dataset_id: str = Field(description="dataset_id returned by fetch_live_telemetry or parse_telemetry_csv")
    sensors: list[str] | None = Field(default=None, description="Optional subset of sensor columns; default all")


class RulesIn(BaseModel):
    dataset_id: str = Field(description="dataset_id returned by fetch_live_telemetry or parse_telemetry_csv")


class ManualIn(BaseModel):
    query: str = Field(description="Natural-language question about the alarm, symptom or procedure")
    alarm_code: str | None = Field(default=None, description="Alarm code such as ALM-4402, if known")
    asset_id: str | None = Field(default=None, description="Machine ID, used to select the correct manual for its model")


class SimilarIn(BaseModel):
    symptoms: str = Field(description="Short description of observed symptoms")
    alarm_code: str | None = Field(default=None, description="Alarm code, if any")
    asset_id: str | None = Field(default=None, description="Machine ID")


# --------------------------------------------------------------------------- implementations
def _register(ctx: ToolContext, df: pd.DataFrame | None, report: dict, source: str, asset_id: str | None) -> dict:
    if df is None or len(df) == 0:
        raise ToolError("; ".join(report.get("errors", ["no data"])) or "no usable rows")
    mismatch = [e for e in report.get("errors", []) if e.startswith("Asset mismatch")]
    if mismatch:   # never analyse another machine's data as if it were this one
        raise ToolError(mismatch[0] + ". Request the correct log file.")
    ds_id = tm.STORE.put(df, source, report, asset_id)
    ctx.datasets[ds_id] = report
    return {"status": "ok", "dataset_id": ds_id, "quality_report": report}


def build_tools(ctx: ToolContext, enabled: set[str] | None = None) -> list[StructuredTool]:
    s = ctx.settings

    def get_asset_status(asset_id: str) -> dict:
        try:
            r = httpx.get(f"{s.api_base}/assets/{asset_id}/status", timeout=ctx.api_timeout_s)
        except httpx.TimeoutException:
            raise ToolError("Telemetry API timed out", retryable=True)
        except httpx.HTTPError as exc:
            raise ToolError(f"Telemetry API unreachable: {exc}", retryable=True)
        if r.status_code == 404:
            raise ToolError(f"Unknown asset {asset_id}. Known: {', '.join(ASSETS)}")
        if r.status_code >= 500:
            raise ToolError(f"Telemetry API error HTTP {r.status_code}", retryable=True)
        try:
            body = r.json()
        except json.JSONDecodeError:
            raise ToolError("Telemetry API returned a malformed (non-JSON) response", retryable=True)
        return {"status": "ok", **body}

    def fetch_live_telemetry(asset_id: str, minutes: int = 120) -> dict:
        try:
            r = httpx.get(f"{s.api_base}/assets/{asset_id}/telemetry", params={"minutes": minutes},
                          timeout=ctx.api_timeout_s)
        except httpx.TimeoutException:
            raise ToolError("Telemetry API timed out", retryable=True)
        except httpx.HTTPError as exc:
            raise ToolError(f"Telemetry API unreachable: {exc}", retryable=True)
        if r.status_code == 404:
            raise ToolError(f"Unknown asset {asset_id}. Known: {', '.join(ASSETS)}")
        if r.status_code >= 500:
            raise ToolError(f"Telemetry API error HTTP {r.status_code}", retryable=True)
        try:
            rows = r.json()["rows"]
        except (json.JSONDecodeError, KeyError, TypeError):
            raise ToolError("Telemetry API returned a malformed payload", retryable=True)
        df, report = tm.load_and_validate(pd.DataFrame(rows), f"live API ({minutes} min)", asset_id)
        if df is not None:
            df.to_csv(RUNTIME_DIR / f"live_{asset_id}.csv", index=False)
        return _register(ctx, df, report, "live API", asset_id)

    def parse_telemetry_csv(file_name: str, asset_id: str | None = None) -> dict:
        path = tm.resolve_csv_path(file_name)
        if path is None:
            raise ToolError(f"CSV log '{file_name}' not found in the telemetry log folder")
        df, report = tm.load_and_validate(path.read_text(encoding="utf-8", errors="replace"), path.name, asset_id)
        return _register(ctx, df, report, path.name, asset_id or report.get("asset_id"))

    def analyze_telemetry(dataset_id: str, sensors: list[str] | None = None) -> dict:
        ds = tm.STORE.get(dataset_id)
        if not ds:
            raise ToolError(f"Unknown dataset_id '{dataset_id}'. Load data first with fetch_live_telemetry or parse_telemetry_csv.")
        res = tm.analyze(ds["df"], sensors, ds["asset_id"])
        return {"status": "ok", "dataset_id": dataset_id, "asset_id": ds["asset_id"],
                "data_quality_flags": ds["report"].get("sensor_quality_flags", {}), **res}

    def check_failure_rules(dataset_id: str) -> dict:
        ds = tm.STORE.get(dataset_id)
        if not ds:
            raise ToolError(f"Unknown dataset_id '{dataset_id}'.")
        return {"status": "ok", "dataset_id": dataset_id, **tm.check_rules(ds["df"], ds["report"], ds["asset_id"])}

    def search_manual(query: str, alarm_code: str | None = None, asset_id: str | None = None) -> dict:
        aid = asset_id or ctx.asset_id
        model = ASSETS[aid].model if aid in ASSETS else None
        hits = get_index().search(query, model=model, alarm_code=alarm_code, k=3)
        for h in hits:
            ctx.manual_chunks[h["chunk_id"]] = h
        note = None
        if alarm_code and alarm_code not in ALARMS:
            note = f"Alarm code {alarm_code} is not documented in the {model or 'available'} manual - results are generic matches."
        elif alarm_code and not any(alarm_code in h["codes"] for h in hits):
            note = f"No section specific to {alarm_code} was retrieved."
        return {"status": "ok", "machine_model_filter": model, "note": note,
                "passages": [{"chunk_id": h["chunk_id"], "doc": h["doc"], "page": h["page"], "section": h["section"],
                              "text": h["text"][:1100]} for h in hits]}

    def get_asset_history(asset_id: str) -> dict:
        prof = ctx.memory.asset_profile(asset_id)
        if "error" in prof:
            raise ToolError(prof["error"])
        for i in prof["recent_incidents"]:
            ctx.incidents_seen.add(i["incident_id"])
        return {"status": "ok", **prof}

    def find_similar_incidents(symptoms: str, alarm_code: str | None = None, asset_id: str | None = None) -> dict:
        res = ctx.memory.find_similar(alarm_code, symptoms, asset_id or ctx.asset_id)
        for i in res:
            ctx.incidents_seen.add(i["incident_id"])
        return {"status": "ok", "matches": res,
                "caution": "Similar past cases are analogies, not proof of the current cause."}

    def submit_diagnosis(**kwargs) -> dict:
        return {"status": "ok", "accepted": True}

    specs = [
        (get_asset_status, AssetIn, "get_asset_status",
         "LIVE API: current machine state, active alarm and the latest sensor reading."),
        (fetch_live_telemetry, FetchIn, "fetch_live_telemetry",
         "LIVE API: download the recent telemetry window for a machine; validates it and returns a dataset_id plus a data-quality report."),
        (parse_telemetry_csv, CsvIn, "parse_telemetry_csv",
         "CSV LOG PARSER: load an archived/uploaded telemetry CSV log by file name; validates columns, units and timestamps; returns a dataset_id."),
        (analyze_telemetry, AnalyzeIn, "analyze_telemetry",
         "Deterministic statistics for a dataset: per-sensor baseline vs recent mean, min/max, trend per hour, normal-range breaches, "
         "and derived power, process-air temperature difference and tool strain."),
        (check_failure_rules, RulesIn, "check_failure_rules",
         "Deterministic failure-physics rules (tool wear, heat dissipation, power, overstrain, vibration, coolant, sensor validity) "
         "evaluated on the most recent samples; returns which fault conditions are met and how strongly."),
        (search_manual, ManualIn, "search_manual",
         "RAG search of the PDF service manuals and maintenance policy for the machine's model; returns passages with page and section."),
        (get_asset_history, AssetIn, "get_asset_history",
         "ENTITY MEMORY: maintenance history of one machine - past incidents, recurring faults and known facts."),
        (find_similar_incidents, SimilarIn, "find_similar_incidents",
         "INCIDENT MEMORY: past incidents across the fleet similar to the current alarm/symptoms, with their confirmed cause and fix."),
        (submit_diagnosis, DiagnosisSubmission, "submit_diagnosis",
         "FINAL STEP: submit the structured diagnosis. Call exactly once, after gathering evidence."),
    ]
    tools = []
    for fn, schema, name, desc in specs:
        if enabled is not None and name not in enabled and name != "submit_diagnosis":
            continue
        tools.append(StructuredTool.from_function(func=fn, name=name, description=desc, args_schema=schema))
    return tools


ALL_TOOLS = ["get_asset_status", "fetch_live_telemetry", "parse_telemetry_csv", "analyze_telemetry",
             "check_failure_rules", "search_manual", "get_asset_history", "find_similar_incidents"]
MEMORY_TOOLS = {"get_asset_history", "find_similar_incidents"}
