"""Mock plant telemetry API (stands in for a real machine-data / IIoT gateway).

Run standalone:  python -m sim.api_server        (port from TELEMETRY_API_PORT, default 8077)
The Streamlit app also starts it automatically in a background thread.

Admin endpoints let the dashboard / evaluation switch each machine's fault scenario and inject
API failures (timeout, HTTP 500, malformed payload) to test loop-failure resistance.
"""
from __future__ import annotations

import asyncio
import threading
import time
from datetime import datetime

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from agent.domain import ASSETS
from sim.simulator import DEFAULT_ALARM, SCENARIOS, generate_window

app = FastAPI(title="Plant telemetry API (mock)", version="1.0")

DEFAULT_SCENARIOS = {
    "CNC-101": ("NO_FAULT", "normal", 11),
    "CNC-102": ("COOLANT", "normal", 12),
    "CNC-103": ("OSF", "normal", 13),
    "CNC-104": ("BEARING", "normal", 14),
    "CNC-105": ("HDF", "normal", 15),
    "CNC-106": ("TWF", "normal", 16),
}
STATE = {
    "scenarios": {k: {"scenario": s, "severity": sev, "seed": seed} for k, (s, sev, seed) in DEFAULT_SCENARIOS.items()},
    "fault": {"mode": "none", "remaining": 0},   # mode: none | timeout | error | malformed
}
_lock = threading.Lock()


class ScenarioIn(BaseModel):
    asset_id: str
    scenario: str
    severity: str = "normal"
    seed: int | None = None


class FaultIn(BaseModel):
    mode: str = "none"
    count: int = 1            # number of requests affected; -1 = until reset


async def _maybe_fail():
    with _lock:
        f = STATE["fault"]
        mode = f["mode"]
        if mode == "none" or f["remaining"] == 0:
            return None
        if f["remaining"] > 0:
            f["remaining"] -= 1
            if f["remaining"] == 0:
                f["mode"] = "none"
    if mode == "timeout":
        await asyncio.sleep(15)
    if mode == "error":
        raise HTTPException(status_code=500, detail="Upstream historian unavailable")
    if mode == "malformed":
        return PlainTextResponse("<html>gateway error: <b>502</b></html>", status_code=200)
    return None


def _window(asset_id: str, minutes: int):
    if asset_id not in ASSETS:
        raise HTTPException(404, f"Unknown asset {asset_id}")
    sc = STATE["scenarios"][asset_id]
    end = datetime.now().replace(microsecond=0)
    return generate_window(asset_id, sc["scenario"], minutes=minutes, seed=sc["seed"], end_time=end,
                           severity=sc["severity"]), sc


@app.get("/health")
def health():
    return {"ok": True, "time": datetime.now().isoformat(timespec="seconds")}


@app.get("/assets")
def assets():
    out = []
    for a in ASSETS.values():
        sc = STATE["scenarios"][a.asset_id]
        alarm = DEFAULT_ALARM.get(sc["scenario"])
        out.append({"asset_id": a.asset_id, "model": a.model, "variant": a.variant, "line": a.line,
                    "description": a.description, "state": "ALARM" if alarm else "RUNNING", "active_alarm": alarm})
    return out


@app.get("/assets/{asset_id}/status")
async def status(asset_id: str):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    df, sc = _window(asset_id, 10)
    last = df.iloc[-1].to_dict()
    alarm = DEFAULT_ALARM.get(sc["scenario"])
    return {"asset_id": asset_id, "model": ASSETS[asset_id].model, "state": "ALARM" if alarm else "RUNNING",
            "active_alarm": alarm, "last_reading": last, "served_at": datetime.now().isoformat(timespec="seconds")}


@app.get("/assets/{asset_id}/telemetry")
async def telemetry(asset_id: str, minutes: int = 120):
    failed = await _maybe_fail()
    if failed is not None:
        return failed
    minutes = max(10, min(minutes, 720))
    df, _ = _window(asset_id, minutes)
    return {"asset_id": asset_id, "sample_period_s": 30, "rows": df.to_dict(orient="records")}


@app.get("/admin/state")
def admin_state():
    return STATE


@app.post("/admin/scenario")
def set_scenario(body: ScenarioIn):
    if body.asset_id not in ASSETS or body.scenario not in SCENARIOS:
        raise HTTPException(400, "bad asset or scenario")
    with _lock:
        cur = STATE["scenarios"][body.asset_id]
        STATE["scenarios"][body.asset_id] = {"scenario": body.scenario, "severity": body.severity,
                                             "seed": cur["seed"] if body.seed is None else body.seed}
    return STATE["scenarios"][body.asset_id]


@app.post("/admin/fault")
def set_fault(body: FaultIn):
    with _lock:
        STATE["fault"] = {"mode": body.mode, "remaining": body.count if body.mode != "none" else 0}
    return STATE["fault"]


@app.post("/admin/reset")
def reset():
    with _lock:
        STATE["scenarios"] = {k: {"scenario": s, "severity": sev, "seed": seed}
                              for k, (s, sev, seed) in DEFAULT_SCENARIOS.items()}
        STATE["fault"] = {"mode": "none", "remaining": 0}
    return STATE


# --------------------------------------------------------------------------- background runner
_server_thread: threading.Thread | None = None


def is_up(base: str) -> bool:
    try:
        return httpx.get(f"{base}/health", timeout=1.0).status_code == 200
    except Exception:
        return False


def ensure_running(port: int) -> bool:
    """Start the API in a daemon thread if nothing is listening on the port yet."""
    global _server_thread
    base = f"http://127.0.0.1:{port}"
    if is_up(base):
        return True
    if _server_thread is None or not _server_thread.is_alive():
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        server = uvicorn.Server(config)
        _server_thread = threading.Thread(target=server.run, daemon=True, name="telemetry-api")
        _server_thread.start()
    for _ in range(40):
        if is_up(base):
            return True
        time.sleep(0.1)
    return False


if __name__ == "__main__":
    from agent.config import get_settings
    uvicorn.run(app, host="127.0.0.1", port=get_settings().api_port)
