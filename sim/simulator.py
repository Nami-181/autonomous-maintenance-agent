"""Synthetic CNC telemetry generator calibrated to the AI4I 2020 failure physics.

Each scenario starts healthy and develops its fault over the last ~40 % of the window,
so trend analysis is meaningful. All randomness is seeded for reproducible evaluation.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from agent.domain import ASSETS, OSF_LIMIT

SAMPLE_S = 30
SCENARIOS = ["NO_FAULT", "TWF", "HDF", "PWF", "OSF", "BEARING", "COOLANT", "SENSOR"]

DEFAULT_ALARM = {
    "NO_FAULT": None,
    "TWF": "ALM-1021",
    "HDF": "ALM-2040",
    "PWF": "ALM-3105",
    "OSF": "ALM-3310",
    "BEARING": "ALM-4402",
    "COOLANT": "ALM-5120",
    "SENSOR": "ALM-9001",
}


def _ramp(n: int, start_frac: float = 0.6) -> np.ndarray:
    """0 until start_frac of the window, then a smooth 0->1 ramp."""
    x = np.linspace(0, 1, n)
    r = np.clip((x - start_frac) / (1 - start_frac), 0, 1)
    return r ** 1.4


def generate_window(
    asset_id: str,
    scenario: str = "NO_FAULT",
    minutes: int = 120,
    seed: int = 0,
    end_time: datetime | None = None,
    severity: str = "normal",
) -> pd.DataFrame:
    asset = ASSETS[asset_id]
    rng = np.random.default_rng(seed)
    n = max(10, minutes * 60 // SAMPLE_S)
    end_time = end_time or datetime(2026, 11, 14, 14, 0, 0)
    ts = [end_time - timedelta(seconds=SAMPLE_S * (n - 1 - i)) for i in range(n)]
    ramp = _ramp(n)
    sev = 1.35 if severity == "high" else 1.0

    air = 300.0 + np.cumsum(rng.normal(0, 0.03, n)) + rng.normal(0, 0.08, n)
    proc = air + 10.0 + rng.normal(0, 0.15, n)
    rpm = 1530 + rng.normal(0, 25, n)
    torque = 40 + rng.normal(0, 2.0, n)
    wear0 = float(rng.uniform(40, 110))
    wear = wear0 + np.arange(n) * (SAMPLE_S / 60.0) * 0.3
    vib = 1.6 + rng.normal(0, 0.12, n)
    coolant = 15.0 + rng.normal(0, 0.35, n)

    if scenario == "TWF":
        wear = np.linspace(150, 212 + 8 * sev, n)
        torque = torque + 5 * ramp
        vib = vib + 0.9 * ramp
    elif scenario == "HDF":
        air = air + 3.2 * ramp
        proc = air + 10.0 - 2.1 * sev * ramp + rng.normal(0, 0.1, n)
        rpm = rpm - 230 * ramp
    elif scenario == "PWF":
        if seed % 2 == 0:   # over-power
            torque = torque + 30 * sev * ramp
        else:               # under-power
            torque = torque - 17 * ramp
            rpm = rpm - 330 * ramp
    elif scenario == "OSF":
        limit = OSF_LIMIT[asset.variant]
        wear = np.linspace(172, 199, n)
        target_torque = limit * (1.04 + 0.08 * (sev - 1) + 0.06 * (seed % 3 == 0)) / wear[-1]
        torque = 40 + (target_torque - 40) * ramp + rng.normal(0, 1.0, n)
        rpm = rpm - 380 * ramp          # heavy cut at reduced speed keeps power inside the window
    elif scenario == "BEARING":
        peak = 5.6 if severity != "high" else 7.6
        vib = vib + (peak - 1.6) * ramp + rng.normal(0, 0.18, n) * ramp
        proc = proc + 1.6 * ramp
    elif scenario == "COOLANT":
        coolant = coolant - 9.5 * sev * ramp
        proc = proc + 5.0 * ramp
    elif scenario == "SENSOR":
        k = int(n * 0.7)
        vib[k:] = 0.0                       # flat-lined accelerometer
        drop = rng.choice(np.arange(k // 2, n), size=max(3, n // 25), replace=False)
        proc[drop] = np.nan                 # intermittent dropouts
        proc[n - 4] = 999.9                 # out-of-physics spike

    df = pd.DataFrame(
        {
            "timestamp": [t.isoformat(timespec="seconds") for t in ts],
            "asset_id": asset_id,
            "air_temp_k": np.round(air, 2),
            "process_temp_k": np.round(proc, 2),
            "rpm": np.round(rpm, 0),
            "torque_nm": np.round(np.clip(torque, 0, None), 2),
            "tool_wear_min": np.round(wear, 1),
            "vibration_mm_s": np.round(np.clip(vib, 0, None), 3),
            "coolant_flow_lpm": np.round(np.clip(coolant, 0, None), 2),
        }
    )
    return df


INJECTIONS = ["none", "missing_column", "unit_mismatch", "bad_timestamps", "noisy_conflict"]


def apply_injection(df: pd.DataFrame, injection: str, seed: int = 0) -> pd.DataFrame:
    """Data-quality failure injections used by the robustness test set."""
    df = df.copy()
    rng = np.random.default_rng(seed + 99)
    if injection == "missing_column":
        df = df.drop(columns=["torque_nm"])
    elif injection == "unit_mismatch":
        df["air_temp_k"] = (df["air_temp_k"] - 273.15).round(2)       # logged in Celsius
        df["process_temp_k"] = (df["process_temp_k"] - 273.15).round(2)
    elif injection == "bad_timestamps":
        idx = rng.choice(len(df), size=len(df) // 6, replace=False)
        df.loc[idx, "timestamp"] = df["timestamp"].iloc[0]           # duplicates
        df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # out of order
    elif injection == "noisy_conflict":
        # vibration looks alarming but the channel is clearly corrupted (spiky noise)
        spikes = rng.choice(len(df), size=len(df) // 5, replace=False)
        df.loc[spikes, "vibration_mm_s"] = np.round(rng.uniform(6, 25, len(spikes)), 2)
    return df
