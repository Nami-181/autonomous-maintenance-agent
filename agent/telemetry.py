"""Deterministic telemetry processing: parsing, validation, statistics and failure-physics rules.

Design principle (Paper 2, Predictive-Maintenance MCP): every number the agent reports must come
from these functions, never from the language model's own arithmetic.
"""
from __future__ import annotations

import io
import threading
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from agent.config import RUNTIME_DIR, TELEMETRY_DIR
from agent.domain import (
    ASSETS, COOLANT_LOW_BY_MODEL, HDF_RPM, HDF_TEMP_DIFF_K, OSF_LIMIT, PWF_HIGH_W, PWF_LOW_W,
    REQUIRED_COLUMNS, SENSORS, TWF_WEAR_MIN, VIB_ALARM, VIB_CRITICAL, power_w,
)

RECENT_FRAC = 0.15


# --------------------------------------------------------------------------- dataset registry
class DatasetStore:
    """Holds parsed telemetry windows so tools can refer to them by a short dataset_id."""

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()

    def put(self, df: pd.DataFrame, source: str, report: dict, asset_id: str | None) -> str:
        ds_id = "DS-" + uuid.uuid4().hex[:6].upper()
        with self._lock:
            self._data[ds_id] = {"df": df, "source": source, "report": report, "asset_id": asset_id}
        return ds_id

    def get(self, ds_id: str) -> dict | None:
        with self._lock:
            return self._data.get(ds_id)


STORE = DatasetStore()


# --------------------------------------------------------------------------- parsing + validation
def resolve_csv_path(file_name: str) -> Path | None:
    """Only files inside the telemetry/runtime folders are readable (tool sandboxing)."""
    name = Path(file_name).name
    for base in (RUNTIME_DIR, TELEMETRY_DIR):
        p = base / name
        if p.exists() and p.suffix.lower() == ".csv":
            return p
    return None


def load_and_validate(raw: pd.DataFrame | str | bytes, source: str, asset_id: str | None = None):
    """Parse a telemetry table and return (clean_df, quality_report)."""
    errors: list[str] = []
    warnings: list[str] = []
    if isinstance(raw, (str, bytes)):
        try:
            text = raw.decode() if isinstance(raw, bytes) else raw
            df = pd.read_csv(io.StringIO(text))
        except Exception as exc:  # malformed file
            return None, {"ok": False, "errors": [f"CSV could not be parsed: {exc}"], "warnings": []}
    else:
        df = raw.copy()

    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if "timestamp" in missing:
        return None, {"ok": False, "errors": ["Missing required column 'timestamp'"], "warnings": []}
    if missing:
        errors.append(f"Missing sensor columns: {', '.join(missing)} - analyses that need them are unavailable")

    if asset_id is None and "asset_id" in df.columns and df["asset_id"].nunique() == 1:
        asset_id = str(df["asset_id"].iloc[0])
    if asset_id and "asset_id" in df.columns and df["asset_id"].nunique() == 1 and str(df["asset_id"].iloc[0]) != asset_id:
        errors.append(f"Asset mismatch: file belongs to {df['asset_id'].iloc[0]}, request is for {asset_id}")

    # timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_bad_ts = int(df["timestamp"].isna().sum())
    if n_bad_ts:
        warnings.append(f"{n_bad_ts} unparseable timestamps dropped")
        df = df.dropna(subset=["timestamp"])
    if not df["timestamp"].is_monotonic_increasing:
        warnings.append("Timestamps were out of order - rows re-sorted")
        df = df.sort_values("timestamp")
    n_dup = int(df["timestamp"].duplicated().sum())
    if n_dup:
        warnings.append(f"{n_dup} duplicate timestamps removed (kept first)")
        df = df.drop_duplicates(subset="timestamp", keep="first")
    df = df.reset_index(drop=True)

    # numeric coercion + unit sanity checks
    for c in SENSORS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("air_temp_k", "process_temp_k"):
        if c in df.columns and df[c].median() < 150:
            warnings.append(f"{c} looks like degrees Celsius (median {df[c].median():.1f}) - converted to Kelvin (+273.15)")
            df[c] = df[c] + 273.15

    quality: dict[str, list[str]] = {}
    for c in SENSORS:
        if c not in df.columns:
            continue
        s = df[c]
        flags = []
        miss = float(s.isna().mean())
        if miss > 0:
            flags.append(f"{miss:.0%} missing")
        tail = s.iloc[int(len(s) * 0.6):].dropna()
        if len(tail) > 10 and tail.std() < 1e-6:
            flags.append(f"flat-lined at {tail.iloc[-1]:g} for the last {len(tail)} samples")
        if c in ("air_temp_k", "process_temp_k") and (s > 400).any():
            flags.append(f"{int((s > 400).sum())} physically impossible values (>400 K)")
        med = s.rolling(9, center=True, min_periods=3).median()
        resid = (s - med).abs()
        mad = resid.median() or 1e-9
        spikes = int((resid > 8 * mad + 0.5 * abs(s.median())).sum())
        if spikes > max(5, len(s) * 0.05):
            flags.append(f"{spikes} isolated spikes ({spikes / len(s):.0%} of samples) - channel noisy/unreliable")
        if flags:
            quality[c] = flags

    report = {
        "ok": not errors,
        "source": source,
        "asset_id": asset_id,
        "rows": int(len(df)),
        "time_range": [str(df["timestamp"].min()), str(df["timestamp"].max())] if len(df) else None,
        "columns_present": [c for c in SENSORS if c in df.columns],
        "errors": errors,
        "warnings": warnings,
        "sensor_quality_flags": quality,
    }
    return df, report


# --------------------------------------------------------------------------- statistics
def _slope_per_hour(t: pd.Series, y: pd.Series) -> float:
    m = y.notna()
    if m.sum() < 5:
        return float("nan")
    x = (t[m] - t[m].iloc[0]).dt.total_seconds() / 3600.0
    return float(np.polyfit(x, y[m], 1)[0])


def _clean(series: pd.Series, col: str) -> pd.Series:
    s = series.copy()
    if col in ("air_temp_k", "process_temp_k"):
        s[s > 400] = np.nan
    return s


def analyze(df: pd.DataFrame, sensors: list[str] | None = None, asset_id: str | None = None) -> dict:
    n = len(df)
    base = df.iloc[: int(n * 0.4)]
    recent = df.iloc[int(n * (1 - RECENT_FRAC)):]
    out: dict = {"window_rows": n, "sensors": {}}
    cols = [c for c in (sensors or list(SENSORS)) if c in df.columns]
    for c in cols:
        unit, lo, hi, _ = SENSORS[c]
        s = _clean(df[c], c)
        rs = _clean(recent[c], c)
        bs = _clean(base[c], c)
        tail = df.iloc[int(n * 0.5):]
        out["sensors"][c] = {
            "unit": unit,
            "normal_range": [lo, hi],
            "baseline_mean": round(float(bs.mean()), 3),
            "recent_mean": round(float(rs.mean()), 3),
            "last": round(float(s.dropna().iloc[-1]), 3) if s.notna().any() else None,
            "min": round(float(s.min()), 3),
            "max": round(float(s.max()), 3),
            "trend_per_hour_last_half": round(_slope_per_hour(tail["timestamp"], _clean(tail[c], c)), 3),
            "samples_outside_normal_recent": int(((rs < lo) | (rs > hi)).sum()),
            "recent_samples": int(rs.notna().sum()),
        }
    derived = {}
    if {"torque_nm", "rpm"} <= set(df.columns):
        p = power_w(recent["torque_nm"], recent["rpm"])
        derived["power_w"] = {"recent_mean": round(float(p.mean()), 1), "recent_min": round(float(p.min()), 1),
                              "recent_max": round(float(p.max()), 1), "allowed_range": [PWF_LOW_W, PWF_HIGH_W]}
    if {"process_temp_k", "air_temp_k"} <= set(df.columns):
        d = _clean(recent["process_temp_k"], "process_temp_k") - recent["air_temp_k"]
        derived["process_minus_air_k"] = {"recent_mean": round(float(d.mean()), 2), "recent_min": round(float(d.min()), 2),
                                          "hdf_limit": HDF_TEMP_DIFF_K}
    if {"tool_wear_min", "torque_nm"} <= set(df.columns):
        strain = recent["tool_wear_min"] * recent["torque_nm"]
        variant = ASSETS[asset_id].variant if asset_id in ASSETS else "M"
        lim = OSF_LIMIT[variant]
        derived["strain_min_nm"] = {"recent_max": round(float(strain.max()), 0), "osf_limit": lim,
                                    "ratio_to_limit": round(float(strain.max() / lim), 3), "variant": variant}
    out["derived"] = derived
    return out


# --------------------------------------------------------------------------- failure physics rules
def check_rules(df: pd.DataFrame, report: dict, asset_id: str | None) -> dict:
    """Evaluate AI4I-style failure conditions on the most recent part of the window.

    Returns each candidate fault with the fraction of recent samples satisfying its condition
    (rule strength) and the measured values behind it.
    """
    asset = ASSETS.get(asset_id or "", None)
    model = asset.model if asset else "VMC-850"
    variant = asset.variant if asset else "M"
    n = len(df)
    r = df.iloc[int(n * (1 - RECENT_FRAC)):]
    cols = set(df.columns)
    findings: list[dict] = []
    unavailable: list[str] = []

    def add(label: str, mask: pd.Series, evidence: dict):
        frac = float(mask.mean()) if len(mask) else 0.0
        if frac > 0:
            findings.append({"fault": label, "rule_strength": round(frac, 2), "evidence": evidence})

    if "tool_wear_min" in cols:
        add("TWF", r["tool_wear_min"] >= TWF_WEAR_MIN,
            {"tool_wear_last_min": float(r["tool_wear_min"].iloc[-1]), "limit_min": TWF_WEAR_MIN})
    else:
        unavailable.append("TWF")
    if {"process_temp_k", "air_temp_k", "rpm"} <= cols:
        diff = _clean(r["process_temp_k"], "process_temp_k") - r["air_temp_k"]
        add("HDF", (diff < HDF_TEMP_DIFF_K) & (r["rpm"] < HDF_RPM),
            {"temp_diff_recent_min_k": round(float(diff.min()), 2), "rpm_recent_min": float(r["rpm"].min()),
             "rule": f"diff < {HDF_TEMP_DIFF_K} K and rpm < {HDF_RPM}"})
    else:
        unavailable.append("HDF")
    if {"torque_nm", "rpm"} <= cols:
        p = power_w(r["torque_nm"], r["rpm"])
        add("PWF", (p < PWF_LOW_W) | (p > PWF_HIGH_W),
            {"power_recent_min_w": round(float(p.min()), 0), "power_recent_max_w": round(float(p.max()), 0),
             "allowed_w": [PWF_LOW_W, PWF_HIGH_W]})
    else:
        unavailable.append("PWF")
    if {"torque_nm", "tool_wear_min"} <= cols:
        strain = r["tool_wear_min"] * r["torque_nm"]
        lim = OSF_LIMIT[variant]
        add("OSF", strain > lim, {"strain_recent_max": round(float(strain.max()), 0), "limit": lim, "variant": variant})
    else:
        unavailable.append("OSF")
    if "vibration_mm_s" in cols:
        v = r["vibration_mm_s"]
        rolling = v.rolling(5, min_periods=3).median()
        add("BEARING", rolling > VIB_ALARM,
            {"vibration_recent_median": round(float(v.median()), 2), "vibration_recent_max": round(float(v.max()), 2),
             "alarm_mm_s": VIB_ALARM, "critical_mm_s": VIB_CRITICAL})
    if "coolant_flow_lpm" in cols:
        low = COOLANT_LOW_BY_MODEL.get(model, 8.0)
        add("COOLANT", r["coolant_flow_lpm"] < low,
            {"coolant_recent_min_lpm": round(float(r["coolant_flow_lpm"].min()), 2), "low_limit_lpm": low, "model": model})

    q = report.get("sensor_quality_flags", {})
    serious = {c: f for c, f in q.items() if any(k in " ".join(f) for k in ("flat-lined", "impossible", "unreliable", "missing"))}
    if serious:
        findings.append({"fault": "SENSOR", "rule_strength": 1.0, "evidence": {"channels": serious}})

    # vibration rule built on an unreliable channel is not trustworthy
    if "vibration_mm_s" in serious:
        for f in findings:
            if f["fault"] == "BEARING":
                f["unreliable_input"] = True

    findings.sort(key=lambda f: f["rule_strength"], reverse=True)
    return {"asset_model": model, "variant": variant, "conditions_met": findings,
            "rules_unavailable_missing_data": unavailable, "evaluated_on": f"last {len(r)} samples"}


def rule_based_label(rules: dict) -> tuple[str, float]:
    """Deterministic diagnosis used by baseline B0 and by the verifier."""
    conds = [c for c in rules["conditions_met"] if not c.get("unreliable_input")]
    if any(c["fault"] == "SENSOR" for c in rules["conditions_met"]):
        mech = [c for c in conds if c["fault"] != "SENSOR" and c["rule_strength"] >= 0.5]
        if not mech:
            return "SENSOR", 1.0
    conds = [c for c in conds if c["fault"] != "SENSOR"]
    if not conds:
        return "NO_FAULT", 0.0
    # OSF/PWF/HDF are more specific than TWF when several hold at once
    prio = {"OSF": 5, "PWF": 4, "HDF": 4, "COOLANT": 4, "BEARING": 3, "TWF": 2}
    best = max(conds, key=lambda c: (c["rule_strength"] >= 0.5, prio.get(c["fault"], 0), c["rule_strength"]))
    return best["fault"], best["rule_strength"]
