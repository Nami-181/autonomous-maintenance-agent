"""CNC milling domain model.

Telemetry channels and failure physics follow the AI4I 2020 Predictive Maintenance
Dataset (S. Matzka, UCI ML Repository, CC BY 4.0), which models a CNC milling process:
air/process temperature, rotational speed, torque and tool wear, with five failure modes
(TWF, HDF, PWF, OSF, RNF). Two channels (spindle vibration, coolant flow) are added so that
bearing and coolant faults can be represented as well.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# --------------------------------------------------------------------------- assets
@dataclass(frozen=True)
class Asset:
    asset_id: str
    model: str            # machine model -> selects the correct manual
    variant: str          # AI4I product-quality variant L / M / H (sets overstrain limit)
    line: str
    description: str


ASSETS: dict[str, Asset] = {
    a.asset_id: a
    for a in [
        Asset("CNC-101", "VMC-850", "L", "Line A", "Vertical machining center, roughing cell"),
        Asset("CNC-102", "VMC-850", "M", "Line A", "Vertical machining center, finishing cell"),
        Asset("CNC-103", "VMC-850", "H", "Line B", "Vertical machining center, aerospace parts"),
        Asset("CNC-104", "VMC-850", "M", "Line B", "Vertical machining center, housing line"),
        Asset("CNC-105", "HMC-500", "M", "Line C", "Horizontal machining center, pallet system"),
        Asset("CNC-106", "HMC-500", "L", "Line C", "Horizontal machining center, prototype shop"),
    ]
}

# --------------------------------------------------------------------------- sensors
# column -> (unit, normal_low, normal_high, description)
SENSORS: dict[str, tuple[str, float, float, str]] = {
    "air_temp_k": ("K", 295.0, 304.5, "Ambient air temperature"),
    "process_temp_k": ("K", 305.0, 313.8, "Process (spindle housing) temperature"),
    "rpm": ("rpm", 1168.0, 2886.0, "Spindle rotational speed"),
    "torque_nm": ("Nm", 3.8, 76.6, "Spindle torque"),
    "tool_wear_min": ("min", 0.0, 200.0, "Accumulated cutting time of the current tool"),
    "vibration_mm_s": ("mm/s", 0.5, 2.8, "Spindle vibration velocity (RMS)"),
    "coolant_flow_lpm": ("L/min", 12.0, 18.0, "Coolant flow rate"),
}
REQUIRED_COLUMNS = ["timestamp", *SENSORS.keys()]

# --------------------------------------------------------------------------- faults
FAULT_LABELS = ["TWF", "HDF", "PWF", "OSF", "BEARING", "COOLANT", "SENSOR", "NO_FAULT"]
FAULT_NAMES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Spindle power failure",
    "OSF": "Overstrain failure",
    "BEARING": "Spindle bearing degradation",
    "COOLANT": "Coolant system fault",
    "SENSOR": "Sensor / signal fault",
    "NO_FAULT": "No fault found",
}

ALARMS: dict[str, dict] = {
    "ALM-1021": {"title": "Tool wear limit exceeded", "faults": ["TWF"]},
    "ALM-2040": {"title": "Spindle thermal / heat dissipation fault", "faults": ["HDF", "COOLANT"]},
    "ALM-3105": {"title": "Spindle power out of range", "faults": ["PWF"]},
    "ALM-3310": {"title": "Spindle overload / overstrain", "faults": ["OSF", "TWF"]},
    "ALM-4402": {"title": "Spindle vibration high", "faults": ["BEARING", "TWF"]},
    "ALM-5120": {"title": "Coolant flow low", "faults": ["COOLANT"]},
    "ALM-9001": {"title": "Sensor signal invalid", "faults": ["SENSOR"]},
}

# AI4I 2020 failure thresholds
HDF_TEMP_DIFF_K = 8.6
HDF_RPM = 1380.0
PWF_LOW_W = 3500.0
PWF_HIGH_W = 9000.0
OSF_LIMIT = {"L": 11000.0, "M": 12000.0, "H": 13000.0}   # tool wear [min] x torque [Nm]
TWF_WEAR_MIN = 200.0
VIB_ALARM = 4.5        # mm/s  (ISO 10816-3 style zone boundary used by the manual)
VIB_CRITICAL = 7.1     # mm/s
COOLANT_LOW = 8.0      # L/min (VMC-850); HMC-500 manual uses 10.0
COOLANT_LOW_BY_MODEL = {"VMC-850": 8.0, "HMC-500": 10.0}


def power_w(torque_nm: float, rpm: float) -> float:
    return torque_nm * rpm * 2 * math.pi / 60.0


# --------------------------------------------------------------------------- priority policy
PRIORITY_TEXT = {
    "P1": "Emergency - stop machine, respond within 1 hour",
    "P2": "Urgent - respond within 8 hours",
    "P3": "Normal - schedule within 72 hours",
    "P4": "Planned - next preventive-maintenance window",
}


def policy_priority(label: str, metrics: dict | None = None) -> str:
    """Plant maintenance policy SOP-PM-07 (mirrors the policy PDF)."""
    m = metrics or {}
    if label == "BEARING":
        return "P1" if m.get("vibration_max", 0) >= VIB_CRITICAL else "P2"
    if label == "OSF":
        return "P1" if m.get("strain_ratio", 0) >= 1.10 else "P2"
    if label == "PWF":
        return "P1" if m.get("power_max", 0) > PWF_HIGH_W else "P2"
    if label in ("HDF", "COOLANT"):
        return "P2"
    if label in ("TWF", "SENSOR"):
        return "P3"
    return "P4"
