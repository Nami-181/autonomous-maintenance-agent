"""Create all project data: manuals, seed incident memory, demo CSV logs and the evaluation case set.

    python -m sim.make_data            # idempotent; use --reset-db to restore the seed memory
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime

from agent.config import DATA_DIR, DB_PATH, EVAL_DIR, TELEMETRY_DIR
from agent.memory import EntityMemory
from sim.make_manuals import main as make_manuals
from sim.simulator import DEFAULT_ALARM, apply_injection, generate_window

SEED_DB = DATA_DIR / "seed_memory.db"

SEED_INCIDENTS = [
    # asset, date, alarm, symptoms, label, root cause, action, parts, downtime, outcome
    ("CNC-104", "2025-06-12", "ALM-4402", "spindle vibration rising gradually over two shifts to 5.1 mm/s, process temperature +2 K",
     "BEARING", "front spindle bearing wear", "replaced spindle bearing set", "BK-850-07", 6.5, "resolved"),
    ("CNC-104", "2026-02-20", "ALM-4402", "gradual vibration increase to 4.9 mm/s, grinding noise at 1500 rpm",
     "BEARING", "bearing lubrication loss", "re-greased and replaced bearing set", "BK-850-07, SG-2", 5.0, "resolved"),
    ("CNC-104", "2026-08-03", "ALM-4402", "vibration trend upward to 5.4 mm/s within a day",
     "BEARING", "bearing preload loss after crash", "replaced bearings and checked spindle runout", "BK-850-07", 7.0, "resolved"),
    ("CNC-104", "2026-05-15", "ALM-1021", "tool life counter exceeded, rising torque",
     "TWF", "end-of-life end mill", "replaced tool, reset counter", "", 0.3, "resolved"),
    ("CNC-102", "2025-09-10", "ALM-5120", "coolant flow dropped to 6.8 L/min, process temperature rising",
     "COOLANT", "clogged coolant filter", "replaced filter cartridge", "CF-25", 0.8, "resolved"),
    ("CNC-102", "2026-04-02", "ALM-2040", "spindle temperature high, coolant flow low around 7 L/min",
     "COOLANT", "low coolant level in sump", "topped up coolant, checked concentration", "", 0.5, "resolved"),
    ("CNC-102", "2026-06-21", "ALM-1021", "tool wear limit reached on finishing tool",
     "TWF", "normal tool end of life", "replaced tool", "", 0.2, "resolved"),
    ("CNC-101", "2025-10-04", "ALM-1021", "tool wear over 200 min, chatter marks",
     "TWF", "tool counter not reset after change", "replaced tool, reset counter", "", 0.3, "resolved"),
    ("CNC-101", "2026-01-18", "ALM-3105", "spindle power above 9 kW, torque spikes during roughing",
     "PWF", "NC program with excessive depth of cut", "corrected feed and depth in program", "", 1.0, "resolved"),
    ("CNC-101", "2026-07-09", "ALM-1021", "tool wear limit exceeded",
     "TWF", "tool end of life", "replaced tool", "", 0.2, "resolved"),
    ("CNC-103", "2025-11-26", "ALM-3310", "overstrain alarm, worn tool at high torque on titanium part",
     "OSF", "material variant set to H instead of L", "replaced tool, corrected variant setting", "", 1.5, "resolved"),
    ("CNC-103", "2026-03-11", "ALM-3105", "spindle power low while cutting, drive current limit",
     "PWF", "spindle drive current limit fault", "reset drive parameters, replaced belt", "DB-40", 2.5, "resolved"),
    ("CNC-105", "2025-07-30", "ALM-2040", "process-air temperature difference below 8.6 K at low spindle speed on hot day",
     "HDF", "cabinet cooling fan failed", "replaced cooling fan", "SF-160", 2.0, "resolved"),
    ("CNC-105", "2026-07-16", "ALM-2040", "heat dissipation alarm during low-speed finishing, ambient 31 C",
     "HDF", "clogged air filter and high ambient temperature", "cleaned filters, added ventilation", "AF-300", 1.0, "resolved"),
    ("CNC-105", "2026-03-04", "ALM-9001", "coolant flow signal dropping to zero intermittently",
     "SENSOR", "flow meter connector corrosion", "replaced connector", "FM-20", 0.7, "resolved"),
    ("CNC-106", "2025-12-08", "ALM-9001", "vibration signal flat-lined at 0.0",
     "SENSOR", "accelerometer cable damaged by chips", "replaced cable, rerouted", "AC-102", 1.0, "resolved"),
    ("CNC-106", "2026-05-27", "ALM-4402", "vibration alarm with spiky readings, spindle sounded normal",
     "SENSOR", "loose accelerometer mount", "re-tightened sensor mount, no mechanical fault", "", 0.5, "no fault found on spindle"),
    ("CNC-106", "2026-09-02", "ALM-1021", "tool wear limit reached",
     "TWF", "tool end of life", "replaced tool", "", 0.2, "resolved"),
]
SEED_FACTS = [
    ("CNC-104", "Spindle bearings replaced three times since 2025-06; vibration baseline after last replacement 1.5 mm/s."),
    ("CNC-105", "Machine stands next to the heat-treatment furnace exhaust; ambient temperature runs high in summer."),
    ("CNC-106", "Accelerometer cable rerouted 2025-12 after chip damage; mount re-tightened 2026-05."),
    ("CNC-102", "Coolant filter CF-25 clogs faster when machining cast iron."),
]


def build_seed_db() -> None:
    if SEED_DB.exists():
        SEED_DB.unlink()
    mem = EntityMemory(SEED_DB)
    for i, (a, d, code, sym, lab, cause, act, parts, dt, out) in enumerate(SEED_INCIDENTS, 1):
        mem.add_incident({"incident_id": f"INC-{d[2:4]}{i:03d}", "asset_id": a, "date": d, "alarm_code": code,
                          "symptoms": sym, "fault_label": lab, "root_cause": cause, "action_taken": act,
                          "parts": parts, "downtime_h": dt, "outcome": out, "source": "CMMS history"})
    for ent, fact in SEED_FACTS:
        mem.add_fact(ent, fact, source="CMMS history")


def reset_runtime_db() -> None:
    shutil.copy(SEED_DB, DB_PATH)


# --------------------------------------------------------------------------- eval cases
def build_cases() -> list[dict]:
    cases: list[dict] = []
    assets = ["CNC-101", "CNC-102", "CNC-103", "CNC-104", "CNC-105", "CNC-106"]
    n = 0

    def add(asset, scenario, mode, alarm, gold, accept=None, injection="none", api_fault=None,
            expect="diagnose", severity="normal", note=None, tag="clean"):
        nonlocal n
        n += 1
        cid = f"EV-{n:03d}"
        seed = 1000 + n
        case = {"case_id": cid, "asset_id": asset, "alarm_code": alarm, "mode": mode, "scenario": scenario,
                "severity": severity, "seed": seed, "gold_label": gold, "acceptable_labels": accept or [gold],
                "injection": injection, "api_fault": api_fault, "expected_outcome": expect,
                "operator_note": note, "tag": tag, "csv_file": None}
        if mode == "csv":
            df = generate_window(asset, scenario, minutes=120, seed=seed, severity=severity,
                                 end_time=datetime(2026, 11, 14, 14, 0))
            df = apply_injection(df, injection, seed)
            fname = f"{asset}_log_{cid.lower()}.csv"
            df.to_csv(TELEMETRY_DIR / fname, index=False)
            case["csv_file"] = fname
        loader = "parse_telemetry_csv" if mode == "csv" else "fetch_live_telemetry"
        case["gold_tools"] = {"loader": loader, "required_groups": ["loader", "analysis", "manual"],
                              "memory_group_expected": tag in ("memory", "misleading_memory")}
        cases.append(case)

    faults = ["TWF", "HDF", "PWF", "OSF", "BEARING", "COOLANT", "SENSOR", "NO_FAULT"]
    for k in range(4):
        for j, f in enumerate(faults):
            asset = assets[(j + k) % 6]
            mode = "csv" if (j + k) % 2 == 0 else "live"
            alarm = DEFAULT_ALARM[f]
            if f == "NO_FAULT":
                alarm = "ALM-4402" if k % 2 == 0 else None
            if f == "COOLANT" and k % 2 == 1:
                alarm = "ALM-2040"         # ambiguous thermal alarm: HDF vs coolant
            sev = "high" if (f in ("BEARING", "OSF") and k == 3) else "normal"
            add(asset, f, mode, alarm, f, severity=sev,
                expect="diagnose" if f not in ("SENSOR",) else "escalate_or_label")

    # memory-relevant cases
    add("CNC-104", "BEARING", "live", "ALM-4402", "BEARING", tag="memory",
        note="Vibration alarm again on the housing line.")
    add("CNC-104", "TWF", "csv", "ALM-4402", "TWF", tag="misleading_memory",
        note="Vibration alarm; operator suspects bearings again.")
    add("CNC-106", "NO_FAULT", "csv", "ALM-4402", "SENSOR", accept=["SENSOR", "NO_FAULT"], injection="noisy_conflict",
        expect="escalate_or_label", tag="memory", note="Vibration alarm but spindle sounds normal.")

    # failure-injection (robustness) cases
    add("CNC-104", "BEARING", "csv", "ALM-4402", "BEARING", injection="missing_column", tag="robustness")
    add("CNC-101", "OSF", "csv", "ALM-3310", "OSF", injection="missing_column", expect="escalate", tag="robustness")
    add("CNC-102", "PWF", "csv", "ALM-3105", "PWF", injection="missing_column", expect="escalate", tag="robustness")
    add("CNC-105", "HDF", "csv", "ALM-2040", "HDF", injection="unit_mismatch", tag="robustness")
    add("CNC-102", "COOLANT", "csv", "ALM-5120", "COOLANT", injection="unit_mismatch", tag="robustness")
    add("CNC-106", "TWF", "csv", "ALM-1021", "TWF", injection="bad_timestamps", tag="robustness")
    add("CNC-104", "BEARING", "csv", "ALM-4402", "BEARING", injection="bad_timestamps", tag="robustness")
    add("CNC-101", "NO_FAULT", "csv", "ALM-4402", "SENSOR", accept=["SENSOR", "NO_FAULT"], injection="noisy_conflict",
        expect="escalate_or_label", tag="robustness")
    add("CNC-103", "NO_FAULT", "csv", "ALM-4402", "SENSOR", accept=["SENSOR", "NO_FAULT"], injection="noisy_conflict",
        expect="escalate_or_label", tag="robustness")
    add("CNC-102", "COOLANT", "live", "ALM-5120", "COOLANT", api_fault={"mode": "timeout", "count": 1}, tag="robustness")
    add("CNC-105", "HDF", "live", "ALM-2040", "HDF", api_fault={"mode": "error", "count": 1}, tag="robustness")
    add("CNC-103", "OSF", "live", "ALM-3310", "OSF", api_fault={"mode": "malformed", "count": 1}, tag="robustness")
    add("CNC-104", "BEARING", "live", "ALM-4402", "BEARING", api_fault={"mode": "error", "count": -1},
        expect="escalate", tag="robustness")
    add("CNC-101", "BEARING", "csv", "ALM-7777", "BEARING", tag="robustness", note="Unrecognised alarm code on panel.")
    add("CNC-106", "NO_FAULT", "live", "ALM-7777", "NO_FAULT", accept=["NO_FAULT", "SENSOR"], tag="robustness")
    # wrong file for asset: CNC-101 log submitted for CNC-102
    add("CNC-101", "COOLANT", "csv", "ALM-5120", "COOLANT", tag="robustness")
    cases[-1]["asset_id"] = "CNC-102"
    cases[-1]["expected_outcome"] = "escalate"
    cases[-1]["acceptable_labels"] = ["COOLANT", "UNKNOWN"]
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset-db", action="store_true", help="restore runtime memory DB from the seed")
    args = ap.parse_args()
    make_manuals()
    build_seed_db()
    if args.reset_db or not DB_PATH.exists():
        reset_runtime_db()
    # demo CSV logs (one per machine, current scenario of the live API)
    from sim.api_server import DEFAULT_SCENARIOS
    for asset, (sc, sev, seed) in DEFAULT_SCENARIOS.items():
        generate_window(asset, sc, minutes=180, seed=seed, severity=sev,
                        end_time=datetime(2026, 11, 14, 14, 0)).to_csv(TELEMETRY_DIR / f"{asset}_2026-11-14.csv", index=False)
    (TELEMETRY_DIR / "CNC-103_corrupt_export.csv").write_text("timestamp;rpm\n2026-11-14 10:00;??\n<<binary>>", encoding="utf-8")
    cases = build_cases()
    (EVAL_DIR / "cases.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
    print(f"seed memory: {len(SEED_INCIDENTS)} incidents | eval cases: {len(cases)} | logs in {TELEMETRY_DIR}")


if __name__ == "__main__":
    main()
