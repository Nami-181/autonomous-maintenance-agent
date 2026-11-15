"""Generate the synthetic (but realistic) PDF service manuals and the plant maintenance SOP.

Real OEM manuals are copyrighted, so the project ships its own. Any additional PDF placed in
data/manuals/ (e.g. a publicly downloadable Haas mill operator's manual) is indexed as well.
"""
from __future__ import annotations

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from agent.config import MANUALS_DIR

SS = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=SS["Heading1"], fontSize=16, spaceAfter=8, textColor=colors.HexColor("#0F172A"))
H2 = ParagraphStyle("h2", parent=SS["Heading2"], fontSize=13, spaceAfter=6, textColor=colors.HexColor("#1E3A8A"))
H3 = ParagraphStyle("h3", parent=SS["Heading3"], fontSize=11, spaceAfter=4)
BODY = ParagraphStyle("b", parent=SS["BodyText"], fontSize=9.5, leading=13)


MODELS = {
    "VMC-850": {
        "name": "Meridian VMC-850 Vertical Machining Center",
        "rev": "Rev C (2025-03)",
        "doc": "MM-VMC850-SVC",
        "coolant_low": 8.0, "coolant_nominal": "12-18",
        "bearing_kit": "BK-850-07 (angular-contact pair, P4 class)",
        "spindle_motor": "15 kW AC spindle motor, 8,000 rpm max",
        "pump": "CP-850 coolant pump (0.75 kW)",
        "filter": "CF-25 coolant filter cartridge (25 um)",
        "fan": "SF-120 spindle housing cooling fan",
        "drive": "SD-15 spindle drive",
    },
    "HMC-500": {
        "name": "Meridian HMC-500 Horizontal Machining Center",
        "rev": "Rev A (2024-09)",
        "doc": "MM-HMC500-SVC",
        "coolant_low": 10.0, "coolant_nominal": "14-22",
        "bearing_kit": "BK-500-11 (ceramic hybrid set)",
        "spindle_motor": "18.5 kW AC spindle motor, 12,000 rpm max",
        "pump": "CP-500H high-pressure coolant pump (1.1 kW)",
        "filter": "CF-10 coolant filter cartridge (10 um)",
        "fan": "SF-160 spindle chiller fan",
        "drive": "SD-22 spindle drive",
    },
}


def alarm_sections(m: dict) -> list[dict]:
    return [
        {
            "code": "ALM-1021", "title": "Tool wear limit exceeded",
            "desc": "The controller has accumulated cutting time on the active tool beyond the tool-life limit. "
                    "Continued cutting with a worn tool increases cutting torque, surface roughness and spindle load, "
                    "and can escalate to an overstrain condition (ALM-3310).",
            "trigger": "Tool wear counter >= 200 min (default tool-life limit). Typical tool failure occurs between 200 and 240 min.",
            "causes": ["Tool has reached end of life (most common).",
                       "Tool-life counter not reset after the last tool change.",
                       "Aggressive feeds/speeds for the workpiece material accelerating wear."],
            "checks": ["Read tool_wear counter and compare with 200 min limit.",
                       "Inspect cutting edges for chipping, flank wear (VB > 0.3 mm) or built-up edge.",
                       "Check torque trend: a rising torque at constant feed confirms wear.",
                       "Confirm the tool-life counter was reset at the last tool change."],
            "action": "Replace the cutting tool, reset the tool-life counter, verify tool length offset, run a test cut.",
            "parts": "Replacement cutting tool per job sheet; no machine parts.",
            "skill": "Machine operator / setter, 0.3 h",
            "priority": "Normally P3 (normal). Raise to P2 if torque is also above normal or ALM-3310 is present.",
        },
        {
            "code": "ALM-2040", "title": "Spindle thermal / heat dissipation fault",
            "desc": "The spindle housing cannot reject heat fast enough. Two distinct mechanisms trigger this alarm: "
                    "(a) heat-dissipation failure - the difference between process temperature and air temperature "
                    "collapses while the spindle runs slowly, so convective cooling is insufficient; "
                    "(b) cooling-medium failure - coolant flow is low, so process temperature rises well above normal.",
            "trigger": "(a) process minus air temperature < 8.6 K with spindle speed < 1380 rpm; or "
                       "(b) process temperature above 313.8 K together with low coolant flow.",
            "causes": [f"High ambient temperature and low spindle speed reduce heat transfer (heat dissipation failure).",
                       f"Spindle cooling fan {m['fan']} failed or blocked.",
                       f"Coolant flow below {m['coolant_low']} L/min - see ALM-5120 (coolant system fault).",
                       "Fouled heat exchanger fins or clogged air filter."],
            "checks": ["Compute process minus air temperature; below 8.6 K indicates heat-dissipation failure.",
                       "Check spindle speed; operation below 1380 rpm at high ambient temperature is a risk factor.",
                       f"Check coolant flow. Below {m['coolant_low']} L/min points to the coolant system instead (ALM-5120 procedure).",
                       f"Verify fan {m['fan']} runs and airflow is unobstructed; clean filters."],
            "action": "Restore cooling: clean or replace the cooling fan/filters, improve cabinet ventilation, "
                      "avoid prolonged low-speed operation at high ambient temperature. If coolant flow is low, follow ALM-5120.",
            "parts": f"{m['fan']}; cabinet air filter AF-300.",
            "skill": "Maintenance technician (mechanical), 1.0 h",
            "priority": "P2 (urgent). Stop the machine if process temperature exceeds 320 K.",
        },
        {
            "code": "ALM-3105", "title": "Spindle power out of range",
            "desc": "Mechanical power at the spindle (torque x angular speed) is outside the permitted process window. "
                    "Power above the window indicates excessive cutting load or a jam; power below the window during cutting "
                    "indicates loss of drive capacity.",
            "trigger": "Spindle power < 3500 W or > 9000 W during a cutting cycle (power = torque x rpm x 2 pi / 60).",
            "causes": ["Excessive depth of cut or feed rate (over-power).",
                       "Workpiece or tool jam, chip packing (over-power).",
                       f"Spindle drive {m['drive']} fault or current limit (under-power).",
                       "Belt slip or coupling wear between motor and spindle (under-power)."],
            "checks": ["Compute power from torque and rpm over the last minutes; compare with 3500-9000 W.",
                       "Review the active NC program for changed feeds/depths.",
                       f"Read drive {m['drive']} fault history and motor current.",
                       "Inspect belt tension / coupling."],
            "action": "Over-power: reduce cutting parameters, clear the jam, inspect tool. Under-power: inspect drive, "
                      "belt and coupling; replace worn components.",
            "parts": f"{m['drive']} spares kit; drive belt DB-40.",
            "skill": "Electrical technician, 1.5 h",
            "priority": "P2 (urgent); P1 if power exceeds 9000 W repeatedly (risk of spindle damage).",
        },
        {
            "code": "ALM-3310", "title": "Spindle overload / overstrain",
            "desc": "The product of tool wear and torque exceeds the strain limit for the product-quality variant, "
                    "meaning a worn tool is being driven at high torque. This causes tool breakage and can damage the spindle.",
            "trigger": "tool wear [min] x torque [Nm] > 11,000 (variant L), 12,000 (variant M) or 13,000 (variant H).",
            "causes": ["Worn tool combined with heavy cutting load.",
                       "Wrong variant/material programmed (strain limit too high for the actual material).",
                       "Tool-life counter not reset, hiding real wear."],
            "checks": ["Compute strain = tool wear x torque and compare with the variant limit.",
                       "Check tool wear counter and torque trend separately.",
                       "Inspect the tool and the workpiece for chatter marks."],
            "action": "Stop cutting, replace the tool, reduce torque demand (feeds/depth), reset counters and verify the variant setting.",
            "parts": "Replacement cutting tool; inspect tool holder.",
            "skill": "Machine setter + mechanical technician, 0.8 h",
            "priority": "P2 (urgent); P1 if strain exceeds the limit by 10 % or more.",
        },
        {
            "code": "ALM-4402", "title": "Spindle vibration high",
            "desc": "Spindle vibration velocity (RMS) exceeds the alarm level. Progressive increase over hours to days "
                    "is characteristic of rolling-element bearing degradation; a step change suggests imbalance or a damaged tool.",
            "trigger": "Vibration velocity RMS > 4.5 mm/s (alarm). > 7.1 mm/s is critical.",
            "causes": [f"Spindle bearing degradation (wear, lubrication loss) - replace with {m['bearing_kit']}.",
                       "Worn or chipped cutting tool / tool holder imbalance.",
                       "Loose mounting or damaged accelerometer (verify signal quality first)."],
            "checks": ["Verify the accelerometer signal: flat-lining or isolated spikes indicate a sensor fault (ALM-9001), not a bearing fault.",
                       "Check the vibration trend: a steady rise over the window supports bearing degradation.",
                       "Run spindle without tool at 1500 rpm; if vibration remains high, the bearing is the likely source.",
                       "Check tool wear; above 200 min, replace the tool and re-measure.",
                       "Check process temperature; bearing distress often adds 1-3 K."],
            "action": f"If confirmed bearing degradation: schedule spindle bearing replacement with {m['bearing_kit']}, "
                      "re-grease, run-in and record vibration baseline. If tool-related: replace tool/holder and re-balance.",
            "parts": f"{m['bearing_kit']}; spindle grease SG-2.",
            "skill": "Spindle specialist, 4-6 h (bearing replacement)",
            "priority": "P2 (urgent) at 4.5-7.1 mm/s; P1 (emergency, stop machine) at >= 7.1 mm/s.",
        },
        {
            "code": "ALM-5120", "title": "Coolant flow low",
            "desc": f"Coolant flow measured at the spindle manifold is below the minimum of {m['coolant_low']} L/min "
                    f"(nominal {m['coolant_nominal']} L/min). Insufficient coolant leads to rising process temperature, "
                    "thermal growth of the spindle and accelerated tool wear.",
            "trigger": f"Coolant flow < {m['coolant_low']} L/min for more than 60 s.",
            "causes": [f"Clogged coolant filter {m['filter']} (most common).",
                       "Low coolant level in the sump.",
                       f"Coolant pump {m['pump']} wear or failure.",
                       "Kinked hose or blocked nozzle."],
            "checks": ["Check coolant flow trend and confirm it is below the minimum.",
                       "Check sump level and coolant concentration.",
                       f"Inspect and replace filter {m['filter']}; measure flow again.",
                       f"If flow is still low, measure pump {m['pump']} discharge pressure and current."],
            "action": "Restore flow: replace filter, top up coolant, clear hoses/nozzles; replace the pump if pressure is low.",
            "parts": f"{m['filter']}; {m['pump']} (if required).",
            "skill": "Maintenance technician, 0.5-2 h",
            "priority": "P2 (urgent).",
        },
        {
            "code": "ALM-9001", "title": "Sensor signal invalid",
            "desc": "A monitored channel delivers a signal that is physically implausible: flat-lined, missing, "
                    "out of physical range or dominated by isolated spikes. Diagnoses based on that channel are unreliable.",
            "trigger": "Flat signal for > 2 min, > 5 % missing samples, values outside physical limits, or spike rate > 5 %.",
            "causes": ["Loose or damaged connector / cable.", "Failed transducer (accelerometer, RTD, flow meter).",
                       "Electrical noise from drive cabling.", "Data-acquisition configuration error."],
            "checks": ["Identify which channel is affected from the data-quality report.",
                       "Inspect the connector and cable routing of that sensor.",
                       "Compare with a handheld reference instrument.",
                       "Do not act on mechanical diagnoses that rely only on the affected channel."],
            "action": "Repair/replace the sensor or cable, re-calibrate and verify the signal before resuming condition monitoring.",
            "parts": "Accelerometer AC-102 / RTD PT100 / flow meter FM-20 as applicable.",
            "skill": "Instrumentation technician, 1.0 h",
            "priority": "P3 (normal) unless the channel protects a critical function.",
        },
    ]


def bullets(items):
    return [Paragraph(f"&bull; {t}", BODY) for t in items]


def build_manual(model_key: str) -> None:
    m = MODELS[model_key]
    path = MANUALS_DIR / f"{model_key}_Service_Manual.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"{m['name']} Service Manual", author="Meridian Machine Works (synthetic)")
    s = [Paragraph(f"{m['name']}", H1),
         Paragraph(f"Service and Troubleshooting Manual - Document {m['doc']}, {m['rev']}", H2),
         Paragraph("Applies to machine model " + model_key + " only. Using procedures from another model's manual can "
                   "lead to wrong limits, parts and torque values.", BODY),
         Paragraph("Synthetic document created for an academic project; it does not describe a real product.", BODY),
         PageBreak()]

    s += [Paragraph("1. Safety and lockout/tagout", H2),
          Paragraph("All inspection inside the work envelope, spindle housing or electrical cabinet requires lockout/tagout "
                    "(LOTO) per plant procedure SOP-PM-07 section 4. Wait for the spindle to come to a full stop and "
                    "allow 15 minutes for the spindle housing to cool below 313 K before touching components.", BODY),
          *bullets(["Wear cut-resistant gloves and eye protection when handling tools.",
                    "Never bypass door interlocks to observe a running spindle.",
                    "Coolant is a skin irritant; use nitrile gloves.",
                    "Only qualified spindle specialists may disassemble the spindle cartridge."]),
          Spacer(1, 6)]

    s += [Paragraph("2. Specifications and normal operating ranges", H2)]
    rows = [["Parameter", "Normal range", "Alarm limit"],
            ["Air temperature", "295-304.5 K", "-"],
            ["Process temperature", "305-313.8 K", "320 K stop"],
            ["Process minus air", "approx. 10 K", "< 8.6 K with < 1380 rpm (ALM-2040)"],
            ["Spindle speed", "1168-2886 rpm (process)", m["spindle_motor"]],
            ["Torque", "3.8-76.6 Nm", "see power / strain"],
            ["Spindle power", "3500-9000 W", "outside window (ALM-3105)"],
            ["Tool wear", "0-200 min", ">= 200 min (ALM-1021)"],
            ["Strain (wear x torque)", "below variant limit", "L 11000 / M 12000 / H 13000 (ALM-3310)"],
            ["Vibration velocity RMS", "0.5-2.8 mm/s", "4.5 alarm / 7.1 critical (ALM-4402)"],
            ["Coolant flow", f"{m['coolant_nominal']} L/min", f"< {m['coolant_low']} L/min (ALM-5120)"]]
    t = Table(rows, colWidths=[45 * mm, 50 * mm, 75 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0"))]))
    s += [t, PageBreak()]

    s += [Paragraph("3. Alarm reference", H2),
          Paragraph("Each alarm section lists the trigger condition, possible causes in order of likelihood, the diagnostic "
                    "checks that distinguish between them, and the corrective action. Priority guidance follows SOP-PM-07.", BODY),
          PageBreak()]
    for i, a in enumerate(alarm_sections(m), start=1):
        s += [Paragraph(f"3.{i} {a['code']} - {a['title']}", H2),
              Paragraph(f"<b>Machine model:</b> {model_key}", BODY),
              Paragraph(f"<b>Description.</b> {a['desc']}", BODY),
              Paragraph(f"<b>Trigger condition.</b> {a['trigger']}", BODY),
              Paragraph("Possible causes", H3), *bullets(a["causes"]),
              Paragraph("Diagnostic checks", H3), *bullets(a["checks"]),
              Paragraph("Corrective action", H3), Paragraph(a["action"], BODY),
              Paragraph(f"<b>Parts.</b> {a['parts']}", BODY),
              Paragraph(f"<b>Skill and time.</b> {a['skill']}", BODY),
              Paragraph(f"<b>Priority guidance.</b> {a['priority']}", BODY),
              PageBreak()]

    s += [Paragraph("4. Troubleshooting by symptom", H2),
          Paragraph("4.1 Rising temperature", H3),
          Paragraph("Determine first whether coolant flow is normal. Normal flow with a collapsing process-air temperature "
                    "difference at low speed indicates heat-dissipation failure (ALM-2040 a). Low flow with rising process "
                    "temperature indicates a coolant system fault (ALM-5120).", BODY),
          Paragraph("4.2 Rising vibration", H3),
          Paragraph("Validate the accelerometer signal before any mechanical conclusion. A gradual rise with slightly "
                    "higher process temperature points to bearings; high tool wear points to the tool. Spiky or flat "
                    "signals point to the sensor (ALM-9001).", BODY),
          Paragraph("4.3 Torque or power abnormal", H3),
          Paragraph("Compute power and strain. Strain above the variant limit is an overstrain condition (ALM-3310); "
                    "power outside 3500-9000 W is a power fault (ALM-3105).", BODY),
          Paragraph("4.4 Alarm with normal readings", H3),
          Paragraph("If all channels are within normal ranges and data quality is good, record the alarm as "
                    "'no fault found', reset, and monitor. Repeated occurrences require an instrumentation check.", BODY),
          PageBreak(),
          Paragraph("5. Preventive maintenance schedule", H2),
          *bullets(["Daily: coolant level, chip removal, visual check of way covers.",
                    f"Weekly: clean {m['filter']}; check fan {m['fan']}.",
                    "Monthly: spindle vibration baseline measurement at 1500 rpm without tool.",
                    "Every 2000 h: spindle bearing condition assessment; grease per lubrication chart.",
                    "Yearly: drive and motor insulation test; calibration of temperature and flow sensors."])]
    doc.build(s)


def build_policy() -> None:
    path = MANUALS_DIR / "SOP-PM-07_Maintenance_Policy.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            title="SOP-PM-07 Maintenance Work Order and Priority Policy", author="Plant Maintenance (synthetic)")
    s = [Paragraph("SOP-PM-07 - Maintenance work order and priority policy", H1),
         Paragraph("Plant maintenance department. Applies to all CNC machining centers. Synthetic document for an academic project.", BODY),
         Paragraph("1. Purpose", H2),
         Paragraph("Defines how maintenance work orders are created, prioritised, approved and closed, including work orders "
                   "drafted by the AI maintenance assistant.", BODY),
         Paragraph("2. Priority matrix", H2)]
    rows = [["Priority", "Definition", "Response", "Examples"],
            ["P1 Emergency", "Safety risk or imminent major damage", "Stop machine, < 1 h",
             "Vibration >= 7.1 mm/s; strain >= 110 % of limit; power > 9000 W repeatedly"],
            ["P2 Urgent", "Fault active, degradation likely", "< 8 h",
             "Heat dissipation fault, coolant flow low, vibration 4.5-7.1 mm/s, overstrain, power fault"],
            ["P3 Normal", "Fault contained, no immediate damage", "< 72 h", "Tool wear limit, sensor signal invalid"],
            ["P4 Planned", "Improvement / no fault found", "Next PM window", "Alarm with normal readings"]]
    t = Table(rows, colWidths=[25 * mm, 45 * mm, 30 * mm, 72 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0"))]))
    s += [t,
          Paragraph("3. Required work order fields", H2),
          *bullets(["Work order ID, asset ID, machine model, reported alarm/symptom.",
                    "Diagnosis status and ranked probable causes with confidence and the evidence for each.",
                    "Recommended checks and corrective actions referencing the manual section and page.",
                    "Priority according to section 2, safety precautions, required skill, parts and estimated time.",
                    "References to similar historical incidents, approval status and the audit-trace ID."]),
          Paragraph("4. Safety", H2),
          Paragraph("Lockout/tagout is mandatory for any work inside the spindle housing, electrical cabinet or work envelope. "
                    "Spindle disassembly is restricted to qualified spindle specialists.", BODY),
          Paragraph("5. AI-drafted work orders", H2),
          Paragraph("Work orders drafted by the AI assistant are created with status DRAFT. A maintenance technician or "
                    "supervisor must approve, edit or reject the draft before it is released. The assistant must never "
                    "issue machine-control commands. Diagnoses with conflicting or insufficient evidence must be escalated "
                    "for human review rather than auto-drafted with high confidence. Technician feedback and the final repair "
                    "outcome are recorded as an incident for future reference.", BODY)]
    doc.build(s)


def main() -> None:
    for k in MODELS:
        build_manual(k)
    build_policy()
    print("manuals written to", MANUALS_DIR)


if __name__ == "__main__":
    main()
