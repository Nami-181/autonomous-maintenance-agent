"""Typed contracts for the agent's final answer and the structured work order."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

FaultLabel = Literal["TWF", "HDF", "PWF", "OSF", "BEARING", "COOLANT", "SENSOR", "NO_FAULT", "UNKNOWN"]
Priority = Literal["P1", "P2", "P3", "P4"]


class Hypothesis(BaseModel):
    fault_label: FaultLabel = Field(description="Fault class: TWF tool wear, HDF heat dissipation, PWF power, "
                                                "OSF overstrain, BEARING, COOLANT, SENSOR, NO_FAULT, UNKNOWN")
    cause: str = Field(description="One-sentence probable cause, phrased as 'possible'/'likely' unless certain")
    confidence: Literal["high", "medium", "low"]
    supporting_evidence: list[str] = Field(default_factory=list,
                                           description="Evidence IDs (E1, E2 ...), manual chunk IDs or incident IDs that support it")
    contradicting_evidence: list[str] = Field(default_factory=list, description="Evidence IDs that argue against it")


class DiagnosisSubmission(BaseModel):
    """Final structured answer. Call this tool exactly once when the investigation is complete."""
    summary: str = Field(description="2-3 sentence diagnosis summary for the technician. Quote numbers only as returned by tools.")
    hypotheses: list[Hypothesis] = Field(description="Ranked hypotheses, most likely first (1-3 items)")
    recommended_checks: list[str] = Field(description="Ordered inspection / corrective steps taken from the manual")
    priority: Priority = Field(description="Priority per SOP-PM-07 policy")
    safety_notes: list[str] = Field(default_factory=list, description="Safety precautions, e.g. lockout/tagout")
    parts: list[str] = Field(default_factory=list, description="Parts likely required")
    manual_refs: list[str] = Field(default_factory=list, description="Manual chunk IDs used, e.g. VMC850SERV-p8-1")
    incident_refs: list[str] = Field(default_factory=list, description="Similar incident IDs used")
    needs_human_review: bool = Field(default=False, description="True if evidence is conflicting, missing or insufficient")
    question_for_technician: str | None = Field(default=None, description="What extra information would resolve the uncertainty")


class WorkOrder(BaseModel):
    wo_id: str
    created_at: str
    status: Literal["DRAFT", "ESCALATED", "APPROVED", "REJECTED"]
    asset_id: str
    machine_model: str
    reported_issue: str
    diagnostic_status: str
    primary_fault: str
    hypotheses: list[Hypothesis]
    summary: str
    recommended_checks: list[str]
    priority: Priority
    priority_rationale: str
    safety_notes: list[str]
    parts: list[str]
    required_skill: str | None = None
    manual_references: list[dict]
    incident_references: list[str]
    verification: dict
    audit_trace_id: str
    approval: dict = Field(default_factory=dict)
