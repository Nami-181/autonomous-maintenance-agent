"""Automated tests: deterministic tools, RAG, verifier, and agent-loop guardrails.

Run:  .venv/Scripts/python -m pytest -q
The loop tests use scripted fake LLMs that misbehave on purpose (repeat calls, call
non-existent tools, never submit) to prove the guardrails stop them.
"""
import uuid

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent import telemetry as tm
from agent.config import get_settings
from agent.memory import EntityMemory
from agent.rag import get_index
from agent.react_agent import Variant, run_agent
from sim.api_server import ensure_running
from sim.simulator import SCENARIOS, apply_injection, generate_window

S = get_settings(provider="heuristic")


@pytest.fixture(scope="session", autouse=True)
def api():
    assert ensure_running(S.api_port)


@pytest.fixture()
def mem(tmp_path):
    import shutil
    from agent.config import DATA_DIR
    shutil.copy(DATA_DIR / "seed_memory.db", tmp_path / "m.db")
    return EntityMemory(tmp_path / "m.db")


# ------------------------------------------------------------------ deterministic layer
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_rules_recover_each_scenario(scenario):
    for asset in ("CNC-101", "CNC-103", "CNC-105"):
        df, rep = tm.load_and_validate(generate_window(asset, scenario, seed=7), "t", asset)
        assert tm.rule_based_label(tm.check_rules(df, rep, asset))[0] == scenario


def test_validation_detects_celsius_and_missing_columns():
    df = apply_injection(generate_window("CNC-102", "HDF", seed=1), "unit_mismatch")
    _, rep = tm.load_and_validate(df, "t", "CNC-102")
    assert any("Celsius" in w for w in rep["warnings"])
    df = apply_injection(generate_window("CNC-102", "OSF", seed=1), "missing_column")
    d, rep = tm.load_and_validate(df, "t", "CNC-102")
    assert rep["errors"] and "OSF" in tm.check_rules(d, rep, "CNC-102")["rules_unavailable_missing_data"]


def test_rag_returns_alarm_section_for_right_model():
    hits = get_index().search("vibration high causes", model="HMC-500", alarm_code="ALM-4402", k=3)
    assert hits[0]["model"] == "HMC-500" and "ALM-4402" in hits[0]["codes"] and hits[0]["page"] > 0


# ------------------------------------------------------------------ agent loop (offline planner)
def test_fixed_workflow_csv_case(mem):
    r = run_agent({"asset_id": "CNC-102", "alarm_code": "ALM-5120", "csv_file": "CNC-102_2026-11-14.csv"},
                  S, Variant("FW", "fw"), memory=mem)
    assert r["trace"]["exit_status"] == "COMPLETED"
    assert r["work_order"]["primary_fault"] == "COOLANT" and r["work_order"]["status"] == "DRAFT"
    assert r["verification"]["decision"] in ("ACCEPT", "ACCEPT_WITH_WARNINGS")


def test_corrupt_csv_escalates(mem):
    r = run_agent({"asset_id": "CNC-103", "alarm_code": "ALM-3310", "csv_file": "CNC-103_corrupt_export.csv"},
                  S, Variant("FW", "fw"), memory=mem)
    assert r["work_order"]["status"] == "ESCALATED"


def test_api_timeout_is_retried_and_recovers(mem):
    import httpx
    httpx.post(f"{S.api_base}/admin/fault", json={"mode": "error", "count": 1})
    r = run_agent({"asset_id": "CNC-104", "alarm_code": "ALM-4402"}, S, Variant("FW", "fw"), memory=mem)
    httpx.post(f"{S.api_base}/admin/fault", json={"mode": "none", "count": 0})
    assert r["trace"]["retries"] >= 1 and r["work_order"]["primary_fault"] == "BEARING"


# ------------------------------------------------------------------ guardrails vs misbehaving LLMs
class ScriptedLLM(BaseChatModel):
    script: str = "loop"

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        if self.script == "loop":       # same successful call forever
            call = {"name": "search_manual", "args": {"query": "vibration", "asset_id": "CNC-104"}}
        elif self.script == "bad_tool":  # hallucinated tool names
            call = {"name": "reset_spindle", "args": {}}
        else:                            # chatter, never submits
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="I think it is fine."))])
        call["id"] = "c" + uuid.uuid4().hex[:6]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Thought: again", tool_calls=[call]))])


@pytest.mark.parametrize("script,status", [("loop", "LOOP_ABORTED"), ("bad_tool", "ERROR_LIMIT"),
                                           ("chatter", "NO_SUBMISSION")])
def test_guardrails_stop_misbehaving_llm(mem, script, status):
    r = run_agent({"asset_id": "CNC-104", "alarm_code": "ALM-4402"}, get_settings(provider="groq"),
                  Variant("B5", "full"), memory=mem, model=ScriptedLLM(script=script))
    assert r["trace"]["exit_status"] == status
    assert r["work_order"]["status"] == "ESCALATED"          # never a confident answer after a failure
    assert r["trace"]["llm_calls"] <= get_settings().limits.max_steps
