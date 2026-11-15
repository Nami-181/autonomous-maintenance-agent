"""Agent memory.

Two complementary memories, as named in the project brief:

* ConversationBufferMemory - short-term, per-session window of recent turns, so follow-up
  questions ("what about the coolant?") are understood in context.
* EntityMemory - long-term, persistent, keyed by entity (asset / component). Stores structured
  incident records (alarm, symptoms, confirmed fault, action, parts, downtime, outcome) and
  entity facts. Retrieved through tools, updated only after technician review (governed update).

LangChain >= 1.0 moved the legacy ConversationBufferMemory / ConversationEntityMemory classes to
`langchain-classic`; these are equivalent, explicit implementations with an auditable store.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from agent.config import DB_PATH
from agent.domain import ASSETS

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY, asset_id TEXT, model TEXT, date TEXT, alarm_code TEXT,
    symptoms TEXT, fault_label TEXT, root_cause TEXT, action_taken TEXT, parts TEXT,
    downtime_h REAL, outcome TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS entity_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, entity TEXT, fact TEXT, updated_at TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS work_orders (
    wo_id TEXT PRIMARY KEY, created_at TEXT, asset_id TEXT, status TEXT, priority TEXT,
    fault_label TEXT, trace_id TEXT, body TEXT
);
CREATE TABLE IF NOT EXISTS audit_runs (
    trace_id TEXT PRIMARY KEY, created_at TEXT, asset_id TEXT, variant TEXT, exit_status TEXT, body TEXT
);
"""

_WORD = re.compile(r"[a-z]{3,}")
_STOP = {"the", "and", "with", "from", "for", "was", "were", "has", "had", "after", "over", "high", "low"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP}


# =========================================================================== short-term
@dataclass
class ConversationBufferMemory:
    """Windowed conversation buffer (last k exchanges)."""
    k: int = 6
    turns: list[dict] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content, "at": datetime.now().isoformat(timespec="seconds")})
        self.turns = self.turns[-2 * self.k:]

    def as_text(self) -> str:
        if not self.turns:
            return ""
        return "\n".join(f"{t['role'].upper()}: {t['content']}" for t in self.turns)

    def clear(self) -> None:
        self.turns.clear()


# =========================================================================== long-term
class EntityMemory:
    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------ incidents
    def add_incident(self, rec: dict) -> str:
        rec = dict(rec)
        if not rec.get("incident_id"):
            rec["incident_id"] = f"INC-{datetime.now():%y%m%d%H%M%S}"
        rec.setdefault("model", ASSETS[rec["asset_id"]].model if rec.get("asset_id") in ASSETS else None)
        cols = ["incident_id", "asset_id", "model", "date", "alarm_code", "symptoms", "fault_label", "root_cause",
                "action_taken", "parts", "downtime_h", "outcome", "source"]
        with self._lock, self._conn() as c:
            c.execute(f"INSERT OR REPLACE INTO incidents ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                      [rec.get(k) for k in cols])
        return rec["incident_id"]

    def incidents(self, asset_id: str | None = None, limit: int = 200) -> list[dict]:
        q, args = "SELECT * FROM incidents", []
        if asset_id:
            q += " WHERE asset_id = ?"
            args.append(asset_id)
        q += " ORDER BY date DESC LIMIT ?"
        args.append(limit)
        with self._conn() as c:
            return [dict(r) for r in c.execute(q, args)]

    # ------------------------------------------------------------------ facts
    def add_fact(self, entity: str, fact: str, source: str = "review") -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO entity_facts (entity, fact, updated_at, source) VALUES (?,?,?,?)",
                      (entity, fact, datetime.now().isoformat(timespec="seconds"), source))

    def facts(self, entity_prefix: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT entity, fact, updated_at, source FROM entity_facts WHERE entity LIKE ? ORDER BY updated_at DESC",
                (entity_prefix + "%",))]

    # ------------------------------------------------------------------ retrieval used by tools
    def asset_profile(self, asset_id: str, n_recent: int = 5) -> dict:
        asset = ASSETS.get(asset_id)
        if not asset:
            return {"error": f"Unknown asset '{asset_id}'. Known assets: {', '.join(ASSETS)}"}
        incs = self.incidents(asset_id)
        counts = Counter(i["fault_label"] for i in incs)
        recurring = [f"{k} x{v}" for k, v in counts.items() if v >= 2]
        return {
            "asset_id": asset_id, "model": asset.model, "variant": asset.variant, "line": asset.line,
            "description": asset.description,
            "entity_facts": [f["fact"] for f in self.facts(asset_id)][:8],
            "incident_count": len(incs),
            "fault_counts": dict(counts),
            "recurring_faults": recurring,
            "recent_incidents": [
                {k: i[k] for k in ("incident_id", "date", "alarm_code", "fault_label", "root_cause", "action_taken", "outcome")}
                for i in incs[:n_recent]
            ],
        }

    def find_similar(self, alarm_code: str | None = None, symptoms: str = "", asset_id: str | None = None,
                     k: int = 4) -> list[dict]:
        model = ASSETS[asset_id].model if asset_id in ASSETS else None
        qw = _words(symptoms)
        scored = []
        for inc in self.incidents(limit=1000):
            basis, score = [], 0.0
            if alarm_code and inc["alarm_code"] == alarm_code:
                score += 0.4
                basis.append("same alarm")
            if asset_id and inc["asset_id"] == asset_id:
                score += 0.25
                basis.append("same asset")
            elif model and inc["model"] == model:
                score += 0.1
                basis.append("same model")
            if qw:
                iw = _words(f"{inc['symptoms']} {inc['root_cause']}")
                j = len(qw & iw) / max(1, len(qw | iw))
                if j > 0:
                    score += 0.35 * min(1.0, j * 3)
                    basis.append(f"symptom overlap {j:.2f}")
            if score > 0.15:
                scored.append((score, basis, inc))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [
            {"incident_id": i["incident_id"], "similarity": round(s, 2), "basis": b, "asset_id": i["asset_id"],
             "date": i["date"], "alarm_code": i["alarm_code"], "fault_label": i["fault_label"],
             "root_cause": i["root_cause"], "action_taken": i["action_taken"], "outcome": i["outcome"]}
            for s, b, i in scored[:k]
        ]

    # ------------------------------------------------------------------ work orders + audit
    def save_work_order(self, wo: dict) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO work_orders VALUES (?,?,?,?,?,?,?,?)",
                      (wo["wo_id"], wo["created_at"], wo["asset_id"], wo["status"], wo["priority"],
                       wo.get("primary_fault"), wo.get("audit_trace_id"), json.dumps(wo, default=str)))

    def work_orders(self, status: str | None = None) -> list[dict]:
        q = "SELECT body FROM work_orders"
        args: list = []
        if status:
            q += " WHERE status = ?"
            args.append(status)
        q += " ORDER BY created_at DESC"
        with self._conn() as c:
            return [json.loads(r["body"]) for r in c.execute(q, args)]

    def get_work_order(self, wo_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT body FROM work_orders WHERE wo_id = ?", (wo_id,)).fetchone()
        return json.loads(r["body"]) if r else None

    def save_run(self, trace: dict) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO audit_runs VALUES (?,?,?,?,?,?)",
                      (trace["trace_id"], trace["started_at"], trace.get("asset_id"), trace.get("variant"),
                       trace.get("exit_status"), json.dumps(trace, default=str)))

    def runs(self, limit: int = 50) -> list[dict]:
        with self._conn() as c:
            return [json.loads(r["body"]) for r in
                    c.execute("SELECT body FROM audit_runs ORDER BY created_at DESC LIMIT ?", (limit,))]

    def get_run(self, trace_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT body FROM audit_runs WHERE trace_id = ?", (trace_id,)).fetchone()
        return json.loads(r["body"]) if r else None
