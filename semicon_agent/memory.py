"""Long-term memory in one SQLite file.

episodes  - episodic ledger: every candidate outcome (pass / fail / blocked / error) with reasons
facts     - semantic memory: properties computed by converged runs, keyed by engine signature
skills    - procedural memory: input fixes that recovered a failed QE/LAMMPS job
decisions - engineer decisions at the fab gate (source of DPO preference pairs)
outcomes  - wafer metrology vs prediction (sim-to-real)
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS episodes(
  id INTEGER PRIMARY KEY, run_id TEXT, iteration INT, cand_key TEXT, chem_key TEXT,
  candidate TEXT, outcome TEXT, reasons TEXT, metrics TEXT, created REAL);
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY, subject TEXT, property TEXT, value REAL, unit TEXT, method TEXT,
  engine TEXT, run_id TEXT, payload TEXT, created REAL);
CREATE TABLE IF NOT EXISTS skills(
  id INTEGER PRIMARY KEY, family TEXT, tool TEXT, signature TEXT, fix TEXT,
  successes INT DEFAULT 0, failures INT DEFAULT 0, updated REAL,
  UNIQUE(family, tool, signature, fix));
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY, run_id TEXT, engineer TEXT, decision TEXT, notes TEXT,
  approved TEXT, context TEXT, created REAL);
CREATE TABLE IF NOT EXISTS outcomes(
  id INTEGER PRIMARY KEY, wafer_id TEXT, cand_key TEXT, measured TEXT, predicted TEXT,
  errors TEXT, verdict TEXT, created REAL);
CREATE INDEX IF NOT EXISTS ix_ep_chem ON episodes(chem_key);
CREATE INDEX IF NOT EXISTS ix_fact ON facts(subject, property, engine);
"""


class Memory:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ------------------------------------------------------------ episodic
    def record_episode(self, run_id, iteration, cand: dict, cand_key, chem_key, outcome, reasons, metrics):
        self.db.execute(
            "INSERT INTO episodes(run_id,iteration,cand_key,chem_key,candidate,outcome,reasons,metrics,created)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (run_id, iteration, cand_key, chem_key, json.dumps(cand), outcome,
             json.dumps(reasons), json.dumps(metrics, default=float), time.time()))
        self.db.commit()

    def episodes(self, outcome: str | None = None, limit: int = 500) -> list[dict]:
        q = "SELECT * FROM episodes" + (" WHERE outcome=?" if outcome else "") + " ORDER BY id DESC LIMIT ?"
        rows = self.db.execute(q, ((outcome, limit) if outcome else (limit,))).fetchall()
        return [{**dict(r), "candidate": json.loads(r["candidate"]), "reasons": json.loads(r["reasons"]),
                 "metrics": json.loads(r["metrics"])} for r in rows]

    def failures_for(self, chem_key: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT reasons, run_id FROM episodes WHERE chem_key=? AND outcome IN ('fail','error')",
            (chem_key,)).fetchall()
        return [{"reasons": json.loads(r["reasons"]), "run_id": r["run_id"]} for r in rows]

    def warnings(self, limit: int = 20) -> list[str]:
        rows = self.db.execute(
            "SELECT chem_key, reasons FROM episodes WHERE outcome IN ('fail','error') "
            "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [f"{r['chem_key']}: {'; '.join(json.loads(r['reasons']))[:240]}" for r in rows]

    # ------------------------------------------------------------ semantic
    def add_fact(self, subject, prop, value, unit, method, engine, run_id, payload=None):
        self.db.execute(
            "INSERT INTO facts(subject,property,value,unit,method,engine,run_id,payload,created)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (subject, prop, None if value is None else float(value), unit, method, engine, run_id,
             json.dumps(payload or {}, default=float), time.time()))
        self.db.commit()

    def get_fact(self, subject, prop, engine=None) -> dict | None:
        q = "SELECT * FROM facts WHERE subject=? AND property=?" + (" AND engine=?" if engine else "")
        args = (subject, prop, engine) if engine else (subject, prop)
        row = self.db.execute(q + " ORDER BY id DESC LIMIT 1", args).fetchone()
        if not row:
            return None
        return {**dict(row), "payload": json.loads(row["payload"])}

    def facts(self, subject_like: str = "%") -> list[dict]:
        rows = self.db.execute("SELECT subject,property,value,unit,method FROM facts WHERE subject LIKE ? "
                               "ORDER BY id DESC LIMIT 200", (subject_like,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------ procedural
    def known_fixes(self, family: str, tool: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT signature, fix, successes, failures FROM skills WHERE family=? AND tool=? "
            "AND successes > failures ORDER BY successes DESC", (family, tool)).fetchall()
        return [{"signature": r["signature"], "fix": json.loads(r["fix"])} for r in rows]

    def record_fix(self, family, tool, signature, fix: dict, success: bool):
        self.db.execute(
            "INSERT INTO skills(family,tool,signature,fix,successes,failures,updated) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(family,tool,signature,fix) DO UPDATE SET "
            "successes=successes+excluded.successes, failures=failures+excluded.failures, updated=excluded.updated",
            (family, tool, signature, json.dumps(fix, sort_keys=True), int(success), int(not success), time.time()))
        self.db.commit()

    # ------------------------------------------------------------ governance
    def record_decision(self, run_id, engineer, decision, notes, approved, context):
        self.db.execute(
            "INSERT INTO decisions(run_id,engineer,decision,notes,approved,context,created) VALUES(?,?,?,?,?,?,?)",
            (run_id, engineer, decision, notes, json.dumps(approved, default=float),
             json.dumps(context, default=float), time.time()))
        self.db.commit()

    def decisions(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM decisions ORDER BY id").fetchall()
        return [{**dict(r), "approved": json.loads(r["approved"]), "context": json.loads(r["context"])}
                for r in rows]

    def record_outcome(self, wafer_id, cand_key, measured, predicted, errors, verdict):
        self.db.execute(
            "INSERT INTO outcomes(wafer_id,cand_key,measured,predicted,errors,verdict,created) VALUES(?,?,?,?,?,?,?)",
            (wafer_id, cand_key, json.dumps(measured), json.dumps(predicted), json.dumps(errors), verdict,
             time.time()))
        self.db.commit()

    def outcomes(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM outcomes ORDER BY id").fetchall()
        return [{**dict(r), **{k: json.loads(r[k]) for k in ("measured", "predicted", "errors")}} for r in rows]
