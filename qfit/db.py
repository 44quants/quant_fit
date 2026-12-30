# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""SQLite store — verification history + saved loadouts."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    plan_json TEXT NOT NULL,
    results_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS loadouts (
    name TEXT PRIMARY KEY,
    spec_json TEXT NOT NULL,
    updated REAL NOT NULL
);
"""


class DB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.executescript(SCHEMA)
            self._db.commit()

    def _all(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:         # one connection, many request threads
            return self._db.execute(sql, args).fetchall()

    def add_verification(self, plan: dict, results: dict) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO verifications (ts, plan_json, results_json) VALUES (?,?,?)",
                (time.time(), json.dumps(plan), json.dumps(results)))
            self._db.commit()
            return cur.lastrowid

    def verifications(self, limit: int = 100) -> list[dict]:
        rows = self._all(
            "SELECT id, ts, plan_json, results_json FROM verifications "
            "ORDER BY id DESC LIMIT ?", (limit,))
        return [{"id": r["id"], "ts": r["ts"],
                 "plan": json.loads(r["plan_json"]),
                 "results": json.loads(r["results_json"])} for r in rows]

    def verification(self, vid: int) -> dict | None:
        rows = self._all(
            "SELECT id, ts, plan_json, results_json FROM verifications WHERE id=?",
            (vid,))
        if not rows:
            return None
        r = rows[0]
        return {"id": r["id"], "ts": r["ts"],
                "plan": json.loads(r["plan_json"]),
                "results": json.loads(r["results_json"])}

    def delete_verification(self, vid: int) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM verifications WHERE id=?",
                                   (vid,))
            self._db.commit()
            return cur.rowcount > 0

    def save_loadout(self, name: str, spec: dict) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO loadouts (name, spec_json, updated) VALUES (?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET spec_json=excluded.spec_json, "
                "updated=excluded.updated",
                (name, json.dumps(spec), time.time()))
            self._db.commit()

    def loadouts(self) -> list[dict]:
        rows = self._all(
            "SELECT name, spec_json, updated FROM loadouts ORDER BY name")
        return [{"name": r["name"], "spec": json.loads(r["spec_json"]),
                 "updated": r["updated"]} for r in rows]

    def delete_loadout(self, name: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM loadouts WHERE name=?", (name,))
            self._db.commit()
            return cur.rowcount > 0
