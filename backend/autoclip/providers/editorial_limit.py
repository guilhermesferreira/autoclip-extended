"""Coordinate AutoClip editorial requests across jobs sharing a gateway."""

from __future__ import annotations

import asyncio
import hashlib
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from pathlib import Path
from uuid import uuid4


class EditorialLimit:
    def __init__(self, database: Path, endpoint: str):
        self.database = database
        self.scope = hashlib.sha256(endpoint.encode()).hexdigest()
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS schedule (
                scope TEXT PRIMARY KEY, start_at REAL NOT NULL, cool_until REAL NOT NULL,
                probe_until REAL NOT NULL)""")
            conn.execute("""CREATE TABLE IF NOT EXISTS leases (
                scope TEXT NOT NULL, owner TEXT NOT NULL, expires REAL NOT NULL,
                PRIMARY KEY(scope, owner))""")

    def _connect(self):
        return closing(sqlite3.connect(self.database, timeout=5, isolation_level=None))

    def _acquire(self, owner: str, duration: float) -> float:
        now = time.time()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM leases WHERE scope=? AND expires<=?", (self.scope, now))
            start, cool, probe = conn.execute(
                "SELECT start_at,cool_until,probe_until FROM schedule WHERE scope=?",
                (self.scope,),
            ).fetchone() or (0, 0, 0)
            delay = max(start, cool) - now
            active = conn.execute(
                "SELECT COUNT(*) FROM leases WHERE scope=?", (self.scope,)
            ).fetchone()[0]
            if delay > 0 or active >= (1 if probe > now else 3):
                conn.commit()
                return min(2, max(0.25, delay))
            conn.execute(
                "INSERT INTO leases VALUES(?,?,?)", (self.scope, owner, now + duration + 10)
            )
            conn.execute(
                """INSERT INTO schedule VALUES(?,?,0,0)
                ON CONFLICT(scope) DO UPDATE SET start_at=excluded.start_at""",
                (self.scope, now + 0.35),
            )
            conn.commit()
            return 0

    def _release(self, owner: str, cooldown: float) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM leases WHERE scope=? AND owner=?", (self.scope, owner))
            if cooldown:
                cool = time.time() + cooldown
                conn.execute(
                    """UPDATE schedule SET cool_until=max(cool_until,?),
                    probe_until=max(probe_until,?) WHERE scope=?""",
                    (cool, cool + 40, self.scope),
                )
            conn.commit()

    @asynccontextmanager
    async def slot(self, duration: float):
        owner = uuid4().hex
        started = time.monotonic()
        while delay := self._acquire(owner, duration):
            if time.monotonic() - started > 150:
                raise TimeoutError("Editorial admission")
            await asyncio.sleep(delay)
        charge = {"wait": round(time.monotonic() - started, 3), "cooldown": 0.0}
        try:
            yield charge
        finally:
            self._release(owner, charge["cooldown"])
