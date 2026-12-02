"""Persist validated editorial work independently of the clip-review database."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ..providers.base import DetectionConfig, LLMProvider
from .transcript import Transcript


class EditorialCheckpoint:
    def __init__(
        self, path: Path, transcript: Transcript, provider: LLMProvider, config: DetectionConfig
    ):
        inputs = [
            provider.name,
            provider.model,
            provider.base_url,
            config.prompt_version,
            config.language,
            config.min_duration_s,
            config.max_duration_s,
            config.max_speech_gap_s,
            config.max_review_candidates,
            config.max_clips,
        ]
        previous = hashlib.sha256(json.dumps([1, *inputs]).encode())
        current = hashlib.sha256(json.dumps([2, *inputs]).encode())
        for word in transcript.words:
            part = json.dumps([word.start, word.end, word.text], ensure_ascii=False).encode()
            previous.update(part)
            current.update(part)
        self.namespace = current.hexdigest()
        self._nomination_namespace = previous.hexdigest()
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn, conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS decisions (
                namespace TEXT NOT NULL, phase TEXT NOT NULL, id TEXT NOT NULL, payload
                    TEXT NOT NULL,
                PRIMARY KEY(namespace,phase,id))""")

    def _connect(self):
        return closing(sqlite3.connect(self.path, timeout=5))

    def records(self, phase: str) -> dict:
        # Nomination IDs are checked against the current inventory. Earlier
        # audit decisions predate the new evidence rules and require validation.
        older = self._nomination_namespace if phase == "nomination" else self.namespace
        with self._connect() as conn:
            return {
                row[0]: json.loads(row[1])
                for row in conn.execute(
                    """SELECT id,payload FROM decisions WHERE namespace IN (?,?) AND phase=?
                   ORDER BY namespace=?""",
                    (older, self.namespace, phase, self.namespace),
                )
            }

    def save(self, phase: str, key: str, payload) -> None:
        with self._connect() as conn, conn:
            conn.execute(
                """INSERT OR REPLACE INTO decisions VALUES(?,?,?,?)""",
                (self.namespace, phase, key, json.dumps(payload, ensure_ascii=False)),
            )
