"""Scale pipeline: idempotent, parallel, back-pressured batch/stream auditing.

Delivery from telephony/ASR is at-least-once (retries, replays), so the
pipeline makes auditing EFFECTIVELY-ONCE per call_id via a durable ledger:

  claim(call_id, content_hash) ->
      new        first sighting: audit it
      duplicate  same id + same content already claimed/done: drop
      conflict   same id, DIFFERENT content: never silently overwrite; dead-letter
      retry      claimed by an EARLIER run but never committed (crash): audit again
             (a claim held by the CURRENT run is in flight -> duplicate)

Commit is conditional on the claim, so a crash between dispatch and commit can
never produce two committed verdicts for one call.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from multiprocessing import get_context
from typing import Any, Iterable

from .engine import Auditor, worker_audit, worker_init
from .models import content_hash


class Ledger:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path)
        if path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS audits (call_id TEXT PRIMARY KEY, content_hash TEXT NOT NULL, "
            "status TEXT NOT NULL, run_id TEXT NOT NULL, result TEXT)")
        self.db.commit()
        self.run_id = uuid.uuid4().hex

    def new_run(self) -> None:
        """Start a new run (e.g. after a restart): stale claims become retryable."""
        self.run_id = uuid.uuid4().hex

    def claim(self, call_id: str, h: str) -> str:
        cur = self.db.execute(
            "INSERT OR IGNORE INTO audits(call_id, content_hash, status, run_id) VALUES (?,?, 'claimed', ?)",
            (call_id, h, self.run_id))
        if cur.rowcount == 1:
            return "new"
        row_hash, status, run = self.db.execute(
            "SELECT content_hash, status, run_id FROM audits WHERE call_id=?", (call_id,)).fetchone()
        if row_hash != h:
            return "conflict"
        if status == "claimed" and run != self.run_id:
            self.db.execute("UPDATE audits SET run_id=? WHERE call_id=?", (self.run_id, call_id))
            return "retry"
        return "duplicate"  # done, or in flight in this run

    def commit(self, call_id: str, result: dict) -> bool:
        cur = self.db.execute("UPDATE audits SET status='done', result=? WHERE call_id=? AND status='claimed'",
                              (json.dumps(result, sort_keys=True), call_id))
        return cur.rowcount == 1

    def flush(self) -> None:
        self.db.commit()

    def count(self, status: str = "done") -> int:
        return self.db.execute("SELECT COUNT(*) FROM audits WHERE status=?", (status,)).fetchone()[0]


@dataclass
class PipelineReport:
    results: list[dict] = field(default_factory=list)
    duplicates: int = 0
    conflicts: list[str] = field(default_factory=list)
    retried: int = 0
    received: int = 0
    wall_s: float = 0.0
    workers: int = 1

    @property
    def throughput(self) -> float:
        return len(self.results) / self.wall_s if self.wall_s else 0.0


def _call_id(raw: Any) -> str:
    if isinstance(raw, dict) and isinstance(raw.get("call_id"), str) and raw["call_id"].strip():
        return raw["call_id"]
    return "<invalid>:" + content_hash(raw)[:16]


def run_pipeline(records: Iterable[Any], workers: int | None = None, batch_size: int = 64,
                 ledger: Ledger | None = None, policy_path: str | None = None,
                 model_path: str | None = None, auditor: Auditor | None = None) -> PipelineReport:
    workers = workers or max(1, os.cpu_count() or 1)
    ledger = ledger or Ledger()
    rep = PipelineReport(workers=workers)
    t0 = time.perf_counter()

    def admit(raw: Any) -> bool:
        rep.received += 1
        cid = _call_id(raw)
        state = ledger.claim(cid, content_hash(raw))
        if state == "duplicate":
            rep.duplicates += 1
            return False
        if state == "conflict":
            rep.conflicts.append(cid)
            return False
        if state == "retry":
            rep.retried += 1
        return True

    def commit(batch_results: list[dict], batch_raw: list[Any]) -> None:
        for raw, res in zip(batch_raw, batch_results):
            cid = _call_id(raw)
            res["call_id"] = cid
            if ledger.commit(cid, res):
                rep.results.append(res)

    if workers == 1:
        aud = auditor or Auditor()
        batch: list[Any] = []
        for raw in records:
            if admit(raw):
                batch.append(raw)
            if len(batch) >= batch_size:
                commit([aud.audit(r).to_dict() for r in batch], batch)
                batch = []
        if batch:
            commit([aud.audit(r).to_dict() for r in batch], batch)
    else:
        max_inflight = workers * 4  # back-pressure: bounded memory under bursts
        inflight: deque[tuple[Future, list[Any]]] = deque()
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                 initializer=worker_init, initargs=(policy_path, model_path)) as ex:
            batch = []

            def drain(block_until: int) -> None:
                while len(inflight) > block_until:
                    fut, raw_batch = inflight.popleft()
                    commit(fut.result(), raw_batch)

            for raw in records:
                if admit(raw):
                    batch.append(raw)
                if len(batch) >= batch_size:
                    inflight.append((ex.submit(worker_audit, batch), batch))
                    batch = []
                    drain(max_inflight)
            if batch:
                inflight.append((ex.submit(worker_audit, batch), batch))
            drain(0)
    ledger.flush()
    rep.wall_s = time.perf_counter() - t0
    rep.results.sort(key=lambda r: r["call_id"])
    return rep
