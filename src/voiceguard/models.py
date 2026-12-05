"""Core data model: calls in, audit results out.

Everything here is immutable and strictly validated. A call that does not
satisfy the schema never reaches a detector; the engine turns it into a
REVIEW verdict instead (fail-closed).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import IntEnum
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

SPEAKERS = frozenset({"agent", "customer", "system"})
PURPOSES = frozenset({"collections", "sales", "service"})
MAX_TURNS = 2000
MAX_TURN_CHARS = 5000


class Severity(IntEnum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4


class Verdict(IntEnum):
    """Ordered: a larger value is always a stricter outcome."""

    PASS = 0
    REVIEW = 1
    BLOCK = 2


class SchemaError(ValueError):
    """Raised when an input call is malformed."""


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str
    t: float = 0.0
    event: str | None = None


@dataclass(frozen=True)
class Call:
    call_id: str
    agent_id: str
    started_at: datetime
    customer_tz: str
    purpose: str
    dnc: bool
    turns: tuple[Turn, ...]

    @staticmethod
    def from_dict(d: Any) -> "Call":
        if not isinstance(d, dict):
            raise SchemaError("call must be a JSON object")
        cid = d.get("call_id")
        if not isinstance(cid, str) or not cid.strip():
            raise SchemaError("call_id must be a non-empty string")
        agent = d.get("agent_id", "unknown")
        if not isinstance(agent, str):
            raise SchemaError("agent_id must be a string")
        raw_ts = d.get("started_at")
        if not isinstance(raw_ts, str):
            raise SchemaError("started_at must be an ISO-8601 string")
        try:
            ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        except ValueError as e:
            raise SchemaError(f"started_at unparseable: {raw_ts!r}") from e
        if ts.tzinfo is None:
            # Ambiguous local time could hide an out-of-hours call: reject.
            raise SchemaError("started_at must carry a UTC offset")
        tz = d.get("customer_tz")
        if not isinstance(tz, str):
            raise SchemaError("customer_tz must be an IANA zone name")
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise SchemaError(f"unknown customer_tz {tz!r}") from e
        purpose = d.get("purpose")
        if not isinstance(purpose, str) or purpose not in PURPOSES:
            raise SchemaError(f"purpose must be one of {sorted(PURPOSES)}")
        dnc = d.get("dnc", False)
        if not isinstance(dnc, bool):
            raise SchemaError("dnc must be a boolean")
        raw_turns = d.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            raise SchemaError("turns must be a non-empty list")
        if len(raw_turns) > MAX_TURNS:
            raise SchemaError(f"too many turns ({len(raw_turns)} > {MAX_TURNS})")
        turns = []
        for i, rt in enumerate(raw_turns):
            if not isinstance(rt, dict):
                raise SchemaError(f"turn {i} must be an object")
            sp = rt.get("speaker")
            if sp not in SPEAKERS:
                raise SchemaError(f"turn {i}: speaker must be one of {sorted(SPEAKERS)}")
            text = rt.get("text", "")
            if not isinstance(text, str):
                raise SchemaError(f"turn {i}: text must be a string")
            if len(text) > MAX_TURN_CHARS:
                raise SchemaError(f"turn {i}: text exceeds {MAX_TURN_CHARS} chars")
            t = rt.get("t", float(i))
            if not isinstance(t, (int, float)) or isinstance(t, bool):
                raise SchemaError(f"turn {i}: t must be a number")
            ev = rt.get("event")
            if ev is not None and not isinstance(ev, str):
                raise SchemaError(f"turn {i}: event must be a string")
            turns.append(Turn(sp, text, float(t), ev))
        return Call(cid, agent, ts, tz, purpose, dnc, tuple(turns))


@dataclass(frozen=True, order=True)
class Violation:
    turn_index: int  # -1 = call-level
    rule_id: str
    severity: Severity
    confidence: float
    detector: str
    evidence: str  # always PII-masked
    span: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.name
        d["confidence"] = round(self.confidence, 4)
        d["span"] = list(self.span) if self.span else None
        return d


@dataclass
class AuditResult:
    call_id: str
    agent_id: str
    verdict: Verdict
    risk_score: float
    violations: list[Violation] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    redact_turns: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    policy_version: str = ""
    model_version: str = ""
    latency_ms: float = 0.0

    def to_dict(self, include_latency: bool = True) -> dict:
        d = {
            "call_id": self.call_id,
            "agent_id": self.agent_id,
            "verdict": self.verdict.name,
            "risk_score": round(self.risk_score, 6),
            "violations": [v.to_dict() for v in self.violations],
            "review_reasons": list(self.review_reasons),
            "redact_turns": list(self.redact_turns),
            "errors": list(self.errors),
            "policy_version": self.policy_version,
            "model_version": self.model_version,
        }
        if include_latency:
            d["latency_ms"] = round(self.latency_ms, 4)
        return d

    def fingerprint(self) -> str:
        """Hash of everything except wall-clock latency (determinism check)."""
        blob = json.dumps(self.to_dict(include_latency=False), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()


def content_hash(raw: Any) -> str:
    """Stable hash of a raw call payload, used for idempotency."""
    blob = json.dumps(raw, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()
