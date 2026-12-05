"""Audit engine: run every detector, aggregate, decide a verdict.

Guarantees (each one has a test in tests/test_invariants.py):
  I1 Determinism      same input + policy + model -> identical result fingerprint
  I2 Monotonicity     adding a finding can never lower risk score or verdict
  I3 Critical floor   any deterministic CRITICAL finding -> BLOCK; any finding >= MEDIUM -> never PASS
  I4 Fail-closed      malformed input or a crashing detector -> REVIEW, never PASS
  I5 Attribution      customer speech never produces an agent violation
  I6 Traceability     every finding points at a real turn (and span inside it)
  I7 No PII re-leak   serialized results never contain checksum-valid card/Aadhaar numbers
"""
from __future__ import annotations

import time
from typing import Any, Callable

from .detectors.base import CallContext
from .detectors.pii import detect_credentials, detect_pii, redaction_targets
from .detectors.rules import RULE_DETECTORS
from .detectors.semantic import LABEL_TO_RULE, SemanticModel, detect_semantic
from .judge import Judge, NullJudge
from .models import AuditResult, Call, SchemaError, Severity, Verdict, Violation
from .policy import Policy

DETECTORS: tuple[Callable[[CallContext], list[Violation]], ...] = (detect_pii, detect_credentials, *RULE_DETECTORS)


def risk_score(violations: list[Violation], policy: Policy) -> float:
    """Noisy-OR aggregation: 1 - prod(1 - w_sev * conf). Monotone by construction."""
    keep = 1.0
    for v in violations:
        keep *= 1.0 - policy.weights[v.severity] * v.confidence
    return 1.0 - keep


def decide(violations: list[Violation], review_reasons: list[str], errors: list[str], policy: Policy) -> tuple[Verdict, float]:
    score = risk_score(violations, policy)
    verdict = Verdict.PASS
    if any(v.severity >= policy.block_on and v.confidence >= policy.block_conf for v in violations):
        verdict = Verdict.BLOCK
    elif (any(v.severity >= policy.review_on for v in violations) or score >= policy.review_risk
          or review_reasons or errors):
        verdict = Verdict.REVIEW
    if errors and verdict < Verdict.REVIEW:  # fail-closed
        verdict = Verdict.REVIEW
    return verdict, score


class Auditor:
    def __init__(self, policy: Policy | None = None, model: SemanticModel | None = None,
                 judge: Judge | None = None):
        self.policy = policy or Policy.load()
        self.model = model or SemanticModel.load_or_train()
        self.judge = judge or NullJudge()

    def audit(self, raw: Any) -> AuditResult:
        t0 = time.perf_counter()
        cid = raw.get("call_id", "<missing>") if isinstance(raw, dict) else "<invalid>"
        agent = raw.get("agent_id", "unknown") if isinstance(raw, dict) else "unknown"
        res = AuditResult(call_id=str(cid), agent_id=str(agent), verdict=Verdict.REVIEW, risk_score=0.0,
                          policy_version=f"{self.policy.version}@{self.policy.digest}",
                          model_version=self.model.version)
        try:
            call = Call.from_dict(raw)
        except Exception as e:  # noqa: BLE001 - ANY parse failure is fail-closed
            res.errors.append(f"SCHEMA_INVALID: {e}" if isinstance(e, SchemaError)
                              else f"SCHEMA_INVALID: unexpected {type(e).__name__}")
            res.latency_ms = (time.perf_counter() - t0) * 1000
            return res
        ctx = CallContext(call, self.policy)
        violations: list[Violation] = []
        reasons: list[str] = []
        for det in DETECTORS:
            try:
                violations.extend(det(ctx))
            except Exception as e:  # noqa: BLE001 - fail closed on any detector bug
                res.errors.append(f"DETECTOR_FAILED:{det.__name__}:{type(e).__name__}")
        try:
            sv, sr, borderline = detect_semantic(ctx, self.model)
            violations.extend(sv)
            reasons.extend(self._resolve_borderline(ctx, borderline, sr, violations))
        except Exception as e:  # noqa: BLE001
            res.errors.append(f"DETECTOR_FAILED:semantic:{type(e).__name__}")
        try:
            res.redact_turns = redaction_targets(ctx)
        except Exception as e:  # noqa: BLE001
            res.errors.append(f"DETECTOR_FAILED:redaction:{type(e).__name__}")

        violations = sorted(set(violations), key=lambda v: (v.turn_index, v.rule_id, v.span or (-1, -1), v.detector))
        res.violations = violations
        res.review_reasons = sorted(set(reasons))
        res.verdict, res.risk_score = decide(violations, res.review_reasons, res.errors, self.policy)
        res.latency_ms = (time.perf_counter() - t0) * 1000
        return res

    def _resolve_borderline(self, ctx: CallContext, borderline, reasons, violations) -> list[str]:
        if isinstance(self.judge, NullJudge) or not borderline:
            return reasons
        remaining = []
        for (i, lbl, p), reason in zip(borderline, reasons):
            rule = LABEL_TO_RULE[lbl]
            out = self.judge.judge(rule, ctx.call.turns[i].text)
            if out is None:
                remaining.append(reason)  # judge unavailable -> human review
            elif out[0]:
                violations.append(ctx.violation(rule, i, "semantic.llm_judge", ctx.call.turns[i].text, max(p, out[1])))
            # judge dismissed -> borderline flag cleared (deterministic findings untouched)
        return remaining


_WORKER: Auditor | None = None


def worker_init(policy_path: str | None, model_path: str | None) -> None:
    """Process-pool initializer: load policy/model once per worker."""
    global _WORKER
    from pathlib import Path
    from .detectors.semantic import DEFAULT_MODEL_PATH
    _WORKER = Auditor(Policy.load(policy_path), SemanticModel.load_or_train(Path(model_path) if model_path else DEFAULT_MODEL_PATH))


def worker_audit(batch: list[Any]) -> list[dict]:
    assert _WORKER is not None
    return [_WORKER.audit(raw).to_dict() for raw in batch]


__all__ = ["Auditor", "decide", "risk_score", "Severity", "Verdict"]
