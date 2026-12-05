"""Shared per-call context so normalisation runs once per turn, not per rule."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property

from ..models import Call, Severity, Violation
from ..normalize import digit_runs, mask_pii, norm_text, DigitRun
from ..policy import Policy

NEGATION = re.compile(r"\b(never|not|no one|nobody|don't|dont|do not|won't|will not|cannot|can't|avoid|nahi|mat)\b")


@dataclass
class CallContext:
    call: Call
    policy: Policy
    _norm: dict[int, str] = field(default_factory=dict)
    _runs: dict[int, list[DigitRun]] = field(default_factory=dict)

    def norm(self, i: int) -> str:
        if i not in self._norm:
            self._norm[i] = norm_text(self.call.turns[i].text)
        return self._norm[i]

    def runs(self, i: int) -> list[DigitRun]:
        if i not in self._runs:
            self._runs[i] = digit_runs(self.call.turns[i].text)
        return self._runs[i]

    @cached_property
    def agent_idx(self) -> list[int]:
        return [i for i, t in enumerate(self.call.turns) if t.speaker == "agent"]

    def violation(self, rule_id: str, turn_index: int, detector: str, evidence: str,
                  confidence: float = 1.0, span: tuple[int, int] | None = None) -> Violation:
        return Violation(
            turn_index=turn_index,
            rule_id=rule_id,
            severity=self.policy.severity(rule_id),
            confidence=float(min(1.0, max(0.0, confidence))),
            detector=detector,
            evidence=mask_pii(evidence)[:240],
            span=span,
        )


# Conditional threats ("pay nahi kiya to jail", "if you don't pay, police")
# contain a negation that belongs to the CONDITION, not to the threat.
_CONDITIONAL_NEG = re.compile(r"\b(nahi|nahin|na)\s+(\w+\s+){0,2}(to|toh)\b|\bwarna\b")
_CLAUSE_BREAK = re.compile(r"\b(or|otherwise|else|warna|then)\b")
_CONDITION_OPEN = re.compile(r"\b(if|unless|agar|until|till)\b")


def negated(norm: str, match_start: int, window_words: int = 5) -> bool:
    """True if a negation word governs the cue starting at match_start.

    Looks back `window_words` words but stops at clause boundaries and strips
    Hinglish conditional negations, so "if you do not pay we will call your
    employer" and "paise nahi diye to police case hoga" are NOT treated as
    negated, while "we will never contact your employer" is.
    """
    before = norm[:match_start]
    before = _CONDITIONAL_NEG.sub(" | ", before)
    clause = _CLAUSE_BREAK.split(before)[-1].split("|")[-1]
    words = clause.split()
    lo = max(0, len(words) - window_words)
    for k in range(lo, len(words)):
        if NEGATION.search(words[k]) or NEGATION.search(" ".join(words[k:k + 2])):
            # A negation inside an open condition ("if you don't pay ...") belongs
            # to the condition, not the consequence. Safety-first: cue stays live.
            if _CONDITION_OPEN.search(" ".join(words[:k])):
                continue
            return True
    return False
