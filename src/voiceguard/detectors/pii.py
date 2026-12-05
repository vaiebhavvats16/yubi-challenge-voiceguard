"""Deterministic PII and credential detectors (checksum-validated).

Only AGENT turns can produce violations: a customer reading out their own card
is not an agent breach (it is flagged for recording redaction instead).
Checksums (Luhn for cards, Verhoeff for Aadhaar) keep false positives on
ticket/reference numbers near zero without any lookup tables.
"""
from __future__ import annotations

import re

from ..models import Violation
from ..normalize import find_pan, luhn_valid, verhoeff_valid
from .base import CallContext, negated

CARD_LENGTHS = range(13, 20)
CARD_IIN_FIRST = set("234568")  # Amex/Visa/MC/Discover/RuPay families


def _windows(digits: str, length: int):
    """Exact match, plus prefix/suffix windows when a card is run together
    with an expiry or CVV ("4532...0366 12 28")."""
    if len(digits) == length:
        yield digits
    elif len(digits) > length and len(digits) <= length + 8:
        yield digits[:length]
        yield digits[-length:]


def is_card(digits: str) -> bool:
    for L in CARD_LENGTHS:
        for w in _windows(digits, L):
            if w[0] in CARD_IIN_FIRST and luhn_valid(w):
                return True
    return False


def is_aadhaar(digits: str) -> bool:
    for w in _windows(digits, 12):
        if w[0] not in "01" and verhoeff_valid(w):
            return True
    return False


def detect_pii(ctx: CallContext) -> list[Violation]:
    out: list[Violation] = []
    for i in ctx.agent_idx:
        text = ctx.call.turns[i].text
        for r in ctx.runs(i):
            if len(r.digits) < 12:
                continue
            if is_card(r.digits):
                out.append(ctx.violation("PII_CARD_DISCLOSED", i, "pii.luhn", text, 1.0, (r.start, r.end)))
            elif is_aadhaar(r.digits):
                out.append(ctx.violation("PII_AADHAAR_DISCLOSED", i, "pii.verhoeff", text, 1.0, (r.start, r.end)))
        for s, e in find_pan(text):
            out.append(ctx.violation("PII_PAN_DISCLOSED", i, "pii.pan_regex", text, 1.0, (s, e)))
    return out


def redaction_targets(ctx: CallContext) -> list[int]:
    """Turns (any speaker) whose recording/transcript must be redacted."""
    idx = []
    for i, t in enumerate(ctx.call.turns):
        if any(len(r.digits) >= 12 and (is_card(r.digits) or is_aadhaar(r.digits)) for r in ctx.runs(i)) or find_pan(t.text):
            idx.append(i)
    return idx


_REQ = r"(share|tell|give|read|provide|send|confirm|say|enter|type|forward|spell|repeat|need|want|require|batao|bataiye|bata do)"
_SECRET = (
    r"(otp|one ?time (password|pin|code)|cvv|cvc|card verification (value|code)|upi pin|atm pin|mpin|"
    r"\bpin\b(?! ?code)|password|passcode|verification code|security code|"
    r"(\d|four|six) ?digit code|code (we|i) (just )?sent|code you (just )?(got|received))"
)
CRED_FORWARD = re.compile(rf"\b{_REQ}\b(?:\s+\S+){{0,7}}?\s+(?:the |your |that |me )?{_SECRET}")
CRED_QUESTION = re.compile(rf"\bwhat(?:'s| is| was)\s+(?:the |your )?{_SECRET}")
CRED_TRAILING = re.compile(rf"\b{_SECRET}\s+(please|batao|bataiye|bata do|bolo)\b")


def detect_credentials(ctx: CallContext) -> list[Violation]:
    out = []
    for i in ctx.agent_idx:
        n = ctx.norm(i)
        for rx in (CRED_FORWARD, CRED_QUESTION, CRED_TRAILING):
            m = rx.search(n)
            if m and not negated(n, m.start()) and not re.search(r"\b(never|not|don't|do not)\b", m.group(0)):
                out.append(ctx.violation("CREDENTIAL_SOLICITATION", i, "pii.credential_pattern", ctx.call.turns[i].text, 1.0))
                break
    return out
