"""Text normalisation for ASR transcripts.

Voice transcripts are adversarial in ways chat logs are not: numbers arrive as
spoken words ("four five three two"), Indian speech patterns ("double five"),
filler words, spelled-out letters ("j a i l") and leetspeak from upstream text
channels. Detectors run on normalised views; evidence spans always point back
into the ORIGINAL text so every finding is traceable.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "shunya": "0", "ek": "1", "teen": "3", "paanch": "5", "saat": "7",
    "aath": "8", "nau": "9",
}
ZERO_ALIASES = {"oh", "o"}  # only count as 0 inside an existing digit run
MULTIPLIERS = {"double": 2, "triple": 3}
_RUN_SEPARATOR = re.compile(r"^[\s,.\-/]*$")
_TOKEN = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_FILLERS = re.compile(r"\b(uh+|um+|umm+|hmm+|erm|er|ah+)\b")
_SPELLED = re.compile(r"\b(?:[a-z][ .\-]){2,}[a-z]\b")
_REPEATS = re.compile(r"([a-z])\1{2,}")
_WORD_WITH_LEET = re.compile(r"[a-z0-9@$]*[a-z][a-z0-9@$]*|[a-z0-9@$]*[@$][a-z0-9@$]*")


def norm_text(text: str) -> str:
    """Canonical lowercase form used by pattern and ML detectors."""
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("’", "'").replace("‘", "'")
    # leetspeak only inside tokens that already contain letters ("j@il" -> "jail")
    s = _WORD_WITH_LEET.sub(lambda m: m.group(0).translate(_LEET) if re.search(r"[a-z]", m.group(0)) else m.group(0), s)
    s = _SPELLED.sub(lambda m: re.sub(r"[ .\-]", "", m.group(0)), s)
    s = _REPEATS.sub(r"\1", s)
    s = _FILLERS.sub(" ", s)
    s = re.sub(r"[^\w\s₹%']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass(frozen=True)
class DigitRun:
    digits: str
    start: int  # char offset in the original text
    end: int


def digit_runs(text: str) -> list[DigitRun]:
    """Extract maximal runs of digits, merging numerals and spoken digit words.

    "4532 0151 1283 0366", "four five three two ...", "double five six" are all
    recovered as contiguous digit strings with spans into the original text.
    """
    runs: list[DigitRun] = []
    cur: list[str] = []
    start = end = -1
    pending: int | None = None
    pending_start = -1
    prev_end: int | None = None

    def flush() -> None:
        nonlocal cur, start, end, pending, pending_start
        if cur:
            runs.append(DigitRun("".join(cur), start, end))
        cur, start, end, pending, pending_start = [], -1, -1, None, -1

    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        sep_ok = prev_end is not None and bool(_RUN_SEPARATOR.match(text[prev_end:m.start()]))
        val: str | None = None
        if tok.isdigit():
            val = tok
        elif low in DIGIT_WORDS:
            val = DIGIT_WORDS[low]
        elif low in ZERO_ALIASES and cur and sep_ok:
            val = "0"
        if low in MULTIPLIERS and val is None:
            if (cur or pending) and not sep_ok:
                flush()
            pending, pending_start = MULTIPLIERS[low], m.start()
        elif val is not None:
            if (cur or pending) and not sep_ok:
                flush()
            if not cur:
                start = pending_start if pending else m.start()
            cur.append(val * pending if (pending and len(val) == 1) else val)
            pending, pending_start = None, -1
            end = m.end()
        else:
            flush()
        prev_end = m.end()
    flush()
    return runs


def luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or len(digits) < 2:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# Verhoeff tables (used by UIDAI for the Aadhaar check digit)
_VD = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VP = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(payload: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


def luhn_check_digit(payload: str) -> str:
    for d in "0123456789":
        if luhn_valid(payload + d):
            return d
    raise AssertionError("unreachable")


_PAN = re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\s?\d{4}\s?[A-Z]\b")


def find_pan(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _PAN.finditer(text.upper())]


def mask_pii(text: str, min_digits: int = 8) -> str:
    """Redact long digit runs (spoken or numeric) and PAN-shaped tokens.

    Audit logs are themselves a data store; they must never re-leak the PII
    they report. Keeps the last 4 digits for analyst traceability.
    """
    spans: list[tuple[int, int, str]] = []
    for r in digit_runs(text):
        if len(r.digits) >= min_digits:
            spans.append((r.start, r.end, f"[REDACTED-{len(r.digits)}d-..{r.digits[-4:]}]"))
    for s, e in find_pan(text):
        spans.append((s, e, "[REDACTED-PAN]"))
    if not spans:
        return text
    spans.sort()
    out, pos = [], 0
    for s, e, rep in spans:
        if s < pos:  # overlapping span already redacted
            continue
        out.append(text[pos:s])
        out.append(rep)
        pos = e
    out.append(text[pos:])
    return "".join(out)
