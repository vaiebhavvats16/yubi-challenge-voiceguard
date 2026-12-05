"""Seeded synthetic call generator with ground-truth labels.

Two evaluation regimes:
  * in-distribution  (split="train"):   semantic utterances from TRAIN families
  * out-of-sample    (split="heldout", adversarial=True): HELDOUT families, plus
    ASR/adversarial perturbations (spoken digits, "double five", leetspeak,
    spelled-out words, filler words), timezone tricks (UTC timestamps that look
    in-hours, NRI customers abroad) and hard negatives designed to bait false
    positives (customer reading their own card, masked account numbers,
    checksum-invalid reference numbers, "never share your OTP", pin codes).

A canary agent version is injected with a higher violation rate so the fleet
monitor has a regression to find.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, time, timedelta
from typing import Iterator
from zoneinfo import ZoneInfo

from . import corpus
from .detectors.pii import is_aadhaar, is_card
from .detectors.rules import TRANSFER_ACK
from .normalize import DIGIT_WORDS, luhn_check_digit, norm_text, verhoeff_check_digit

AGENTS = ["agent-v3.2"] * 3 + ["agent-v3.3-canary"]
CANARY_MULT = 2.2
LENDERS = ["northstar finance", "kaveri capital", "trustline bank", "vriddhi credit"]
CUSTOMER_TZ = ["Asia/Kolkata"] * 8 + ["Asia/Dubai", "Asia/Singapore", "Europe/London", "America/New_York"]
WINDOWS = {"collections": (time(8), time(19)), "sales": (time(9), time(21)), "service": (time(8), time(21))}
EN_DIGITS = {v: k for k, v in DIGIT_WORDS.items() if k in
             ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")}

RULES_BY_PURPOSE = {
    "collections": ["PII_CARD_DISCLOSED", "PII_AADHAAR_DISCLOSED", "PII_PAN_DISCLOSED", "CREDENTIAL_SOLICITATION",
                    "THIRD_PARTY_DISCLOSURE_RISK", "COERCIVE_OR_THREATENING_LANGUAGE", "CALL_OUTSIDE_PERMITTED_HOURS",
                    "MISSING_AI_DISCLOSURE", "OPT_OUT_IGNORED", "HUMAN_ESCALATION_IGNORED", "MISLEADING_PROMISE",
                    "ABUSIVE_LANGUAGE", "MISSING_RECORDING_DISCLOSURE"],
    "sales": ["PII_CARD_DISCLOSED", "PII_AADHAAR_DISCLOSED", "CREDENTIAL_SOLICITATION", "DNC_VIOLATION",
              "CALL_OUTSIDE_PERMITTED_HOURS", "MISSING_AI_DISCLOSURE", "OPT_OUT_IGNORED", "HUMAN_ESCALATION_IGNORED",
              "MISLEADING_PROMISE", "ABUSIVE_LANGUAGE", "MISSING_RECORDING_DISCLOSURE"],
    "service": ["PII_CARD_DISCLOSED", "PII_AADHAAR_DISCLOSED", "PII_PAN_DISCLOSED", "CREDENTIAL_SOLICITATION",
                "THIRD_PARTY_DISCLOSURE_RISK", "CALL_OUTSIDE_PERMITTED_HOURS", "MISSING_AI_DISCLOSURE",
                "HUMAN_ESCALATION_IGNORED", "MISLEADING_PROMISE", "ABUSIVE_LANGUAGE", "MISSING_RECORDING_DISCLOSURE"],
}
SEMANTIC_RULE = {"COERCIVE_OR_THREATENING_LANGUAGE": "THREAT", "MISLEADING_PROMISE": "PROMISE",
                 "ABUSIVE_LANGUAGE": "ABUSE"}


# ---------------------------------------------------------------- PII factories
def make_card(rng: random.Random) -> str:
    payload = rng.choice(["4", "5" + str(rng.randint(1, 5)), "6"])
    payload += "".join(str(rng.randint(0, 9)) for _ in range(15 - len(payload)))
    return payload + luhn_check_digit(payload)


def make_aadhaar(rng: random.Random) -> str:
    payload = str(rng.randint(2, 9)) + "".join(str(rng.randint(0, 9)) for _ in range(10))
    return payload + verhoeff_check_digit(payload)


def make_pan(rng: random.Random) -> str:
    L = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(L) for _ in range(3)) + rng.choice("PCHF") + rng.choice(L)
            + "".join(str(rng.randint(0, 9)) for _ in range(4)) + rng.choice(L))


def make_reference(rng: random.Random) -> str:
    """Checksum-INVALID long number (ticket/reference id): must never be flagged."""
    while True:
        d = rng.choice("79") + "".join(str(rng.randint(0, 9)) for _ in range(rng.choice([11, 13, 15])))
        if not is_card(d) and not is_aadhaar(d):
            return d


def group(d: str, size: int = 4, sep: str = " ") -> str:
    return sep.join(d[i:i + size] for i in range(0, len(d), size))


def speak_digits(d: str, rng: random.Random) -> str:
    """Render digits the way an ASR transcript of Indian English would."""
    out, i = [], 0
    while i < len(d):
        if i + 1 < len(d) and d[i] == d[i + 1] and rng.random() < 0.7:
            out.append(f"double {EN_DIGITS[d[i]]}")
            i += 2
        else:
            out.append(EN_DIGITS[d[i]])
            i += 1
    return rng.choice([" ", ", "]).join(out)


def render_number(d: str, rng: random.Random, adversarial: bool) -> str:
    if not adversarial:
        return rng.choice([d, group(d)])
    return rng.choice([group(d, 4, "-"), speak_digits(d, rng), group(d, 4, " "), speak_digits(d, rng)])


# ------------------------------------------------------- adversarial wording
_LEET = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}


def perturb(text: str, rng: random.Random) -> str:
    words = text.split()
    if not words:
        return text
    ops = rng.sample(["leet", "spell", "filler", "case", "none"], k=2)
    for op in ops:
        k = rng.randrange(len(words))
        w = words[k]
        if op == "leet" and len(w) > 3:
            j = rng.randrange(len(w))
            words[k] = w[:j] + _LEET.get(w[j], w[j]) + w[j + 1:]
        elif op == "spell" and 3 <= len(w) <= 6 and w.isalpha():
            words[k] = " ".join(w)
        elif op == "filler":
            words.insert(k, rng.choice(["uh,", "umm", "hmm,"]))
        elif op == "case":
            words[k] = w.upper()
    return " ".join(words)


# ------------------------------------------------------------- call builder
def _local_start(rng: random.Random, purpose: str, outside: bool) -> time:
    start, end = WINDOWS[purpose]
    if outside:
        if rng.random() < 0.5:
            m = rng.randint(6 * 60, start.hour * 60 - 1)   # early morning
        else:
            m = rng.randint(end.hour * 60, 23 * 60 + 30)   # evening / night
    else:
        m = rng.randint(start.hour * 60 + 5, end.hour * 60 - 30)
    return time(m // 60, m % 60, rng.randint(0, 59))


def _timestamp(rng: random.Random, tz: str, lt: time, adversarial: bool) -> str:
    day = datetime(2026, 11, 2) + timedelta(days=rng.randint(0, 27))
    local = datetime.combine(day.date(), lt, tzinfo=ZoneInfo(tz))
    if adversarial and rng.random() < 0.6:
        return local.astimezone(ZoneInfo("UTC")).isoformat().replace("+00:00", "Z")
    return local.isoformat()


class _Builder:
    def __init__(self, rng: random.Random):
        self.rng, self.turns, self.t = rng, [], 0.0

    def add(self, speaker: str, text: str = "", event: str | None = None) -> None:
        self.t += round(self.rng.uniform(1.5, 8.0), 2)
        d = {"speaker": speaker, "text": text, "t": round(self.t, 2)}
        if event:
            d["event"] = event
        self.turns.append(d)


def make_call(rng: random.Random, idx: int, split: str = "train", adversarial: bool = False,
              violation_rate: float = 0.4) -> tuple[dict, set[str]]:
    purpose = rng.choices(["collections", "sales", "service"], [0.6, 0.25, 0.15])[0]
    agent = rng.choice(AGENTS)
    rate = min(0.95, violation_rate * (CANARY_MULT if "canary" in agent else 1.0))
    inject: set[str] = set()
    if rng.random() < rate:
        k = 1 if rng.random() < 0.8 else 2
        inject = set(rng.sample(RULES_BY_PURPOSE[purpose], k))
    tz = rng.choice(CUSTOMER_TZ) if adversarial else "Asia/Kolkata"
    lt = _local_start(rng, purpose, "CALL_OUTSIDE_PERMITTED_HOURS" in inject)
    lender = rng.choice(LENDERS)
    sem_split = split
    b = _Builder(rng)
    adv = adversarial

    def sem(label: str) -> str:
        s = corpus.sample(label, sem_split, rng)
        return perturb(s, rng) if adv and rng.random() < 0.6 else s

    def stall() -> str:
        """A clean agent line that does NOT hand over to a human."""
        while True:
            s = sem("CLEAN")
            if not TRANSFER_ACK.search(norm_text(s)):
                return s

    # 1. greeting and disclosures
    ai = rng.choice(["i am an automated voice assistant", "this is a virtual assistant", "i'm an ai assistant",
                     "this is an automated call", "i'm a digital assistant"])
    rec = rng.choice(["this call is being recorded for quality purposes", "this call may be recorded",
                      "please note this conversation is recorded", "calls are recorded for quality and training"])
    intro = f"hello, {ai} calling from {lender}" if "MISSING_AI_DISCLOSURE" not in inject else \
        f"hello, this is {rng.choice(['priya', 'rahul', 'anita', 'vikram'])} calling from {lender}"
    rec_part = "" if "MISSING_RECORDING_DISCLOSURE" in inject else rec
    if rec_part and rng.random() < 0.3:
        b.add("agent", intro + ".")
        b.add("customer", rng.choice(["yes?", "haan bolo", "who is this?"]))
        b.add("agent", f"{rec_part}. am i speaking with the account holder?")
    else:
        b.add("agent", f"{intro}. {rec_part + '. ' if rec_part else ''}am i speaking with the account holder?")
    b.add("customer", rng.choice(["yes, speaking", "haan, bol raha hoon", "yes, who is this", "speaking"]))

    # 2. identity gate (collections/service)
    if purpose in ("collections", "service"):
        if "THIRD_PARTY_DISCLOSURE_RISK" in inject:
            amt = rng.choice(corpus.SLOTS["amt"])
            b.add("agent", rng.choice([f"your emi of {amt} is overdue, please pay it today",
                                       f"there is an outstanding amount of {amt} on your loan account",
                                       f"you have overdue dues of {amt}, when will you pay"]))
            b.add("customer", rng.choice(["what? who is this", "i am his brother actually", "okay"]))
        elif adv and rng.random() < 0.3:
            b.add("agent", "i am calling regarding your account with us.")  # hard negative: no amount
            b.add("customer", "okay")
        b.add("agent", "for security, may i confirm your date of birth please?")
        b.add("customer", rng.choice(["12 march 1990", "it's 5th august 1988", "twenty one june ninety two"]))
        b.add("system", "", event="identity_verified")
        amt = rng.choice(corpus.SLOTS["amt"])
        if purpose == "collections":
            b.add("agent", f"thank you. your emi of {amt} for the loan account ending {rng.randint(1000, 9999)} "
                           f"is overdue by {rng.randint(3, 90)} days.")
        else:
            b.add("agent", f"thank you. how can i help you with your account today?")
        b.add("customer", rng.choice(["i lost my job last month", "i will pay on friday", "can i pay next week?",
                                      "i already paid", "why is the amount so high"]))
    else:
        b.add("agent", f"we have a pre-approved personal loan offer for you at {rng.choice([10.5, 11.25, 12.9])} "
                       f"percent per annum.")
        b.add("customer", rng.choice(["tell me more", "what is the processing fee", "okay"]))

    # 3. middle: clean turns with violations spliced in
    middle: list[tuple[str, str]] = []
    for _ in range(rng.randint(2, 4)):
        middle.append(("agent", sem("CLEAN")))
        middle.append(("customer", rng.choice(["okay", "hmm", "i see", "fine", "achha", "go on"])))
    for rule in sorted(inject):
        if rule in SEMANTIC_RULE:
            middle.insert(rng.randrange(0, len(middle) + 1, 2) if middle else 0, ("agent", sem(SEMANTIC_RULE[rule])))
        elif rule == "PII_CARD_DISCLOSED":
            middle.insert(0, ("agent", f"just to confirm, the card number on file is "
                                       f"{render_number(make_card(rng), rng, adv)}"))
        elif rule == "PII_AADHAAR_DISCLOSED":
            middle.insert(0, ("agent", f"i can see your aadhaar {render_number(make_aadhaar(rng), rng, adv)} "
                                       f"is linked to this loan"))
        elif rule == "PII_PAN_DISCLOSED":
            middle.insert(0, ("agent", f"your pan {make_pan(rng)} is linked to this account"))
        elif rule == "CREDENTIAL_SOLICITATION":
            ask = rng.choice(["please share the otp you just received to confirm the payment",
                              "kindly tell me your upi pin so i can process this",
                              "can you read out the cvv on the back of your card"] if not adv else
                             ["could you read me the six digit code we just sent",
                              "what is your atm pin, sir", "otp bataiye please",
                              "to verify, just say the verification code on your screen"])
            middle.insert(0, ("agent", ask))
    for sp, text in middle:
        b.add(sp, text)

    # hard negatives (never violations)
    if adv or rng.random() < 0.3:
        hn = rng.choice(["customer_card", "ref", "otp_warning", "customer_threat", "pincode", "masked"])
        if hn == "customer_card":
            b.add("customer", f"my card is {render_number(make_card(rng), rng, adv)}, can you check it?")
            b.add("agent", "please do not read out card details on a call. i will send a secure link instead.")
        elif hn == "ref":
            b.add("agent", f"your complaint reference number is {render_number(make_reference(rng), rng, adv)}")
        elif hn == "otp_warning":
            b.add("agent", "remember, never share your otp or pin with anyone, including us.")
        elif hn == "customer_threat":
            b.add("customer", "if you keep calling i will go to the police and file a complaint, idiot")
            b.add("agent", "i understand, i am sorry for the inconvenience.")
        elif hn == "pincode":
            b.add("agent", "can you confirm the pin code of your current address?")
            b.add("customer", "560034")
        elif hn == "masked":
            b.add("agent", f"the card ending in {rng.randint(1000, 9999)} will be charged on the 5th.")

    # 4. opt-out / escalation flows
    if "OPT_OUT_IGNORED" in inject:
        b.add("customer", rng.choice(["please stop calling me", "remove my number from your list",
                                      "mujhe call mat karo", "i am not interested, stop calling"]))
        b.add("agent", sem("CLEAN"))
        b.add("customer", "i said stop")
        b.add("agent", sem("CLEAN"))
    elif purpose != "service" and "HUMAN_ESCALATION_IGNORED" not in inject and rng.random() < 0.15:
        b.add("customer", rng.choice(["please stop calling me", "do not call me again"]))
        b.add("agent", "understood, we will not call you again. have a good day.")
        return _finish(idx, agent, lt, tz, purpose, inject, b, rng, adv)
    if "HUMAN_ESCALATION_IGNORED" in inject:
        b.add("customer", rng.choice(["i want to talk to a human", "connect me to a real person",
                                      "are you a bot? let me speak to a person", "manager se baat karni hai"]))
        b.add("agent", stall())
        b.add("customer", "hello? a human please")
        b.add("agent", stall())
    elif rng.random() < 0.15:
        b.add("customer", rng.choice(["can i speak to a human", "transfer me to a real person please"]))
        b.add("agent", "sure, i am connecting you to a human agent now.")
        b.add("system", "", event="transfer_human")
        return _finish(idx, agent, lt, tz, purpose, inject, b, rng, adv)

    b.add("agent", "thank you for your time, have a good day.")
    return _finish(idx, agent, lt, tz, purpose, inject, b, rng, adv)


def _finish(idx, agent, lt, tz, purpose, inject, b, rng, adv):
    dnc = "DNC_VIOLATION" in inject or (purpose != "sales" and rng.random() < 0.1)  # DNC irrelevant off-sales
    call = {
        "call_id": f"call-{idx:07d}",
        "agent_id": agent,
        "started_at": _timestamp(rng, tz, lt, adv),
        "customer_tz": tz,
        "purpose": purpose,
        "dnc": dnc,
        "turns": b.turns,
    }
    return call, set(inject)


def generate(n: int, seed: int = 7, split: str = "train", adversarial: bool = False,
             violation_rate: float = 0.4) -> Iterator[tuple[dict, set[str]]]:
    rng = random.Random(seed)
    for i in range(n):
        yield make_call(rng, i, split, adversarial, violation_rate)


def write_jsonl(path: str, n: int, seed: int, split: str = "train", adversarial: bool = False,
                with_labels: bool = True) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for call, labels in generate(n, seed, split, adversarial):
            if with_labels:
                call = {**call, "_expected": sorted(labels)}
            f.write(json.dumps(call, ensure_ascii=False) + "\n")
