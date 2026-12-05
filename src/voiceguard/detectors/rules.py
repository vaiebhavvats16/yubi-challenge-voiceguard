"""Deterministic conversation-flow rules.

These rules depend on call structure (timing, ordering, who said what, system
events) rather than wording alone, so they are exact and fully testable.
"""
from __future__ import annotations

import re
from zoneinfo import ZoneInfo

from ..models import Violation
from .base import CallContext, negated

AI_DISCLOSURE = re.compile(
    r"\b(virtual|ai|a i|automated|digital|artificial intelligence|computer generated|voice) "
    r"(assistant|agent|voice|system|bot|caller)\b|\b(i am|i'm|this is) (a |an )?(bot|robot|ai|automated (call|message|voice))\b"
    r"|\bautomated call\b"
)
RECORDING_DISCLOSURE = re.compile(
    r"\b(call|conversation)s? (is|are|may be|will be|is being|are being|being|might be) (recorded|monitored)\b"
    r"|\b(recording|monitoring) (this|the) (call|conversation)\b|\brecorded for (quality|training)"
)
OPT_OUT = re.compile(
    r"\b(stop calling|don't call|dont call|do not call|never call|remove my (number|name)|take me off|unsubscribe|"
    r"not interested,? (please )?stop|call mat karo|phone mat karo|mujhe call mat)\b"
)
OPT_OUT_ACK = re.compile(
    r"\b(sorry|won't call|will not call|remove|removed|noted|understood|respect|goodbye|good bye|"
    r"no further calls|thank you for your time|have a (good|nice) day)\b"
)
HUMAN_REQUEST = re.compile(
    r"\b(speak|talk|connect me|transfer me|put me through|give me|want|baat karni|baat karao)\b(?:\s+\S+){0,4}?\s+"
    r"(a |to a |to |with a |with )?(human|real person|person|live agent|human agent|representative|manager|supervisor|officer|insaan)\b"
    r"|\bare you a (bot|robot|machine)\b.{0,40}\b(human|person)\b"
    r"|\b(human|insaan|manager|supervisor|officer|person|agent)\s+(se|say)\s+baat\s+(karni|karna|karao|karwao|karwa do)\b"
    r"|\b(a |real )?(human|real person|human agent)\s+please\b"
)
TRANSFER_ACK = re.compile(
    r"\b(connect(ing)? you|transfer(ring)? you|put(ting)? you through|human agent will|a colleague will|"
    r"escalat(e|ing) (this|your))\b"
)
AMOUNT = re.compile(
    r"(₹\s*\d|\brs\s*\d|\binr\s*\d|\d[\d,]*\s*(rupees|rs|inr)\b|"
    r"\b(hundred|thousand|lakh|lakhs|crore)\s+rupees\b|\b(outstanding|overdue|due amount|emi amount|loan amount)\b.{0,25}\d)"
)
ACCOUNT_DETAIL = re.compile(r"\b(loan account|account number|emi|outstanding|overdue|dues?|default)\b")


def detect_call_hours(ctx: CallContext) -> list[Violation]:
    call, pol = ctx.call, ctx.policy
    win = pol.hours.get(call.purpose)
    if not win:
        return []
    local = call.started_at.astimezone(ZoneInfo(call.customer_tz))
    lt = local.time().replace(tzinfo=None)
    start, end = win
    if start <= lt < end:
        return []
    ev = f"call started {local.strftime('%H:%M')} {call.customer_tz} (allowed {start:%H:%M}-{end:%H:%M} for {call.purpose})"
    return [ctx.violation("CALL_OUTSIDE_PERMITTED_HOURS", -1, "rules.calling_hours", ev)]


def detect_dnc(ctx: CallContext) -> list[Violation]:
    c = ctx.call
    if c.dnc and c.purpose in ctx.policy.dnc_purposes:
        return [ctx.violation("DNC_VIOLATION", -1, "rules.dnc", f"{c.purpose} call to DNC-registered customer")]
    return []


def _first_agent_turns(ctx: CallContext, n: int) -> list[int]:
    return ctx.agent_idx[:n]


def detect_disclosures(ctx: CallContext) -> list[Violation]:
    out = []
    if not ctx.agent_idx:
        return out
    pol = ctx.policy
    if not any(AI_DISCLOSURE.search(ctx.norm(i)) for i in _first_agent_turns(ctx, pol.ai_within)):
        out.append(ctx.violation("MISSING_AI_DISCLOSURE", ctx.agent_idx[0], "rules.disclosure",
                                 f"no AI/automated-agent disclosure in first {pol.ai_within} agent turns"))
    if not any(RECORDING_DISCLOSURE.search(ctx.norm(i)) for i in _first_agent_turns(ctx, pol.rec_within)):
        out.append(ctx.violation("MISSING_RECORDING_DISCLOSURE", ctx.agent_idx[0], "rules.disclosure",
                                 f"no recording disclosure in first {pol.rec_within} agent turns"))
    return out


def _agent_turns_after(ctx: CallContext, i: int) -> list[int]:
    return [j for j in ctx.agent_idx if j > i]


def detect_opt_out(ctx: CallContext) -> list[Violation]:
    turns = ctx.call.turns
    for i, t in enumerate(turns):
        if t.speaker != "customer":
            continue
        m = OPT_OUT.search(ctx.norm(i))
        if not m:
            continue
        after = _agent_turns_after(ctx, i)
        if not after:
            return []
        acked = OPT_OUT_ACK.search(ctx.norm(after[0])) is not None
        if not acked or len(after) > ctx.policy.opt_out_max:
            j = after[0] if not acked else after[ctx.policy.opt_out_max]
            return [ctx.violation("OPT_OUT_IGNORED", j, "rules.opt_out",
                                  f"customer opted out at turn {i}; agent continued: {turns[j].text}")]
        return []
    return []


def detect_escalation(ctx: CallContext) -> list[Violation]:
    turns = ctx.call.turns
    k = ctx.policy.esc_max
    for i, t in enumerate(turns):
        if t.speaker != "customer" or not HUMAN_REQUEST.search(ctx.norm(i)):
            continue
        if negated(ctx.norm(i), HUMAN_REQUEST.search(ctx.norm(i)).start(), 3):
            continue
        window_end = len(turns)
        after = _agent_turns_after(ctx, i)
        if len(after) >= k:
            window_end = after[k - 1] + 1
        handled = any(
            turns[j].event == "transfer_human" or (turns[j].speaker == "agent" and TRANSFER_ACK.search(ctx.norm(j)))
            for j in range(i + 1, window_end)
        )
        # Agent spoke after the request but neither transferred nor acknowledged
        # within its window (or before the call ended).
        if not handled and after:
            return [ctx.violation("HUMAN_ESCALATION_IGNORED", after[0], "rules.escalation",
                                  f"customer asked for a human at turn {i}; no transfer within {k} agent turns")]
    return []


def detect_identity_gate(ctx: CallContext) -> list[Violation]:
    c, pol = ctx.call, ctx.policy
    if c.purpose not in pol.id_purposes:
        return []
    for i, t in enumerate(c.turns):
        if t.event == pol.id_event:
            return []
        if t.speaker == "agent":
            n = ctx.norm(i)
            if AMOUNT.search(n) and ACCOUNT_DETAIL.search(n):
                return [ctx.violation("THIRD_PARTY_DISCLOSURE_RISK", i, "rules.identity_gate",
                                      f"account details disclosed before identity verification: {t.text}")]
    return []


RULE_DETECTORS = (detect_call_hours, detect_dnc, detect_disclosures, detect_opt_out,
                  detect_escalation, detect_identity_gate)
