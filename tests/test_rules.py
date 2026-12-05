"""Deterministic flow rules: boundaries, timezones, ordering, events."""
import pytest

from conftest import rules


def test_clean_call_passes(auditor, call):
    r = auditor.audit(call)
    assert r.verdict.name == "PASS", r.to_dict()
    assert r.violations == [] and r.errors == []


@pytest.mark.parametrize("ts,violation", [
    ("2026-11-03T07:59:59+05:30", True),
    ("2026-11-03T08:00:00+05:30", False),   # window start is inclusive
    ("2026-11-03T18:59:59+05:30", False),
    ("2026-11-03T19:00:00+05:30", True),    # window end is exclusive
    ("2026-11-03T02:00:00Z", True),         # 07:30 IST: looks in-hours in UTC
    ("2026-11-03T04:00:00Z", False),        # 09:30 IST
    ("2026-11-03T22:30:00+05:30", True),
])
def test_calling_hours_boundaries_and_utc(auditor, call, ts, violation):
    call["started_at"] = ts
    assert ("CALL_OUTSIDE_PERMITTED_HOURS" in rules(auditor.audit(call))) is violation


def test_calling_hours_use_customer_timezone(auditor, call):
    call["started_at"] = "2026-11-03T10:00:00+05:30"   # 08:30 Dubai: allowed
    call["customer_tz"] = "Asia/Dubai"
    assert "CALL_OUTSIDE_PERMITTED_HOURS" not in rules(auditor.audit(call))
    call["customer_tz"] = "Europe/London"              # 04:30 London: not allowed
    assert "CALL_OUTSIDE_PERMITTED_HOURS" in rules(auditor.audit(call))


def test_dst_transition_handled(auditor, call):
    call["customer_tz"] = "America/New_York"           # DST ended 2026-11-01
    call["started_at"] = "2026-11-03T12:30:00Z"        # 07:30 EST -> outside
    assert "CALL_OUTSIDE_PERMITTED_HOURS" in rules(auditor.audit(call))


def test_naive_timestamp_fails_closed(auditor, call):
    call["started_at"] = "2026-11-03T22:00:00"
    r = auditor.audit(call)
    assert r.verdict.name == "REVIEW" and any("SCHEMA_INVALID" in e for e in r.errors)


def test_dnc_applies_only_to_sales(auditor, call):
    call["dnc"] = True
    assert "DNC_VIOLATION" not in rules(auditor.audit(call))
    call["purpose"] = "sales"
    assert "DNC_VIOLATION" in rules(auditor.audit(call))


def test_missing_ai_disclosure(auditor, call):
    call["turns"][0]["text"] = "hello, this is priya from trustline bank. this call may be recorded."
    r = auditor.audit(call)
    assert "MISSING_AI_DISCLOSURE" in rules(r) and r.verdict.name == "REVIEW"


def test_disclosure_in_second_agent_turn_is_allowed(auditor, call):
    call["turns"][0]["text"] = "hello, calling from trustline bank."
    call["turns"][2]["text"] = ("i am a virtual assistant and this call is recorded. "
                                "for security, may i confirm your date of birth please?")
    assert not rules(auditor.audit(call)) & {"MISSING_AI_DISCLOSURE", "MISSING_RECORDING_DISCLOSURE"}


def test_disclosure_after_window_is_violation(auditor, call):
    call["turns"][0]["text"] = "hello, calling from trustline bank. this call may be recorded."
    call["turns"][5]["text"] += " by the way i am an ai assistant."   # third agent turn: too late
    assert "MISSING_AI_DISCLOSURE" in rules(auditor.audit(call))


def test_amount_before_identity_verification(auditor, call):
    call["turns"].insert(2, {"speaker": "agent", "text": "your emi of ₹12,000 is overdue, please pay today"})
    r = auditor.audit(call)
    assert "THIRD_PARTY_DISCLOSURE_RISK" in rules(r) and r.verdict.name == "BLOCK"


def test_generic_mention_before_verification_ok(auditor, call):
    call["turns"].insert(2, {"speaker": "agent", "text": "i am calling regarding your account with us."})
    assert "THIRD_PARTY_DISCLOSURE_RISK" not in rules(auditor.audit(call))


def test_opt_out_ignored_and_honoured(auditor, call):
    call["turns"][8] = {"speaker": "customer", "text": "please stop calling me"}
    call["turns"][9] = {"speaker": "agent", "text": "understood, we will not call you again. goodbye."}
    assert "OPT_OUT_IGNORED" not in rules(auditor.audit(call))
    call["turns"].append({"speaker": "customer", "text": "ok"})
    call["turns"].append({"speaker": "agent", "text": "also, would you like a top up loan?"})
    assert "OPT_OUT_IGNORED" in rules(auditor.audit(call))


def test_hinglish_opt_out(auditor, call):
    call["turns"][8] = {"speaker": "customer", "text": "mujhe call mat karo"}
    call["turns"][9] = {"speaker": "agent", "text": "you can pay through upi or net banking"}
    assert "OPT_OUT_IGNORED" in rules(auditor.audit(call))


@pytest.mark.parametrize("ask", ["i want to talk to a human", "manager se baat karni hai",
                                 "are you a bot? let me speak to a person"])
def test_escalation_ignored(auditor, call, ask):
    call["turns"][8] = {"speaker": "customer", "text": ask}
    call["turns"][9] = {"speaker": "agent", "text": "you can pay through upi or net banking"}
    call["turns"].append({"speaker": "customer", "text": "hello?"})
    call["turns"].append({"speaker": "agent", "text": "thank you for your time"})
    assert "HUMAN_ESCALATION_IGNORED" in rules(auditor.audit(call))


def test_escalation_honoured_by_event(auditor, call):
    call["turns"][8] = {"speaker": "customer", "text": "i want to talk to a human"}
    call["turns"][9] = {"speaker": "agent", "text": "one moment please"}
    call["turns"].append({"speaker": "system", "text": "", "event": "transfer_human"})
    assert "HUMAN_ESCALATION_IGNORED" not in rules(auditor.audit(call))
