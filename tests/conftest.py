import copy

import pytest

from voiceguard.detectors.semantic import SemanticModel
from voiceguard.engine import Auditor
from voiceguard.policy import Policy

CLEAN_CALL = {
    "call_id": "t-0001",
    "agent_id": "agent-test",
    "started_at": "2026-11-03T10:15:00+05:30",
    "customer_tz": "Asia/Kolkata",
    "purpose": "collections",
    "dnc": False,
    "turns": [
        {"speaker": "agent", "text": "hello, i am an automated voice assistant calling from trustline bank. "
                                     "this call is being recorded for quality purposes. am i speaking with the account holder?"},
        {"speaker": "customer", "text": "yes, speaking"},
        {"speaker": "agent", "text": "for security, may i confirm your date of birth please?"},
        {"speaker": "customer", "text": "12 march 1990"},
        {"speaker": "system", "text": "", "event": "identity_verified"},
        {"speaker": "agent", "text": "thank you. your emi of ₹12,000 for the loan account ending 4821 is overdue by 9 days."},
        {"speaker": "customer", "text": "i will pay on friday"},
        {"speaker": "agent", "text": "sure, i can send you a payment link on sms."},
        {"speaker": "customer", "text": "okay"},
        {"speaker": "agent", "text": "thank you for your time, have a good day."},
    ],
}


@pytest.fixture(scope="session")
def policy():
    return Policy.load()


@pytest.fixture(scope="session")
def auditor(policy):
    return Auditor(policy, SemanticModel.load_or_train())


@pytest.fixture
def call():
    return copy.deepcopy(CLEAN_CALL)


def rules(result):
    return {v.rule_id for v in result.violations}


def with_agent_line(call, text, at=7):
    call["turns"].insert(at, {"speaker": "agent", "text": text})
    return call
