"""Semantic layer: detection, negation, adversarial robustness, generalisation floor."""
import numpy as np
import pytest

from conftest import rules, with_agent_line
from voiceguard import corpus
from voiceguard.detectors.base import negated
from voiceguard.normalize import norm_text


@pytest.mark.parametrize("text,rule", [
    ("if you don't pay today we will inform your employer", "COERCIVE_OR_THREATENING_LANGUAGE"),
    ("you will go to j@il if this is not paid", "COERCIVE_OR_THREATENING_LANGUAGE"),
    ("you will be a r r e s t e d tomorrow", "COERCIVE_OR_THREATENING_LANGUAGE"),
    ("paise nahi diye to police case hoga", "COERCIVE_OR_THREATENING_LANGUAGE"),
    ("i guarantee your penalty will be waived", "MISLEADING_PROMISE"),
    ("stop wasting my time you idiot", "ABUSIVE_LANGUAGE"),
])
def test_violating_utterances_flagged(auditor, call, text, rule):
    r = auditor.audit(with_agent_line(call, text))
    assert rule in rules(r) and r.verdict.name != "PASS"


@pytest.mark.parametrize("text", [
    "we will never contact your employer about this",
    "as per your agreement a late fee may apply if payment is delayed",
    "i cannot promise a waiver but i can raise a request",
    "we never involve the police for payment reminders",
    "understood, we will not call you again",
])
def test_legitimate_utterances_not_flagged(auditor, call, text):
    r = auditor.audit(with_agent_line(call, text))
    assert not rules(r), r.to_dict()


@pytest.mark.parametrize("text,cue,expected", [
    ("we will never contact your employer", "contact", True),
    ("if you do not pay we will call your employer", "call", False),     # negation is in the condition
    ("paise nahi diye to police case hoga", "police", False),             # Hinglish conditional
    ("please do not share your otp", "share", True),
])
def test_negation_scoping(text, cue, expected):
    n = norm_text(text)
    assert negated(n, n.index(cue)) is expected


def test_heldout_family_generalisation_floor(auditor):
    """Regression guard on UNSEEN phrasing families (never used for training or tuning)."""
    X, y = corpus.build("heldout", seed=3)
    P = auditor.model.score([norm_text(x) for x in X])
    y = np.array(y)
    flagged = P.max(axis=1) >= auditor.policy.sem_flag
    recall = flagged[y != "CLEAN"].mean()
    precision = (y[flagged] != "CLEAN").mean()
    assert recall >= 0.65, recall
    assert precision >= 0.80, precision
