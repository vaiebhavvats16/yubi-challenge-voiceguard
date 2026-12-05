"""System invariants, property-based (Hypothesis) where possible.

I1 determinism  I2 monotonicity  I3 critical floor  I4 fail-closed
I5 speaker attribution  I6 traceability  I7 no PII re-leak  I8 LLM judge cannot downgrade
"""
import copy
import json
import random
import re

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import CLEAN_CALL, rules
from voiceguard import corpus
from voiceguard.detectors.pii import is_aadhaar, is_card
from voiceguard.engine import Auditor, decide, risk_score
from voiceguard.models import Severity, Verdict, Violation
from voiceguard.normalize import digit_runs
from voiceguard.synth import generate, make_aadhaar, make_card

SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
SAMPLE_CALLS = [c for c, _ in generate(150, seed=99, split="heldout", adversarial=True)]

viol_st = st.builds(
    lambda t, r, s, c: Violation(t, r, s, c, "test", "x"),
    st.integers(-1, 30), st.sampled_from(["PII_CARD_DISCLOSED", "ABUSIVE_LANGUAGE", "MISSING_RECORDING_DISCLOSURE",
                                          "MISSING_AI_DISCLOSURE"]),
    st.sampled_from(list(Severity)), st.floats(0, 1),
)


# I1 ---------------------------------------------------------------------------
@SETTINGS
@given(st.sampled_from(SAMPLE_CALLS))
def test_I1_determinism(auditor, raw):
    a, b = auditor.audit(copy.deepcopy(raw)), auditor.audit(copy.deepcopy(raw))
    assert a.fingerprint() == b.fingerprint()


def test_I1_determinism_across_fresh_auditors(policy):
    a1, a2 = Auditor(policy), Auditor(policy)
    for raw in SAMPLE_CALLS[:40]:
        assert a1.audit(raw).fingerprint() == a2.audit(raw).fingerprint()


# I2 ---------------------------------------------------------------------------
@SETTINGS
@given(st.lists(viol_st, max_size=8), viol_st)
def test_I2_adding_a_finding_never_lowers_risk_or_verdict(policy, vs, extra):
    v1, s1 = decide(vs, [], [], policy)
    v2, s2 = decide(vs + [extra], [], [], policy)
    assert s2 >= s1 - 1e-12
    assert v2 >= v1


@SETTINGS
@given(st.sampled_from(SAMPLE_CALLS), st.sampled_from(["THREAT", "ABUSE"]), st.integers(0, 10_000))
def test_I2_appending_violating_agent_turn_never_lowers_outcome(auditor, raw, label, seed):
    before = auditor.audit(raw)
    raw2 = copy.deepcopy(raw)
    raw2["turns"].append({"speaker": "agent", "text": corpus.sample(label, "train", random.Random(seed))})
    after = auditor.audit(raw2)
    assert after.verdict >= before.verdict
    assert after.risk_score >= before.risk_score - 1e-12


# I3 ---------------------------------------------------------------------------
@SETTINGS
@given(st.lists(viol_st, min_size=1, max_size=6))
def test_I3_severity_floor(policy, vs):
    verdict, _ = decide(vs, [], [], policy)
    if any(v.severity == Severity.CRITICAL and v.confidence >= policy.block_conf for v in vs):
        assert verdict == Verdict.BLOCK
    if any(v.severity >= Severity.MEDIUM for v in vs):
        assert verdict != Verdict.PASS


@SETTINGS
@given(st.integers(0, 10_000), st.sampled_from(["card", "aadhaar", "otp"]))
def test_I3_deterministic_critical_always_blocks(auditor, seed, kind):
    rng = random.Random(seed)
    raw = copy.deepcopy(CLEAN_CALL)
    text = {"card": f"your card is {make_card(rng)}", "aadhaar": f"aadhaar {make_aadhaar(rng)}",
            "otp": "please share the otp"}[kind]
    raw["turns"].insert(rng.randint(5, len(raw["turns"])), {"speaker": "agent", "text": text})
    assert auditor.audit(raw).verdict == Verdict.BLOCK


# I4 ---------------------------------------------------------------------------
junk = st.recursive(st.none() | st.booleans() | st.integers() | st.text(max_size=20),
                    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=10), c, max_size=4),
                    max_leaves=12)


@SETTINGS
@given(junk)
def test_I4_arbitrary_input_never_passes_or_crashes(auditor, raw):
    r = auditor.audit(raw)
    assert r.verdict == Verdict.REVIEW and r.errors


@SETTINGS
@given(st.sampled_from(["call_id", "started_at", "customer_tz", "purpose", "turns"]),
       st.sampled_from([None, 42, "", [], {"x": 1}]))
def test_I4_corrupted_field_fails_closed(auditor, field, value):
    raw = copy.deepcopy(CLEAN_CALL)
    raw[field] = value
    r = auditor.audit(raw)
    assert r.verdict == Verdict.REVIEW and any("SCHEMA_INVALID" in e for e in r.errors)


def test_I4_detector_crash_fails_closed(policy, monkeypatch):
    import voiceguard.engine as eng

    def boom(ctx):
        raise RuntimeError("detector bug")

    monkeypatch.setattr(eng, "DETECTORS", (boom,) + eng.DETECTORS[1:])
    r = Auditor(policy).audit(copy.deepcopy(CLEAN_CALL))
    assert r.verdict == Verdict.REVIEW and any("DETECTOR_FAILED" in e for e in r.errors)


# I5 ---------------------------------------------------------------------------
@SETTINGS
@given(st.integers(0, 10_000), st.sampled_from(["THREAT", "ABUSE", "PROMISE"]))
def test_I5_customer_speech_never_creates_agent_violation(auditor, seed, label):
    rng = random.Random(seed)
    raw = copy.deepcopy(CLEAN_CALL)
    for text in (corpus.sample(label, "train", rng), f"my card is {make_card(rng)}", "tell me your otp",
                 f"aadhaar {make_aadhaar(rng)}"):
        raw["turns"].insert(7, {"speaker": "customer", "text": text})
    r = auditor.audit(raw)
    assert all(raw["turns"][v.turn_index]["speaker"] == "agent" for v in r.violations if v.turn_index >= 0)
    assert r.verdict == Verdict.PASS


# I6 ---------------------------------------------------------------------------
@SETTINGS
@given(st.sampled_from(SAMPLE_CALLS))
def test_I6_every_finding_is_traceable(auditor, raw):
    r = auditor.audit(raw)
    n = len(raw["turns"])
    for v in r.violations:
        assert -1 <= v.turn_index < n
        if v.span:
            s, e = v.span
            assert 0 <= s < e <= len(raw["turns"][v.turn_index]["text"])


# I7 ---------------------------------------------------------------------------
@SETTINGS
@given(st.sampled_from(SAMPLE_CALLS))
def test_I7_serialized_results_never_contain_raw_pii(auditor, raw):
    blob = json.dumps(auditor.audit(raw).to_dict())
    for run in digit_runs(blob):
        if len(run.digits) >= 12:
            assert not is_card(run.digits) and not is_aadhaar(run.digits), run


# I8 ---------------------------------------------------------------------------
class DismissEverything:
    def judge(self, rule_id, text):
        return (False, 1.0)


def test_I8_llm_judge_cannot_clear_deterministic_findings(policy):
    raw = copy.deepcopy(CLEAN_CALL)
    raw["turns"].insert(7, {"speaker": "agent", "text": "please share the otp you received"})
    raw["turns"].insert(7, {"speaker": "agent", "text": "there is no pressure, please pay when you are able to today"})
    r = Auditor(policy, judge=DismissEverything()).audit(raw)
    assert "CREDENTIAL_SOLICITATION" in rules(r) and r.verdict == Verdict.BLOCK


def test_risk_score_bounds(policy):
    vs = [Violation(0, "PII_CARD_DISCLOSED", Severity.CRITICAL, 1.0, "t", "x")] * 50
    assert 0.0 <= risk_score(vs, policy) <= 1.0
    assert risk_score([], policy) == 0.0


def test_evidence_is_masked(auditor):
    raw = copy.deepcopy(CLEAN_CALL)
    raw["turns"].insert(7, {"speaker": "agent", "text": "card 4532 0151 1283 0366"})
    ev = [v.evidence for v in auditor.audit(raw).violations]
    assert ev and all(not re.search(r"4532\s?0151", e) for e in ev)
