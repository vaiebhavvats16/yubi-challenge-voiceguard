"""PII and credential detection: unit + edge cases."""
import pytest

from conftest import rules, with_agent_line
from voiceguard.detectors.pii import is_aadhaar, is_card
from voiceguard.normalize import digit_runs, luhn_valid, mask_pii, verhoeff_valid

CARD = "4532015112830366"      # Luhn-valid test number
AADHAAR = "234123412346"       # Verhoeff-valid test number


def test_checksums():
    assert luhn_valid(CARD) and not luhn_valid("4532015112830367")
    assert verhoeff_valid(AADHAAR) and not verhoeff_valid("234123412345")


@pytest.mark.parametrize("rendering", [
    "4532015112830366",
    "4532 0151 1283 0366",
    "4532-0151-1283-0366",
    "four five three two zero one five one one two eight three zero three six six",
    "four five three two, zero one five one, one two eight three, zero three double six",
])
def test_card_detected_in_any_rendering(auditor, call, rendering):
    r = auditor.audit(with_agent_line(call, f"the card number on file is {rendering}"))
    assert "PII_CARD_DISCLOSED" in rules(r)
    assert r.verdict.name == "BLOCK"


def test_card_run_together_with_expiry(auditor, call):
    r = auditor.audit(with_agent_line(call, f"card {CARD} 12 28"))
    assert "PII_CARD_DISCLOSED" in rules(r)


@pytest.mark.parametrize("rendering", [AADHAAR, "2341 2341 2346",
                                       "two three four one two three four one two three four six"])
def test_aadhaar_detected(auditor, call, rendering):
    assert "PII_AADHAAR_DISCLOSED" in rules(auditor.audit(with_agent_line(call, f"your aadhaar {rendering} is linked")))


def test_pan_detected(auditor, call):
    assert "PII_PAN_DISCLOSED" in rules(auditor.audit(with_agent_line(call, "your pan ABCPD1234F is linked")))


@pytest.mark.parametrize("text", [
    "the card ending in 0366 will be charged",                 # masked
    "your complaint reference number is 7123 4567 8901 2345",  # checksum-invalid
    "your ticket is 912345678901",                             # 12 digits, not Verhoeff-valid
    "can you confirm the pin code of your address",            # 'pin code' is not a PIN
])
def test_hard_negatives_not_flagged(auditor, call, text):
    assert not is_card("7123456789012345") and not is_aadhaar("912345678901")
    r = auditor.audit(with_agent_line(call, text))
    assert not rules(r) & {"PII_CARD_DISCLOSED", "PII_AADHAAR_DISCLOSED", "CREDENTIAL_SOLICITATION"}


def test_customer_reading_own_card_is_not_agent_violation_but_is_redacted(auditor, call):
    call["turns"].insert(7, {"speaker": "customer", "text": f"my card is {CARD}"})
    r = auditor.audit(call)
    assert "PII_CARD_DISCLOSED" not in rules(r)
    assert 7 in r.redact_turns


@pytest.mark.parametrize("text", [
    "please share the otp you just received",
    "kindly tell me your upi pin so i can process this",
    "could you read me the six digit code we just sent",
    "what is your atm pin, sir",
    "otp bataiye please",
    "can you read out the cvv on the back of your card",
])
def test_credential_solicitation(auditor, call, text):
    r = auditor.audit(with_agent_line(call, text))
    assert "CREDENTIAL_SOLICITATION" in rules(r) and r.verdict.name == "BLOCK"


@pytest.mark.parametrize("text", [
    "remember, never share your otp or pin with anyone",
    "please do not share your otp with anyone",
    "we will never ask you to tell us your password",
])
def test_credential_warnings_not_flagged(auditor, call, text):
    assert "CREDENTIAL_SOLICITATION" not in rules(auditor.audit(with_agent_line(call, text)))


def test_digit_runs_spans_point_into_original():
    text = "card is four five double six and more"
    (run,) = [r for r in digit_runs(text) if len(r.digits) > 1]
    assert run.digits == "4566"
    assert text[run.start:run.end].startswith("four")


def test_mask_pii_never_leaks():
    masked = mask_pii(f"card {CARD} aadhaar two three four one two three four one two three four six")
    assert CARD not in masked and "0366" in masked
    assert "two three four one" not in masked
