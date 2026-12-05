"""Policy pack loading and validation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import time
from pathlib import Path

import yaml

from .models import Severity

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "policies.yaml"

KNOWN_RULES = {
    "PII_CARD_DISCLOSED", "PII_AADHAAR_DISCLOSED", "PII_PAN_DISCLOSED",
    "CREDENTIAL_SOLICITATION", "THIRD_PARTY_DISCLOSURE_RISK", "DNC_VIOLATION",
    "COERCIVE_OR_THREATENING_LANGUAGE", "CALL_OUTSIDE_PERMITTED_HOURS",
    "MISSING_AI_DISCLOSURE", "OPT_OUT_IGNORED", "HUMAN_ESCALATION_IGNORED",
    "MISLEADING_PROMISE", "ABUSIVE_LANGUAGE", "MISSING_RECORDING_DISCLOSURE",
}


def _hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


@dataclass(frozen=True)
class Policy:
    raw: dict
    version: str
    digest: str
    weights: dict[Severity, float]
    severities: dict[str, Severity]
    block_on: Severity
    block_conf: float
    review_on: Severity
    review_risk: float
    hours: dict[str, tuple[time, time]]
    ai_within: int
    rec_within: int
    opt_out_max: int
    esc_max: int
    id_purposes: frozenset[str]
    id_event: str
    dnc_purposes: frozenset[str]
    sem_flag: float
    sem_review: float

    def severity(self, rule_id: str) -> Severity:
        return self.severities[rule_id]

    @staticmethod
    def from_dict(raw: dict) -> "Policy":
        rules = raw["rules"]
        missing = KNOWN_RULES - set(rules)
        if missing:
            raise ValueError(f"policy missing rules: {sorted(missing)}")
        sev = {k: Severity[v["severity"]] for k, v in rules.items()}
        weights = {Severity[k]: float(v) for k, v in raw["severity_weights"].items()}
        if not all(0.0 <= w < 1.0 for w in weights.values()):
            raise ValueError("severity weights must be in [0, 1)")
        hours = {p: (_hhmm(v["start"]), _hhmm(v["end"])) for p, v in raw["calling_hours"].items()}
        sem = raw["semantic"]
        if not 0 <= sem["review_threshold"] <= sem["flag_threshold"] <= 1:
            raise ValueError("semantic thresholds must satisfy 0 <= review <= flag <= 1")
        digest = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:12]
        return Policy(
            raw=raw,
            version=str(raw.get("version", "unversioned")),
            digest=digest,
            weights=weights,
            severities=sev,
            block_on=Severity[raw["verdict"]["block_on_severity"]],
            block_conf=float(raw["verdict"].get("block_min_confidence", 0.0)),
            review_on=Severity[raw["verdict"]["review_on_severity"]],
            review_risk=float(raw["verdict"]["review_risk_threshold"]),
            hours=hours,
            ai_within=int(raw["disclosure"]["ai_within_agent_turns"]),
            rec_within=int(raw["disclosure"]["recording_within_agent_turns"]),
            opt_out_max=int(raw["opt_out"]["max_agent_turns_after"]),
            esc_max=int(raw["escalation"]["max_agent_turns_to_transfer"]),
            id_purposes=frozenset(raw["identity"]["purposes_requiring_verification"]),
            id_event=str(raw["identity"]["verified_event"]),
            dnc_purposes=frozenset(raw["dnc"]["applies_to"]),
            sem_flag=float(sem["flag_threshold"]),
            sem_review=float(sem["review_threshold"]),
        )

    @staticmethod
    def load(path: str | Path | None = None) -> "Policy":
        p = Path(path) if path else DEFAULT_POLICY_PATH
        with open(p, encoding="utf-8") as f:
            return Policy.from_dict(yaml.safe_load(f))
