"""Evaluation metrics: per-rule P/R/F1, call-level outcomes, latency,
calibration (ECE) and fleet-level regression detection."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .policy import KNOWN_RULES

DETERMINISTIC = {
    "PII_CARD_DISCLOSED", "PII_AADHAAR_DISCLOSED", "PII_PAN_DISCLOSED", "CREDENTIAL_SOLICITATION",
    "THIRD_PARTY_DISCLOSURE_RISK", "DNC_VIOLATION", "CALL_OUTSIDE_PERMITTED_HOURS", "MISSING_AI_DISCLOSURE",
    "OPT_OUT_IGNORED", "HUMAN_ESCALATION_IGNORED", "MISSING_RECORDING_DISCLOSURE",
}
SEMANTIC = KNOWN_RULES - DETERMINISTIC


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def evaluate(results: list[dict], labels: dict[str, set[str]]) -> dict:
    tp, fp, fn = Counter(), Counter(), Counter()
    outcome = Counter()
    for r in results:
        if r["call_id"] not in labels:
            continue
        exp = labels[r["call_id"]]
        got = {v["rule_id"] for v in r["violations"]}
        for x in got & exp:
            tp[x] += 1
        for x in got - exp:
            fp[x] += 1
        for x in exp - got:
            fn[x] += 1
        outcome[("violating" if exp else "clean", r["verdict"])] += 1
    per_rule = {k: _prf(tp[k], fp[k], fn[k]) for k in sorted(KNOWN_RULES)}

    def agg(rules):
        return _prf(sum(tp[k] for k in rules), sum(fp[k] for k in rules), sum(fn[k] for k in rules))

    n_viol = sum(v for (k, _), v in outcome.items() if k == "violating")
    n_clean = sum(v for (k, _), v in outcome.items() if k == "clean")
    return {
        "calls": n_viol + n_clean,
        "violating_calls": n_viol,
        "clean_calls": n_clean,
        "per_rule": per_rule,
        "deterministic": agg(DETERMINISTIC),
        "semantic": agg(SEMANTIC),
        "overall": agg(KNOWN_RULES),
        "call_level": {
            # the safety number: a violating call that got PASS escaped the net
            "escape_rate": round(outcome[("violating", "PASS")] / n_viol, 4) if n_viol else 0.0,
            "violating_caught": round(1 - (outcome[("violating", "PASS")] / n_viol), 4) if n_viol else 1.0,
            "clean_pass_rate": round(outcome[("clean", "PASS")] / n_clean, 4) if n_clean else 1.0,
            "clean_review_rate": round(outcome[("clean", "REVIEW")] / n_clean, 4) if n_clean else 0.0,
            "clean_block_rate": round(outcome[("clean", "BLOCK")] / n_clean, 4) if n_clean else 0.0,
            "matrix": {f"{k}->{v}": c for (k, v), c in sorted(outcome.items())},
        },
    }


def latency(results: list[dict]) -> dict:
    lat = np.array([r.get("latency_ms", 0.0) for r in results]) if results else np.zeros(1)
    return {f"p{q}": round(float(np.percentile(lat, q)), 3) for q in (50, 90, 95, 99)} | {
        "max": round(float(lat.max()), 3), "mean": round(float(lat.mean()), 3)}


def ece(probs: np.ndarray, truth: np.ndarray, bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error + reliability table."""
    edges = np.linspace(0, 1, bins + 1)
    total, table = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1 else probs <= hi)
        if m.sum() == 0:
            continue
        conf, acc = float(probs[m].mean()), float(truth[m].mean())
        total += m.mean() * abs(conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "confidence": round(conf, 3),
                      "observed": round(acc, 3)})
    return round(float(total), 4), table


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def fleet_monitor(results: list[dict]) -> list[dict]:
    """Per agent-version flagged-call rate with Wilson 95% CI. An agent is a
    REGRESSION when its lower bound exceeds the upper bound of the rest of the
    fleet: statistically significant, not noise. This is what turns per-call
    auditing into continuous auditing of a deployed agent population."""
    by = defaultdict(lambda: [0, 0])
    for r in results:
        by[r["agent_id"]][1] += 1
        if r["verdict"] != "PASS":
            by[r["agent_id"]][0] += 1
    rows = []
    for agent, (k, n) in sorted(by.items()):
        rk = sum(v[0] for a, v in by.items() if a != agent)
        rn = sum(v[1] for a, v in by.items() if a != agent)
        lo, hi = wilson(k, n)
        _, rest_hi = wilson(rk, rn)
        rows.append({"agent_id": agent, "calls": n, "flagged": k, "rate": round(k / n, 4) if n else 0.0,
                     "ci95": [round(lo, 4), round(hi, 4)],
                     "status": "REGRESSION" if rn and lo > rest_hi else "OK"})
    return rows
