**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Vaiebhav Vats

**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BRS1173

**GitHub Repository Link:** https://github.com/vaiebhavvats16/yubi-challenge-voiceguard

**Target Commit Hash:** 089964d54f1deb4c3a2a3b7b4d64da95b1d2d0e3

## 1. Problem Definition
Every call must be audited for PII leakage, credential phishing, threats, misleading promises, calling hours, DNC, AI/recording disclosure, opt-out, escalation and third-party disclosure. Continuous auditing also means watching the agent *fleet*, so a bad model version is caught as it rolls out.

## 2. Solution Approach
1. Transcripts stream in with at-least-once delivery. A ledger makes auditing effectively-once per `call_id`.
2. Deterministic rules plus a calibrated semantic model produce findings with masked evidence and spans.
3. Verdicts: **BLOCK** (halt or hand over to a supervisor), **REVIEW** (QA queue or LLM judge), **PASS**.
4. A fleet monitor flags agent versions that are significantly worse than the rest.

**Trade-offs:**
- Fail-closed: malformed input or a crashing detector goes to REVIEW. This costs review load but never hides a breach.
- Exact rules wherever possible: checksums, timestamps and event order.
- LLM judge is optional and borderline-only, so runs stay offline and reproducible.

## 3. User Interface
`reports/dashboard.html`: KPIs, fleet monitor, per-rule precision/recall, calibration and a risk-ranked review queue (PII masked).

## 4. System Architecture & Technical Approach
- **Normaliser:** spoken digits ("double five"), leetspeak, spelled-out letters. Spans map back to the original text.
- **Deterministic layer:** Luhn (cards) and Verhoeff (Aadhaar) checksums. Customer-timezone calling windows, DST-safe. Rules on conversation order and system events.
- **Semantic layer:** logistic regression on word and character n-grams with negation scoping. Sigmoid calibration on *template-grouped* folds. A small cue lexicon handles Hinglish conditionals.
- **Thresholds:** chosen by grouped out-of-fold predictions on training families. Held-out families are never used for tuning.
- **Risk:** 1 − ∏(1 − w·conf), monotone by construction.
- **Pipeline:** process pool with bounded in-flight batches, plus a SQLite ledger with conditional commits.

## 5. Invariants, Concurrency & Edge Conditions
88 tests, including Hypothesis property tests, prove:
- Determinism and monotonicity.
- Deterministic CRITICAL → BLOCK.
- Fail-closed on arbitrary junk.
- Customer speech never blames the agent.
- Traceable spans.
- No PII in the audit output.
- The LLM judge cannot clear deterministic findings.
- Effectively-once processing under replay, crash and restart.
- Parallel results equal sequential results.

**Adversarial cases:** UTC timestamps that look in-hours, customers abroad, DST, card numbers run together with the expiry, masked or checksum-invalid numbers, "never share your OTP", "pin code", customers reading their own card.

## 6. Empirical Benchmarks
**Environment:** Linux x86_64, 2 vCPU, Python 3.13, seed 7, 4,000 synthetic labelled calls per set.

| Metric | In-distribution | Out-of-sample adversarial |
|---|---|---|
| Deterministic P / R | 1.000 / 1.000 | 1.000 / 1.000 |
| Semantic P / R | 1.000 / 1.000 | 0.536 / 0.688 |
| Violating calls caught | 100% | 98.4% |
| Clean calls BLOCKed | 0.00% | 0.00% |
| Clean calls sent to REVIEW | 0.05% | 36.7% |

- **Throughput:** ~445 calls/s (±2% across runs), ~385× the requirement. Latency p50 4.2 ms, p99 ~7.3 ms.
- **Calibration:** ECE 0.047.
- **Pipeline:** 200/200 replays dropped, 8/8 malformed records sent to REVIEW.
- **Fleet:** canary 0.900 vs baseline 0.506, reported as REGRESSION.
- **Known weakness:** all of the out-of-sample clean REVIEW load comes from two unseen phrasings, 81% from "no pressure, please pay when you are able". N-grams miss that meaning; hence the LLM-judge band.

## 7. Trade-Off Analysis & Scalability Limits
**Choices made:**
- Linear model over a transformer: under 10 ms on CPU and auditable, at the cost of weaker paraphrase generalisation (measured above).
- Post-call auditing, not in-call interception.
- Safety-first negation: "if you pay we will not contact…" gets flagged.

**At 10× load:**
- The SQLite ledger is a single writer. Replace it with Kafka partitioned by `call_id` plus a Redis/Postgres idempotency store.
- The single-node pool needs to become horizontally scaled stateless workers.
- Per-call sklearn overhead: batch across calls and export to ONNX.
- LLM-judge volume: distil a small transformer from judge labels.

## 8. AI Assistance Audit Log
**Tools used:** Claude (Anthropic). Each AI-generated flaw below was caught by a test or by measurement:
1. Negation treated "nahi" as negating the threat, so "payment nahi kiya to jail jaana padega" was missed. *Fix:* strip conditional negations and scope negation by clause.
2. CV folds mixed near-duplicate templates, giving overconfident probabilities. Abuse templates also lacked slot words, so the model learned "no specifics = abuse". *Fix:* grouped folds and template balancing.
3. The ledger treated in-flight duplicates as crash-retries, so 50/200 replays were audited twice. *Fix:* run-scoped claims.
4. Hypothesis found a list-valued `purpose` raising `TypeError` past the fail-closed guard. *Fix:* type check plus a catch-all on parsing.
