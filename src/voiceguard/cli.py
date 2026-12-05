"""Command line entry point.

  python -m voiceguard run       end-to-end: generate eval data, audit, benchmark, report
  python -m voiceguard audit     audit your own JSONL file of calls
  python -m voiceguard generate  write a synthetic labelled JSONL dataset
  python -m voiceguard train     (re)train and cache the semantic model
  python -m voiceguard tune      recommend semantic thresholds (grouped CV, train families only)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np

from . import corpus
from .detectors.semantic import DEFAULT_MODEL_PATH, SemanticModel, train
from .engine import Auditor
from .metrics import ece, evaluate, fleet_monitor, latency
from .normalize import norm_text
from .pipeline import run_pipeline
from .policy import Policy
from .report import write_all
from .synth import generate, write_jsonl


def _env(workers: int) -> str:
    return (f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, "
            f"{os.cpu_count()} CPUs visible, {workers} workers")


def _print_table(name: str, ev: dict) -> None:
    cl = ev["call_level"]
    print(f"\n== {name}: {ev['calls']} calls ({ev['violating_calls']} violating) ==")
    print(f"{'rule':36s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'prec':>6s} {'rec':>6s}")
    for k, v in ev["per_rule"].items():
        print(f"{k:36s} {v['tp']:5d} {v['fp']:5d} {v['fn']:5d} {v['precision']:6.3f} {v['recall']:6.3f}")
    print(f"deterministic P/R = {ev['deterministic']['precision']:.3f}/{ev['deterministic']['recall']:.3f}   "
          f"semantic P/R = {ev['semantic']['precision']:.3f}/{ev['semantic']['recall']:.3f}")
    print(f"violating calls caught: {cl['violating_caught']:.2%} | clean PASS {cl['clean_pass_rate']:.2%} "
          f"REVIEW {cl['clean_review_rate']:.2%} BLOCK {cl['clean_block_rate']:.2%}")


def cmd_run(a: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    out = Path(a.out)
    workers = a.workers or max(1, os.cpu_count() or 1)
    model = SemanticModel.load_or_train(Path(a.model) if a.model else DEFAULT_MODEL_PATH)
    policy = Policy.load(a.policy)
    print(f"[voiceguard] policy {policy.version}@{policy.digest}, model {model.version}, {_env(workers)}")

    def labelled(n, seed, split, adv):
        calls, labels = [], {}
        for c, exp in generate(n, seed=seed, split=split, adversarial=adv):
            calls.append(c)
            labels[c["call_id"]] = exp
        return calls, labels

    # 1. in-distribution and out-of-sample adversarial evaluation
    ind_calls, ind_labels = labelled(a.calls, a.seed, "train", False)
    oos_calls, oos_labels = labelled(a.calls, a.seed + 1000, "heldout", True)
    # pipeline-integrity chaos: replayed duplicates, a conflicting payload, malformed records
    rng = random.Random(a.seed)
    dupes = rng.sample(oos_calls, max(1, len(oos_calls) // 20))
    conflict = json.loads(json.dumps(oos_calls[0]))
    conflict["turns"][0]["text"] = "tampered replay with different content"
    malformed = [{"call_id": f"bad-{i}", "turns": "not-a-list"} for i in range(5)] + [
        {"call_id": "bad-naive-ts", "agent_id": "x", "started_at": "2026-11-03T22:00:00",
         "customer_tz": "Asia/Kolkata", "purpose": "collections", "turns": [{"speaker": "agent", "text": "hi"}]},
        ["not", "an", "object"], {"call_id": "bad-tz", "agent_id": "x", "started_at": "2026-11-03T10:00:00+05:30",
                                  "customer_tz": "Mars/Olympus", "purpose": "sales", "turns": [{"speaker": "agent", "text": "hi"}]},
    ]
    stream = oos_calls + dupes + malformed
    rng.shuffle(stream)
    stream.append(conflict)  # a tampered replay of an already-audited call_id

    t = time.perf_counter()
    ind_rep = run_pipeline(ind_calls, workers=workers, policy_path=a.policy, model_path=a.model)
    oos_rep = run_pipeline(stream, workers=workers, policy_path=a.policy, model_path=a.model)
    print(f"[voiceguard] audited {len(ind_rep.results) + len(oos_rep.results)} calls in {time.perf_counter() - t:.1f}s")

    ind_ev = evaluate(ind_rep.results, ind_labels)
    oos_ev = evaluate(oos_rep.results, oos_labels)
    _print_table("IN-DISTRIBUTION", ind_ev)
    _print_table("OUT-OF-SAMPLE ADVERSARIAL (held-out phrasing, ASR noise, tz tricks, hard negatives)", oos_ev)

    malformed_ids = {r["call_id"] for r in oos_rep.results if r["call_id"].startswith(("bad-", "<invalid>"))}
    malformed_review = sum(1 for r in oos_rep.results
                           if r["call_id"] in malformed_ids and r["verdict"] == "REVIEW" and r["errors"])
    integrity = {
        "duplicates_injected": len(dupes) + 1,
        "duplicates_dropped": oos_rep.duplicates,
        "conflicts": oos_rep.conflicts,
        "malformed_injected": len(malformed),
        "malformed_review": malformed_review,
        "exactly_once": len(oos_rep.results) == len({r["call_id"] for r in oos_rep.results}) == len(oos_calls) + len(malformed),
    }
    print(f"\n[pipeline] duplicates dropped {integrity['duplicates_dropped']}, conflicts dead-lettered "
          f"{len(integrity['conflicts'])}, malformed->REVIEW {malformed_review}/{len(malformed)}, "
          f"exactly-once={integrity['exactly_once']}")

    # 2. throughput benchmark
    bench_calls = [c for c, _ in generate(a.bench, seed=a.seed + 2000, split="heldout", adversarial=True)]
    brep = run_pipeline(bench_calls, workers=workers, policy_path=a.policy, model_path=a.model)
    cps = brep.throughput
    bench = {"calls": len(bench_calls), "workers": workers, "wall_s": round(brep.wall_s, 2),
             "calls_per_s": round(cps, 1), "daily_capacity": int(cps * 86400),
             "headroom_x": round(cps * 86400 / 100_000, 1), "latency_ms": latency(brep.results),
             "note": "wall time includes worker process start-up"}
    print(f"[bench] {len(bench_calls)} calls in {brep.wall_s:.1f}s -> {cps:.0f} calls/s "
          f"(~{bench['daily_capacity']:,}/day, {bench['headroom_x']:.0f}x the 100k/day target); "
          f"latency ms {bench['latency_ms']}")

    # 3. calibration on held-out families (utterance level)
    X, y = corpus.build("heldout", seed=a.seed)
    P = model.score([norm_text(x) for x in X])
    lab_idx = {"THREAT": 0, "PROMISE": 1, "ABUSE": 2}
    probs, truth = [], []
    for row, lbl in zip(P, y):
        for lab, c in lab_idx.items():
            probs.append(row[c])
            truth.append(1.0 if lbl == lab else 0.0)
    e, table = ece(np.array(probs), np.array(truth))
    print(f"[calibration] held-out ECE = {e}")

    fleet = fleet_monitor(ind_rep.results + [r for r in oos_rep.results if not r["call_id"].startswith(("bad-", "<"))])
    for r in fleet:
        print(f"[fleet] {r['agent_id']:20s} rate={r['rate']:.3f} ci95={r['ci95']} {r['status']}")

    metrics = {
        "environment": _env(workers), "policy_version": f"{policy.version}@{policy.digest}",
        "model_version": model.version, "seed": a.seed,
        "in_distribution": ind_ev, "out_of_sample_adversarial": oos_ev, "throughput": bench,
        "pipeline_integrity": integrity, "calibration": {"ece": e, "reliability": table}, "fleet": fleet,
        "total_runtime_s": round(time.perf_counter() - t_start, 1),
    }
    sample = sorted((r for r in oos_rep.results if r["verdict"] != "PASS" and r["violations"]),
                    key=lambda r: (-r["risk_score"], r["call_id"]))[:25]
    write_all(out, metrics, sample)
    with open(out / "audit_results.jsonl", "w", encoding="utf-8") as f:
        for r in oos_rep.results:
            f.write(json.dumps(r) + "\n")
    print(f"\n[voiceguard] reports written to {out}/ (dashboard.html, summary.md, metrics.json, audit_results.jsonl)")
    print(f"[voiceguard] total runtime {metrics['total_runtime_s']}s")
    if a.strict:
        ok = (oos_ev["deterministic"]["recall"] >= 0.99 and ind_ev["deterministic"]["precision"] >= 0.99
              and integrity["exactly_once"] and malformed_review == len(malformed))
        print(f"[voiceguard] strict gate: {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0


def cmd_audit(a: argparse.Namespace) -> int:
    def records():
        with open(a.input, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        yield {"call_id": None, "_raw": line[:200]}

    rep = run_pipeline(records(), workers=a.workers, policy_path=a.policy, model_path=a.model)
    out = open(a.output, "w", encoding="utf-8") if a.output != "-" else sys.stdout
    for r in rep.results:
        out.write(json.dumps(r) + "\n")
    counts = {v: sum(1 for r in rep.results if r["verdict"] == v) for v in ("PASS", "REVIEW", "BLOCK")}
    print(f"[voiceguard] {len(rep.results)} audited, {rep.duplicates} duplicates dropped, "
          f"{len(rep.conflicts)} conflicts, verdicts {counts}, {rep.throughput:.0f} calls/s", file=sys.stderr)
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    write_jsonl(a.out, a.n, a.seed, "heldout" if a.adversarial else "train", a.adversarial, not a.no_labels)
    print(f"wrote {a.n} calls to {a.out}")
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    m = train()
    p = m.save(Path(a.model) if a.model else DEFAULT_MODEL_PATH)
    print(f"trained {m.version} -> {p}")
    return 0


def cmd_tune(a: argparse.Namespace) -> int:
    from .tune import recommend
    print(json.dumps(recommend(a.precision, a.recall), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voiceguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default=None, help="policy YAML (default config/policies.yaml)")
    ap.add_argument("--model", default=None, help="semantic model path (default models/semantic.pkl)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--calls", type=int, default=4000, help="calls per evaluation set")
    r.add_argument("--bench", type=int, default=20000, help="calls for the throughput benchmark")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=0)
    r.add_argument("--out", default="reports")
    r.add_argument("--strict", action="store_true", help="non-zero exit if safety gates fail")
    au = sub.add_parser("audit")
    au.add_argument("--input", required=True)
    au.add_argument("--output", default="-")
    au.add_argument("--workers", type=int, default=0)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=100)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="data/sample_calls.jsonl")
    g.add_argument("--adversarial", action="store_true")
    g.add_argument("--no-labels", action="store_true")
    sub.add_parser("train")
    t = sub.add_parser("tune")
    t.add_argument("--precision", type=float, default=0.9)
    t.add_argument("--recall", type=float, default=0.85)
    a = ap.parse_args(argv)
    if getattr(a, "workers", None) == 0:
        a.workers = None
    return {"run": cmd_run, "audit": cmd_audit, "generate": cmd_generate, "train": cmd_train,
            "tune": cmd_tune}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
