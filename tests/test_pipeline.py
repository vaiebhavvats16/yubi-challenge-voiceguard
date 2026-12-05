"""Pipeline concurrency invariants: effectively-once, order/worker independence,
crash recovery, conflicting replays, back-pressure."""
import copy
import random

import pytest

from voiceguard.models import content_hash
from voiceguard.pipeline import Ledger, run_pipeline
from voiceguard.synth import generate

CALLS = [c for c, _ in generate(300, seed=5, split="heldout", adversarial=True)]


def strip(results):
    return [{k: v for k, v in r.items() if k != "latency_ms"} for r in results]


def test_duplicates_are_audited_once(auditor):
    stream = CALLS + random.Random(1).sample(CALLS, 100)
    rep = run_pipeline(stream, workers=1, auditor=auditor)
    assert len(rep.results) == len(CALLS) == len({r["call_id"] for r in rep.results})
    assert rep.duplicates == 100 and rep.retried == 0


def test_conflicting_replay_is_dead_lettered_not_overwritten(auditor):
    tampered = copy.deepcopy(CALLS[0])
    tampered["turns"][0]["text"] = "different content"
    rep = run_pipeline(CALLS[:10] + [tampered], workers=1, auditor=auditor)
    assert rep.conflicts == [CALLS[0]["call_id"]] and len(rep.results) == 10


def test_order_independence(auditor):
    a = run_pipeline(CALLS, workers=1, auditor=auditor)
    shuffled = CALLS[:]
    random.Random(3).shuffle(shuffled)
    b = run_pipeline(shuffled, workers=1, auditor=auditor)
    assert strip(a.results) == strip(b.results)


@pytest.mark.slow
def test_parallel_equals_sequential(auditor):
    seq = run_pipeline(CALLS, workers=1, auditor=auditor)
    par = run_pipeline(CALLS + CALLS[:50], workers=2, batch_size=16)
    assert strip(seq.results) == strip(par.results)
    assert par.duplicates == 50


def test_crash_recovery_is_effectively_once(auditor, tmp_path):
    db = str(tmp_path / "ledger.db")
    led = Ledger(db)
    # simulate a crash: 20 calls claimed but never committed
    for c in CALLS[:20]:
        assert led.claim(c["call_id"], content_hash(c)) == "new"
    led.flush()
    led2 = Ledger(db)  # restart = new run id
    rep = run_pipeline(CALLS[:50], workers=1, ledger=led2, auditor=auditor)
    assert rep.retried == 20 and len(rep.results) == 50
    # a third run sees everything done: zero re-audits
    rep3 = run_pipeline(CALLS[:50], workers=1, ledger=Ledger(db), auditor=auditor)
    assert rep3.results == [] and rep3.duplicates == 50


def test_ledger_commit_is_conditional():
    led = Ledger()
    led.claim("c1", "h")
    assert led.commit("c1", {"v": 1}) is True
    assert led.commit("c1", {"v": 2}) is False  # second commit can never overwrite
    assert led.count("done") == 1


def test_malformed_records_do_not_stop_the_stream(auditor):
    stream = [CALLS[0], "garbage", None, {"call_id": "x"}, CALLS[1]]
    rep = run_pipeline(stream, workers=1, auditor=auditor)
    by = {r["call_id"]: r for r in rep.results}
    assert len(rep.results) == 5
    assert by["x"]["verdict"] == "REVIEW"
    assert sum(1 for r in rep.results if r["call_id"].startswith("<invalid>")) == 2
