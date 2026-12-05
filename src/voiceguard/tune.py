"""Pick semantic thresholds from GROUPED out-of-fold predictions on TRAIN
families only (held-out families are never used for any tuning).

flag threshold   = lowest t with OOF precision >= target_precision
review threshold = highest t with OOF recall    >= target_recall
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from . import corpus
from .detectors.semantic import LEXICON, LEXICON_CONF, SemanticModel, train_on
from .detectors.base import negated
from .normalize import norm_text

LABELS = ("THREAT", "PROMISE", "ABUSE")


def oof_scores(seed: int = 13, n_splits: int = 4):
    X, y, g = corpus.build("train", seed=seed, with_groups=True)
    Xn = np.array([norm_text(x) for x in X], dtype=object)
    y = np.array(y)
    P = np.zeros((len(X), 3))
    for tr, te in StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(Xn, y, g):
        m = train_on(list(Xn[tr]), list(y[tr]), [g[i] for i in tr], seed)
        P[te] = m.score(list(Xn[te]))
    return P, y


def recommend(target_precision: float = 0.9, target_recall: float = 0.9, seed: int = 13) -> dict:
    P, y = oof_scores(seed)
    pos = np.concatenate([P[:, c][y == l] for c, l in enumerate(LABELS)])
    s = P.max(axis=1)
    is_pos = y != "CLEAN"
    grid = np.round(np.arange(0.2, 0.96, 0.01), 2)
    flag = next((t for t in grid if (s >= t).sum() and (is_pos & (s >= t)).sum() / (s >= t).sum() >= target_precision), 0.5)
    review = max((t for t in grid if (pos >= t).mean() >= target_recall), default=0.3)
    review = min(review, flag)
    prec = (is_pos & (s >= flag)).sum() / max((s >= flag).sum(), 1)
    rec_flag = (pos >= flag).mean()
    rec_review = (pos >= review).mean()
    clean_review_rate = ((~is_pos) & (s >= review)).sum() / max((~is_pos).sum(), 1)
    return {"flag_threshold": float(flag), "review_threshold": float(review),
            "oof_precision_at_flag": round(float(prec), 3), "oof_recall_at_flag": round(float(rec_flag), 3),
            "oof_recall_at_review": round(float(rec_review), 3), "oof_clean_review_rate": round(float(clean_review_rate), 3)}


if __name__ == "__main__":
    import json
    print(json.dumps(recommend(), indent=2))
