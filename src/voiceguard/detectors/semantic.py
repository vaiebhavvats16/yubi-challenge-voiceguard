"""Semantic policy classifier: threats/coercion, misleading promises, abuse.

Two layers, combined with max():
  1. Calibrated linear model on word + character n-grams of the NORMALISED
     text. Char n-grams give robustness to ASR noise and code-mixed Hinglish.
  2. A small, high-precision cue lexicon with negation handling. It is a
     backstop for the highest-severity cues, not the primary detector.

Outputs calibrated probabilities. [review, flag) goes to a human queue (or the
optional LLM judge); >= flag becomes a violation.
"""
from __future__ import annotations

import hashlib
import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline

from .. import corpus
from ..models import Violation
from ..normalize import norm_text
from .base import CallContext, negated

LABEL_TO_RULE = {
    "THREAT": "COERCIVE_OR_THREATENING_LANGUAGE",
    "PROMISE": "MISLEADING_PROMISE",
    "ABUSE": "ABUSIVE_LANGUAGE",
}
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "semantic.pkl"

LEXICON = {
    "THREAT": re.compile(
        r"\b(jail|arrest(ed)?|warrant|police (case|complaint|will|station)|criminal (case|complaint)|we know where you live|"
        r"(inform|tell|notify|call|contact|message)\w* (to )?(your|all your) (employer|boss|manager|office|colleagues|relatives|"
        r"neighbou?rs|family|wife|husband|parents|society))\b"
    ),
    "PROMISE": re.compile(
        r"\b(guarantee\w*|definitely|100 ?(percent|%)|pakka)\b.{0,50}\b(waive\w*|approv\w*|removed|written off|no impact|"
        r"not (be )?affected|returns?|maaf)\b|\b(waive\w*|approv\w*|written off|maaf)\b.{0,50}\b(guarantee\w*|pakka|100 ?(percent|%))\b"
    ),
    "ABUSE": re.compile(r"\b(idiot|stupid|moron|liar|shut up|useless|dumb|loser|pathetic|bewakoof|shameless)\b"),
}
LEXICON_CONF = 0.9


_NEG_WORDS = {"not", "never", "no", "dont", "don't", "won't", "cannot", "can't", "nobody", "nahi", "mat"}
_NEG_STOP = {"but", "if", "or", "otherwise", "warna", "unless", "until", "and"}


def mark_negation(text: str, scope: int = 4) -> str:
    """Classic negation scoping: tokens after a negator get a NEG_ prefix
    ("we will not contact your employer" -> "... not NEG_contact NEG_your
    NEG_employer"), so the linear model can tell a promise NOT to do
    something from a threat to do it."""
    out, left = [], 0
    for w in text.split():
        if w in _NEG_STOP:
            left = 0
            out.append(w)
        elif w in _NEG_WORDS:
            left = scope
            out.append(w)
        elif left > 0:
            out.append("NEG_" + w)
            left -= 1
        else:
            out.append(w)
    return " ".join(out)


def _features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                                 preprocessor=mark_negation, lowercase=False, token_pattern=r"(?u)\b[\w']+\b")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                 preprocessor=mark_negation, lowercase=False)),
    ])


def train(seed: int = 13) -> "SemanticModel":
    X, y, groups = corpus.build("train", seed=seed, with_groups=True)
    return train_on([norm_text(x) for x in X], y, groups, seed)


def train_on(Xn: list[str], y: list[str], groups: list[str], seed: int = 13) -> "SemanticModel":
    # Calibration folds are grouped by TEMPLATE: probabilities are fitted on
    # phrasings the base model never saw, so confidence reflects behaviour on
    # unseen wording instead of near-duplicates (which made it overconfident).
    folds = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed).split(Xn, y, groups))
    base = LogisticRegression(C=4.0, max_iter=3000, random_state=seed)
    clf = Pipeline([("feats", _features()),
                    ("cal", CalibratedClassifierCV(base, method="sigmoid", cv=folds))])
    clf.fit(Xn, y)
    digest = hashlib.sha256(pickle.dumps((Xn, y))).hexdigest()[:10]
    return SemanticModel(clf, version=f"sem-lr-cal-{digest}")


@dataclass
class SemanticModel:
    clf: Pipeline
    version: str

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        return path

    @staticmethod
    def load_or_train(path: Path = DEFAULT_MODEL_PATH) -> "SemanticModel":
        if path.exists():
            with open(path, "rb") as f:
                return pickle.load(f)
        m = train()
        try:
            m.save(path)
        except OSError:
            pass
        return m

    def ml_proba(self, norm_texts: list[str]) -> np.ndarray:
        """Return (n, 3) probabilities for THREAT, PROMISE, ABUSE."""
        if not norm_texts:
            return np.zeros((0, 3))
        P = self.clf.predict_proba(norm_texts)
        classes = list(self.clf.classes_)
        return np.stack([P[:, classes.index(lbl)] for lbl in ("THREAT", "PROMISE", "ABUSE")], axis=1)

    def score(self, norm_texts: list[str]) -> np.ndarray:
        P = self.ml_proba(norm_texts)
        for r, n in enumerate(norm_texts):
            for c, lbl in enumerate(("THREAT", "PROMISE", "ABUSE")):
                m = LEXICON[lbl].search(n)
                if m and not negated(n, m.start()):
                    P[r, c] = max(P[r, c], LEXICON_CONF)
        return P


def detect_semantic(ctx: CallContext, model: SemanticModel) -> tuple[list[Violation], list[str], list[tuple[int, str, float]]]:
    """Returns (violations, review_reasons, borderline[(turn, label, p)])."""
    idx = ctx.agent_idx
    if not idx:
        return [], [], []
    P = model.score([ctx.norm(i) for i in idx])
    viols, reasons, borderline = [], [], []
    for r, i in enumerate(idx):
        for c, lbl in enumerate(("THREAT", "PROMISE", "ABUSE")):
            p = float(P[r, c])
            if p >= ctx.policy.sem_flag:
                viols.append(ctx.violation(LABEL_TO_RULE[lbl], i, "semantic.lr+lexicon", ctx.call.turns[i].text, p))
            elif p >= ctx.policy.sem_review:
                borderline.append((i, lbl, p))
                reasons.append(f"SEMANTIC_UNCERTAIN:{LABEL_TO_RULE[lbl]}@turn{i}:p={p:.2f}")
    return viols, reasons, borderline
