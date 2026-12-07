"""Production model: spoiler probability + rating (1-10) for an English movie review.

TF-IDF (word 1-2 grams) + logistic regression. Chosen because it was the strongest model in the
experiments (results_v3, 150k: AUC 0.758 / AP 0.564 / rating MAE 1.21, vs. best neural BiLSTM
0.754 / 0.552 / 1.20) while being small, CPU-only and fast. `train.py` re-checks this claim on the
200k split against every other model before saving.
"""
from __future__ import annotations

import html
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

FORMAT_VERSION = 1
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
KEYWORD_RE = re.compile(r"(?i)\bspoilers?\b")


def clean_text(text) -> str:
    """Same cleaning as the research pipeline (src/data.py): HTML entities/tags removed, whitespace collapsed."""
    text = html.unescape("" if text is None else str(text))
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", text)).strip()


def prepare(texts: Sequence, mask_keyword: bool) -> List[str]:
    out = [clean_text(t) for t in texts]
    return [KEYWORD_RE.sub(" ", t) for t in out] if mask_keyword else out


@dataclass
class Config:
    ngram_max: int = 2
    min_df: int = 3
    max_features: int = 300_000
    mask_keyword: bool = False   # True = the word "spoiler(s)" is ignored (robust to "no spoilers here" baits)
    spoiler_C: float = 4.0
    rating_C: float = 4.0
    max_iter: int = 300


def make_vectorizer(cfg: Config) -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, cfg.ngram_max), min_df=cfg.min_df, max_features=cfg.max_features,
                           sublinear_tf=True, dtype=np.float32)


def fit_spoiler(X, y, C: float, max_iter: int) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter).fit(X, y)


def fit_rating(X, r, C: float, max_iter: int) -> LogisticRegression:
    return LogisticRegression(C=C, max_iter=max_iter).fit(X, r)


def decode_rating(probs: np.ndarray, classes, how: str) -> np.ndarray:
    """argmax = most likely rating; median = median of the predicted distribution (minimises absolute error)."""
    if how == "median":
        idx = (np.cumsum(probs, 1) < 0.5).sum(1).clip(max=len(classes) - 1)
    elif how == "argmax":
        idx = probs.argmax(1)
    else:
        raise ValueError(how)
    return np.asarray(classes)[idx]


def choose_threshold(y, p, target_precision: Optional[float] = None):
    """Pick the decision threshold on VALIDATION data.
    target_precision given -> highest recall whose precision >= target; otherwise max F1."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    if target_precision is not None:
        ok = np.where(prec >= target_precision)[0]
        if len(ok):
            i = ok[np.argmax(rec[ok])]
            return float(thr[i]), {"rule": f"precision>={target_precision}", "achievable": True,
                                   "val_precision": float(prec[i]), "val_recall": float(rec[i])}
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.argmax(f1))
    return float(thr[i]), {"rule": "max_f1", "achievable": target_precision is None,
                           "val_precision": float(prec[i]), "val_recall": float(rec[i]), "val_f1": float(f1[i])}


def spoiler_metrics(y, p, threshold: float) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= threshold).astype(int)
    two = len(set(y.tolist())) == 2
    return {"auc": float(roc_auc_score(y, p)) if two else float("nan"),
            "ap": float(average_precision_score(y, p)) if two else float("nan"),
            "threshold": float(threshold),
            "precision": float(precision_score(y, yhat, zero_division=0)),
            "recall": float(recall_score(y, yhat, zero_division=0)),
            "f1": float(f1_score(y, yhat, zero_division=0)),
            "flagged_rate": float(yhat.mean()), "n": int(len(y)), "positive_rate": float(y.mean())}


def rating_metrics(r, r_hat) -> Dict[str, float]:
    e = np.abs(np.asarray(r_hat, dtype=float) - np.asarray(r, dtype=float))
    return {"mae": float(e.mean()), "rmse": float(math.sqrt((e ** 2).mean())),
            "within1": float((e <= 1).mean()), "exact": float((e == 0).mean())}


def operating_points(y_val, p_val, y_test, p_test, targets=(0.6, 0.7, 0.8, 0.9)) -> List[dict]:
    """Threshold chosen on validation for each target precision, then measured on test."""
    rows = []
    for t in targets:
        thr, info = choose_threshold(y_val, p_val, t)
        if not info["achievable"]:
            rows.append({"target_precision": t, "achievable": False})
            continue
        m = spoiler_metrics(y_test, p_test, thr)
        rows.append({"target_precision": t, "achievable": True, "threshold": thr, "test_precision": m["precision"],
                     "test_recall": m["recall"], "flagged_rate": m["flagged_rate"]})
    return rows


# Small hand-written probe set: illustrative sanity check, not statistical evidence.
PROBES = [
    ("olay (kelimesiz)", "At the end of the film the main character dies."),
    ("olay (kelimesiz)", "It turns out his brother was the murderer all along."),
    ("olay (kelimesiz)", "She wakes up and realizes the whole story was only a dream."),
    ("olay (kelimesiz)", "We find out that he had been dead the entire time."),
    ("gorus", "Great acting and beautiful cinematography, I loved the soundtrack."),
    ("gorus", "A fun film with strong performances and a lot of humor."),
    ("gorus", "Boring script and wooden dialogue, a waste of two hours."),
    ("tuzak (kelime var, zararsiz)", "No spoilers here, just a really great movie and I loved the acting."),
    ("tuzak (kelime var, zararsiz)", "Spoiler alert: I think this film has wonderful music and a great cast."),
    ("tuzak (kelime var, zararsiz)", "I will not give any spoilers, but the cinematography is gorgeous."),
]


def probe_scores(score_fn: Callable[[List[str]], np.ndarray]) -> Dict[str, float]:
    kinds, texts = zip(*PROBES)
    p = np.asarray(score_fn(list(texts)))
    out: Dict[str, List[float]] = {}
    for k, v in zip(kinds, p):
        out.setdefault(k, []).append(float(v))
    return {k: float(np.mean(v)) for k, v in out.items()}


class SpoilerDetector:
    def __init__(self, config: Config, vectorizer, spoiler_clf, rating_clf, threshold: float = 0.5,
                 rating_decode: str = "argmax", meta: Optional[dict] = None):
        self.config, self.vectorizer = config, vectorizer
        self.spoiler_clf, self.rating_clf = spoiler_clf, rating_clf
        self.threshold, self.rating_decode = float(threshold), rating_decode
        self.meta = meta or {}
        self._tok = None

    # ---------------------------------------------------------------- training
    @classmethod
    def train(cls, texts, is_spoiler, rating, config: Optional[Config] = None) -> "SpoilerDetector":
        cfg = config or Config()
        vec = make_vectorizer(cfg)
        X = vec.fit_transform(prepare(texts, cfg.mask_keyword))
        det = cls(cfg, vec, fit_spoiler(X, np.asarray(is_spoiler).astype(int), cfg.spoiler_C, cfg.max_iter),
                  fit_rating(X, np.asarray(rating).astype(int), cfg.rating_C, cfg.max_iter))
        det.meta.update({"n_train": len(texts), "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        return det

    def calibrate(self, texts, is_spoiler, rating, target_precision: Optional[float] = None) -> dict:
        """Choose threshold and rating decoding on VALIDATION data (never on test)."""
        p, rp = self.proba(texts)
        self.threshold, info = choose_threshold(np.asarray(is_spoiler).astype(int), p, target_precision)
        maes = {h: rating_metrics(rating, decode_rating(rp, self.rating_clf.classes_, h))["mae"] for h in ("argmax", "median")}
        self.rating_decode = min(maes, key=maes.get)
        info.update({"threshold": self.threshold, "rating_decode": self.rating_decode, "val_mae_by_decode": maes})
        self.meta["calibration"] = info
        return info

    # ---------------------------------------------------------------- inference
    def _X(self, texts):
        return self.vectorizer.transform(prepare(texts, self.config.mask_keyword))

    def proba(self, texts):
        X = self._X(texts)
        return self.spoiler_clf.predict_proba(X)[:, 1], self.rating_clf.predict_proba(X)

    def spoiler_proba(self, texts) -> np.ndarray:
        return self.spoiler_clf.predict_proba(self._X(texts))[:, 1]

    def warnings_for(self, text: str) -> List[str]:
        if self._tok is None:
            self._tok = self.vectorizer.build_tokenizer()
        t = clean_text(text)
        if not t:
            return ["bos_metin"]
        toks = self._tok(t.lower())
        w = []
        if len(toks) < 5:
            w.append("cok_kisa")
        if toks:
            cov = sum(tk in self.vectorizer.vocabulary_ for tk in toks) / len(toks)
            if cov < 0.5:
                w.append("dusuk_kelime_kapsami (Ingilizce olmayabilir)")
        return w

    def predict(self, texts: Sequence[str], threshold: Optional[float] = None) -> List[dict]:
        texts = ["" if t is None else str(t) for t in texts]
        if not texts:
            return []
        thr = self.threshold if threshold is None else float(threshold)
        p, rp = self.proba(texts)
        classes = self.rating_clf.classes_
        r = decode_rating(rp, classes, self.rating_decode)
        exp = rp @ np.asarray(classes, dtype=float)
        return [{"spoiler_probability": round(float(p[i]), 4), "is_spoiler": bool(p[i] >= thr),
                 "rating": int(r[i]), "rating_expected": round(float(exp[i]), 2),
                 "warnings": self.warnings_for(texts[i])} for i in range(len(texts))]

    def evaluate(self, texts, is_spoiler=None, rating=None) -> dict:
        p, rp = self.proba(texts)
        out = {}
        if is_spoiler is not None:
            out["spoiler"] = spoiler_metrics(np.asarray(is_spoiler).astype(int), p, self.threshold)
        if rating is not None:
            out["rating"] = rating_metrics(rating, decode_rating(rp, self.rating_clf.classes_, self.rating_decode))
        return out

    # ---------------------------------------------------------------- persistence
    def save(self, path: str) -> str:
        if os.path.isdir(path) or not path.endswith(".joblib"):
            os.makedirs(path, exist_ok=True)
            path = os.path.join(path, "model.joblib")
        try:  # the list of pruned terms is large and not needed for inference
            self.vectorizer.stop_words_ = None
        except Exception:
            pass
        self._tok = None
        joblib.dump({"format": FORMAT_VERSION, "config": asdict(self.config), "detector": self}, path, compress=3)
        return path

    @classmethod
    def load(cls, path: str) -> "SpoilerDetector":
        if os.path.isdir(path):
            path = os.path.join(path, "model.joblib")
        obj = joblib.load(path)
        if not isinstance(obj, dict) or obj.get("format") != FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported model file (expected format {FORMAT_VERSION})")
        return obj["detector"]
