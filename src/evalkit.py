"""Shared evaluation helpers: val-tuned threshold, spoiler/rating metrics, bootstrap CIs."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score


def best_threshold(ys, p):
    """F1-optimal threshold; call on VALIDATION data only."""
    prec, rec, thr = precision_recall_curve(ys, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.argmax(f1))])


def spoiler_metrics(ys, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (ys == 1)).sum())
    prec = tp / max(int(yhat.sum()), 1)
    rec = tp / max(int(ys.sum()), 1)
    return {"f1": f1_score(ys, yhat, zero_division=0), "precision": prec, "recall": rec,
            "auc": roc_auc_score(ys, p), "ap": average_precision_score(ys, p)}


def rating_metrics(yr, r):
    err = np.asarray(r, float) - np.asarray(yr, float)
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "within1": float((np.abs(err) <= 1).mean()), "acc": float((err == 0).mean())}


def fast_auc(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1
    return (rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fast_ap(y, p):
    o = np.argsort(-p, kind="stable")
    yy = y[o]
    tp = np.cumsum(yy)
    return float((tp / np.arange(1, len(yy) + 1))[yy == 1].mean())


def _stat(name, ys, p, thr, yr, r):
    if name == "auc":
        return fast_auc(ys, p)
    if name == "ap":
        return fast_ap(ys, p)
    if name == "f1":
        yhat = p >= thr
        tp = np.sum(yhat & (ys == 1))
        return float(2 * tp / max(yhat.sum() + ys.sum(), 1))
    err = np.asarray(r, float) - np.asarray(yr, float)
    return {"mae": np.abs(err).mean(), "within1": (np.abs(err) <= 1).mean(), "acc": (err == 0).mean(),
            "rmse": np.sqrt((err ** 2).mean())}[name]


def bootstrap(ys, yr, preds: dict, stats, thr: dict, n=2000, seed=0):
    """Paired bootstrap over test examples. preds = {model: (p, r)}. Returns
    {model: {stat: (point, lo, hi)}} and the resampled values for pairwise differences."""
    rng = np.random.default_rng(seed)
    N = len(ys)
    idx = rng.integers(0, N, size=(n, N))
    draws = {m: {s: np.empty(n) for s in stats} for m in preds}
    for b in range(n):
        i = idx[b]
        for m, (p, r) in preds.items():
            for s in stats:
                draws[m][s][b] = _stat(s, ys[i], p[i], thr[m], yr[i], r[i])
    out = {}
    for m, (p, r) in preds.items():
        out[m] = {s: (_stat(s, ys, p, thr[m], yr, r),
                      *np.percentile(draws[m][s], [2.5, 97.5])) for s in stats}
    return out, draws
