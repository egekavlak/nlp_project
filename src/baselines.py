"""Leakage audit + classical baselines on the exact same split as the neural runs.

    python src/baselines.py [--split-seed 42] [--out results_v2]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.insert(0, os.path.dirname(__file__))
from data import load_splits  # noqa: E402
from evalkit import best_threshold, rating_metrics, spoiler_metrics  # noqa: E402


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--n-samples", type=int, default=40000)
    ap.add_argument("--out", default="results_v2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr, va, te = load_splits(a.data, a.n_samples, a.split_seed)
    rep = {"sizes": [len(tr), len(va), len(te)]}

    # ---------- leakage audit ----------
    ntr = tr["text"].map(norm)
    trset = set(ntr)
    leak = {}
    for nm, d in (("val", va), ("test", te)):
        nd = d["text"].map(norm)
        leak[nm] = {"exact_dup_in_train": int(nd.isin(trset).sum()), "n": len(d),
                    "dup_within_split": int(nd.duplicated().sum())}
    leak["train_dup_within_split"] = int(ntr.duplicated().sum())
    # near duplicates: cosine > 0.9 on word tf-idf
    vec0 = TfidfVectorizer(min_df=2, sublinear_tf=True).fit(tr["text"])
    Xtr0, Xte0 = vec0.transform(tr["text"]), vec0.transform(te["text"])
    sims = np.zeros(len(te))
    for i in range(0, len(te), 500):
        sims[i:i + 500] = (Xte0[i:i + 500] @ Xtr0.T).max(axis=1).toarray().ravel()
    leak["test_near_dup_gt0.9"] = int((sims > 0.9).sum())
    leak["test_near_dup_gt0.8"] = int((sims > 0.8).sum())
    rep["leakage"] = leak
    rep["label_balance"] = {"spoiler_rate": [float(d["is_spoiler"].mean()) for d in (tr, va, te)],
                            "rating_dist_test": np.bincount(te["rating"], minlength=11)[1:].tolist()}
    print(json.dumps(rep, indent=1))

    ys_va, ys_te = va["is_spoiler"].values, te["is_spoiler"].values
    yr_te = te["rating"].values - 1
    out, preds = {}, {}

    def add_spoiler(name, p_va, p_te):
        thr = best_threshold(ys_va, p_va)
        out.setdefault(name, {})["spoiler"] = {
            "thr_0.5": spoiler_metrics(ys_te, p_te, 0.5),
            "thr_val": {**spoiler_metrics(ys_te, p_te, thr), "threshold": thr}}
        preds.setdefault(name, {}).update(p=p_te, val_p=p_va, thr=thr)

    def add_rating(name, r_te):
        out.setdefault(name, {})["rating"] = rating_metrics(yr_te, r_te)
        preds.setdefault(name, {})["r"] = r_te

    rng = np.random.default_rng(0)
    prev = float(tr["is_spoiler"].mean())
    add_spoiler("always_spoiler", np.ones(len(va)), np.ones(len(te)))
    add_spoiler("random_prior", rng.random(len(va)), rng.random(len(te)))
    out["random_prior"]["spoiler"]["thr_0.5"] = spoiler_metrics(ys_te, rng.random(len(te)), 1 - prev)
    med = int(np.median(tr["rating"].values - 1))
    mode = int(np.bincount(tr["rating"].values - 1).argmax())
    add_rating("always_spoiler", np.full(len(te), med))  # rating half of the trivial baseline = train median
    out["trivial_median_rating"] = {"rating": rating_metrics(yr_te, np.full(len(te), med))}
    out["trivial_mode_rating"] = {"rating": rating_metrics(yr_te, np.full(len(te), mode))}

    # ---------- TF-IDF baselines (hyper-parameters picked on validation) ----------
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    Xtr, Xva, Xte = (vec.fit_transform(tr["text"]), vec.transform(va["text"]), vec.transform(te["text"]))
    best = None
    for C in (0.1, 0.3, 1, 3, 10):
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xtr, tr["is_spoiler"])
        pv = m.predict_proba(Xva)[:, 1]
        auc = spoiler_metrics(ys_va, pv, 0.5)["auc"]
        print(f"tfidf-LR spoiler C={C}: val AUC {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, C, pv, m.predict_proba(Xte)[:, 1])
    out["tfidf_lr"] = {"C_spoiler": best[1]}
    add_spoiler("tfidf_lr", best[2], best[3])

    best = None
    for C in (3, 10, 30, 100):
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, tr["rating"] - 1)
        mae = rating_metrics(va["rating"].values - 1, m.predict(Xva))["mae"]
        print(f"tfidf-LR rating C={C}: val MAE {mae:.3f}")
        if best is None or mae < best[0]:
            best = (mae, C, m.predict(Xte))
    out["tfidf_lr"]["C_rating"] = best[1]
    add_rating("tfidf_lr", best[2])
    best = None
    for al in (0.3, 1, 3, 10):
        m = Ridge(alpha=al).fit(Xtr, tr["rating"] - 1)
        r = lambda X: np.clip(np.rint(m.predict(X)), 0, 9)
        mae = rating_metrics(va["rating"].values - 1, r(Xva))["mae"]
        if best is None or mae < best[0]:
            best = (mae, al, r(Xte))
    out["tfidf_ridge"] = {"alpha": best[1], "rating": rating_metrics(yr_te, best[2])}

    rep["baselines"] = out
    json.dump(rep, open(f"{a.out}/baselines.json", "w"), indent=1, default=float)
    np.savez(f"{a.out}/baselines_pred.npz", ys=ys_te, yr=yr_te, val_ys=ys_va,
             **{f"{m}__{k}": v for m, d in preds.items() for k, v in d.items()})
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
