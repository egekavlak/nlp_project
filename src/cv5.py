"""5-fold stratified cross-validation on the 40k subset (same subset as the main experiments).

Each fold: test = one fold (8,000 reviews); the other 4 folds are split 85/15 into train/validation
(validation is used for early stopping and for the F1-optimal threshold, never the test fold).
Vocabulary and Word2Vec/GloVe matrix are rebuilt from the fold's training data only.

    python src/cv5.py --model bilstm_attn          # one neural model, 5 folds
    python src/cv5.py --model tfidf                # TF-IDF + logistic regression baseline
    python src/cv5.py --summary                    # table over all finished folds -> results_cv5/
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402
from data import Vocab, clean_text, make_loaders, tokenize  # noqa: E402
from embeddings import build_matrix  # noqa: E402
from evalkit import best_threshold, rating_metrics, spoiler_metrics  # noqa: E402
from models import MODELS  # noqa: E402

NAMES = {"mlp": "MLP", "bilstm": "BiLSTM", "bilstm_attn": "BiLSTM+Attention",
         "transformer": "Transformer", "tfidf": "TF-IDF + LR"}


def load_subset(path, n_samples, seed):
    """Same 40k spoiler-stratified subset as data.load_splits (identical sampling call)."""
    df = pd.read_json(path, lines=True)
    df = df[["review_text", "is_spoiler", "rating"]].dropna(subset=["rating", "review_text"])
    df["rating"] = df["rating"].astype(int).clip(1, 10)
    df["is_spoiler"] = df["is_spoiler"].astype(int)
    if n_samples and len(df) > n_samples:
        df, _ = train_test_split(df, train_size=n_samples, stratify=df["is_spoiler"], random_state=seed)
    df = df.drop(columns="review_text").assign(text=df["review_text"].map(clean_text))
    df["tokens"] = df["text"].map(tokenize)
    return df.reset_index(drop=True)


def all_metrics(ys, p, thr, yr, r):
    s = spoiler_metrics(ys, p, thr)
    s["accuracy"] = float(((p >= thr).astype(int) == ys).mean())
    s["threshold"] = thr
    s["cm"] = confusion_matrix(ys, (p >= thr).astype(int), labels=[0, 1]).tolist()
    return {"spoiler": s, "rating": rating_metrics(yr, r)}


def run_neural(a, tr, va, te, fold):
    T.set_seed(a.seed + fold)
    device = T.get_device()
    vocab = Vocab(tr["tokens"])
    _, (tr_l, va_l, te_l) = make_loaders(tr, va, te, vocab, a.max_len, a.batch_size)
    emb = build_matrix(vocab, a.embedding, 100, tr["tokens"], a.glove)
    model = MODELS[a.model](emb).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    pf = float(tr["is_spoiler"].mean())
    pos_weight = torch.tensor((1 - pf) / pf, device=device)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        for ids, lens, ys, yr in tr_l:
            ids, ys, yr = ids.to(device), ys.to(device), yr.to(device)
            s, r, _ = model(ids, lens)
            loss, _, _ = T.compute_loss(s, r, ys, yr, pos_weight, a.lam)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for ids, lens, ys, yr in va_l:
                ids, ys, yr = ids.to(device), ys.to(device), yr.to(device)
                s, r, _ = model(ids, lens)
                vt += T.compute_loss(s, r, ys, yr, pos_weight, a.lam)[0].item() * len(ys)
                vn += len(ys)
        hist.append(vt / vn)
        print(f"  fold {fold} epoch {ep:02d} val {vt / vn:.4f}", flush=True)
        if vt / vn < best:
            best, bad = vt / vn, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    pt, pv = T.predict(model, te_l, device), T.predict(model, va_l, device)
    return pt["p"], pt["r"] + 1, pv["p"], hist


def run_tfidf(tr, va, te, n_samples):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    # same settings as src/baselines.py; C values = the ones selected on validation there (results_v2/baselines.json).
    # Used for all subset sizes (the 150k CV results were produced with these values).
    c_sp, it_sp, c_rt, it_rt = 1.0, 2000, 100.0, 3000
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    Xtr, Xva, Xte = vec.fit_transform(tr["text"]), vec.transform(va["text"]), vec.transform(te["text"])
    print(f"   tfidf features {Xtr.shape[1]} ({time.time() - t0:.0f}s)", flush=True)
    sp = LogisticRegression(C=c_sp, max_iter=it_sp, class_weight="balanced").fit(Xtr, tr["is_spoiler"])
    print(f"   spoiler LR done ({time.time() - t0:.0f}s)", flush=True)
    rt = LogisticRegression(C=c_rt, max_iter=it_rt).fit(Xtr, tr["rating"])
    print(f"   rating LR done ({time.time() - t0:.0f}s)", flush=True)
    return sp.predict_proba(Xte)[:, 1], rt.predict(Xte), sp.predict_proba(Xva)[:, 1], []


def summary(out):
    rows = []
    for f in sorted(glob.glob(f"{out}/*_fold*.json")):
        d = json.load(open(f))
        s, r = d["metrics"]["spoiler"], d["metrics"]["rating"]
        rows.append({"model": d["model"], "fold": d["fold"], "accuracy": s["accuracy"],
                     "precision": s["precision"], "recall": s["recall"], "f1": s["f1"], "auc": s["auc"],
                     "ap": s["ap"], "mae": r["mae"], "within1": r["within1"], "rating_acc": r["acc"]})
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/cv5_folds.csv", index=False)
    cols = ["accuracy", "precision", "recall", "f1", "auc", "mae", "within1"]
    agg = df.groupby("model")[cols].agg(["mean", "std"])
    nfold = df.groupby("model")["fold"].count()
    print(df.round(4).to_string(index=False))
    print(agg.round(4).to_string())
    order = [m for m in ["tfidf", "mlp", "bilstm", "bilstm_attn", "transformer"] if m in agg.index]
    lines = []
    for m in order:
        cells = [f"{agg.loc[m, (c, 'mean')]:.3f} $\\pm$ {agg.loc[m, (c, 'std')]:.3f}" for c in cols]
        flag = "" if nfold[m] == 5 else f" ({nfold[m]} folds)"
        lines.append(f"{NAMES[m]}{flag} & " + " & ".join(cells) + r" \\")
    with open(f"{out}/cv5_table.tex", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    # per-fold F1/AUC rows for the fold-wise table
    per = []
    for m in order:
        sub = df[df.model == m].sort_values("fold")
        per.append(f"{NAMES[m]} & " + " & ".join(f"{a:.3f}/{b:.3f}" for a, b in zip(sub.f1, sub.auc)) + r" \\")
    with open(f"{out}/cv5_folds_table.tex", "w") as fh:
        fh.write("\n".join(per) + "\n")
    print(f"wrote {out}/cv5_table.tex, {out}/cv5_folds_table.tex, {out}/cv5_folds.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS) + ["tfidf"])
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--embedding", default="glove", choices=["glove", "w2v", "random"])
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--glove", default="data/glove.6B.100d.txt")
    ap.add_argument("--n-samples", type=int, default=40000)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default="results_cv5")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        return summary(a.out)
    t0 = time.time()
    print(f"loading {a.n_samples} reviews ...", flush=True)
    df = load_subset(a.data, a.n_samples, a.seed)
    print(f"loaded {len(df)} reviews ({time.time() - t0:.0f}s)", flush=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=a.seed)
    for fold, (trv_idx, te_idx) in enumerate(skf.split(df, df["is_spoiler"])):
        if str(fold) not in a.folds.split(","):
            continue
        path = f"{a.out}/{a.model}_fold{fold}.json"
        if os.path.exists(path):
            print("skip (done)", path)
            continue
        trv, te = df.iloc[trv_idx], df.iloc[te_idx].reset_index(drop=True)
        tr, va = train_test_split(trv, test_size=0.15, stratify=trv["is_spoiler"], random_state=a.seed)
        tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
        print(f"== {a.model} fold {fold}: train {len(tr)} val {len(va)} test {len(te)}", flush=True)
        t0 = time.time()
        p, r, pv, hist = run_tfidf(tr, va, te, a.n_samples) if a.model == "tfidf" else run_neural(a, tr, va, te, fold)
        thr = best_threshold(va["is_spoiler"].values, pv)
        m = all_metrics(te["is_spoiler"].values, p, thr, te["rating"].values, r)
        m05 = all_metrics(te["is_spoiler"].values, p, 0.5, te["rating"].values, r)
        res = {"model": a.model, "fold": fold, "sizes": [len(tr), len(va), len(te)], "metrics": m,
               "metrics_thr05": m05, "val_loss": hist, "time_s": time.time() - t0, "args": vars(a)}
        json.dump(res, open(path, "w"), indent=1)
        np.savez(f"{a.out}/{a.model}_fold{fold}_pred.npz", p=p, r=r, ys=te["is_spoiler"].values,
                 yr=te["rating"].values)
        print(f"   F1 {m['spoiler']['f1']:.3f} AUC {m['spoiler']['auc']:.3f} MAE {m['rating']['mae']:.2f} "
              f"({res['time_s']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
