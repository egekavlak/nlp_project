"""Aggregate results_v2: seed mean±std, bootstrap CIs, paired comparisons, baselines.

    python src/aggregate_v2.py [--dir results_v2] [--boot 2000]
Writes results_v2/report.md and results_v2/report.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from evalkit import best_threshold, bootstrap  # noqa: E402

SP = ["f1", "auc", "ap"]
RT = ["mae", "within1", "acc"]
PAIRS = [
    ("bilstm_attn_glove_lam1", "mlp_glove_lam1", "attention BiLSTM vs MLP"),
    ("bilstm_attn_glove_lam1", "bilstm_glove_lam1", "attention vs plain BiLSTM"),
    ("transformer_glove_lam1", "mlp_glove_lam1", "Transformer vs MLP"),
    ("transformer_glove_lam1", "bilstm_attn_glove_lam1", "Transformer vs attention BiLSTM"),
    ("bilstm_glove_lam1", "mlp_glove_lam1", "BiLSTM vs MLP"),
    ("bilstm_attn_glove_lam1", "tfidf_lr", "attention BiLSTM vs TF-IDF+LR"),
    ("transformer_glove_lam1", "tfidf_lr", "Transformer vs TF-IDF+LR"),
    ("mlp_glove_lam1", "tfidf_lr", "MLP vs TF-IDF+LR"),
    ("bilstm_glove_lam1", "tfidf_lr", "BiLSTM vs TF-IDF+LR"),
    ("mlp_glove_lam1", "mlp_glove_lam0", "multi-task vs single-task (MLP)"),
    ("transformer_glove_lam1", "transformer_glove_lam0", "multi-task vs single-task (Transformer)"),
    ("bilstm_attn_glove_lam1", "bilstm_attn_glove_lam0", "multi-task vs single-task (BiLSTM+attn)"),
    ("mlp_glove_lam1", "mlp_w2v_lam1", "GloVe vs own Word2Vec (MLP)"),
    ("bilstm_glove_lam1", "bilstm_w2v_lam1", "GloVe vs own Word2Vec (BiLSTM)"),
]


def fmt(v, lo=None, hi=None, d=3):
    return f"{v:+.{d}f}" + (f" [{lo:+.{d}f}, {hi:+.{d}f}]" if lo is not None else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_v2")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    runs = defaultdict(dict)
    ys = yr = None
    for f in sorted(glob.glob(f"{a.dir}/*_s*_pred.npz")):
        m = re.match(r"(.*)_s(\d+)_pred\.npz", os.path.basename(f))
        cfg, seed = m.group(1), int(m.group(2))
        d = np.load(f)
        if "val_p" not in d.files:
            continue
        if ys is None:
            ys, yr = d["ys"], d["yr"]
        assert (d["ys"] == ys).all() and (d["yr"] == yr).all(), f"{f}: different test set!"
        runs[cfg][seed] = {k: d[k] for k in d.files}
    base = np.load(f"{a.dir}/baselines_pred.npz")
    assert (base["ys"] == ys).all(), "baselines use a different test set"
    print({c: sorted(s) for c, s in runs.items()})

    def build(sel):
        preds, thr, owner = {}, {}, {}
        for cfg, by_seed in runs.items():
            for s, d in by_seed.items():
                k = f"{cfg}@{s}"
                preds[k] = (d[f"{sel}p"], d[f"{sel}r"])
                thr[k] = best_threshold(d[f"{sel}val_ys"], d[f"{sel}val_p"])
                owner[k] = cfg
        preds["tfidf_lr"] = (base["tfidf_lr__p"], base["tfidf_lr__r"])
        thr["tfidf_lr"] = float(base["tfidf_lr__thr"])
        owner["tfidf_lr"] = "tfidf_lr"
        return preds, thr, owner

    report, md = {}, []
    for sel, title in (("", "checkpoint selected on total validation loss (headline)"),
                       ("sp_", "checkpoint selected on validation SPOILER loss (fair multi- vs single-task)")):
        preds, thr, owner = build(sel)
        stats = SP + RT
        print(f"bootstrap [{title}] with {len(preds)} models ...", flush=True)
        point, draws = bootstrap(ys, yr, preds, stats, thr, n=a.boot)
        cfgs = sorted(set(owner.values()))
        agg, cdraw = {}, {}
        for c in cfgs:
            ks = [k for k in preds if owner[k] == c]
            cdraw[c] = {s: np.mean([draws[k][s] for k in ks], axis=0) for s in stats}
            agg[c] = {"n_seeds": len(ks)}
            for s in stats:
                pv = np.array([point[k][s][0] for k in ks])
                lo, hi = np.percentile(cdraw[c][s], [2.5, 97.5])
                agg[c][s] = {"mean": float(pv.mean()), "seed_std": float(pv.std(ddof=1)) if len(ks) > 1 else None,
                             "ci": [float(lo), float(hi)]}
        md += [f"\n## Test results, {title}\n",
               "F1 uses the threshold tuned on the validation set. [CI] = 95% bootstrap over test reviews "
               "(of the seed-mean); ± = std over training seeds.\n",
               "| config | seeds | F1 | AUC | AP | rating MAE | ±1 acc | exact acc |", "|---|---|---|---|---|---|---|---|"]
        for c in cfgs:
            g = agg[c]
            def cell(s, d=3):
                x = g[s]
                sd = f" ± {x['seed_std']:.3f}" if x["seed_std"] is not None else ""
                return f"{x['mean']:.{d}f}{sd} [{x['ci'][0]:.{d}f}, {x['ci'][1]:.{d}f}]"
            md.append(f"| {c} | {g['n_seeds']} | {cell('f1')} | {cell('auc')} | {cell('ap')} | "
                      f"{cell('mae', 2)} | {cell('within1')} | {cell('acc')} |")
        prs = []
        for A, B, what in PAIRS:
            if A in cdraw and B in cdraw:
                row = {"test": what, "A": A, "B": B}
                for s in ("f1", "auc", "ap", "mae"):
                    diff = cdraw[A][s] - cdraw[B][s]
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    row[s] = {"diff": float(agg[A][s]["mean"] - agg[B][s]["mean"]), "ci": [float(lo), float(hi)],
                              "significant": bool(lo > 0 or hi < 0)}
                prs.append(row)
        report[sel or "total"] = {"configs": agg, "pairs": prs}
        md += ["\n### Paired comparisons (A − B, same test reviews; MAE: negative = A better)\n",
               "| comparison | ΔF1 | ΔAUC | ΔAP | ΔMAE | verdict (AUC) |", "|---|---|---|---|---|---|"]
        for r in prs:
            v = ("A better" if r["auc"]["diff"] > 0 else "B better") if r["auc"]["significant"] else "no clear difference"
            md.append(f"| {r['test']} | {fmt(r['f1']['diff'], *r['f1']['ci'])} | {fmt(r['auc']['diff'], *r['auc']['ci'])} | "
                      f"{fmt(r['ap']['diff'], *r['ap']['ci'])} | {fmt(r['mae']['diff'], *r['mae']['ci'], d=2)} | {v} |")
    open(f"{a.dir}/report.md", "w").write("\n".join(md) + "\n")
    json.dump(report, open(f"{a.dir}/report.json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
