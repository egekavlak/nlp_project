"""English figures + LaTeX tables for the Springer report, from saved predictions in results_v2/
(no dataset loading, runs in seconds).

    python src/paper_figures.py [--res results_v2] [--out report/springer]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from evalkit import best_threshold, rating_metrics, spoiler_metrics  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
MODELS = [("tfidf", "TF-IDF + LR"), ("mlp_glove_lam1", "MLP"), ("bilstm_glove_lam1", "BiLSTM"),
          ("bilstm_attn_glove_lam1", "BiLSTM+Attn"), ("transformer_glove_lam1", "Transformer")]
COL = {"TF-IDF + LR": "#c8582a", "MLP": "#4a7bb7", "BiLSTM": "#7a68b5", "BiLSTM+Attn": "#1b9e77",
       "Transformer": "#d0428a"}


def runs(res, cfg):
    """List of dicts (one per seed) with test p, r (1..10), ys, yr (1..10), val_p, val_ys, meta."""
    if cfg == "tfidf" and not os.path.exists(f"{res}/baselines_pred.npz"):
        # 150k runs (results_v3): TF-IDF saved by src/pretrained.py
        z = np.load(f"{res}/tfidf_lr_lam1_s42_pred.npz")
        return [{"p": z["p"], "r": z["r"] + 1, "ys": z["ys"], "yr": z["yr"] + 1,
                 "val_p": z["val_p"], "val_ys": z["val_ys"], "meta": None}]
    if cfg == "tfidf":
        b = np.load(f"{res}/baselines_pred.npz")
        return [{"p": b["tfidf_lr__p"], "r": b["tfidf_lr__r"] + 1, "ys": b["ys"], "yr": b["yr"] + 1,
                 "val_p": b["tfidf_lr__val_p"], "val_ys": b["val_ys"], "meta": None}]
    out = []
    for f in sorted(glob.glob(f"{res}/{cfg}_s4[2-6]_pred.npz")):
        z = np.load(f)
        meta = json.load(open(f.replace("_pred.npz", ".json")))
        out.append({"p": z["p"], "r": z["r"] + 1, "ys": z["ys"], "yr": z["yr"] + 1, "val_p": z["val_p"],
                    "val_ys": z["val_ys"], "meta": meta, "orig_len": z["orig_len"]})
    return out


def scores(d):
    thr = best_threshold(d["val_ys"], d["val_p"])
    s = spoiler_metrics(d["ys"], d["p"], thr)
    s["accuracy"] = float(((d["p"] >= thr) == d["ys"]).mean())
    s["thr"] = thr
    s.update({f"r_{k}": v for k, v in rating_metrics(d["yr"], d["r"]).items()})
    return s


def ms(vals, nd=3):
    vals = np.asarray(vals)
    return f"{vals.mean():.{nd}f}" + (f" $\\pm$ {vals.std(ddof=1):.{nd}f}" if len(vals) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_v2")
    ap.add_argument("--out", default="report/springer")
    a = ap.parse_args()
    fdir, tdir = f"{a.out}/figures", f"{a.out}/tables"
    os.makedirs(fdir, exist_ok=True)
    os.makedirs(tdir, exist_ok=True)
    R = {lab: runs(a.res, cfg) for cfg, lab in MODELS}
    S = {lab: [scores(d) for d in R[lab]] for lab in R}

    # ---------- Table: main test results ----------
    lines = []
    for lab in S:
        s = S[lab]
        g = lambda k: [x[k] for x in s]  # noqa: E731
        meta = R[lab][0]["meta"]
        par = f"{meta['params'] / 1e6:.2f}M" if meta else "--"
        tm = f"{np.mean([d['meta']['train_time_s'] for d in R[lab]]) / 60:.1f}" if meta else "--"
        lines.append(f"{lab} & {len(s)} & {ms(g('accuracy'))} & {ms(g('precision'))} & {ms(g('recall'))} & "
                     f"{ms(g('f1'))} & {ms(g('auc'))} & {ms(g('ap'))} \\\\")
    open(f"{tdir}/main_spoiler.tex", "w").write("\n".join(lines) + "\n")
    lines = []
    for lab in S:
        s = S[lab]
        g = lambda k: [x[k] for x in s]  # noqa: E731
        meta = R[lab][0]["meta"]
        par = f"{meta['params'] / 1e6:.2f}M" if meta else "--"
        tm = f"{np.mean([d['meta']['train_time_s'] for d in R[lab]]) / 60:.1f}" if meta else "--"
        lines.append(f"{lab} & {ms(g('r_mae'), 2)} & {ms(g('r_rmse'), 2)} & {ms(g('r_within1'))} & "
                     f"{ms(g('r_acc'))} & {par} & {tm} \\\\")
    open(f"{tdir}/main_rating.tex", "w").write("\n".join(lines) + "\n")

    # ---------- Table: multi-task vs single-task ----------
    lines = []
    for cfg, lab in [("mlp_glove", "MLP"), ("bilstm_attn_glove", "BiLSTM+Attn"), ("transformer_glove", "Transformer")]:
        s0 = [scores(d) for d in runs(a.res, cfg + "_lam0")]
        s1 = [scores(d) for d in runs(a.res, cfg + "_lam1")]
        lines.append(f"{lab} & {ms([x['f1'] for x in s0])} & {ms([x['f1'] for x in s1])} & "
                     f"{ms([x['auc'] for x in s0])} & {ms([x['auc'] for x in s1])} & "
                     f"{ms([x['r_mae'] for x in s1], 2)} \\\\")
    open(f"{tdir}/multitask.tex", "w").write("\n".join(lines) + "\n")

    # ---------- Table: GloVe vs own Word2Vec ----------
    lines = []
    if not glob.glob(f"{a.res}/*_w2v_lam1_s*_pred.npz"):
        print("no Word2Vec runs in", a.res, "-> embeddings.tex not rewritten")
    for cfg, lab in ([] if not glob.glob(f"{a.res}/*_w2v_lam1_s*_pred.npz") else [("mlp", "MLP"), ("bilstm", "BiLSTM")]):
        for emb, el in [("glove", "GloVe 6B (pre-trained)"), ("w2v", "Word2Vec (ours, IMDB)")]:
            s = [scores(d) for d in runs(a.res, f"{cfg}_{emb}_lam1")]
            lines.append(f"{lab} & {el} & {len(s)} & {ms([x['f1'] for x in s])} & {ms([x['auc'] for x in s])} & "
                         f"{ms([x['r_mae'] for x in s], 2)} \\\\")
    if lines:
        open(f"{tdir}/embeddings.tex", "w").write("\n".join(lines) + "\n")

    # ---------- Fig: model comparison ----------
    labs = list(S)
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.8))
    for ax, (k, title) in zip(axs, [("auc", "Spoiler ROC-AUC (higher = better)"), ("f1", "Spoiler F1 (higher = better)"),
                                    ("r_mae", "Rating MAE (lower = better)")]):
        m = [np.mean([x[k] for x in S[l]]) for l in labs]
        e = [np.std([x[k] for x in S[l]], ddof=1) if len(S[l]) > 1 else 0 for l in labs]
        y = np.arange(len(labs))[::-1]
        ax.barh(y, m, xerr=e, color=[COL[l] for l in labs], capsize=3)
        for yi, mi, ei in zip(y, m, e):
            ax.text(mi + ei, yi, f" {mi:.3f}" if k != "r_mae" else f" {mi:.2f}", va="center", fontsize=8)
        ax.set_yticks(y, labs if ax is axs[0] else [""] * len(labs))
        ax.set_title(title, fontsize=9)
        lo = {"auc": 0.65, "f1": 0.45, "r_mae": 1.0}[k]
        ax.set_xlim(lo, max(m) * (1.06 if k != "r_mae" else 1.15))
    fig.savefig(f"{fdir}/fig_comparison.pdf")
    plt.close(fig)

    # ---------- Fig: ROC + PR (seed 42) ----------
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for lab in labs:
        d = R[lab][0]
        fpr, tpr, _ = roc_curve(d["ys"], d["p"])
        pr, rc, _ = precision_recall_curve(d["ys"], d["p"])
        axs[0].plot(fpr, tpr, color=COL[lab], lw=1.2, label=f"{lab} (AUC {S[lab][0]['auc']:.3f})")
        axs[1].plot(rc, pr, color=COL[lab], lw=1.2, label=f"{lab} (AP {S[lab][0]['ap']:.3f})")
    axs[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    base = R[labs[0]][0]["ys"].mean()
    axs[1].axhline(base, color="k", ls="--", lw=0.8)
    axs[1].text(0.02, base + 0.01, f"chance ({base:.3f})", fontsize=7)
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    for ax in axs:
        ax.legend(fontsize=7, frameon=False)
    fig.savefig(f"{fdir}/fig_roc_pr.pdf")
    plt.close(fig)

    # ---------- Fig: spoiler confusion matrices (seed 42, val-tuned threshold) ----------
    fig, axs = plt.subplots(1, 5, figsize=(12, 2.6))
    for ax, lab in zip(axs, labs):
        d, s = R[lab][0], S[lab][0]
        cm = confusion_matrix(d["ys"], (d["p"] >= s["thr"]).astype(int))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                v = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]}\n({v:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.5 else "black")
        ax.set_xticks([0, 1], ["non-sp.", "spoiler"])
        ax.set_yticks([0, 1], ["non-sp.", "spoiler"] if ax is axs[0] else ["", ""])
        ax.set_xlabel("Predicted")
        if ax is axs[0]:
            ax.set_ylabel("True")
        ax.set_title(f"{lab}\n(thr {s['thr']:.2f})", fontsize=8)
        ax.spines[:].set_visible(True)
    fig.savefig(f"{fdir}/fig_cm_spoiler.pdf")
    plt.close(fig)

    # ---------- Fig: rating confusion matrices ----------
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, lab in zip(axs, ["BiLSTM+Attn", "TF-IDF + LR"]):
        d = R[lab][0]
        cm = confusion_matrix(d["yr"], d["r"], labels=range(1, 11)).astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cmn[i, j] >= 0.1:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(10), range(1, 11))
        ax.set_yticks(range(10), range(1, 11))
        ax.set(xlabel="Predicted rating", ylabel="True rating", title=f"{lab} (row-normalised)")
        ax.spines[:].set_visible(True)
    fig.colorbar(im, ax=axs, shrink=0.8)
    fig.savefig(f"{fdir}/fig_cm_rating.pdf")
    plt.close(fig)

    # ---------- Fig: learning curves (seed 42) ----------
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6), sharey=True)
    for ax, lab in zip(axs, labs[1:]):
        h = R[lab][0]["meta"]["history"]
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_loss"] for x in h], "o-", ms=3, label="train", color="#555555")
        ax.plot(ep, [x["val_loss"] for x in h], "s-", ms=3, label="validation", color=COL[lab])
        best = min(h, key=lambda x: x["val_loss"])["epoch"]
        ax.axvline(best, color="k", ls=":", lw=0.8)
        ax.set(title=lab, xlabel="Epoch")
        if ax is axs[0]:
            ax.set_ylabel("Total loss  $L_{sp}+\\lambda L_{rt}$")
            ax.legend(fontsize=7, frameon=False)
    fig.savefig(f"{fdir}/fig_learning_curves.pdf")
    plt.close(fig)

    # ---------- Fig: AUC by review length ----------
    from evalkit import fast_auc
    bins = [(0, 100, "<100"), (100, 200, "100-199"), (200, 400, "200-399"), (400, 10 ** 9, "400+")]
    L = R["MLP"][0]["orig_len"]
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    w = 0.16
    for k, lab in enumerate(labs):
        vals = []
        for lo, hi, _ in bins:
            m = (L >= lo) & (L < hi)
            vals.append(np.mean([fast_auc(d["ys"][m], d["p"][m]) for d in R[lab]]))
        ax.bar(np.arange(4) + (k - 2) * w, vals, w, color=COL[lab], label=lab)
    y = R["MLP"][0]["ys"]
    ax.set_xticks(range(4), [f"{b[2]} tokens\n(n={((L >= b[0]) & (L < b[1])).sum()}, "
                             f"{y[(L >= b[0]) & (L < b[1])].mean():.0%} sp.)" for b in bins], fontsize=7)
    ax.set_ylim(0.5, 0.8)
    ax.set_ylabel("ROC-AUC")
    ax.legend(fontsize=6, frameon=False, ncol=3)
    fig.savefig(f"{fdir}/fig_by_length.pdf")
    plt.close(fig)

    summary = {lab: {k: float(np.mean([x[k] for x in S[lab]])) for k in S[lab][0]} for lab in S}
    json.dump(summary, open(f"{tdir}/_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
