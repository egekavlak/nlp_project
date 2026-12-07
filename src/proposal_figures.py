"""One standalone figure per analysis promised in the project proposal (40k subset, 256 tokens, results_v2).

    python src/proposal_figures.py --out ~/Desktop/hoca_istenenler
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from compare_figures import CAT, GRID, HALO, INK, INK2, REF, grid  # noqa: E402,F401  (also applies rcParams)
from evalkit import fast_auc  # noqa: E402
from paper_figures import runs, scores  # noqa: E402

RES = "results_v2"
MODELS = [("tfidf", "TF-IDF + LR"), ("mlp_glove_lam1", "MLP"), ("bilstm_glove_lam1", "BiLSTM"),
          ("bilstm_attn_glove_lam1", "BiLSTM+Attn"), ("transformer_glove_lam1", "Transformer")]
COL = {"TF-IDF + LR": REF, "MLP": CAT[0], "Transformer": CAT[1], "BiLSTM": CAT[2], "BiLSTM+Attn": CAT[3]}
NEURAL = [m for m in MODELS if m[0] != "tfidf"]


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.png", dpi=220)
    fig.savefig(f"{out}/{name}.pdf")
    plt.close(fig)
    print("  ", name)


def load():
    R = {lab: runs(RES, cfg) for cfg, lab in MODELS}
    S = {lab: [scores(d) for d in R[lab]] for lab in R}
    return R, S


def ms(v, nd=3):
    v = np.asarray(v)
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def table(R, S, out):
    cols = ["Model", "Seeds", "F1", "ROC-AUC", "Precision", "Recall", "Rating MAE", "RMSE", "±1 acc", "Params", "Train (min)"]
    rows = []
    for lab in S:
        g = lambda k: [x[k] for x in S[lab]]  # noqa: E731
        meta = R[lab][0]["meta"]
        rows.append([lab, str(len(S[lab])), ms(g("f1")), ms(g("auc")), ms(g("precision")), ms(g("recall")),
                     ms(g("r_mae"), 2), ms(g("r_rmse"), 2), ms(g("r_within1")),
                     f"{meta['params'] / 1e6:.2f}M" if meta else "–",
                     f"{np.mean([d['meta']['train_time_s'] for d in R[lab]]) / 60:.1f}" if meta else "–"])
    fig, ax = plt.subplots(figsize=(11, 2.0))
    ax.axis("off")
    t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.5)
    best = {c: None for c in cols}
    for j, c in enumerate(cols):
        if c in ("F1", "ROC-AUC", "±1 acc"):
            best[c] = int(np.argmax([float(r[j].split(" ")[0]) for r in rows]))
        if c in ("Rating MAE", "RMSE"):
            best[c] = int(np.argmin([float(r[j].split(" ")[0]) for r in rows]))
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if i == 0:
            cell.set_text_props(weight="bold", color=INK)
            cell.set_facecolor("#f2f2f2")
        elif best.get(cols[j]) == i - 1:
            cell.set_text_props(weight="bold")
    ax.set_title("Test results, 40,000 reviews, 256 tokens (mean ± std over seeds; bold = best)", fontsize=9, loc="left")
    save(fig, out, "01_karsilastirma_tablosu")


def comparison(S, out):
    labs = list(S)
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for ax, (k, title, nd) in zip(axs, [("auc", "Spoiler ROC-AUC (higher is better)", 3),
                                         ("f1", "Spoiler F1 (higher is better)", 3),
                                         ("r_mae", "Rating MAE (lower is better)", 2)]):
        for i, lab in enumerate(labs):
            v = np.array([x[k] for x in S[lab]])
            ax.barh(i, v.mean(), color=COL[lab], height=0.6, xerr=v.std(ddof=1) if len(v) > 1 else 0,
                    error_kw=dict(lw=1, ecolor=INK2))
            ax.text(v.mean(), i, f"  {v.mean():.{nd}f}", va="center", fontsize=7, color=INK)
        lo = min(np.mean([x[k] for x in S[lab]]) for lab in labs)
        hi = max(np.mean([x[k] for x in S[lab]]) for lab in labs)
        ax.set_xlim(lo - (hi - lo) * 0.8, hi + (hi - lo) * 0.6)
        ax.set_title(title, fontsize=8.5, loc="left")
        grid(ax, "x")
    axs[0].set_yticks(range(len(labs)), labs)
    axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", length=0)
    save(fig, out, "02_model_karsilastirmasi")


def loss_curves(R, out):
    fig, axs = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
    for ax, (_, lab) in zip(axs, NEURAL):
        h = R[lab][0]["meta"]["history"]
        ep = [x["epoch"] for x in h]
        ax.plot(ep, [x["train_loss"] for x in h], "o-", ms=4, lw=2, color=INK2, label="train")
        ax.plot(ep, [x["val_loss"] for x in h], "s-", ms=4, lw=2, color=COL[lab], label="validation")
        best = min(h, key=lambda x: x["val_loss"])["epoch"]
        ax.axvline(best, color=INK, ls=":", lw=0.8)
        ax.text(best, ax.get_ylim()[1], " best", fontsize=6.5, color=INK2, va="top")
        ax.set(title=lab, xlabel="Epoch")
        ax.title.set_fontsize(8.5)
        grid(ax)
    axs[0].set_ylabel("Total loss  L_sp + λ·L_rt")
    axs[0].legend(fontsize=7)
    fig.suptitle("Training and validation loss (seed 42); dotted line = checkpoint kept by early stopping",
                 fontsize=8.5, x=0.01, ha="left", y=1.04)
    save(fig, out, "03_kayip_egrileri")


def gradients(out):
    a = json.load(open("results/bilstm_glove_lam1.0.json"))
    b = json.load(open("results/bilstm_glove_lam1.0_noclip.json"))
    sm = lambda g, w=25: np.convolve(g, np.ones(w) / w, mode="valid")  # noqa: E731
    fig, axs = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [2, 1]})
    for d, lab, col in ((a, "with clipping (max norm 1.0)", CAT[0]), (b, "without clipping", CAT[1])):
        g = np.array(d["grad_norms"])
        axs[0].plot(sm(g), color=col, lw=1.2, label=lab)
        h = d["history"]
        axs[1].plot([x["epoch"] for x in h], [x["val_loss"] for x in h], "o-", ms=4, lw=2, color=col, label=lab)
        print(f"     {lab}: max norm {g.max():.2f}, steps > 1.0: {(g > 1).mean():.0%}, test AUC {d['test'].get('spoiler_auc', float('nan')):.3f}")
    axs[0].axhline(1.0, color=INK, ls=":", lw=0.8)
    axs[0].text(len(sm(np.array(a["grad_norms"]))), 1.0, "clip threshold 1.0 ", ha="right", va="bottom", fontsize=6.5, color=INK2)
    axs[0].set_yscale("log")
    axs[0].set(xlabel="Training step", ylabel="Gradient norm before clipping\n(moving average, log scale)")
    axs[0].set_title("BiLSTM gradient norm", fontsize=8.5, loc="left")
    axs[1].set(xlabel="Epoch", ylabel="Validation loss")
    axs[1].set_title("Validation loss", fontsize=8.5, loc="left")
    axs[0].legend(fontsize=7, loc="lower right")
    for ax in axs:
        grid(ax)
    save(fig, out, "04_gradyan_normlari")


def cm_rating(R, out):
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.1))
    for ax, (_, lab) in zip(axs, MODELS):
        d = R[lab][0]
        cm = confusion_matrix(d["yr"], d["r"], labels=range(1, 11)).astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cmn[i, j] >= 0.15:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=5,
                            color="white" if cmn[i, j] > 0.5 else INK)
        ax.set_xticks(range(10), range(1, 11), fontsize=6)
        ax.set_yticks(range(10), range(1, 11), fontsize=6)
        ax.set_xlabel("Predicted rating")
        if ax is axs[0]:
            ax.set_ylabel("True rating")
        ax.set_title(f"{lab} (MAE {np.abs(d['yr'] - d['r']).mean():.2f})", fontsize=8, loc="left")
        ax.spines[:].set_visible(True)
    fig.colorbar(im, ax=axs, shrink=0.8, label="row share")
    save(fig, out, "05_puan_confusion_matrix")


def cm_spoiler(R, S, out):
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.7))
    for ax, (_, lab) in zip(axs, MODELS):
        d, s = R[lab][0], S[lab][0]
        cm = confusion_matrix(d["ys"], (d["p"] >= s["thr"]).astype(int))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                v = cm[i, j] / cm[i].sum()
                ax.text(j, i, f"{cm[i, j]}\n({v:.0%})", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.5 else INK)
        ax.set_xticks([0, 1], ["non-sp.", "spoiler"])
        ax.set_yticks([0, 1], ["non-sp.", "spoiler"] if ax is axs[0] else ["", ""])
        ax.set_xlabel("Predicted")
        if ax is axs[0]:
            ax.set_ylabel("True")
        ax.set_title(f"{lab}\n(threshold {s['thr']:.2f})", fontsize=8, loc="left")
        ax.spines[:].set_visible(True)
    save(fig, out, "06_spoiler_confusion_matrix")


def roc(R, out):
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    for _, lab in MODELS:
        d = R[lab][0]
        fpr, tpr, _ = roc_curve(d["ys"], d["p"])
        pr, rc, _ = precision_recall_curve(d["ys"], d["p"])
        ls, lw = ("--", 1.2) if lab == "TF-IDF + LR" else ("-", 1.8)
        axs[0].plot(fpr, tpr, color=COL[lab], ls=ls, lw=lw, label=f"{lab} ({fast_auc(d['ys'], d['p']):.3f})")
        axs[1].plot(rc, pr, color=COL[lab], ls=ls, lw=lw)
    base = R["MLP"][0]["ys"].mean()
    axs[0].plot([0, 1], [0, 1], color=GRID, lw=1)
    axs[1].axhline(base, color=GRID, lw=1)
    axs[1].text(0.02, base + 0.012, f"chance ({base:.2f})", fontsize=6.5, color=INK2)
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate")
    axs[1].set(xlabel="Recall", ylabel="Precision", ylim=(0.2, 1.0))
    axs[0].set_title("ROC (legend: AUC)", fontsize=8.5, loc="left")
    axs[1].set_title("Precision–recall", fontsize=8.5, loc="left")
    axs[0].legend(fontsize=6.5, loc="lower right")
    for ax in axs:
        grid(ax, "both")
    save(fig, out, "07_roc_pr_egrileri")


def by_length(R, out):
    bins = [(0, 100, "<100"), (100, 200, "100–199"), (200, 400, "200–399"), (400, 10 ** 9, "400+")]
    L = R["MLP"][0]["orig_len"]
    y = R["MLP"][0]["ys"]
    fig, ax = plt.subplots(figsize=(7, 2.9))
    w = 0.16
    for k, (_, lab) in enumerate(MODELS):
        vals = [np.mean([fast_auc(d["ys"][(L >= lo) & (L < hi)], d["p"][(L >= lo) & (L < hi)]) for d in R[lab]])
                for lo, hi, _ in bins]
        ax.bar(np.arange(4) + (k - 2) * w, vals, w * 0.92, color=COL[lab], label=lab)
    ax.axvspan(2.5, 3.5, color="#f5f5f5", lw=0, zorder=0)
    ax.text(3.45, 0.795, "neural models read only the first 256 tokens:\nmore than a third of each review is cut off",
            fontsize=6.5, color=INK2, va="top", ha="right")
    ax.set_xticks(range(4), [f"{b[2]} tokens\n(n={((L >= b[0]) & (L < b[1])).sum()}, "
                             f"{y[(L >= b[0]) & (L < b[1])].mean():.0%} spoilers)" for b in bins], fontsize=7)
    ax.set_ylim(0.55, 0.8)
    ax.set_ylabel("Spoiler ROC-AUC")
    ax.legend(fontsize=6.5, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.13))
    grid(ax)
    save(fig, out, "08_uzunluga_gore_performans")


def embeddings(out):
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.0), sharey=True)
    rows = [("mlp", "MLP"), ("bilstm", "BiLSTM")]
    for ax, (k, title, nd) in zip(axs, [("auc", "Spoiler ROC-AUC", 3), ("r_mae", "Rating MAE (lower is better)", 2)]):
        for i, (key, lab) in enumerate(rows):
            v = {e: np.array([scores(x)[k] for x in runs(RES, f"{key}_{e}_lam1")]) for e in ("glove", "w2v")}
            for j, (e, el, col) in enumerate((("glove", "GloVe 6B", CAT[0]), ("w2v", "Word2Vec (ours)", CAT[1]))):
                yy = i + (-0.18 if j == 0 else 0.18)
                ax.barh(yy, v[e].mean(), 0.34, color=col, xerr=v[e].std(ddof=1), error_kw=dict(lw=1, ecolor=INK2),
                        label=el if i == 0 else None)
                ax.text(v[e].mean() + v[e].std(ddof=1), yy, f"  {v[e].mean():.{nd}f}", va="center", fontsize=7)
        lo = min(min(scores(x)[k] for x in runs(RES, f"{a}_{e}_lam1")) for a, _ in rows for e in ("glove", "w2v"))
        hi = max(max(scores(x)[k] for x in runs(RES, f"{a}_{e}_lam1")) for a, _ in rows for e in ("glove", "w2v"))
        ax.set_xlim(lo - (hi - lo) * 0.6, hi + (hi - lo) * 0.5)
        ax.set_title(title, fontsize=8.5, loc="left")
        grid(ax, "x")
    axs[0].set_yticks(range(2), [r[1] for r in rows])
    axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", length=0)
    axs[0].legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.35))
    save(fig, out, "09b_gomme_karsilastirmasi_model")


def multitask(out):
    mods = [("mlp_glove", "MLP"), ("bilstm_attn_glove", "BiLSTM+Attn"), ("transformer_glove", "Transformer")]
    fig, axs = plt.subplots(1, 2, figsize=(8, 2.2), sharey=True)
    for ax, (k, title, nd) in zip(axs, [("auc", "Spoiler ROC-AUC", 3), ("f1", "Spoiler F1", 3)]):
        for i, (cfg, lab) in enumerate(mods):
            v = {lam: np.array([scores(x)[k] for x in runs(RES, f"{cfg}_lam{lam}")]) for lam in (0, 1)}
            for j, (lam, ll, col) in enumerate(((0, "λ=0: spoiler only", "#aaaaaa"), (1, "λ=1: + rating task", CAT[0]))):
                yy = i + (-0.18 if j == 0 else 0.18)
                ax.barh(yy, v[lam].mean(), 0.34, color=col, xerr=v[lam].std(ddof=1), error_kw=dict(lw=1, ecolor=INK2),
                        label=ll if i == 0 else None)
                ax.text(v[lam].mean() + v[lam].std(ddof=1), yy, f"  {v[lam].mean():.{nd}f}", va="center", fontsize=7)
        lo = min(np.mean([scores(x)[k] for x in runs(RES, f"{c}_lam{l}")]) for c, _ in mods for l in (0, 1))
        hi = max(np.mean([scores(x)[k] for x in runs(RES, f"{c}_lam{l}")]) for c, _ in mods for l in (0, 1))
        ax.set_xlim(lo - (hi - lo) * 1.2, hi + (hi - lo) * 1.0)
        ax.set_title(title, fontsize=8.5, loc="left")
        grid(ax, "x")
    axs[0].set_yticks(range(3), [m[1] for m in mods])
    axs[0].invert_yaxis()
    axs[0].tick_params(axis="y", length=0)
    axs[0].legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.3))
    save(fig, out, "10_tek_gorev_vs_cok_gorev")


def cost(R, S, out):
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    for _, lab in NEURAL:
        t = np.mean([d["meta"]["train_time_s"] for d in R[lab]]) / 60
        p = R[lab][0]["meta"]["params"] / 1e6
        a = np.mean([x["auc"] for x in S[lab]])
        ax.scatter(t, a, s=70, color=COL[lab], edgecolor="white", lw=1, zorder=3)
        ax.annotate(f"{lab}\n{p:.2f}M params", (t, a), xytext=(9, 0), textcoords="offset points", va="center",
                    fontsize=6.5, color=INK, bbox=HALO)
    tf = np.mean([x["auc"] for x in S["TF-IDF + LR"]])
    ax.axhline(tf, color=REF, ls="--", lw=1)
    ax.text(0.98, tf, f"TF-IDF + LR {tf:.3f} ", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 60)
    ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set(xlabel="Training time per run, minutes (log scale)", ylabel="Spoiler ROC-AUC")
    ax.set_title("Accuracy vs. training cost (40k, 256 tokens, mean over 5 seeds)", fontsize=8.5, loc="left")
    grid(ax, "both")
    save(fig, out, "13_dogruluk_maliyet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/Desktop/hoca_istenenler"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R, S = load()
    table(R, S, a.out)
    comparison(S, a.out)
    loss_curves(R, a.out)
    gradients(a.out)
    cm_rating(R, a.out)
    cm_spoiler(R, S, a.out)
    roc(R, a.out)
    by_length(R, a.out)
    embeddings(a.out)
    multitask(a.out)
    cost(R, S, a.out)


if __name__ == "__main__":
    main()
