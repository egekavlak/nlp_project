"""Comparison figures: 256 vs 512 input tokens (150k subset), from saved predictions / CV json files.

    python src/compare_figures.py --res ~/Downloads/results_all --out report/springer/figures

Expects in --res: results_v3 (256), results_v3_512 (512), results_cv5_150k (256 + TF-IDF), results_cv5_150k_512.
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

sys.path.insert(0, os.path.dirname(__file__))
from evalkit import fast_auc  # noqa: E402
from paper_figures import runs, scores  # noqa: E402

V2 = "results_v2"   # 40k / 256-token runs (local)
C256, C512, REF = "#257de0", "#f47230", "#666666"   # categorical slots 1-2, neutral reference
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
M256, M512 = "o", "s"                                # secondary encoding: marker shape
MODELS = [("mlp", "MLP"), ("transformer", "Transformer"), ("bilstm", "BiLSTM"), ("bilstm_attn", "BiLSTM+Attn")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "savefig.bbox": "tight", "savefig.dpi": 300, "legend.frameon": False})


HALO = dict(boxstyle="square,pad=0.1", fc="white", ec="none")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def legend_handles(extra_ref=True, ref_label="TF-IDF + LR"):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C256, marker=M256, ms=6, lw=0, label="256 tokens"),
         Line2D([], [], color=C512, marker=M512, ms=6, lw=0, label="512 tokens")]
    if extra_ref:
        h.append(Line2D([], [], color=REF, ls="--", lw=1, label=ref_label))
    return h


def fig_main(res, out):
    """Dumbbell: per model, 256 -> 512 (mean over 3 seeds, bar = std), TF-IDF reference."""
    tf = scores(runs(f"{res}/results_v3", "tfidf")[0])
    S = {}
    for key, lab in MODELS:
        for L, d in (("256", "results_v3"), ("512", "results_v3_512")):
            S[(lab, L)] = [scores(x) for x in runs(f"{res}/{d}", f"{key}_glove_lam1")]
    panels = [("auc", "Spoiler ROC-AUC", "higher is better", 3), ("f1", "Spoiler F1", "higher is better", 3),
              ("r_mae", "Rating MAE", "lower is better", 2)]
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.5), sharey=True)
    y = np.arange(len(MODELS))
    for ax, (k, title, sub, nd) in zip(axs, panels):
        for i, (_, lab) in enumerate(MODELS):
            m = {L: np.mean([s[k] for s in S[(lab, L)]]) for L in ("256", "512")}
            sd = {L: np.std([s[k] for s in S[(lab, L)]], ddof=1) for L in ("256", "512")}
            ax.plot([m["256"], m["512"]], [i, i], color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
            for L, col, mk, dy in (("256", C256, M256, 0), ("512", C512, M512, 0)):
                ax.errorbar(m[L], i + dy, xerr=sd[L], fmt=mk, color=col, ms=6, elinewidth=1, capsize=0,
                            mec="white", mew=1, zorder=3)
            better512 = m["512"] > m["256"] if k != "r_mae" else m["512"] < m["256"]
            ax.annotate(f"{m['512']:.{nd}f}", (m["512"], i), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, color=INK, bbox=HALO, zorder=5)
            ax.annotate(f"{m['256']:.{nd}f}", (m["256"], i), xytext=(0, -11), textcoords="offset points",
                        ha="center", fontsize=7, color=INK2, bbox=HALO, zorder=5)
            _ = better512
        ax.axvline(tf[k], color=REF, ls="--", lw=1, zorder=0)
        ax.text(tf[k], len(MODELS) - 0.35, f"TF-IDF {tf[k]:.{nd}f}", ha="center", fontsize=7, color=INK2, bbox=HALO)
        ax.set_title(f"{title}  ({sub})", fontsize=8.5, loc="left")
        ax.set_ylim(-0.6, len(MODELS) - 0.1)
        grid(ax, "x")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06)
    axs[0].set_yticks(y, [lab for _, lab in MODELS])
    axs[0].tick_params(axis="y", length=0)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), fontsize=8)
    fig.savefig(f"{out}/fig_len_main.pdf")
    fig.savefig(f"{out}/fig_len_main.png")
    plt.close(fig)


def fig_by_length(res, out):
    """Small multiples: AUC per original-length bin, 256 vs 512, TF-IDF reference."""
    bins = [(0, 100, "<100"), (100, 200, "100–199"), (200, 400, "200–399"), (400, 512, "400–511"),
            (512, 10 ** 9, "512+")]
    t = runs(f"{res}/results_v3", "tfidf")[0]
    L = runs(f"{res}/results_v3", "mlp_glove_lam1")[0]["orig_len"]
    ys = t["ys"]
    masks = [(L >= lo) & (L < hi) for lo, hi, _ in bins]
    auc = lambda rr: [np.mean([fast_auc(d["ys"][m], d["p"][m]) for d in rr]) for m in masks]  # noqa: E731
    tfv = auc([t])
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    x = np.arange(len(bins))
    for ax, (key, lab) in zip(axs, MODELS):
        a256 = auc(runs(f"{res}/results_v3", f"{key}_glove_lam1"))
        a512 = auc(runs(f"{res}/results_v3_512", f"{key}_glove_lam1"))
        ax.axvspan(2.5, 4.5, color="#f5f5f5", zorder=0, lw=0)
        ax.plot(x, tfv, color=REF, ls="--", lw=1, zorder=1)
        ax.plot(x, a256, color=C256, marker=M256, ms=5, lw=2, mec="white", mew=1, zorder=3)
        ax.plot(x, a512, color=C512, marker=M512, ms=5, lw=2, mec="white", mew=1, zorder=4)
        for j in range(len(bins)):
            dlt = a512[j] - a256[j]
            ax.text(x[j], 0.607 if j % 2 == 0 else 0.619, f"{dlt:+.3f}", ha="center", fontsize=6,
                    color=INK if j >= 3 else INK2, fontweight="bold" if j >= 3 else "normal")
        ax.set_title(lab, fontsize=8.5, loc="left")
        ax.set_xticks(x, [b[2] for b in bins], rotation=35, fontsize=6.5)
        ax.set_xlim(-0.6, 4.6)
        grid(ax)
    axs[0].set_ylabel("ROC-AUC")
    axs[0].set_ylim(0.6, 0.8)
    n = [int(m.sum()) for m in masks]
    sp = [ys[m].mean() for m in masks]
    fig.text(0.5, -0.16, "Original review length (tokens); numbers at the bottom: AUC gain 512 − 256.  "
             "Shaded: reviews longer than 400 tokens.\nTest reviews per bin: "
             + ", ".join(f"{b[2]}: {k} ({s:.0%} spoilers)" for b, k, s in zip(bins, n, sp)),
             ha="center", fontsize=6.5, color=INK2, linespacing=1.5)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), fontsize=8)
    fig.savefig(f"{out}/fig_len_bins.pdf")
    fig.savefig(f"{out}/fig_len_bins.png")
    plt.close(fig)


def cv_table(d):
    rows = {}
    for f in glob.glob(f"{d}/*_fold*.json"):
        j = json.load(open(f))
        rows.setdefault(j["model"], {})[j["fold"]] = (j["metrics"]["spoiler"]["auc"], j["metrics"]["rating"]["mae"])
    return rows


def fig_cv(res, out):
    """Slope chart per model: each fold 256 -> 512 (thin lines), means as markers; TF-IDF fold mean/range."""
    c256, c512 = cv_table(f"{res}/results_cv5_150k"), cv_table(f"{res}/results_cv5_150k_512")
    tf = np.array([c256["tfidf"][f][0] for f in range(5)])
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    ax.axhspan(tf.min(), tf.max(), color="#eeeeee", lw=0, zorder=0)
    ax.axhline(tf.mean(), color=REF, ls="--", lw=1, zorder=1)
    ax.text(-0.5, tf.max() + 0.001, f"TF-IDF + LR {tf.mean():.3f} (band: min–max over folds)",
            fontsize=6.5, color=INK2, ha="left", va="bottom")
    for i, (key, lab) in enumerate(MODELS):
        a = np.array([c256[key][f][0] for f in range(5)])
        b = np.array([c512[key][f][0] for f in range(5)])
        x0, x1 = i - 0.17, i + 0.17
        for f in range(5):
            ax.plot([x0, x1], [a[f], b[f]], color="#bbbbbb", lw=0.8, zorder=2)
        ax.scatter([x0] * 5, a, color=C256, marker=M256, s=12, zorder=3, lw=0)
        ax.scatter([x1] * 5, b, color=C512, marker=M512, s=12, zorder=3, lw=0)
        ax.scatter([x0], [a.mean()], color=C256, marker=M256, s=60, zorder=4, edgecolor="white", lw=1)
        ax.scatter([x1], [b.mean()], color=C512, marker=M512, s=60, zorder=4, edgecolor="white", lw=1)
        ax.annotate(f"{a.mean():.3f}", (x0, a.mean()), xytext=(-9, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=6.5, color=INK2, bbox=HALO, zorder=6)
        ax.annotate(f"{b.mean():.3f}", (x1, b.mean()), xytext=(9, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=6.5, color=INK, bbox=HALO, zorder=6)
    ax.set_xticks(range(len(MODELS)), [lab for _, lab in MODELS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(MODELS) - 0.4)
    ax.set_ylabel("Spoiler ROC-AUC (per fold)")
    ax.set_ylim(0.725, 0.785)
    grid(ax)
    ax.legend(handles=legend_handles(ref_label="TF-IDF + LR (mean)"), loc="upper left", ncol=3, fontsize=7,
              bbox_to_anchor=(0, 1.16))
    fig.savefig(f"{out}/fig_cv_len.pdf")
    fig.savefig(f"{out}/fig_cv_len.png")
    plt.close(fig)


def fig_multitask(res, out):
    """lambda=0 vs lambda=1, at 256 and 512 tokens (150k, mean +- std over 3 seeds)."""
    from matplotlib.lines import Line2D
    mods = [("mlp", "MLP"), ("transformer", "Transformer"), ("bilstm_attn", "BiLSTM+Attn")]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.2), sharex=True, sharey=True)
    for ax, (L, d) in zip(axs, (("256", "results_v3"), ("512", "results_v3_512"))):
        for i, (key, lab) in enumerate(mods):
            v = {}
            for lam in (0, 1):
                s = [scores(x)["auc"] for x in runs(f"{res}/{d}", f"{key}_glove_lam{lam}")]
                v[lam] = (np.mean(s), np.std(s, ddof=1)) if s else None
            right = max(x[0] + x[1] for x in v.values() if x)
            if v[0] and v[1]:
                ax.plot([v[0][0], v[1][0]], [i, i], color=GRID, lw=2.5, zorder=1)
                ax.annotate(f"{v[1][0] - v[0][0]:+.3f}", (right, i), xytext=(5, 0), va="center",
                            textcoords="offset points", fontsize=7, color=INK)
            for lam, mk, fc in ((0, "o", "white"), (1, "o", None)):
                if v[lam]:
                    col = C256 if L == "256" else C512
                    ax.errorbar(v[lam][0], i, xerr=v[lam][1], fmt=mk, ms=6, color=col, mfc=fc or col, mec=col,
                                mew=1.3, elinewidth=1, zorder=4 if lam == 0 else 3)
            if not v[0]:
                ax.annotate("(λ=0 not run)", (right, i), xytext=(5, 0), va="center", textcoords="offset points",
                            fontsize=6.5, color=INK2)
        ax.set_title(f"{L} tokens", fontsize=8.5, loc="left")
        ax.set_xlabel("Spoiler ROC-AUC")
        grid(ax, "x")
    axs[0].set_yticks(range(len(mods)), [m[1] for m in mods])
    axs[0].tick_params(axis="y", length=0)
    axs[0].set_ylim(-0.6, len(mods) - 0.4)
    axs[0].set_xlim(0.725, 0.785)
    h = [Line2D([], [], color=INK2, marker="o", mfc="white", ms=6, lw=0, label="λ=0 (spoiler only)"),
         Line2D([], [], color=INK2, marker="o", ms=6, lw=0, label="λ=1 (+ rating task)")]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1), fontsize=8)
    fig.savefig(f"{out}/fig_multitask_len.pdf")
    fig.savefig(f"{out}/fig_multitask_len.png")
    plt.close(fig)


# ---------------------------------------------------------------- more comparisons
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated categorical order (slots 1-5)
MCOL = {"MLP": CAT[0], "Transformer": CAT[1], "BiLSTM": CAT[2], "BiLSTM+Attn": CAT[3], "DistilBERT": CAT[4]}


def npz_runs(pattern):
    """Generic loader (works for files without orig_len / json meta)."""
    out = []
    for f in sorted(glob.glob(pattern)):
        z = np.load(f)
        j = f.replace("_pred.npz", ".json")
        out.append({"p": z["p"], "ys": z["ys"], "r": z["r"] + 1, "yr": z["yr"] + 1,
                    "meta": json.load(open(j)) if os.path.exists(j) else None})
    return out


def fig_embeddings(res, out):
    """GloVe vs own Word2Vec inside MLP / BiLSTM (40k), at 256 and 512 tokens. Mean +- std over seeds."""
    from matplotlib.lines import Line2D
    rows = [("mlp", "MLP"), ("bilstm", "BiLSTM")]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.0), sharey=True)
    for ax, (k, title, nd) in zip(axs, [("auc", "Spoiler ROC-AUC (higher is better)", 3),
                                         ("r_mae", "Rating MAE (lower is better)", 2)]):
        for i, (key, lab) in enumerate(rows):
            for j, (L, d, col, mk) in enumerate((("256", None, C256, M256), ("512", "results_v2_512", C512, M512))):
                y = i + (0.16 if j == 0 else -0.16)
                v = {}
                for emb in ("glove", "w2v"):
                    sc = [scores(x)[k] for x in runs(V2 if d is None else f"{res}/{d}", f"{key}_{emb}_lam1") if x["meta"]["args"]["seed"] in (42, 43, 44)]
                    v[emb] = (np.mean(sc), np.std(sc, ddof=1))
                ax.plot([v["glove"][0], v["w2v"][0]], [y, y], color=GRID, lw=2.5, zorder=1)
                ax.errorbar(v["glove"][0], y, xerr=v["glove"][1], fmt=mk, ms=6, color=col, mec=col, elinewidth=1, zorder=3)
                ax.errorbar(v["w2v"][0], y, xerr=v["w2v"][1], fmt=mk, ms=6, color=col, mfc="white", mec=col, mew=1.3,
                            elinewidth=1, zorder=3)
                ax.annotate(f"{L}: Δ {v['w2v'][0] - v['glove'][0]:+.{nd}f}", (max(v['glove'][0] + v['glove'][1], v['w2v'][0] + v['w2v'][1]), y),
                            xytext=(5, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
        ax.set_title(title, fontsize=8.5, loc="left")
        grid(ax, "x")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.35)
    axs[0].set_yticks(range(len(rows)), [r[1] for r in rows])
    axs[0].tick_params(axis="y", length=0)
    axs[0].set_ylim(-0.5, len(rows) - 0.5)
    h = [Line2D([], [], color=INK2, marker="o", ms=6, lw=0, label="GloVe 6B (filled)"),
         Line2D([], [], color=INK2, marker="o", mfc="white", ms=6, lw=0, label="Word2Vec, ours (hollow)")]
    fig.legend(handles=legend_handles(extra_ref=False) + h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.13), fontsize=7.5)
    fig.savefig(f"{out}/fig_emb_len.pdf")
    fig.savefig(f"{out}/fig_emb_len.png")
    plt.close(fig)


def fig_lambda(res, out, old="results"):
    """Validation AUC and rating MAE vs lambda (Transformer, 40k, seed 42), 256 vs 512."""
    lams = [0.25, 0.5, 1, 2]
    V = {"256": [json.load(open(f"{old}/lamtune_transformer_{float(l)}.json"))["val"] for l in lams],
         "512": [json.load(open(f"{res}/results_v2_512/lamtune_transformer_{l}_s42.json"))["val"] for l in lams]}
    fig, axs = plt.subplots(1, 2, figsize=(7, 2.2))
    for ax, (k, title, nd) in zip(axs, [("spoiler_auc", "Validation spoiler ROC-AUC", 3), ("rating_mae", "Validation rating MAE", 2)]):
        for L, col, mk in (("256", C256, M256), ("512", C512, M512)):
            v = [d[k] for d in V[L]]
            ax.plot(range(4), v, color=col, marker=mk, ms=6, lw=2, mec="white", mew=1)
            ax.annotate(f"{v[2]:.{nd}f}", (2, v[2]), xytext=(9, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=6.5, color=INK, bbox=HALO, zorder=6)
        ax.axvspan(1.75, 2.25, color="#f2f2f2", lw=0, zorder=0)
        ax.set_xticks(range(4), [f"λ={l}" for l in lams])
        ax.set_title(title, fontsize=8.5, loc="left", pad=8)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.08)
        grid(ax)
    axs[0].text(2, axs[0].get_ylim()[0], "chosen", ha="center", va="bottom", fontsize=6.5, color=INK2)
    fig.legend(handles=legend_handles(extra_ref=False), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1), fontsize=8)
    fig.savefig(f"{out}/fig_lambda_len.pdf")
    fig.savefig(f"{out}/fig_lambda_len.png")
    plt.close(fig)


def fig_roc(res, out):
    """ROC and precision-recall: BiLSTM+Attn 256 vs 512 and TF-IDF (150k test, seed 42)."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    t = runs(f"{res}/results_v3", "tfidf")[0]
    a = runs(f"{res}/results_v3", "bilstm_attn_glove_lam1")[0]
    b = runs(f"{res}/results_v3_512", "bilstm_attn_glove_lam1")[0]
    curves = [("TF-IDF + LR", t, REF, "--"), ("BiLSTM+Attn, 256", a, C256, "-"), ("BiLSTM+Attn, 512", b, C512, "-")]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for lab, d, col, ls in curves:
        fpr, tpr, _ = roc_curve(d["ys"], d["p"])
        pr, rc, _ = precision_recall_curve(d["ys"], d["p"])
        auc = fast_auc(d["ys"], d["p"])
        axs[0].plot(fpr, tpr, color=col, ls=ls, lw=2 if ls == "-" else 1.2, label=f"{lab} (AUC {auc:.3f})")
        axs[1].plot(rc, pr, color=col, ls=ls, lw=2 if ls == "-" else 1.2, label=lab)
    base = t["ys"].mean()
    axs[0].plot([0, 1], [0, 1], color=GRID, lw=1)
    axs[1].axhline(base, color=GRID, lw=1)
    axs[1].text(0.02, base + 0.012, f"chance ({base:.2f})", fontsize=6.5, color=INK2)
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall", ylim=(0.2, 1.0))
    for ax, t in zip(axs, ("ROC", "Precision–recall")):
        ax.set_title("")
        ax.set_title(t, loc="left", fontsize=8.5)
        grid(ax, "both")
    axs[0].legend(loc="lower right", fontsize=7)
    fig.savefig(f"{out}/fig_roc_len.pdf")
    fig.savefig(f"{out}/fig_roc_len.png")
    plt.close(fig)


def _thr(d):
    from evalkit import best_threshold
    return best_threshold(d["val_ys"], d["val_p"])


def fig_cm(res, out):
    """Spoiler confusion matrices (validation-tuned threshold) and rating confusion, 256 vs 512 (150k, seed 42)."""
    from sklearn.metrics import confusion_matrix
    t = runs(f"{res}/results_v3", "tfidf")[0]
    a = runs(f"{res}/results_v3", "bilstm_attn_glove_lam1")[0]
    b = runs(f"{res}/results_v3_512", "bilstm_attn_glove_lam1")[0]
    fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.4))
    for ax, (lab, d) in zip(axs, [("TF-IDF + LR", t), ("BiLSTM+Attn, 256 tokens", a), ("BiLSTM+Attn, 512 tokens", b)]):
        thr = _thr(d)
        cm = confusion_matrix(d["ys"], (d["p"] >= thr).astype(int))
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
        ax.set_title(f"{lab}\n(threshold {thr:.2f})", fontsize=8, loc="left")
        ax.spines[:].set_visible(True)
    fig.savefig(f"{out}/fig_cm_spoiler_len.pdf")
    fig.savefig(f"{out}/fig_cm_spoiler_len.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, (lab, d) in zip(axs, [("TF-IDF + LR", t), ("BiLSTM+Attn, 256 tokens", a), ("BiLSTM+Attn, 512 tokens", b)]):
        cm = confusion_matrix(d["yr"], d["r"], labels=range(1, 11)).astype(float)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(10):
            for j in range(10):
                if cmn[i, j] >= 0.1:
                    ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                            color="white" if cmn[i, j] > 0.5 else INK)
        ax.set_xticks(range(10), range(1, 11), fontsize=6.5)
        ax.set_yticks(range(10), range(1, 11), fontsize=6.5)
        mae = np.abs(d["yr"] - d["r"]).mean()
        ax.set(xlabel="Predicted rating", ylabel="True rating" if ax is axs[0] else "")
        ax.set_title(f"{lab} (MAE {mae:.2f})", fontsize=8, loc="left")
        ax.spines[:].set_visible(True)
    fig.colorbar(im, ax=axs, shrink=0.75, label="row share")
    fig.savefig(f"{out}/fig_cm_rating_len.pdf")
    fig.savefig(f"{out}/fig_cm_rating_len.png")
    plt.close(fig)


def fig_scaling(res, out):
    """AUC vs number of training reviews (log x). 256: lines; 512: hollow squares. Test sets differ between sizes."""
    from matplotlib.lines import Line2D
    sizes = {28: (None, "", "results_v2_512"), 105: ("results_v3", "", "results_v3_512"),
             200: ("results_200k", "", None), 250: ("results_200k", "_tr250k", None), 300: ("results_200k", "_tr300k", None)}
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for key, lab in MODELS + [("tfidf", "TF-IDF + LR")]:
        xs, ys256 = [], []
        for n, (d, tag, d512) in sizes.items():
            if n == 28 and key != "tfidf":
                rr = npz_runs(f"{V2}/{key}_glove_lam1_s4[2-4]_pred.npz")
            elif key == "tfidf":
                rr = runs(V2, "tfidf") if n == 28 else runs(f"{res}/results_v3", "tfidf") if n == 105 else \
                    npz_runs(f"{res}/{d}/tfidf_lr{tag}_lam1_s42_pred.npz")
            elif n != 28:
                rr = npz_runs(f"{res}/{d}/{key}_glove_lam1{tag}_s4[2-4]_pred.npz")
            if rr:
                xs.append(n)
                ys256.append(np.mean([fast_auc(x["ys"], x["p"]) for x in rr]))
        col = REF if key == "tfidf" else MCOL[lab]
        ax.plot(xs, ys256, color=col, ls="--" if key == "tfidf" else "-", lw=1.2 if key == "tfidf" else 2,
                marker="o", ms=4.5, mec="white", mew=0.8)
        dy = {"BiLSTM+Attn": 10, "BiLSTM": 0, "MLP": 5, "Transformer": -5, "TF-IDF + LR": -11}.get(lab, 0)
        ax.annotate(lab, (xs[-1], ys256[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=7,
                    color=INK)
        if key != "tfidf":
            for n in (28, 105):
                rr = npz_runs(f"{res}/{sizes[n][2]}/{key}_glove_lam1_s4[2-4]_pred.npz")
                if rr:
                    v = np.mean([fast_auc(x["ys"], x["p"]) for x in rr])
                    ax.plot([n], [v], marker=M512, ms=7, mfc="white", mec=col, mew=1.6, zorder=5, lw=0)
    db = npz_runs(f"{res}/results_200k/distilbert_lam1_s42_pred.npz")
    if db:
        v = fast_auc(db[0]["ys"], db[0]["p"])
        ax.plot([200], [v], marker="D", ms=7, color=MCOL["DistilBERT"], mec="white", lw=0, zorder=5)
        ax.annotate(f"DistilBERT (fine-tuned) {v:.3f}", (200, v), xytext=(-8, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=7, color=INK, bbox=HALO)
    ax.set_xscale("log")
    ax.set_xticks(list(sizes), [f"{n}k" for n in sizes], fontsize=7)
    ax.minorticks_off()
    ax.set_xlim(22, 600)
    ax.set_xlabel("Training reviews (log scale)")
    ax.set_ylabel("Spoiler ROC-AUC (test)")
    grid(ax, "both")
    h = [Line2D([], [], color=INK2, marker="o", ms=5, lw=2, label="256 tokens (line)"),
         Line2D([], [], color=INK2, marker=M512, mfc="white", ms=6, lw=0, label="512 tokens"),
         Line2D([], [], color=REF, ls="--", lw=1.2, label="TF-IDF + LR")]
    ax.legend(handles=h, loc="upper left", fontsize=7, ncol=3, bbox_to_anchor=(0, 1.13))
    ax.text(0.99, 0.02, "Test sets differ between sizes (6k / 22.5k / 42.9k reviews).", transform=ax.transAxes,
            ha="right", fontsize=6, color=INK2)
    fig.savefig(f"{out}/fig_scaling_len.pdf")
    fig.savefig(f"{out}/fig_scaling_len.png")
    plt.close(fig)


def fig_cost(res, out):
    """Training time per run vs test AUC (150k, mean over 3 seeds), arrow 256 -> 512."""
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for key, lab in MODELS:
        pts = []
        for d in ("results_v3", "results_v3_512"):
            rr = runs(f"{res}/{d}", f"{key}_glove_lam1")
            pts.append((np.mean([x["meta"]["train_time_s"] for x in rr]) / 60, np.mean([fast_auc(x["ys"], x["p"]) for x in rr])))
        ax.annotate("", xy=pts[1], xytext=pts[0], arrowprops=dict(arrowstyle="->", color="#aaaaaa", lw=1))
        ax.plot(*pts[0], marker=M256, ms=7, color=C256, mec="white", lw=0, zorder=3)
        ax.plot(*pts[1], marker=M512, ms=7, color=C512, mec="white", lw=0, zorder=3)
        off, ha = {"BiLSTM": ((-8, 0), "right"), "MLP": ((7, -12), "left"),
                   "Transformer": ((7, -12), "left")}.get(lab, ((7, 0), "left"))
        ax.annotate(f"{lab}\n{pts[0][0]:.0f}→{pts[1][0]:.0f} min", pts[1], xytext=off, textcoords="offset points",
                    fontsize=6.5, color=INK, va="center", ha=ha, bbox=HALO, zorder=6)
    tf = fast_auc(*(lambda d: (d["ys"], d["p"]))(runs(f"{res}/results_v3", "tfidf")[0]))
    ax.axhline(tf, color=REF, ls="--", lw=1)
    ax.text(55, tf + 0.0006, f"TF-IDF + LR {tf:.3f}", fontsize=6.5, color=INK2, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlim(0.7, 60)
    ax.set_xlabel("Training time per run, minutes (Colab GPU, log scale)")
    ax.set_ylabel("Spoiler ROC-AUC (test)")
    grid(ax, "both")
    ax.legend(handles=legend_handles(extra_ref=False), loc="lower right", fontsize=7)
    fig.savefig(f"{out}/fig_cost_len.pdf")
    fig.savefig(f"{out}/fig_cost_len.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.expanduser("~/Downloads/results_all"))
    ap.add_argument("--out", default="report/springer/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_main(a.res, a.out)
    fig_by_length(a.res, a.out)
    fig_cv(a.res, a.out)
    fig_multitask(a.res, a.out)
    fig_embeddings(a.res, a.out)
    fig_lambda(a.res, a.out)
    fig_roc(a.res, a.out)
    fig_cm(a.res, a.out)
    fig_scaling(a.res, a.out)
    fig_cost(a.res, a.out)
    print("wrote comparison figures (.pdf/.png) to", a.out)


if __name__ == "__main__":
    main()
