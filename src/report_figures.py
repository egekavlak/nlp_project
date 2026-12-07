"""Report figures from finished runs in results/.  python src/report_figures.py"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
COL = {"mlp": "#8c8c8c", "bilstm": "#4c72b0", "bilstm_attn": "#55a868", "transformer": "#c44e52"}
LABEL = {"mlp": "MLP", "bilstm": "BiLSTM", "bilstm_attn": "BiLSTM+Attn", "transformer": "Transformer"}


def runs():
    return {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob("results/*_lam*.json")}


def model_comparison(R):
    names = [f"{m}_glove_lam1.0" for m in COL if f"{m}_glove_lam1.0" in R]
    ms = [R[n]["args"]["model"] for n in names]
    panels = [("Spoiler F1", lambda r: r["test"]["spoiler_f1"]), ("Spoiler ROC-AUC", lambda r: r["test"]["spoiler_auc"]),
              ("Rating MAE (lower is better)", lambda r: r["test"]["rating_mae"]),
              ("Parameters (M)", lambda r: r["params"] / 1e6), ("Training time (s)", lambda r: r["train_time_s"])]
    fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6))
    for a, (title, f) in zip(ax, panels):
        vals = [f(R[n]) for n in names]
        bars = a.bar([LABEL[m] for m in ms], vals, color=[COL[m] for m in ms])
        a.bar_label(bars, fmt="%.2f" if max(vals) < 50 else "%.0f", fontsize=8)
        a.set_title(title, fontsize=10)
        a.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/model_comparison.png", dpi=170)


def loss_curves(R):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for m in COL:
        r = R.get(f"{m}_glove_lam1.0")
        if r:
            ep = [h["epoch"] for h in r["history"]]
            ax[0].plot(ep, [h["train_loss"] for h in r["history"]], color=COL[m], label=LABEL[m])
            ax[1].plot(ep, [h["val_loss"] for h in r["history"]], color=COL[m], label=LABEL[m])
    ax[0].set(title="Training loss", xlabel="epoch", ylabel="L_spoiler + L_rating")
    ax[1].set(title="Validation loss (early-stopping criterion)", xlabel="epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/loss_curves.png", dpi=170)


def gradient_study(R):
    a, b = R.get("bilstm_glove_lam1.0"), R.get("bilstm_glove_lam1.0_noclip")
    if not (a and b):
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for r, lab, c in [(a, "with clipping (1.0)", "#4c72b0"), (b, "no clipping", "#dd8452")]:
        g = np.array(r["grad_norms"])
        k = 25
        ax[0].plot(np.convolve(g, np.ones(k) / k, mode="valid"), color=c, label=lab)
        ax[1].plot([h["val_loss"] for h in r["history"]], marker="o", color=c, label=lab)
    ax[0].set(title="BiLSTM gradient norm (pre-clip, smoothed)", xlabel="step", ylabel="norm", yscale="log")
    ax[1].set(title="BiLSTM validation loss", xlabel="epoch")
    ax[0].legend(), ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/gradient_study.png", dpi=170)


def embedding_comparison(R):
    pairs = [("MLP", "mlp"), ("BiLSTM", "bilstm")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, (title, key) in zip(ax, [("Spoiler F1", "spoiler_f1"), ("Spoiler AUC", "spoiler_auc"), ("Rating MAE", "rating_mae")]):
        for j, (emb, c) in enumerate([("glove", "#4c72b0"), ("w2v", "#55a868")]):
            vals = [R[f"{m}_{emb}_lam1.0"]["test"][key] if f"{m}_{emb}_lam1.0" in R else 0 for _, m in pairs]
            bars = a.bar(np.arange(2) + j * 0.38, vals, 0.38, color=c, label="GloVe" if emb == "glove" else "Word2Vec (ours)")
            a.bar_label(bars, fmt="%.3f", fontsize=7)
        a.set_xticks(np.arange(2) + 0.19)
        a.set_xticklabels([p[0] for p in pairs])
        a.set_title(title, fontsize=10)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/embedding_downstream.png", dpi=170)


def multitask(R):
    rows = [(m, R.get(f"{m}_glove_lam1.0"), R.get(f"{m}_glove_lam0.0")) for m in ("bilstm_attn", "transformer")]
    rows = [r for r in rows if r[1] and r[2]]
    if not rows:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.4))
    for a, key in zip(ax, ["spoiler_f1", "spoiler_auc"]):
        for j, (lab, idx, c) in enumerate([("single-task (spoiler only)", 2, "#8c8c8c"), ("multi-task (+ rating)", 1, "#55a868")]):
            vals = [r[idx]["test"][key] for r in rows]
            bars = a.bar(np.arange(len(rows)) + j * 0.38, vals, 0.38, color=c, label=lab)
            a.bar_label(bars, fmt="%.3f", fontsize=8)
        a.set_xticks(np.arange(len(rows)) + 0.19)
        a.set_xticklabels([LABEL[r[0]] for r in rows])
        a.set_title(key.replace("_", " ").title(), fontsize=10)
        a.set_ylim(0, 1)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/multitask_vs_single.png", dpi=170)


def rating_confusion(R):
    ms = [m for m in COL if f"{m}_glove_lam1.0" in R]
    fig, ax = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.6))
    for a, m in zip(np.atleast_1d(ax), ms):
        d = np.load(f"results/{m}_glove_lam1.0_pred.npz")
        cm = np.zeros((10, 10))
        for t, p in zip(d["yr"], d["r"]):
            cm[t, p] += 1
        cm = cm / cm.sum(1, keepdims=True).clip(1)
        a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        a.set_xticks(range(10)), a.set_xticklabels(range(1, 11), fontsize=7)
        a.set_yticks(range(10)), a.set_yticklabels(range(1, 11), fontsize=7)
        a.set(title=LABEL[m], xlabel="predicted", ylabel="true")
    fig.suptitle("Rating confusion matrices (row-normalised)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/rating_confusion.png", dpi=170)


def embedding_space():
    """PCA of a few movie words in our Word2Vec vs GloVe (shows domain specificity)."""
    from gensim.models import Word2Vec

    from embeddings import load_glove

    words = ["twist", "ending", "plot", "dies", "killed", "death", "reveal", "spoiler", "actor", "actress",
             "director", "boring", "dull", "brilliant", "masterpiece", "sequel", "scene", "movie", "film"]
    w2v = Word2Vec.load("results/word2vec.model").wv
    g = load_glove("data/glove.6B.100d.txt")
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, (title, get) in zip(ax, [("Word2Vec trained on IMDB reviews", lambda w: w2v[w] if w in w2v else None),
                                    ("GloVe 6B (pre-trained)", g.get)]):
        ws = [w for w in words if get(w) is not None]
        X = np.stack([get(w) for w in ws])
        X = X - X.mean(0)
        _, _, vt = np.linalg.svd(X, full_matrices=False)
        P = X @ vt[:2].T
        a.scatter(P[:, 0], P[:, 1], s=18, color="#4c72b0")
        for w, (x, y) in zip(ws, P):
            a.annotate(w, (x, y), fontsize=9, xytext=(3, 3), textcoords="offset points")
        a.set_title(title, fontsize=10)
        a.set_xticks([]), a.set_yticks([])
    fig.tight_layout()
    fig.savefig(f"{OUT}/embedding_space.png", dpi=170)


if __name__ == "__main__":
    R = runs()
    print("runs:", sorted(R))
    for f in (model_comparison, loss_curves, gradient_study, embedding_comparison, multitask, rating_confusion):
        f(R)
    embedding_space()
    print("figures:", sorted(os.listdir(OUT)))


def final_figures():
    S = json.load(open("results/final_summary.json"))
    ms = list(COL)
    # 1) seeds: mean ± std with individual seeds
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, (k, title) in zip(ax, [("spoiler_f1", "Spoiler F1"), ("spoiler_auc", "Spoiler ROC-AUC"), ("rating_mae", "Rating MAE (lower is better)")]):
        for i, m in enumerate(ms):
            mean, std, pts = S["seeds"][m][k]
            a.bar(i, mean, yerr=std, capsize=4, color=COL[m], alpha=0.85)
            a.scatter([i] * 3, pts, color="k", s=10, zorder=3)
        a.set_xticks(range(4)), a.set_xticklabels([LABEL[m] for m in ms], rotation=20, fontsize=8)
        a.set_title(title, fontsize=10)
        if k != "rating_mae":
            a.set_ylim(0.4 if k == "spoiler_f1" else 0.6, None)
    fig.suptitle("Mean ± std over 3 seeds / splits (dots = individual runs)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/seeds_mean_std.png", dpi=170)
    # 2) 256 vs 512 tokens
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for a, (k, title) in zip(ax, [("spoiler_f1", "Spoiler F1"), ("spoiler_auc", "Spoiler ROC-AUC"), ("rating_mae", "Rating MAE")]):
        for j, (L_, c) in enumerate([(256, "#8c8c8c"), (512, "#55a868")]):
            vals = [S["len"][f"{m}_{L_}"][k] for m in ("mlp", "transformer", "bilstm_attn")]
            bars = a.bar(np.arange(3) + j * 0.38, vals, 0.38, color=c, label=f"{L_} tokens")
            a.bar_label(bars, fmt="%.3f" if k != "rating_mae" else "%.2f", fontsize=7)
        a.set_xticks(np.arange(3) + 0.19), a.set_xticklabels(["MLP", "Transformer", "BiLSTM+Attn"], fontsize=8)
        a.set_title(title, fontsize=10)
        if k != "rating_mae":
            a.set_ylim(0.4 if k == "spoiler_f1" else 0.6, None)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/max_len_256_vs_512.png", dpi=170)
    # 3) lambda tuning (validation)
    ls = ["0.25", "0.5", "1.0", "2.0"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, (k, title) in zip(ax, [("spoiler_f1", "Validation spoiler F1"), ("spoiler_auc", "Validation spoiler AUC"), ("rating_mae", "Validation rating MAE")]):
        a.plot(ls, [S["lam"][l]["val"][k] for l in ls], marker="o", color="#c44e52")
        a.set_title(title, fontsize=10), a.set_xlabel("λ (rating loss weight)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/lambda_tuning.png", dpi=170)


final_figures()
