"""Result analysis.

    python src/analyze.py table                 # comparison table (markdown)
    python src/analyze.py curves NAME [NAME..]  # loss curves + gradient norms
    python src/analyze.py length NAME [NAME..]  # spoiler F1 by review length
    python src/analyze.py attention NAME        # attention heat maps (bilstm_attn / transformer)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from data import Vocab, load_splits  # noqa: E402
from models import MODELS  # noqa: E402

os.makedirs("results/figures", exist_ok=True)


def load(name):
    with open(f"results/{name}.json") as f:
        return json.load(f)


def table():
    rows = [load(os.path.basename(p)[:-5]) for p in sorted(glob.glob("results/*.json"))]
    print("| run | spoiler F1 | AUC | precision | recall | rating MAE | RMSE | ±1 acc | params | time (s) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        t = r["test"]
        print(f"| {r['name']} | {t['spoiler_f1']:.3f} | {t['spoiler_auc']:.3f} | {t['spoiler_precision']:.3f} | "
              f"{t['spoiler_recall']:.3f} | {t['rating_mae']:.2f} | {t['rating_rmse']:.2f} | "
              f"{t['rating_within1']:.3f} | {r['params']:,} | {r['train_time_s']:.0f} |")


def curves(names):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for n in names:
        r = load(n)
        ep = [h["epoch"] for h in r["history"]]
        ax[0].plot(ep, [h["train_loss"] for h in r["history"]], "--", label=f"{n} train")
        ax[0].plot(ep, [h["val_loss"] for h in r["history"]], label=f"{n} val")
        gn = np.array(r["grad_norms"])
        k = 50
        ax[1].plot(np.convolve(gn, np.ones(k) / k, mode="valid") if len(gn) > k else gn, label=n)
    ax[0].set(xlabel="epoch", ylabel="loss", title="Loss curves")
    ax[1].set(xlabel="step", ylabel="grad norm (pre-clip, smoothed)", title="Gradient norms", yscale="log")
    ax[0].legend(fontsize=7), ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("results/figures/curves.png", dpi=150)


def length(names):
    bins = [(0, 100), (100, 200), (200, 400), (400, 10**9)]
    labels = ["<100", "100-200", "200-400", "400+"]
    fig, ax = plt.subplots(figsize=(7, 4))
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        d = np.load(f"results/{n}_pred.npz")
        f1s = []
        for lo, hi in bins:
            m = (d["orig_len"] >= lo) & (d["orig_len"] < hi)
            f1s.append(f1_score(d["ys"][m], (d["p"][m] >= 0.5).astype(int)) if m.sum() and d["ys"][m].any() else 0)
        ax.bar(np.arange(len(bins)) + j * w, f1s, w, label=n)
        print(n, dict(zip(labels, np.round(f1s, 3))))
    ax.set_xticks(np.arange(len(bins)) + 0.4 - w / 2)
    ax.set_xticklabels(labels)
    ax.set(xlabel="review length (tokens)", ylabel="spoiler F1", title="Performance by review length")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("results/figures/length.png", dpi=150)


def attention(name, n_examples=4):
    ck = torch.load(f"results/{name}.pt", map_location="cpu")
    a = ck["args"]
    train, val, test = load_splits(a["data"], a["n_samples"], a["seed"])
    vocab = Vocab(train["tokens"])
    emb = torch.zeros_like(ck["state"]["emb.weight"])
    model = MODELS[a["model"]](emb)
    model.load_state_dict(ck["state"])
    model.eval()
    picks = list(test[test.is_spoiler == 1].index[: n_examples // 2]) + list(test[test.is_spoiler == 0].index[: n_examples // 2])
    fig, axes = plt.subplots(len(picks), 1, figsize=(14, 1.6 * len(picks)))
    for ax, i in zip(np.atleast_1d(axes), picks):
        toks = test.tokens[i][: a["max_len"]][:40]
        ids, n = vocab.encode(test.tokens[i], a["max_len"])
        with torch.no_grad():
            s, _, att = model(torch.tensor([ids]), torch.tensor([n]))
        w = att[0][: len(toks)].numpy()
        ax.imshow(w[None, :], aspect="auto", cmap="Reds")
        ax.set_xticks(range(len(toks)))
        ax.set_xticklabels(toks, rotation=70, fontsize=7)
        ax.set_yticks([])
        ax.set_title(f"true spoiler={test.is_spoiler[i]}  p(spoiler)={torch.sigmoid(s).item():.2f}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(f"results/figures/attention_{name}.png", dpi=150)


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"table": lambda: table(), "curves": lambda: curves(rest), "length": lambda: length(rest),
     "attention": lambda: attention(rest[0])}[cmd]()
