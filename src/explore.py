"""Week 1: dataset exploration. Prints statistics and saves figures to results/figures/.

    python src/explore.py
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/IMDB_reviews.json")
args = ap.parse_args()
os.makedirs("results/figures", exist_ok=True)

df = pd.read_json(args.data, lines=True)[["review_text", "is_spoiler", "rating"]]
print("rows:", len(df), "| missing rating:", int(df.rating.isna().sum()))
df = df.dropna(subset=["rating"])
df["rating"] = df.rating.astype(int)
df["n_tok"] = df.review_text.str.split().str.len()

sp = df.is_spoiler.mean()
print(f"spoiler share: {sp:.3f}  (majority-class accuracy {1 - sp:.3f})")
print("rating distribution:\n", df.rating.value_counts(normalize=True).sort_index().round(3).to_string())
print("mean rating  spoiler / non-spoiler:", df[df.is_spoiler].rating.mean().round(2), df[~df.is_spoiler].rating.mean().round(2))
print("length (words) quantiles:\n", df.n_tok.quantile([.1, .25, .5, .75, .9, .95, .99]).to_string())
print("mean length  spoiler / non-spoiler:", df[df.is_spoiler].n_tok.mean().round(1), df[~df.is_spoiler].n_tok.mean().round(1))
print(f"share of reviews longer than 256 words: {(df.n_tok > 256).mean():.3f}")

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].bar(["non-spoiler", "spoiler"], [(~df.is_spoiler).sum(), df.is_spoiler.sum()], color=["#4c72b0", "#c44e52"])
ax[0].set(title="Spoiler label balance", ylabel="reviews")
r = df.groupby(["rating", "is_spoiler"]).size().unstack(fill_value=0)
r.plot.bar(ax=ax[1], stacked=True, color=["#4c72b0", "#c44e52"], legend=False)
ax[1].set(title="Rating distribution", xlabel="rating", ylabel="reviews")
for lab, c in [(False, "#4c72b0"), (True, "#c44e52")]:
    ax[2].hist(df[df.is_spoiler == lab].n_tok.clip(upper=1500), bins=60, alpha=0.6, color=c, density=True,
               label="spoiler" if lab else "non-spoiler")
ax[2].axvline(256, color="k", ls="--", lw=1)
ax[2].set(title="Review length (words; dashed = 256 cut-off)", xlabel="words")
ax[2].legend()
fig.tight_layout()
fig.savefig("results/figures/data_exploration.png", dpi=150)
