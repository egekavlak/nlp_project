"""Intrinsic embedding study: own Word2Vec (IMDB) vs pre-trained GloVe.

    python src/embedding_study.py
Extrinsic evaluation = train.py with --embedding w2v / glove (Model 1 and 2).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from data import load_splits  # noqa: E402
from embeddings import load_glove, train_word2vec  # noqa: E402

NEIGHBOUR_WORDS = ["twist", "ending", "plot", "dies", "actor", "boring", "sequel", "spoiler"]
ANALOGIES = [  # a is to b as c is to ?
    ("good", "better", "bad", "worse"),
    ("man", "king", "woman", "queen"),
    ("actor", "actress", "king", "queen"),
    ("great", "greatest", "bad", "worst"),
    ("movie", "movies", "film", "films"),
]


class Space:
    def __init__(self, words, matrix):
        self.w2i = {w: i for i, w in enumerate(words)}
        self.words = words
        self.m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True).clip(1e-8)

    def nn(self, query, k=5, exclude=()):
        sims = self.m @ query
        out = []
        for i in np.argsort(-sims):
            if self.words[i] not in exclude:
                out.append(self.words[i])
            if len(out) == k:
                break
        return out


def report(name, space: Space):
    print(f"\n===== {name} =====")
    for w in NEIGHBOUR_WORDS:
        if w in space.w2i:
            print(f"{w:10s} -> {', '.join(space.nn(space.m[space.w2i[w]], 5, {w}))}")
        else:
            print(f"{w:10s} -> (out of vocabulary)")
    ok = tot = 0
    for a, b, c, d in ANALOGIES:
        if all(x in space.w2i for x in (a, b, c, d)):
            q = space.m[space.w2i[b]] - space.m[space.w2i[a]] + space.m[space.w2i[c]]
            pred = space.nn(q, 1, {a, b, c})[0]
            tot += 1
            ok += pred == d
            print(f"{a}:{b} :: {c}:? -> {pred} (expected {d})")
    if tot:
        print(f"analogy accuracy: {ok}/{tot}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--glove", default="data/glove.6B.100d.txt")
    ap.add_argument("--n-samples", type=int, default=40000)
    args = ap.parse_args()

    train, _, _ = load_splits(args.data, args.n_samples)
    w2v = train_word2vec(train["tokens"], dim=100)
    os.makedirs("results", exist_ok=True)
    w2v.save("results/word2vec.model")
    report("Word2Vec (skip-gram, IMDB)", Space(list(w2v.wv.index_to_key), w2v.wv.vectors))

    g = load_glove(args.glove)
    words = list(g.keys())
    report("GloVe 6B 100d", Space(words, np.stack([g[w] for w in words])))


if __name__ == "__main__":
    main()
