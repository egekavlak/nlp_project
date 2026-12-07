"""Word2Vec (own, skip-gram + negative sampling) and GloVe loading."""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import torch


def train_word2vec(token_lists, dim: int = 100, epochs: int = 10, seed: int = 42):
    from gensim.models import Word2Vec

    return Word2Vec(
        sentences=list(token_lists), vector_size=dim, window=5, min_count=2,
        sg=1, negative=5, epochs=epochs, workers=4, seed=seed,
    )


def load_glove(path: str) -> Dict[str, np.ndarray]:
    vecs = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            vecs[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    return vecs


def build_matrix(vocab, source: str, dim: int = 100, train_tokens=None,
                 glove_path: str = "data/glove.6B.100d.txt", cache_dir: str = "results") -> torch.Tensor:
    """Return a (|V|, dim) matrix. source: random | w2v | glove."""
    rng = np.random.RandomState(0)
    mat = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    mat[0] = 0.0
    if source == "random":
        return torch.from_numpy(mat)
    if source == "w2v":
        path = os.path.join(cache_dir, "word2vec.model")
        from gensim.models import Word2Vec

        w2v = Word2Vec.load(path) if os.path.exists(path) else train_word2vec(train_tokens, dim)
        if not os.path.exists(path):
            os.makedirs(cache_dir, exist_ok=True)
            w2v.save(path)
        lookup = lambda w: w2v.wv[w] if w in w2v.wv else None  # noqa: E731
    elif source == "glove":
        g = load_glove(glove_path)
        lookup = g.get  # noqa: E731
    else:
        raise ValueError(source)
    hit = 0
    for w, i in vocab.stoi.items():
        v = lookup(w)
        if v is not None and i > 1:
            mat[i] = v
            hit += 1
    print(f"[{source}] embedding coverage: {hit}/{len(vocab)} vocab words")
    return torch.from_numpy(mat)
