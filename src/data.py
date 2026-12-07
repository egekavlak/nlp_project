"""Data pipeline: load IMDB Spoiler Dataset, subset, split, tokenise, build vocab."""
from __future__ import annotations

import html
import re
from collections import Counter
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

PAD, UNK = "<pad>", "<unk>"
_TOKEN_RE = re.compile(r"[a-z0-9']+|[^\sa-z0-9]")
_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str) -> str:
    text = html.unescape(str(text))
    text = _TAG_RE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def load_splits(
    path: str, n_samples: int = 40000, seed: int = 42, extra_train: int = 0
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load IMDB_reviews.json (JSON lines), drop missing ratings, take a
    spoiler-stratified subset and split 70/15/15 with a fixed seed.

    extra_train > 0: add that many reviews (stratified) from the part of the dataset that was NOT
    in the n_samples subset to the TRAINING split only. Validation and test stay exactly the same
    as with extra_train=0, so runs with different training sizes are comparable on one test set."""
    df = pd.read_json(path, lines=True)
    df = df[["review_text", "is_spoiler", "rating"]].dropna(subset=["rating", "review_text"])
    df["rating"] = df["rating"].astype(int).clip(1, 10)
    df["is_spoiler"] = df["is_spoiler"].astype(int)
    pool = None
    if n_samples and len(df) > n_samples:
        df, pool = train_test_split(
            df, train_size=n_samples, stratify=df["is_spoiler"], random_state=seed
        )
    df["text"] = df["review_text"].map(clean_text)
    df["tokens"] = df["text"].map(tokenize)
    df = df.reset_index(drop=True)
    train, rest = train_test_split(df, train_size=0.70, stratify=df["is_spoiler"], random_state=seed)
    val, test = train_test_split(rest, train_size=0.50, stratify=rest["is_spoiler"], random_state=seed)
    if extra_train:
        if pool is None or extra_train > len(pool):
            raise ValueError(f"extra_train={extra_train} but only {0 if pool is None else len(pool)} unused reviews")
        extra = pool if extra_train == len(pool) else train_test_split(
            pool, train_size=extra_train, stratify=pool["is_spoiler"], random_state=seed)[0]
        extra = extra.copy()
        extra["text"] = extra["review_text"].map(clean_text)
        extra["tokens"] = extra["text"].map(tokenize)
        train = pd.concat([train, extra])
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class Vocab:
    """Built from the training split only."""

    def __init__(self, token_lists, min_freq: int = 2, max_size: int = 30000):
        counts = Counter(t for toks in token_lists for t in toks)
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = [PAD, UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: List[str], max_len: int) -> Tuple[List[int], int]:
        ids = [self.stoi.get(t, 1) for t in tokens[:max_len]]
        n = max(len(ids), 1)
        ids = ids + [0] * (max_len - len(ids))
        return ids, n


class ReviewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab, max_len: int = 256):
        enc = [vocab.encode(t, max_len) for t in df["tokens"]]
        self.ids = torch.tensor([e[0] for e in enc], dtype=torch.long)
        self.lengths = torch.tensor([e[1] for e in enc], dtype=torch.long)
        self.spoiler = torch.tensor(df["is_spoiler"].values, dtype=torch.float)
        self.rating = torch.tensor(df["rating"].values - 1, dtype=torch.long)  # 0..9
        # original (untruncated) length in tokens, for the length analysis
        self.orig_len = np.array([len(t) for t in df["tokens"]])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.lengths[i], self.spoiler[i], self.rating[i]


def make_loaders(train, val, test, vocab, max_len=256, batch_size=64):
    sets = [ReviewDataset(d, vocab, max_len) for d in (train, val, test)]
    loaders = [
        DataLoader(sets[0], batch_size=batch_size, shuffle=True),
        DataLoader(sets[1], batch_size=batch_size),
        DataLoader(sets[2], batch_size=batch_size),
    ]
    return sets, loaders
