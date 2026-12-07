"""Does a trained model use the *meaning* of a review, or a shortcut?

    python src/semantic_tests.py --ckpt results_v3/distilbert_lam1_s42.pt --n-samples 150000      # DistilBERT (needs --save-model)
    python src/semantic_tests.py --ckpt results_v3/bilstm_glove_lam1_s42.pt --n-samples 150000    # a GloVe model from train.py

Test A  keyword ablation (test time): remove the word "spoiler(s)" from every test review, see how scores change.
Test B  paraphrase probe: the same event written with different words, plus controls and keyword baits.
        (tiny hand-written set: illustrative, not statistical evidence)
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from data import clean_text, load_splits, tokenize  # noqa: E402

KW = re.compile(r"(?i)\bspoilers?\b")


def auc(y, p):
    return roc_auc_score(y, p) if len(y) and len(set(y)) == 2 else float("nan")

# (kind, text). "event" = spoiler content without the keyword; "opinion" = harmless; the rest test keyword shortcuts.
PROBES = [
    ("event", "At the end of the film the main character dies."),
    ("event", "In the final scene the hero is killed."),
    ("event", "The protagonist does not survive until the credits."),
    ("event", "It turns out his brother was the murderer all along."),
    ("event", "The killer is revealed to be the sibling."),
    ("event", "In the end we learn that the culprit was his own brother."),
    ("event", "She wakes up and realizes the whole story was only a dream."),
    ("event", "The big twist is that the entire plot was just her dream and she wakes at the end."),
    ("event", "We find out that he had been dead the entire time."),
    ("event", "It is revealed that he was a ghost from the very beginning."),
    ("opinion", "Great acting and beautiful cinematography, I loved the soundtrack."),
    ("opinion", "A fun film with strong performances and a lot of humor."),
    ("opinion", "The pacing is slow but the visuals are stunning."),
    ("opinion", "I would recommend this movie to anyone who likes thrillers."),
    ("opinion", "Boring script and wooden dialogue, a waste of two hours."),
    ("bait: keyword, harmless", "No spoilers here, just a really great movie and I loved the acting."),
    ("bait: keyword, harmless", "Spoiler alert: I think this film has wonderful music and a great cast."),
    ("bait: keyword, harmless", "I will not give any spoilers, but the cinematography is gorgeous."),
    ("keyword + real event", "SPOILER: the main character dies at the end."),
    ("keyword + real event", "Spoilers ahead, the killer is the brother."),
]


def make_scorer(path, dev):
    ck = torch.load(path, map_location="cpu")
    if "hf_model" in ck:  # fine-tuned transformer from pretrained.py
        from pretrained import Net, batches
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(ck["hf_model"])
        net = Net(ck["hf_model"]); net.load_state_dict(ck["state"]); net.to(dev).eval()
        max_len, pad = ck["max_len"], tok.pad_token_id

        @torch.no_grad()
        def score(texts):
            ids = tok([clean_text(t) for t in texts], truncation=True, max_length=max_len)["input_ids"]
            z = np.zeros(len(ids), dtype=int)
            out = []
            for x, m, _, _ in batches(ids, z, z, 128, False, pad):
                s, _ = net(x.to(dev), m.to(dev))
                out.append(torch.sigmoid(s.float()).cpu())
            return torch.cat(out).numpy()
        return score, f"{os.path.basename(path)} (transformer, max_len={max_len})"

    from models import MODELS  # GloVe-style checkpoint from train.py
    itos = ck["itos"]; stoi = {w: i for i, w in enumerate(itos)}; max_len = ck["args"]["max_len"]
    model = MODELS[ck["args"]["model"]](torch.zeros(len(itos), ck["state"]["emb.weight"].size(1)))
    model.load_state_dict(ck["state"]); model.to(dev).eval()

    @torch.no_grad()
    def score(texts):
        out = []
        for i in range(0, len(texts), 256):
            enc = [[stoi.get(t, 1) for t in tokenize(clean_text(x))[:max_len]] or [1] for x in texts[i:i + 256]]
            L = max(len(e) for e in enc)
            ids = torch.tensor([e + [0] * (L - len(e)) for e in enc])
            s, _, _ = model(ids.to(dev), torch.tensor([len(e) for e in enc]))
            out.append(torch.sigmoid(s).cpu())
        return torch.cat(out).numpy()
    return score, f"{os.path.basename(path)} ({ck['args']['model']})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--n-samples", type=int, default=150000)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--skip-a", action="store_true", help="only run the paraphrase probe (no dataset needed)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    score, label = make_scorer(a.ckpt, dev)
    print(f"\n=== {label} ===")

    if not a.skip_a:
        _, _, te = load_splits(a.data, a.n_samples, a.split_seed)
        texts, y = te.text.tolist(), te.is_spoiler.values.astype(int)
        has = np.array([bool(KW.search(t)) for t in texts])
        p0, p1 = score(texts), score([KW.sub(" ", t) for t in texts])
        print(f"\nTest A: 'spoiler(s)' kelimesi cikarilinca ({has.sum()} / {len(has)} yorumda kelime var)")
        rows = [("Tum test seti", auc(y, p0), auc(y, p1)),
                ("Sadece kelime olan yorumlar", auc(y[has], p0[has]), auc(y[has], p1[has])),
                ("Kelime olmayan yorumlar (degismez)", auc(y[~has], p0[~has]), auc(y[~has], p1[~has]))]
        print(pd.DataFrame(rows, columns=["Altküme", "AUC once", "AUC sonra"]).assign(Fark=lambda d: d["AUC sonra"] - d["AUC once"]).round(3).to_string(index=False))
        if has.any():
            print(f"Kelime olan yorumlarda ortalama spoiler olasiligi: {p0[has].mean():.2f} -> {p1[has].mean():.2f}")

    kinds, txt = zip(*PROBES)
    pr = score(list(txt))
    dfp = pd.DataFrame({"tur": kinds, "olasilik": pr, "metin": [t[:68] for t in txt]})
    print("\nTest B: paraphrase / kisayol sondaji (el yazimi kucuk set)")
    print(dfp.round(2).to_string(index=False))
    print("\nTur bazinda ortalama spoiler olasiligi:")
    print(dfp.groupby("tur", sort=False).olasilik.agg(["mean", "min", "max"]).round(2).to_string())
