"""Run a trained checkpoint on your own reviews.

    python src/predict.py --ckpt results_v2/bilstm_attn_glove_lam1_s42.pt --text "I loved it, but the ending where he dies ..."
    python src/predict.py --ckpt results_v2/bilstm_attn_glove_lam1_s42.pt --file reviews.txt   # one review per line
    python src/predict.py --ckpt results_v2/bilstm_attn_glove_lam1_s42.pt                       # interactive (type a review, Enter)

Prints spoiler probability, predicted rating (1-10) and, for attention models, the most-attended words.
Note: reviews are tokenised exactly as in training (lower-case, HTML stripped, max_len from the checkpoint).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from data import clean_text, tokenize  # noqa: E402
from models import MODELS  # noqa: E402


def load(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location="cpu")
    itos = ck["itos"]
    emb_dim = ck["state"]["emb.weight"].size(1)
    model = MODELS[ck["args"]["model"]](torch.zeros(len(itos), emb_dim))  # real weights come from the state dict
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), {w: i for i, w in enumerate(itos)}, ck["args"]["max_len"], ck["args"]


@torch.no_grad()
def run(model, stoi, max_len, text, device):
    toks = tokenize(clean_text(text))[:max_len]
    ids = [stoi.get(t, 1) for t in toks] or [1]
    n = len(ids)
    x = torch.tensor([ids + [0] * (max_len - n)], device=device)
    s, r, att = model(x, torch.tensor([n]))
    p = torch.sigmoid(s)[0].item()
    probs = torch.softmax(r[0], -1).cpu()
    rating = int(probs.argmax()) + 1
    exp_rating = float((probs * torch.arange(1, 11)).sum())
    top = []
    if att is not None:
        a = att[0, :n].cpu()
        k = min(5, n)
        top = [(toks[i], float(a[i])) for i in a.topk(k).indices.tolist()]
    unk = sum(i == 1 for i in ids) / n
    return p, rating, exp_rating, top, n, unk


def show(model, stoi, max_len, text, device, thr):
    p, rating, exp_r, top, n, unk = run(model, stoi, max_len, text, device)
    label = "SPOILER" if p >= thr else "spoiler degil"
    print(f"\n> {text[:110]}{'...' if len(text) > 110 else ''}")
    print(f"  spoiler olasiligi: {p:.2f}  -> {label} (esik {thr})")
    print(f"  tahmini puan: {rating}/10  (beklenen deger {exp_r:.1f})   [{n} kelime, bilinmeyen kelime orani {unk:.0%}]")
    if top:
        print("  en cok dikkat edilen kelimeler:", ", ".join(f"{w}({a:.2f})" for w, a in top))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="path to a .pt checkpoint written by train.py")
    ap.add_argument("--text", help="a single review")
    ap.add_argument("--file", help="text file, one review per line")
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    dev = torch.device("cpu")
    model, stoi, max_len, args = load(a.ckpt, dev)
    print(f"model: {args['model']} (lam={args['lam']}, n_samples={args['n_samples']})")
    if a.text:
        show(model, stoi, max_len, a.text, dev, a.threshold)
    elif a.file:
        for line in open(a.file, encoding="utf-8"):
            if line.strip():
                show(model, stoi, max_len, line.strip(), dev, a.threshold)
    else:
        print("Bir yorum yaz (cikmak icin bos satir):")
        while True:
            try:
                t = input("> ").strip()
            except EOFError:
                break
            if not t:
                break
            show(model, stoi, max_len, t, dev, a.threshold)
