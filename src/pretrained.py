"""Meaning-aware models on the SAME split as train.py (same --n-samples / --split-seed), same metrics.

    python src/pretrained.py --method tfidf      # TF-IDF (1-2 grams) + logistic regression   (strong classical baseline)
    python src/pretrained.py --method minilm     # frozen sentence embeddings + logistic regression
    python src/pretrained.py --method distilbert # fine-tuned DistilBERT with the same two heads (spoiler + rating)

Each run writes <out-dir>/<name>.json and <name>_pred.npz in the same format as train.py, so the
result/visualisation cells of the notebook pick them up automatically.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
import train as T  # noqa: E402  (metrics, compute_loss, set_seed, get_device)
from data import load_splits  # noqa: E402
from models import Heads  # noqa: E402


def save(a, name, params, train_time, history, grad_norms, pred, vpred):
    os.makedirs(a.out_dir, exist_ok=True)
    res = {"name": name, "args": vars(a), "params": params, "train_time_s": train_time, "history": history,
           "grad_norms": grad_norms, "test": T.metrics(pred), "val": T.metrics(vpred)}
    res["test_spsel"], res["val_spsel"] = res["test"], res["val"]
    with open(f"{a.out_dir}/{name}.json", "w") as f:
        json.dump(res, f, indent=1)
    np.savez(f"{a.out_dir}/{name}_pred.npz", **pred, **{f"val_{k}": v for k, v in vpred.items()})
    print(json.dumps(res["test"], indent=1))


def labels(df):
    return df.is_spoiler.values.astype(int), (df.rating.values - 1).astype(int)


def pack(p, r, df):
    ys, yr = labels(df)
    return {"p": np.asarray(p), "r": np.asarray(r).astype(int), "ys": ys, "yr": yr}


def fit_heads(Xtr, Xva, Xte, tr, va, te, C):
    from sklearn.linear_model import LogisticRegression
    ys, yr = labels(tr)
    sp = LogisticRegression(C=C, class_weight="balanced", max_iter=300).fit(Xtr, ys)
    rt = LogisticRegression(C=C, max_iter=300).fit(Xtr, yr)
    f = lambda X, df: pack(sp.predict_proba(X)[:, 1], rt.predict(X), df)  # noqa: E731
    return f(Xte, te), f(Xva, va)


def run_tfidf(a, tr, va, te):
    from sklearn.feature_extraction.text import TfidfVectorizer
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True)
    Xtr = vec.fit_transform(tr.text)
    Xva, Xte = vec.transform(va.text), vec.transform(te.text)
    pred, vpred = fit_heads(Xtr, Xva, Xte, tr, va, te, C=4.0)
    save(a, f"tfidf_lr{a.tag}_lam1_s{a.seed}", Xtr.shape[1], time.time() - t0, [], [], pred, vpred)


def run_minilm(a, tr, va, te):
    from sentence_transformers import SentenceTransformer
    t0 = time.time()
    dev = T.get_device()
    st = SentenceTransformer(a.st_model, device=str(dev))
    st.max_seq_length = a.max_len
    enc = lambda df: st.encode(list(df.text), batch_size=256, show_progress_bar=True,  # noqa: E731
                               convert_to_numpy=True, normalize_embeddings=True)
    Xtr, Xva, Xte = enc(tr), enc(va), enc(te)
    pred, vpred = fit_heads(Xtr, Xva, Xte, tr, va, te, C=10.0)
    save(a, f"minilm_lr{a.tag}_lam1_s{a.seed}", Xtr.shape[1], time.time() - t0, [], [], pred, vpred)


class Net(nn.Module):
    """Pretrained encoder + mean pooling + the same two heads used by the other models."""

    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained(name)
        self.drop = nn.Dropout(0.1)
        self.heads = Heads(self.enc.config.hidden_size)

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        h = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.heads(self.drop(h))


def batches(ids, ys, yr, bs, shuffle, pad):
    idx = np.random.permutation(len(ids)) if shuffle else np.arange(len(ids))
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x = torch.full((len(b), max(len(ids[j]) for j in b)), pad, dtype=torch.long)
        for k, j in enumerate(b):
            x[k, :len(ids[j])] = torch.tensor(ids[j])
        yield x, x != pad, torch.tensor(ys[b], dtype=torch.float), torch.tensor(yr[b])


def run_distilbert(a, tr, va, te):
    from transformers import AutoTokenizer
    T.set_seed(a.seed)
    name = f"distilbert{a.tag}_lam{a.lam:g}_s{a.seed}"
    os.makedirs(a.out_dir, exist_ok=True)
    dev = T.get_device()
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")  # noqa: E731
    tok = AutoTokenizer.from_pretrained(a.hf_model)
    enc = lambda df: tok(list(df.text), truncation=True, max_length=a.max_len)["input_ids"]  # noqa: E731
    (itr, iva, ite), pad = (enc(tr), enc(va), enc(te)), tok.pad_token_id
    ys_tr, yr_tr = labels(tr)
    ys_va, yr_va = labels(va)
    ys_te, yr_te = labels(te)

    model = Net(a.hf_model).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": a.lr},
                             {"params": model.heads.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.epochs * int(np.ceil(len(itr) / a.batch_size)); warm = int(0.06 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(warm, 1), max(0.0, (steps - s) / max(steps - warm, 1))))
    pos = float(tr.is_spoiler.mean())
    pos_weight = torch.tensor((1 - pos) / pos, device=dev)

    @torch.no_grad()
    def predict(ids, ys, yr):
        model.eval(); P, R = [], []
        for x, m, _, _ in batches(ids, ys, yr, 128, False, pad):
            with amp():
                s, r = model(x.to(dev), m.to(dev))
            P.append(torch.sigmoid(s.float()).cpu()); R.append(r.float().argmax(-1).cpu())
        return {"p": torch.cat(P).numpy(), "r": torch.cat(R).numpy(), "ys": ys, "yr": yr}

    @torch.no_grad()
    def val_loss():
        model.eval(); tot, n = 0.0, 0
        for x, m, ys, yr in batches(iva, ys_va, yr_va, 128, False, pad):
            with amp():
                s, r = model(x.to(dev), m.to(dev))
            l, _, _ = T.compute_loss(s.float(), r.float(), ys.to(dev), yr.to(dev), pos_weight, a.lam)
            tot, n = tot + l.item() * len(ys), n + len(ys)
        return tot / n

    history, grad_norms, best, best_state, bad = [], [], float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train(); tot, n = 0.0, 0
        for x, m, ys, yr in batches(itr, ys_tr, yr_tr, a.batch_size, True, pad):
            with amp():
                s, r = model(x.to(dev), m.to(dev))
            loss, _, _ = T.compute_loss(s.float(), r.float(), ys.to(dev), yr.to(dev), pos_weight, a.lam)
            opt.zero_grad(); loss.backward()
            grad_norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
            opt.step(); sched.step()
            tot, n = tot + loss.item() * len(ys), n + len(ys)
        vl = val_loss()
        history.append({"epoch": ep, "train_loss": tot / n, "val_loss": vl, "val_spoiler_loss": float("nan")})
        print(f"epoch {ep:02d}  train {tot / n:.4f}  val {vl:.4f}  elapsed {time.time() - t0:.0f}s", flush=True)
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    if a.save_model:
        torch.save({"hf_model": a.hf_model, "state": best_state, "max_len": a.max_len, "args": vars(a)}, f"{a.out_dir}/{name}.pt")
    save(a, name, n_params, train_time, history, grad_norms,
         predict(ite, ys_te, yr_te), predict(iva, ys_va, yr_va))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["tfidf", "minilm", "distilbert"], required=True)
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--n-samples", type=int, default=150000)
    ap.add_argument("--extra-train", type=int, default=0,
                    help="add this many unused reviews to TRAIN only (val/test unchanged)")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5, help="encoder lr (heads use 1e-3)")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--rating-loss", choices=["ce", "ce_l1", "emd"], default="ce")
    ap.add_argument("--hf-model", default="distilbert-base-uncased")
    ap.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out-dir", default="results_v3")
    ap.add_argument("--tag", default="", help="suffix for the run name, e.g. _len512 or _nokw")
    ap.add_argument("--mask-keyword", action="store_true",
                    help="remove the word 'spoiler(s)' from train/val/test text (shortcut ablation)")
    ap.add_argument("--save-model", action="store_true", help="distilbert: also save a .pt (needed by semantic_tests.py)")
    a = ap.parse_args()
    T.RATING_LOSS = a.rating_loss
    tr, va, te = load_splits(a.data, a.n_samples, a.split_seed, a.extra_train)  # identical split to train.py --split-seed
    if a.mask_keyword:
        for d in (tr, va, te):
            d["text"] = d.text.str.replace(r"(?i)\bspoilers?\b", " ", regex=True)
    print(f"train/val/test = {len(tr)}/{len(va)}/{len(te)}  method={a.method}")
    {"tfidf": run_tfidf, "minilm": run_minilm, "distilbert": run_distilbert}[a.method](a, tr, va, te)
