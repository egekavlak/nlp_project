"""Train and evaluate one model. Example:

    python src/train.py --model bilstm_attn --embedding glove
    python src/train.py --model bilstm --embedding w2v --no-clip     # gradient study
    python src/train.py --model bilstm_attn --lam 0                  # single-task
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, os.path.dirname(__file__))
from data import Vocab, load_splits, make_loaders  # noqa: E402
from embeddings import build_matrix  # noqa: E402
from models import MODELS, count_params  # noqa: E402


def get_device():
    if os.environ.get("NLP_DEVICE"):
        return torch.device(os.environ["NLP_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


RATING_LOSS, DECODE = "ce", "argmax"  # set from CLI in main()


def rating_loss(r_logits, y_r, kind):
    """ce: plain cross-entropy (ignores class order); ce_l1: CE + L1 on the expected rating;
    emd: squared earth-mover distance between predicted and true CDF (ordinal-aware)."""
    ce = F.cross_entropy(r_logits, y_r)
    if kind == "ce":
        return ce
    p = F.softmax(r_logits, -1)
    if kind == "ce_l1":
        exp = (p * torch.arange(10, device=p.device)).sum(-1)
        return ce + 0.5 * (exp - y_r.float()).abs().mean()
    if kind == "emd":
        cdf_t = (torch.arange(10, device=p.device)[None, :] >= y_r[:, None]).float()
        return ((p.cumsum(-1) - cdf_t) ** 2).sum(-1).mean()
    raise ValueError(kind)


def compute_loss(s_logit, r_logits, y_s, y_r, pos_weight, lam):
    l_s = F.binary_cross_entropy_with_logits(s_logit, y_s, pos_weight=pos_weight)
    l_r = rating_loss(r_logits, y_r, RATING_LOSS)
    return l_s + lam * l_r, l_s, l_r


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = {"p": [], "r": [], "ys": [], "yr": []}
    for ids, lens, ys, yr in loader:
        s, r, _ = model(ids.to(device), lens)
        out["p"].append(torch.sigmoid(s).cpu())
        if DECODE == "median":  # median of the predicted distribution minimises expected absolute error
            out["r"].append((F.softmax(r, -1).cumsum(-1) < 0.5).sum(-1).clamp(max=9).cpu())
        else:
            out["r"].append(r.argmax(-1).cpu())
        out["ys"].append(ys)
        out["yr"].append(yr)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def metrics(pred):
    ys, p = pred["ys"], pred["p"]
    yhat = (p >= 0.5).astype(int)
    err = (pred["r"] - pred["yr"]).astype(float)
    return {
        "spoiler_f1": f1_score(ys, yhat),
        "spoiler_precision": precision_score(ys, yhat, zero_division=0),
        "spoiler_recall": recall_score(ys, yhat),
        "spoiler_auc": roc_auc_score(ys, p),
        "rating_mae": float(np.abs(err).mean()),
        "rating_rmse": float(np.sqrt((err ** 2).mean())),
        "rating_within1": float((np.abs(err) <= 1).mean()),
        "rating_acc": float((err == 0).mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--embedding", choices=["random", "w2v", "glove"], default="glove")
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--glove", default="data/glove.6B.100d.txt")
    ap.add_argument("--n-samples", type=int, default=40000)
    ap.add_argument("--extra-train", type=int, default=0,
                    help="add this many unused reviews to TRAIN only (val/test unchanged)")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the rating loss; 0 = single-task")
    ap.add_argument("--rating-loss", choices=["ce", "ce_l1", "emd"], default="ce",
                    help="ce = original; ce_l1 / emd respect the order of ratings (try for better mid-range + MAE)")
    ap.add_argument("--decode", choices=["argmax", "median"], default="argmax",
                    help="how a rating is read from the predicted distribution")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="init / shuffling seed (and split seed unless --split-seed)")
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for subset + split; default = --seed (legacy). Fix it to compare runs on one test set.")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    global RATING_LOSS, DECODE
    RATING_LOSS, DECODE = args.rating_loss, args.decode

    set_seed(args.seed)
    device = get_device()
    name = args.tag or (f"{args.model}_{args.embedding}_lam{args.lam}{'_noclip' if args.no_clip else ''}"
                        f"{'_len%d' % args.max_len if args.max_len != 256 else ''}"
                        f"{'_s%d' % args.seed if args.seed != 42 else ''}")
    print(f"== {name} on {device}")

    train, val, test = load_splits(args.data, args.n_samples,
                                   args.seed if args.split_seed is None else args.split_seed, args.extra_train)
    vocab = Vocab(train["tokens"])
    sets, (tr_l, va_l, te_l) = make_loaders(train, val, test, vocab, args.max_len, args.batch_size)
    emb = build_matrix(vocab, args.embedding, 100, train["tokens"], args.glove)

    model = MODELS[args.model](emb).to(device)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    pos_frac = float(train["is_spoiler"].mean())
    pos_weight = torch.tensor((1 - pos_frac) / pos_frac, device=device)  # class-imbalance handling

    history, grad_norms = [], []
    best_val, best_state, bad = float("inf"), None, 0
    best_sp, best_sp_state = float("inf"), None
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for ids, lens, ys, yr in tr_l:
            ids, ys, yr = ids.to(device), ys.to(device), yr.to(device)
            s, r, _ = model(ids, lens)
            loss, _, _ = compute_loss(s, r, ys, yr, pos_weight, args.lam)
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf") if args.no_clip else args.clip)
            grad_norms.append(float(gn))
            opt.step()
            tot, n = tot + loss.item() * len(ys), n + len(ys)
        # validation loss
        model.eval()
        vtot, vn, vs_tot = 0.0, 0, 0.0
        with torch.no_grad():
            for ids, lens, ys, yr in va_l:
                ids, ys, yr = ids.to(device), ys.to(device), yr.to(device)
                s, r, _ = model(ids, lens)
                vl, vls, _ = compute_loss(s, r, ys, yr, pos_weight, args.lam)
                vtot, vn = vtot + vl.item() * len(ys), vn + len(ys)
                vs_tot += vls.item() * len(ys)
        tr_loss, va_loss, va_sp = tot / n, vtot / vn, vs_tot / vn
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "val_spoiler_loss": va_sp})
        if va_sp < best_sp:  # second checkpoint, selected on spoiler loss only (fair multi- vs single-task comparison)
            best_sp = va_sp
            best_sp_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:02d}  train {tr_loss:.4f}  val {va_loss:.4f}  elapsed {time.time() - t0:.0f}s", flush=True)
        if va_loss < best_val:
            best_val, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    pred = predict(model, te_l, device)
    vpred = predict(model, va_l, device)
    model.load_state_dict(best_sp_state)
    pred_sp = predict(model, te_l, device)
    vpred_sp = predict(model, va_l, device)
    res = {"name": name, "args": vars(args), "params": n_params, "train_time_s": train_time,
           "history": history, "grad_norms": grad_norms, "test": metrics(pred), "val": metrics(vpred),
           "test_spsel": metrics(pred_sp), "val_spsel": metrics(vpred_sp)}
    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.out_dir}/{name}.json", "w") as f:
        json.dump(res, f, indent=1)
    extra = {f"val_{k}": v for k, v in vpred.items()}
    extra.update({f"sp_{k}": v for k, v in pred_sp.items()})
    extra.update({f"sp_val_{k}": v for k, v in vpred_sp.items()})
    np.savez(f"{args.out_dir}/{name}_pred.npz", orig_len=sets[2].orig_len, **pred, **extra)
    torch.save({"state": best_state, "args": vars(args), "itos": vocab.itos}, f"{args.out_dir}/{name}.pt")
    print(json.dumps(res["test"], indent=1))
    print(f"params={n_params:,}  time={train_time:.0f}s")


if __name__ == "__main__":
    main()
