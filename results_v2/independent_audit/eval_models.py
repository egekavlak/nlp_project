"""Run all trained models on the 100 blind-audit reviews (none of which are in our 40k subset)."""
import glob, json, re, sys, os, numpy as np, torch
sys.path.insert(0, "src")
from data import clean_text, tokenize, load_splits
from evalkit import best_threshold, fast_auc
from models import MODELS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
A = "results_v2/independent_audit"; D = "results_v2"
S = json.load(open(f"{A}/blind_sample.json")); key = json.load(open(f"{A}/_key_DO_NOT_OPEN.json")); me = json.load(open(f"{A}/claude_labels_blind.json"))
ids_ = [s["id"] for s in S]; texts = [s["text"] for s in S]
y_ds = np.array([key[str(i)]["is_spoiler"] for i in ids_]); y_me = np.array([me[str(i)]["is_spoiler"] for i in ids_])
toks = [tokenize(clean_text(t)) for t in texts]
P, TH = {}, {}
for f in sorted(glob.glob(f"{D}/*_glove_lam1_s4[2-6].pt")):
    name = os.path.basename(f)[:-3]; cfg, seed = name.rsplit("_s", 1)
    ck = torch.load(f, map_location="cpu"); a = ck["args"]; stoi = {w: i for i, w in enumerate(ck["itos"])}
    model = MODELS[a["model"]](torch.zeros_like(ck["state"]["emb.weight"])); model.load_state_dict(ck["state"]); model.eval()
    enc = [[stoi.get(t, 1) for t in tk[:a["max_len"]]] for tk in toks]
    L = torch.tensor([max(len(e), 1) for e in enc]); X = torch.tensor([e + [0] * (a["max_len"] - len(e)) for e in enc])
    with torch.no_grad(): p = torch.sigmoid(model(X, L)[0]).numpy()
    npz = np.load(f"{D}/{name}_pred.npz"); P.setdefault(cfg, []).append(p); TH.setdefault(cfg, []).append(best_threshold(npz["val_ys"], npz["val_p"]))
# TF-IDF baseline refit exactly as in baselines.py (C chosen on validation there = 1)
tr, va, te = load_splits("data/IMDB_reviews.json", 40000, 42)
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True); Xtr = vec.fit_transform(tr["text"])
lr = LogisticRegression(C=1, class_weight="balanced", max_iter=2000).fit(Xtr, tr["is_spoiler"])
b = np.load(f"{D}/baselines_pred.npz"); assert abs(lr.predict_proba(vec.transform(te["text"]))[:, 1] - b["tfidf_lr__p"]).max() < 1e-6, "refit differs from original baseline"
P["tfidf_lr"] = [lr.predict_proba(vec.transform([clean_text(t) for t in texts]))[:, 1]]; TH["tfidf_lr"] = [float(b["tfidf_lr__thr"])]
def boot_ci(y, p, n=2000, seed=0):
    r = np.random.default_rng(seed); out = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y): out.append(fast_auc(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])
rows = {}
print(f"{'model':26s} {'AUC vs veri etiketi':>22s} {'AUC vs benim kararım':>22s}  {'doğruluk(veri)':>14s} {'dengeli doğr.':>13s} {'ort.p(spoiler etiketli)':>24s} {'ort.p(değil)':>12s}")
for cfg in ["tfidf_lr", "mlp_glove_lam1", "bilstm_glove_lam1", "bilstm_attn_glove_lam1", "transformer_glove_lam1"]:
    ps = P[cfg]; pm = np.mean(ps, axis=0)  # seed-ensemble (mean prob)
    auc_ds = np.mean([fast_auc(y_ds, p) for p in ps]); auc_me = np.mean([fast_auc(y_me, p) for p in ps])
    acc = np.mean([((p >= t) == y_ds).mean() for p, t in zip(ps, TH[cfg])])
    tpr = np.mean([(p[y_ds == 1] >= t).mean() for p, t in zip(ps, TH[cfg])]); tnr = np.mean([(p[y_ds == 0] < t).mean() for p, t in zip(ps, TH[cfg])])
    lo, hi = boot_ci(y_ds, pm)
    rows[cfg] = dict(auc_dataset_label=auc_ds, auc_claude_label=auc_me, acc=acc, tpr=tpr, tnr=tnr, ci=[lo, hi], n_models=len(ps))
    print(f"{cfg:26s} {auc_ds:7.3f} [{lo:.2f},{hi:.2f}]        {auc_me:7.3f}              {acc:10.2f} {np.mean([tpr, tnr]):13.2f} {np.mean([p[y_ds==1].mean() for p in ps]):24.2f} {np.mean([p[y_ds==0].mean() for p in ps]):12.2f}   (recall {tpr:.2f}, özgüllük {tnr:.2f}, {len(ps)} model)")
# the 40 reviews: labeled spoiler by dataset, judged non-spoiler by me
mis = (y_ds == 1) & (y_me == 0); agree_sp = (y_ds == 1) & (y_me == 1); neg = (y_ds == 0) & (y_me == 0)
print("\nGruplara göre modelin ort. spoiler olasılığı (5 seed ortalaması):")
print(f"{'model':26s} {'etiket=spoiler & ben de spoiler (n=10)':>40s} {'etiket=spoiler ama ben değil (n=40)':>38s} {'ikimiz de değil (n=49)':>24s}")
for cfg in ["tfidf_lr", "mlp_glove_lam1", "bilstm_glove_lam1", "bilstm_attn_glove_lam1", "transformer_glove_lam1"]:
    pm = np.mean(P[cfg], axis=0); print(f"{cfg:26s} {pm[agree_sp].mean():40.2f} {pm[mis].mean():38.2f} {pm[neg].mean():24.2f}")
json.dump({"rows": rows, "n": 100}, open(f"{A}/model_eval.json", "w"), indent=1, default=float)
np.savez(f"{A}/model_probs.npz", ids=ids_, y_dataset=y_ds, y_claude=y_me, **{k: np.array(v) for k, v in P.items()})
