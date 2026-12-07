"""More figures from results_v2: per-seed spread, ROC/PR, length, rating confusion, thresholds, embeddings, attention."""
import glob, json, os, re, sys
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, os.path.dirname(__file__))
from data import Vocab, load_splits  # noqa: E402
from evalkit import best_threshold, fast_auc  # noqa: E402
from models import MODELS  # noqa: E402

D = "results_v2"; OUT = f"{D}/figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
NAME = {"tfidf_lr": "TF-IDF + LR", "bilstm_attn_glove_lam1": "BiLSTM+Attn", "bilstm_glove_lam1": "BiLSTM",
        "mlp_glove_lam1": "MLP", "transformer_glove_lam1": "Transformer"}
COL = {"tfidf_lr": "#d95f02", "bilstm_attn_glove_lam1": "#1b9e77", "bilstm_glove_lam1": "#7570b3",
       "mlp_glove_lam1": "#4c78a8", "transformer_glove_lam1": "#e7298a"}
ORDER = list(NAME)

runs = defaultdict(dict)
for f in sorted(glob.glob(f"{D}/*_s*_pred.npz")):
    m = re.match(r"(.*)_s(\d+)_pred\.npz", os.path.basename(f))
    d = np.load(f)
    if "val_p" in d.files:
        runs[m.group(1)][int(m.group(2))] = {k: d[k] for k in d.files}
b = np.load(f"{D}/baselines_pred.npz")
ys, yr = b["ys"], b["yr"]
runs["tfidf_lr"][0] = {"p": b["tfidf_lr__p"], "r": b["tfidf_lr__r"], "ys": ys, "yr": yr, "val_p": b["tfidf_lr__val_p"],
                       "val_ys": b["val_ys"], "orig_len": runs["mlp_glove_lam1"][42]["orig_len"]}
thr = lambda r: best_threshold(r["val_ys"], r["val_p"])

# 5) per-seed spread
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, (key, t) in zip(ax, [("auc", "Spoiler AUC"), ("mae", "Puan MAE (düşük = iyi)")]):
    for i, c in enumerate(ORDER):
        v = [fast_auc(r["ys"], r["p"]) if key == "auc" else np.abs(r["r"] - r["yr"]).mean() for r in runs[c].values()]
        a.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color=COL[c], s=35, zorder=3)
        a.hlines(np.mean(v), i - .25, i + .25, color="k", lw=1.5)
    a.set_xticks(range(5)); a.set_xticklabels([NAME[c] for c in ORDER], rotation=20, fontsize=8); a.set_title(t)
fig.suptitle("Her nokta ayrı bir eğitim (5 seed); çizgi ortalama. Noktalar yakınsa model tutarlı", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/5_seed_spread.png", dpi=160); plt.close()

# 6) ROC + PR (seed 42)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4))
for c in ORDER:
    r = runs[c][42 if c != "tfidf_lr" else 0]
    fpr, tpr, _ = roc_curve(r["ys"], r["p"]); ax[0].plot(fpr, tpr, color=COL[c], label=f"{NAME[c]} ({fast_auc(r['ys'], r['p']):.3f})")
    pr, rc, _ = precision_recall_curve(r["ys"], r["p"]); ax[1].plot(rc, pr, color=COL[c], label=NAME[c])
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set(xlabel="yanlış alarm oranı", ylabel="yakalama oranı", title="ROC (parantez = AUC)")
ax[1].axhline(ys.mean(), color="k", ls="--", lw=1); ax[1].text(.02, ys.mean() + .01, "rastgele", fontsize=8)
ax[1].set(xlabel="recall (spoiler'ların kaçını yakaladı)", ylabel="precision (spoiler dediklerinin kaçı doğru)", title="Precision–Recall")
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/6_roc_pr.png", dpi=160); plt.close()

# 7) F1 by review length
bins = [(0, 100), (100, 200), (200, 400), (400, 10**9)]; labs = ["<100", "100–200", "200–400", "400+"]
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4)); w = .16
ol = runs["mlp_glove_lam1"][42]["orig_len"]
for j, c in enumerate(ORDER):
    f1s, aucs = [], []
    for lo, hi in bins:
        m = (ol >= lo) & (ol < hi); fs, au = [], []
        for r in runs[c].values():
            yh = r["p"][m] >= thr(r); y = r["ys"][m]
            fs.append(2 * (yh & (y == 1)).sum() / max(yh.sum() + y.sum(), 1)); au.append(fast_auc(y, r["p"][m]))
        f1s.append(np.mean(fs)); aucs.append(np.mean(au))
    ax[0].bar(np.arange(4) + (j - 2) * w, f1s, w, color=COL[c], label=NAME[c]); ax[1].bar(np.arange(4) + (j - 2) * w, aucs, w, color=COL[c])
for a, t, lim in zip(ax, ["Spoiler F1", "Spoiler AUC"], [(0.0, 0.7), (0.55, 0.85)]):
    a.set_xticks(range(4)); a.set_xticklabels([f"{l}\n(n={((ol >= lo) & (ol < hi)).sum()})" for l, (lo, hi) in zip(labs, bins)])
    a.set_xlabel("yorum uzunluğu (kelime)"); a.set_title(t); a.set_ylim(*lim)
ax[0].legend(fontsize=7, ncol=2); fig.suptitle("400+ kelimelik yorumlarda sinir ağları TF-IDF'in gerisinde kalıyor (sinir ağları ilk 256 kelimeyi görüyor)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/7_by_length.png", dpi=160); plt.close()

# 8) rating confusion
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for a, c in zip(ax, ["bilstm_attn_glove_lam1", "tfidf_lr"]):
    r = runs[c][42 if c != "tfidf_lr" else 0]; M = np.zeros((10, 10))
    for t, p in zip(r["yr"], r["r"].astype(int)): M[t, p] += 1
    M /= M.sum(1, keepdims=True); im = a.imshow(M, cmap="Blues", vmin=0, vmax=.7)
    a.set_xticks(range(10)); a.set_xticklabels(range(1, 11)); a.set_yticks(range(10)); a.set_yticklabels(range(1, 11))
    a.set(xlabel="tahmin edilen puan", ylabel="gerçek puan", title=f"{NAME[c]} (satır = gerçek puanın dağılımı)")
    for i in range(10):
        for j in range(10):
            if M[i, j] > .12: a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w" if M[i, j] > .4 else "k")
fig.suptitle("BiLSTM+Attn neredeyse sadece 1, 7 ve 10 tahmin ediyor; TF-IDF puanlara daha dengeli dağılıyor", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/8_rating_confusion.png", dpi=160); plt.close()

# 9) threshold vs F1 (validation)
fig, ax = plt.subplots(figsize=(7.5, 4.2)); g = np.linspace(.05, .95, 91)
for c in ["bilstm_attn_glove_lam1", "mlp_glove_lam1", "tfidf_lr"]:
    r = runs[c][42 if c != "tfidf_lr" else 0]; y = r["val_ys"]
    f = [2 * ((r["val_p"] >= t) & (y == 1)).sum() / max((r["val_p"] >= t).sum() + y.sum(), 1) for t in g]
    ax.plot(g, f, color=COL[c], label=NAME[c]); ax.scatter([thr(r)], [max(f)], color=COL[c], zorder=3)
ax.axvline(.5, color="gray", ls="--", lw=1); ax.text(.51, .3, "varsayılan eşik 0.5", fontsize=8, color="gray")
ax.set(xlabel="karar eşiği", ylabel="doğrulama F1", title="Eşik seçimi (nokta = seçilen en iyi eşik)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/9_threshold.png", dpi=160); plt.close()

# 10) GloVe vs own Word2Vec
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8)); w = .35
for j, (key, t) in enumerate([("auc", "Spoiler AUC"), ("mae", "Puan MAE (düşük = iyi)")]):
    for k, (suf, lab, col) in enumerate([("glove_lam1", "GloVe (hazır)", "#4c78a8"), ("w2v_lam1", "Word2Vec (kendi eğittiğimiz)", "#f58518")]):
        v = []
        for m in ("mlp", "bilstm"):
            rs = runs[f"{m}_{suf}"].values()
            v.append([fast_auc(r["ys"], r["p"]) if key == "auc" else np.abs(r["r"] - r["yr"]).mean() for r in rs])
        ax[j].bar(np.arange(2) + (k - .5) * w, [np.mean(x) for x in v], w, yerr=[np.std(x, ddof=1) for x in v], color=col, capsize=3, label=lab)
    ax[j].set_xticks(range(2)); ax[j].set_xticklabels(["MLP", "BiLSTM"]); ax[j].set_title(t)
ax[0].set_ylim(.6, .76); ax[0].legend(fontsize=8); fig.suptitle("Kelime vektörü seçimi: MLP'de fark yok, BiLSTM'de GloVe belirgin üstün (çubuk = seed std)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/10_glove_vs_w2v.png", dpi=160); plt.close()

# 11) attention in context
ck = torch.load(f"{D}/bilstm_attn_glove_lam1_s42.pt", map_location="cpu"); a_ = ck["args"]
tr, va, te = load_splits(a_["data"], a_["n_samples"], a_["split_seed"] if a_.get("split_seed") is not None else a_["seed"])
vocab = Vocab(tr["tokens"]); model = MODELS[a_["model"]](torch.zeros_like(ck["state"]["emb.weight"]))
model.load_state_dict(ck["state"]); model.eval()
rp = runs["bilstm_attn_glove_lam1"][42]; p = rp["p"]; y = te["is_spoiler"].values
assert (y == ys).all()
long_ = np.array([len(t) >= 25 for t in te.tokens])
def pick(mask, key, hi=True):
    idx = np.where(mask & long_)[0]
    return idx[np.argmax(p[idx]) if hi else np.argmin(p[idx])] if len(idx) else None
picks = [(t, i) for t, i in [("Doğru yakaladı: spoiler", pick(y == 1, p, True)), ("Yanlış alarm (spoiler değil ama model spoiler sandı)", pick(y == 0, p, True)),
                              ("Kaçırdı (spoiler ama model fark etmedi)", pick(y == 1, p, False)), ("Doğru: spoiler değil", pick(y == 0, p, False))] if i is not None]
fig, axes = plt.subplots(len(picks), 1, figsize=(13, 2.1 * len(picks)))
for ax, (title, i) in zip(np.atleast_1d(axes), picks):
    toks = te.tokens[i][:a_["max_len"]]; ids, n = vocab.encode(te.tokens[i], a_["max_len"])
    with torch.no_grad():
        s, _, att = model(torch.tensor([ids]), torch.tensor([n]))
    w_ = att[0][:len(toks)].numpy(); w_ = w_ / w_.max(); ax.axis("off")
    fig.canvas.draw(); rend = fig.canvas.get_renderer(); x, yy = 0.0, 0.9
    for t, wt in zip(toks[:70], w_):
        tx = ax.text(x, yy, t, fontsize=8, transform=ax.transAxes, va="top", bbox=dict(fc=plt.cm.Reds(wt * .9), ec="none", pad=1))
        bb = tx.get_window_extent(rend).transformed(ax.transAxes.inverted()); x = bb.x1 + 0.006
        if x > 0.97: x, yy = 0.0, yy - 0.27; tx.set_position((x, yy)); bb = tx.get_window_extent(rend).transformed(ax.transAxes.inverted()); x = bb.x1 + 0.006
    ax.set_title(f"{title}  |  gerçek: {'SPOILER' if y[i] else 'spoiler değil'}  |  model olasılığı = {p[i]:.2f}", fontsize=9, loc="left")
fig.suptitle("BiLSTM+Attention hangi kelimelere bakıyor? (koyu kırmızı = yüksek dikkat)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{OUT}/11_attention_in_context.png", dpi=160); plt.close()
print("ok")
