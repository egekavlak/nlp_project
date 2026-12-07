import sys, os, glob, re, numpy as np
sys.path.insert(0, "src")
from data import load_splits
from evalkit import fast_auc, best_threshold
D = "results_v2"
tr, va, te = load_splits("data/IMDB_reviews.json", 40000, 42)
y = te["is_spoiler"].values; rt = te["rating"].values; L = np.array([len(t) for t in te.tokens])
b = np.load(f"{D}/baselines_pred.npz"); assert (b["ys"] == y).all()
def runs(c): return [np.load(f) for f in sorted(glob.glob(f"{D}/{c}_s4[2-6]_pred.npz"))]
A = runs("bilstm_attn_glove_lam1_"[:-1]); M = runs("mlp_glove_lam1"); T = runs("transformer_glove_lam1"); B = runs("bilstm_glove_lam1")
P = {"TF-IDF": [(b["tfidf_lr__p"], b["tfidf_lr__r"])], "BiLSTM+Attn": [(d["p"], d["r"]) for d in A], "MLP": [(d["p"], d["r"]) for d in M],
     "Transformer": [(d["p"], d["r"]) for d in T], "BiLSTM": [(d["p"], d["r"]) for d in B]}
print("TEST n", len(y), "spoiler rate", y.mean().round(3))
print("\n[1] UZUNLUK: >256 kelime olan yorum:", (L > 256).sum(), f"({(L>256).mean():.1%}); >512:", (L > 512).sum())
for lo, hi, lab in [(0,100,"<100"),(100,200,"100-200"),(200,400,"200-400"),(400,10**9,"400+")]:
    m = (L >= lo) & (L < hi); row = f"{lab:8s} n={m.sum():4d} spoiler%={y[m].mean():.1%} |"
    for k, v in P.items(): row += f" {k} AUC {np.mean([fast_auc(y[m], p[m]) for p, _ in v]):.3f}"
    print(row)
print("\n[2] PUAN TAHMİNİ: tahminlerin dağılımı (%), gerçek dağılım")
true = np.bincount(rt - 1, minlength=10) / len(rt)
print("gerçek      ", " ".join(f"{i+1}:{v*100:4.1f}" for i, v in enumerate(true)))
for k in ["BiLSTM+Attn", "TF-IDF", "MLP", "Transformer"]:
    cnt = np.mean([np.bincount(r.astype(int), minlength=10) / len(r) for _, r in P[k]], axis=0)
    print(f"{k:12s}", " ".join(f"{i+1}:{v*100:4.1f}" for i, v in enumerate(cnt)), f"| 1+7+10 payı {cnt[[0,6,9]].sum():.0%} | hiç tahmin edilmeyen puan sayısı {(cnt<0.005).sum()}")
print("\n[3] KISAYOL: 'spoiler' kelimesi geçen yorumlar")
has = np.array([any(w in ("spoiler", "spoilers") for w in t) for t in te.tokens])
print(f"içeren n={has.sum()} ({has.mean():.1%}), bunların spoiler oranı={y[has].mean():.1%} | içermeyenlerde spoiler oranı={y[~has].mean():.1%}")
for k in ["BiLSTM+Attn", "TF-IDF", "MLP"]:
    print(f"{k:12s} AUC: tümü {np.mean([fast_auc(y, p) for p,_ in P[k]]):.3f} | 'spoiler' kelimesi OLMAYANLARDA {np.mean([fast_auc(y[~has], p[~has]) for p,_ in P[k]]):.3f} | olanlarda {np.mean([fast_auc(y[has], p[has]) for p,_ in P[k]]):.3f}")
print("\n[4] TON/DUYGU: spoiler oranı gerçek puana göre")
for lo, hi, lab in [(1,3,"1-3"),(4,6,"4-6"),(7,8,"7-8"),(9,10,"9-10")]:
    m = (rt >= lo) & (rt <= hi); print(f"puan {lab}: n={m.sum()} spoiler%={y[m].mean():.1%} | BiLSTM+Attn ort. olasılık {np.mean([p[m].mean() for p,_ in P['BiLSTM+Attn']]):.2f}")
print("\n[5] YANLIŞ ALARM / KAÇIRMA (BiLSTM+Attn seed42, eşik val)")
p = A[2]["p"] if False else [d for d in A][0]["p"]; thr = best_threshold(A[0]["val_ys"], A[0]["val_p"]); yh = p >= thr
tp, fp, fn, tn = ((yh & (y==1)).sum(), (yh & (y==0)).sum(), (~yh & (y==1)).sum(), (~yh & (y==0)).sum())
print(f"eşik={thr:.2f}  doğru yakalanan={tp}  yanlış alarm={fp}  kaçırılan={fn}  doğru reddedilen={tn}")
print(f"precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f} -> 'spoiler' dediklerinin {fp/(tp+fp):.0%}'i aslında spoiler değil; gerçek spoiler'ların {fn/(tp+fn):.0%}'i kaçıyor")
print("\n[6] EĞİTİM/DOĞRULAMA: en iyi epoch'ta train-val farkı (seed42)")
import json
for c in ["mlp_glove_lam1","bilstm_glove_lam1","bilstm_attn_glove_lam1","transformer_glove_lam1"]:
    h = json.load(open(f"{D}/{c}_s42.json"))["history"]; bi = min(h, key=lambda x: x["val_loss"])
    print(f"{c:26s} en iyi epoch {bi['epoch']}/{len(h)}  train {bi['train_loss']:.2f} val {bi['val_loss']:.2f} | son epoch: train {h[-1]['train_loss']:.2f} val {h[-1]['val_loss']:.2f} (val +{h[-1]['val_loss']-bi['val_loss']:.2f})")
