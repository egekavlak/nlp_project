"""Figures from results_v2 (5 seeds, fixed split, bootstrap CIs). Writes results_v2/figures/*.png"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = "results_v2"; os.makedirs(f"{D}/figures", exist_ok=True)
R = json.load(open(f"{D}/report.json"))["total"]; C, P = R["configs"], R["pairs"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
NAME = {"tfidf_lr": "TF-IDF + LR\n(basit yöntem)", "bilstm_attn_glove_lam1": "BiLSTM\n+Attention", "bilstm_glove_lam1": "BiLSTM",
        "mlp_glove_lam1": "MLP", "transformer_glove_lam1": "Transformer"}
COL = {"tfidf_lr": "#d95f02"}
order = ["tfidf_lr", "bilstm_attn_glove_lam1", "bilstm_glove_lam1", "mlp_glove_lam1", "transformer_glove_lam1"]

# 1) main comparison with 95% CI
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, (s, t, base) in zip(ax, [("auc", "Spoiler AUC (yüksek = iyi)", 0.5), ("f1", "Spoiler F1 (yüksek = iyi)", 0.416),
                                ("mae", "Puan hatası MAE (düşük = iyi)", 2.40)]):
    m = [C[c][s]["mean"] for c in order]; lo = [C[c][s]["ci"][0] for c in order]; hi = [C[c][s]["ci"][1] for c in order]
    a.barh(range(5), m, xerr=[np.array(m) - lo, np.array(hi) - m], color=[COL.get(c, "#4c78a8") for c in order], capsize=3)
    a.axvline(base, color="gray", ls="--", lw=1); a.text(base, -0.55, " referans: hiç\n öğrenmemiş", fontsize=7, color="gray", va="bottom")
    a.set_yticks(range(5)); a.set_yticklabels([NAME[c] for c in order] if s == "auc" else [""] * 5); a.invert_yaxis()
    a.set_title(t, fontsize=10); lim = (min(lo) - (0.02 if s != "mae" else 0.1), max(max(hi), base) + 0.01)
    a.set_xlim(*(lim if s != "mae" else (1.0, 2.6)) if s != "auc" else (0.45, 0.78))
    if s == "f1": a.set_xlim(0.38, 0.56)
    for i, v in enumerate(m): a.text(hi[i] + 0.002, i, f"{v:.3f}" if s != "mae" else f"{v:.2f}", va="center", fontsize=8)
fig.suptitle("Basit yöntem en iyi çıktı (5 seed ortalaması, çubuk = %95 güven aralığı)", fontsize=11)
fig.tight_layout(); fig.savefig(f"{D}/figures/1_model_comparison.png", dpi=160); plt.close()

# 2) paired differences (forest plot)
rows = [p for p in P if "multi-task" not in p["test"] and "Word2Vec" not in p["test"]]
fig, a = plt.subplots(figsize=(8.5, 4.8))
for i, p in enumerate(rows):
    d, (lo, hi) = p["auc"]["diff"], p["auc"]["ci"]
    a.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color="#2a9d8f" if p["auc"]["significant"] else "#999", capsize=3)
a.axvline(0, color="k", lw=1); a.set_yticks(range(len(rows))); a.set_yticklabels([p["test"] for p in rows], fontsize=8); a.invert_yaxis()
a.set_xlabel("AUC farkı (A − B), %95 güven aralığı  |  yeşil = fark gerçek, gri = ayırt edilemiyor")
a.set_title("Hangi fark gerçek, hangisi şans?"); fig.tight_layout(); fig.savefig(f"{D}/figures/2_pairwise_differences.png", dpi=160); plt.close()

# 3) multi-task: does the rating task help spoiler detection?
mods = [("mlp", "MLP"), ("bilstm_attn", "BiLSTM+Attn"), ("transformer", "Transformer")]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8)); w = .35
for j, (s, t) in enumerate([("auc", "Spoiler AUC"), ("mae", "Puan MAE (düşük = iyi)")]):
    for k, (lam, lab, col) in enumerate([("lam0", "tek görev (λ=0)", "#bbb"), ("lam1", "çok görevli (λ=1)", "#4c78a8")]):
        v = [C[f"{m}_glove_{lam}"][s] for m, _ in mods]
        ax[j].bar(np.arange(3) + (k - .5) * w, [x["mean"] for x in v], w, yerr=[[x["mean"] - x["ci"][0] for x in v], [x["ci"][1] - x["mean"] for x in v]],
                  color=col, label=lab, capsize=3)
    ax[j].set_xticks(range(3)); ax[j].set_xticklabels([n for _, n in mods]); ax[j].set_title(t)
ax[0].set_ylim(0.68, 0.76); ax[0].legend(fontsize=8)
fig.suptitle("Puan görevi spoiler tespitini çok az etkiliyor (sadece Transformer'da küçük kazanç); asıl etkisi puan tahmini", fontsize=10)
fig.tight_layout(); fig.savefig(f"{D}/figures/3_multitask.png", dpi=160); plt.close()

# 4) overfitting: train vs validation loss
fig, ax = plt.subplots(1, 4, figsize=(14, 3.5), sharey=True)
for a, c in zip(ax, order[1:] + []):
    pass
for a, c in zip(ax, ["mlp_glove_lam1", "bilstm_glove_lam1", "bilstm_attn_glove_lam1", "transformer_glove_lam1"]):
    d = json.load(open(f"{D}/{c}_s42.json")); h = d["history"]; ep = [x["epoch"] for x in h]
    a.plot(ep, [x["train_loss"] for x in h], label="eğitim", color="#4c78a8"); a.plot(ep, [x["val_loss"] for x in h], label="doğrulama", color="#d95f02")
    b = min(h, key=lambda x: x["val_loss"])["epoch"]; a.axvline(b, color="gray", ls="--", lw=1); a.text(b, a.get_ylim()[1], " seçilen\n model", fontsize=7, va="top", color="gray")
    a.set_title(NAME[c].replace("\n", " "), fontsize=10); a.set_xlabel("epoch")
ax[0].set_ylabel("kayıp"); ax[0].legend(fontsize=8)
fig.suptitle("Modeller ezberlemeye başlıyor (eğitim↓, doğrulama↑); early stopping en iyi anda durduruyor", fontsize=10)
fig.tight_layout(); fig.savefig(f"{D}/figures/4_overfitting.png", dpi=160); plt.close()
print("ok")
