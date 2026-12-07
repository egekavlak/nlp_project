"""Aggregate final experiments: seeds (mean±std), lambda tuning (validation), 512 vs 256 tokens."""
import json, os, numpy as np
L = lambda n: json.load(open(f"results/{n}.json")) if os.path.exists(f"results/{n}.json") else None
M = ["mlp", "bilstm", "bilstm_attn", "transformer"]
out = {"seeds": {}, "lam": {}, "len": {}}
print("== seeds 42/43/44 (test)")
for m in M:
    rs = [L(f"{m}_glove_lam1.0"), L(f"{m}_glove_lam1.0_s43"), L(f"{m}_glove_lam1.0_s44")]
    d = {}
    for k in ["spoiler_f1", "spoiler_auc", "rating_mae", "rating_within1"]:
        v = np.array([r["test"][k] for r in rs]); d[k] = (v.mean(), v.std(ddof=1), v.tolist())
    d["time"] = float(np.mean([r["train_time_s"] for r in rs]))
    out["seeds"][m] = d
    print(f"{m:12s} F1 {d['spoiler_f1'][0]:.3f}±{d['spoiler_f1'][1]:.3f} {np.round(d['spoiler_f1'][2],3)} | AUC {d['spoiler_auc'][0]:.3f}±{d['spoiler_auc'][1]:.3f} | MAE {d['rating_mae'][0]:.2f}±{d['rating_mae'][1]:.2f} | ±1 {d['rating_within1'][0]:.3f}")
print("\n== lambda tuning (Transformer, VALIDATION)")
for l in ["0.25", "0.5", "1.0", "2.0"]:
    r = L(f"lamtune_transformer_{l}"); v, t = r["val"], r["test"]
    out["lam"][l] = {"val": v, "test": t}
    print(f"lam {l:5s} val F1 {v['spoiler_f1']:.3f} AUC {v['spoiler_auc']:.3f} MAE {v['rating_mae']:.2f} | test F1 {t['spoiler_f1']:.3f} AUC {t['spoiler_auc']:.3f} MAE {t['rating_mae']:.2f}")
print("\n== max_len 256 vs 512 (test)")
for m in ["mlp", "transformer", "bilstm_attn"]:
    for tag, n in [(256, f"{m}_glove_lam1.0"), (512, f"{m}_glove_lam1.0_len512")]:
        r = L(n); t = r["test"]; out["len"][f"{m}_{tag}"] = t | {"time": r["train_time_s"]}
        print(f"{m:12s} {tag}: F1 {t['spoiler_f1']:.3f} AUC {t['spoiler_auc']:.3f} MAE {t['rating_mae']:.2f} time {r['train_time_s']:.0f}s")
json.dump(out, open("results/final_summary.json", "w"), indent=1)
