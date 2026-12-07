"""Train the production spoiler/rating detector and compare ALL models on ONE fixed split.

    python -m spoiler_detector.train --train-size 200000 --out models/spoiler_detector
    python -m spoiler_detector.train --train-size 200000 --compare-dir results_200k --out models/spoiler_detector

Steps (the test set is used exactly once, at the end, never for a choice):
  1. split 70/15/15 (stratified on spoiler, --split-seed), train = --train-size reviews
  2. trivial baselines
  3. candidates: TF-IDF + LR for every C in --c-grid x keyword mask on/off, chosen on VALIDATION average precision
  4. rating head: C in --rating-c-grid x decoding (argmax / median), chosen on VALIDATION MAE
  5. decision threshold chosen on VALIDATION (max F1, or --target-precision)
  6. final evaluation on TEST + operating points + probe sentences
  7. other models (neural runs from src/train.py / src/pretrained.py in --compare-dir) are added to the comparison
     only after checking that their test set is identical (same labels in the same order)
Outputs in --out: model.joblib, report.md, report.json
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from data import load_splits  # noqa: E402  (same split code as all experiments)

from .model import (Config, SpoilerDetector, choose_threshold, decode_rating, fit_rating, fit_spoiler,  # noqa: E402
                    make_vectorizer, operating_points, prepare, probe_scores, rating_metrics, spoiler_metrics)

NAMES = {"mlp": "MLP", "bilstm": "BiLSTM", "bilstm_attn": "BiLSTM+Attn", "transformer": "Transformer (sifirdan)",
         "distilbert": "DistilBERT (fine-tune)", "minilm_lr": "MiniLM gomme + LR", "tfidf_lr": "TF-IDF + LR (deney)"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def external_runs(dirs, y_test, n_samples, split_seed):
    """Read result JSONs written by src/train.py or src/pretrained.py. A run is comparable only if its
    saved test labels (*_pred.npz) are identical to ours, element by element."""
    rows = []
    for d in dirs or []:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            try:
                j = json.load(open(f))
            except Exception:
                continue
            t, args = j.get("test"), j.get("args", {})
            if not isinstance(t, dict) or "spoiler_auc" not in t:
                continue
            name = j.get("name", os.path.basename(f)[:-5])
            m = re.match(r"(.+?)_s(\d+)$", name)
            config, seed = (m.group(1), int(m.group(2))) if m else (name, None)
            npz = f[:-5] + "_pred.npz"
            same, ap = False, None
            if os.path.exists(npz):
                z = np.load(npz)
                ys = z["ys"].astype(int)
                same = len(ys) == len(y_test) and bool((ys == y_test).all())
                if same:
                    ap = float(sklearn.metrics.average_precision_score(ys, z["p"]))
            lam = args.get("lam", 1.0)
            rows.append({"config": config, "seed": seed, "same_test_set": same, "test_auc": t["spoiler_auc"], "test_ap": ap,
                         "test_f1_at_0.5": t["spoiler_f1"], "rating_mae": t.get("rating_mae") if lam else None,
                         "n_samples": args.get("n_samples"), "file": f})
    return rows


def pretty(config):
    base = config.rsplit("_lam", 1)[0].replace("_glove", "")
    lam = config.rsplit("_lam", 1)[1] if "_lam" in config else ""
    name = NAMES.get(base, base)
    return name if base in ("tfidf_lr", "minilm_lr") else f"{name} (lam={lam})"


def fmt(v, d=3):
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/IMDB_reviews.json")
    ap.add_argument("--train-size", type=int, default=200000, help="number of TRAINING reviews (0 = whole dataset)")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--c-grid", default="1,4,16", help="spoiler LR regularisation values to try")
    ap.add_argument("--rating-c-grid", default="1,4")
    ap.add_argument("--masks", choices=["both", "off", "on"], default="both",
                    help="try with and/or without the word 'spoiler(s)'")
    ap.add_argument("--max-features", type=int, default=300000)
    ap.add_argument("--min-df", type=int, default=3)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--target-precision", type=float, default=None,
                    help="choose the threshold for this precision (on validation); default: max F1")
    ap.add_argument("--compare-dir", action="append", default=[], help="folder with other runs (repeatable)")
    ap.add_argument("--out", default="models/spoiler_detector")
    a = ap.parse_args()
    t_start = time.time()

    # 1) split ---------------------------------------------------------------------------------
    n_samples = 0 if a.train_size <= 0 else math.ceil(a.train_size / 0.7)
    log(f"veri okunuyor: {a.data}  (n_samples={n_samples or 'tumu'}, split_seed={a.split_seed})")
    tr, va, te = load_splits(a.data, n_samples, a.split_seed)
    y_tr, y_va, y_te = (d.is_spoiler.values.astype(int) for d in (tr, va, te))
    r_tr, r_va, r_te = (d.rating.values.astype(int) for d in (tr, va, te))
    log(f"train/val/test = {len(tr)}/{len(va)}/{len(te)}, spoiler orani = {y_tr.mean():.3f}/{y_va.mean():.3f}/{y_te.mean():.3f}")

    # 2) baselines -----------------------------------------------------------------------------
    prev = y_te.mean()
    mode_r = int(pd.Series(r_tr).mode()[0]); med_r = int(np.median(r_tr))
    baselines = [
        {"name": "Hep 'spoiler' de", "test_auc": 0.5, "test_ap": float(prev), "test_f1": float(2 * prev / (1 + prev)),
         "rating_mae": None},
        {"name": f"Hep en sik puan ({mode_r})", "test_auc": None, "test_ap": None, "test_f1": None,
         "rating_mae": rating_metrics(r_te, np.full(len(r_te), mode_r))["mae"]},
        {"name": f"Hep medyan puan ({med_r})", "test_auc": None, "test_ap": None, "test_f1": None,
         "rating_mae": rating_metrics(r_te, np.full(len(r_te), med_r))["mae"]},
    ]

    # 3) spoiler candidates ----------------------------------------------------------------------
    masks = {"both": [False, True], "off": [False], "on": [True]}[a.masks]
    Cs = [float(c) for c in a.c_grid.split(",")]
    cands, best, best_parts = [], None, None
    for mask in masks:
        cfg = Config(max_features=a.max_features, min_df=a.min_df, mask_keyword=mask, max_iter=a.max_iter)
        t0 = time.time()
        vec = make_vectorizer(cfg)
        Xtr = vec.fit_transform(prepare(tr.review_text, mask))
        Xva, Xte = vec.transform(prepare(va.review_text, mask)), vec.transform(prepare(te.review_text, mask))
        log(f"TF-IDF (kelime maskesi={mask}): {Xtr.shape[1]} ozellik, {time.time() - t0:.0f} sn")
        for C in Cs:
            t0 = time.time()
            clf = fit_spoiler(Xtr, y_tr, C, a.max_iter)
            pva, pte = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
            thr, _ = choose_threshold(y_va, pva)
            v, t = spoiler_metrics(y_va, pva, thr), spoiler_metrics(y_te, pte, thr)
            pr = probe_scores(lambda txt, c=clf, vz=vec, mk=mask: c.predict_proba(vz.transform(prepare(txt, mk)))[:, 1])
            c = {"name": f"TF-IDF+LR C={C:g}" + (" (kelime maskeli)" if mask else ""), "mask": mask, "C": C,
                 "val_ap": v["ap"], "val_auc": v["auc"], "test_ap": t["ap"], "test_auc": t["auc"], "test_f1": t["f1"],
                 "probe": pr, "fit_s": time.time() - t0}
            cands.append(c)
            log(f"  {c['name']}: val AP {v['ap']:.4f} AUC {v['auc']:.4f}  ({c['fit_s']:.0f} sn)")
            if best is None or c["val_ap"] > best["val_ap"]:
                best, best_parts = c, (cfg, vec, clf, Xtr, Xva, Xte, pva, pte)
    cfg, vec, sp_clf, Xtr, Xva, Xte, pva, pte = best_parts
    cfg.spoiler_C = best["C"]
    log(f"secilen spoiler modeli (validation AP): {best['name']}")

    # 4) rating head ---------------------------------------------------------------------------
    rat, rat_models = [], {}
    for C in [float(c) for c in a.rating_c_grid.split(",")]:
        t0 = time.time()
        rc = fit_rating(Xtr, r_tr, C, a.max_iter)
        rat_models[C] = rc
        prob = rc.predict_proba(Xva)
        for how in ("argmax", "median"):
            rat.append({"C": C, "decode": how, "val_mae": rating_metrics(r_va, decode_rating(prob, rc.classes_, how))["mae"]})
        log(f"  rating LR C={C:g}: val MAE argmax {rat[-2]['val_mae']:.4f} / median {rat[-1]['val_mae']:.4f} ({time.time() - t0:.0f} sn)")
    rbest = min(rat, key=lambda d: d["val_mae"])
    cfg.rating_C = rbest["C"]

    # 5) final model + threshold on validation ------------------------------------------------------
    det = SpoilerDetector(cfg, vec, sp_clf, rat_models[rbest["C"]])
    det.threshold, thr_info = choose_threshold(y_va, pva, a.target_precision)
    det.rating_decode = rbest["decode"]

    # 6) test, once ---------------------------------------------------------------------------
    prob_va, prob_te = det.rating_clf.predict_proba(Xva), det.rating_clf.predict_proba(Xte)
    final = {"val": {"spoiler": spoiler_metrics(y_va, pva, det.threshold),
                     "rating": rating_metrics(r_va, decode_rating(prob_va, det.rating_clf.classes_, det.rating_decode))},
             "test": {"spoiler": spoiler_metrics(y_te, pte, det.threshold),
                      "rating": rating_metrics(r_te, decode_rating(prob_te, det.rating_clf.classes_, det.rating_decode)),
                      "rating_argmax": rating_metrics(r_te, decode_rating(prob_te, det.rating_clf.classes_, "argmax"))}}
    ops = operating_points(y_va, pva, y_te, pte)

    # 7) other models ---------------------------------------------------------------------------
    ext = external_runs(a.compare_dir, y_te, n_samples, a.split_seed)
    ext_df = pd.DataFrame(ext)
    ext_rows = []
    if len(ext_df):
        for (config, same), g in ext_df.groupby(["config", "same_test_set"]):
            ext_rows.append({"name": pretty(config), "same_test_set": bool(same), "n_seed": len(g),
                             "test_auc": g.test_auc.mean(), "test_auc_std": g.test_auc.std(ddof=1) if len(g) > 1 else None,
                             "test_ap": g.test_ap.mean() if g.test_ap.notna().any() else None,
                             "test_f1_at_0.5": g["test_f1_at_0.5"].mean(),
                             "rating_mae": g.rating_mae.mean() if g.rating_mae.notna().any() else None})

    # save -------------------------------------------------------------------------------------
    det.meta.update({
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "data": os.path.abspath(a.data), "n_samples": n_samples,
        "split_seed": a.split_seed, "sizes": {"train": len(tr), "val": len(va), "test": len(te)},
        "selected": best["name"], "threshold_rule": thr_info, "rating_decode": det.rating_decode,
        "test": final["test"], "sklearn": sklearn.__version__})
    os.makedirs(a.out, exist_ok=True)
    path = det.save(a.out)
    report = {"args": vars(a), "sizes": det.meta["sizes"], "baselines": baselines, "spoiler_candidates": cands,
              "rating_candidates": rat, "selected": {"spoiler": best["name"], "rating": rbest},
              "threshold": thr_info, "final": final, "operating_points": ops, "external": ext,
              "external_summary": ext_rows, "minutes": (time.time() - t_start) / 60}
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=float)
    md = render_md(report, det)
    with open(os.path.join(a.out, "report.md"), "w") as f:
        f.write(md)
    print("\n" + md)
    log(f"model: {path}  ({os.path.getsize(path) / 1e6:.1f} MB), toplam {(time.time() - t_start) / 60:.1f} dk")


def render_md(r, det):
    s, f = r["sizes"], r["final"]
    L = ["# Spoiler / puan tespit modeli - egitim raporu", "",
         f"Veri: train **{s['train']}**, validation {s['val']}, test {s['test']} yorum "
         f"(split_seed {r['args']['split_seed']}, spoiler orani {f['test']['spoiler']['positive_rate']:.3f}).",
         "Tum secimler validation'da yapildi; test seti yalnizca en sonda bir kez kullanildi.", "",
         "## Tum modeller (ayni test seti)", "",
         "| Model | Test AUC | Test AP | Test F1 | Rating MAE | Not |", "|---|---|---|---|---|---|"]
    rows = [{"name": "**URUN: " + r["selected"]["spoiler"] + "**", "auc": f["test"]["spoiler"]["auc"],
             "ap": f["test"]["spoiler"]["ap"], "f1": f["test"]["spoiler"]["f1"], "mae": f["test"]["rating"]["mae"],
             "note": "esik validation'da secildi"}]
    for c in r["spoiler_candidates"]:
        if c["name"] != r["selected"]["spoiler"]:
            rows.append({"name": c["name"], "auc": c["test_auc"], "ap": c["test_ap"], "f1": c["test_f1"], "mae": None,
                         "note": "aday (secilmedi)"})
    for e in r["external_summary"]:
        if e["same_test_set"]:
            n = f"{e['n_seed']} seed" + (f", AUC std {e['test_auc_std']:.3f}" if e.get("test_auc_std") else "") + ", F1 esik 0.5"
            rows.append({"name": e["name"], "auc": e["test_auc"], "ap": e["test_ap"], "f1": e["test_f1_at_0.5"],
                         "mae": e["rating_mae"], "note": n})
    for b in r["baselines"]:
        rows.append({"name": b["name"], "auc": b["test_auc"], "ap": b["test_ap"], "f1": b["test_f1"],
                     "mae": b["rating_mae"], "note": "referans"})
    rows.sort(key=lambda x: -(x["ap"] if x["ap"] is not None else -1))
    for x in rows:
        L.append(f"| {x['name']} | {fmt(x['auc'])} | {fmt(x['ap'])} | {fmt(x['f1'])} | {fmt(x['mae'])} | {x['note']} |")
    skipped = [e for e in r["external_summary"] if not e["same_test_set"]]
    if skipped:
        L += ["", "Farkli test setinde olculdugu icin tabloya ALINMAYAN calistirmalar: " +
              ", ".join(sorted({e['name'] for e in skipped}))]
    t = f["test"]["spoiler"]
    L += ["", "## Urun modeli (test)", "",
          f"- Spoiler: AUC {t['auc']:.3f}, AP {t['ap']:.3f}; esik {t['threshold']:.3f} ({r['threshold']['rule']}) -> "
          f"precision {t['precision']:.3f}, recall {t['recall']:.3f}, F1 {t['f1']:.3f}, isaretlenen oran {t['flagged_rate']:.3f}",
          f"- Puan: MAE {f['test']['rating']['mae']:.3f} ({det.rating_decode}), ±1 dogru {f['test']['rating']['within1']:.3f}, "
          f"tam dogru {f['test']['rating']['exact']:.3f} (argmax ile MAE {f['test']['rating_argmax']['mae']:.3f})",
          f"- Validation: AUC {f['val']['spoiler']['auc']:.3f}, AP {f['val']['spoiler']['ap']:.3f}, MAE {f['val']['rating']['mae']:.3f}",
          "", "## Calisma noktalari (esik validation'da, olcum test'te)", "",
          "| Hedef precision | Esik | Test precision | Test recall | Isaretlenen oran |", "|---|---|---|---|---|"]
    for o in r["operating_points"]:
        if o["achievable"]:
            L.append(f"| {o['target_precision']} | {o['threshold']:.3f} | {o['test_precision']:.3f} | {o['test_recall']:.3f} | {o['flagged_rate']:.3f} |")
        else:
            L.append(f"| {o['target_precision']} | ulasilamadi | — | — | — |")
    L += ["", "## Kisayol kontrolu (el yazimi cumleler, ortalama spoiler olasiligi)", "",
          "| Aday | " + " | ".join(r["spoiler_candidates"][0]["probe"].keys()) + " |",
          "|---|" + "---|" * len(r["spoiler_candidates"][0]["probe"])]
    for c in r["spoiler_candidates"]:
        L.append(f"| {c['name']} | " + " | ".join(f"{v:.2f}" for v in c["probe"].values()) + " |")
    L += ["", "Tuzak cumlelerde (kelime var ama zararsiz) yuksek olasilik = model 'spoiler' kelimesine kaniyor. "
          "Maskeli adaylar bu kelimeyi hic gormez. Bu kucuk bir ornek set, istatistiksel kanit degildir.",
          "", f"Toplam sure: {r['minutes']:.1f} dk"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
