"""Evaluate a saved model.

    python -m spoiler_detector.evaluate --model models/spoiler_detector                      # the original test split
    python -m spoiler_detector.evaluate --model models/spoiler_detector --input labeled.csv   # your own labeled file

A labeled file needs a text column (text / review_text / review) and is_spoiler and/or rating.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from .io import read_reviews  # noqa: E402
from .model import SpoilerDetector, probe_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/spoiler_detector")
    ap.add_argument("--input", help="labeled file; default = the test split the model was evaluated on")
    ap.add_argument("--data", help="override the dataset path stored in the model")
    ap.add_argument("--threshold", type=float, help="override the decision threshold")
    ap.add_argument("--json", action="store_true", help="print JSON only")
    a = ap.parse_args()
    det = SpoilerDetector.load(a.model)
    if a.threshold is not None:
        det.threshold = a.threshold
    if a.input:
        df = read_reviews(a.input)
        src = a.input
    else:
        from data import load_splits
        m = det.meta
        data = a.data or m["data"]
        _, _, df = load_splits(data, m["n_samples"], m["split_seed"])
        df = df.rename(columns={"review_text": "text_raw"}).assign(text=lambda d: d["text_raw"])
        src = f"test split ({data}, n_samples={m['n_samples']}, split_seed={m['split_seed']})"
    df = df[df.text.str.strip() != ""]
    y = df.is_spoiler.values if "is_spoiler" in df else None
    r = None
    if "rating" in df:
        df = df[df.rating.between(1, 10) | df.rating.isna()]
        if df.rating.notna().all():
            r = df.rating.astype(int).values
    res = det.evaluate(df.text.tolist(), y, r)
    res.update({"source": src, "n": len(df), "threshold": det.threshold, "rating_decode": det.rating_decode,
                "probe": probe_scores(det.spoiler_proba)})
    if a.json:
        print(json.dumps(res, indent=1))
        return
    print(f"kaynak: {src}  ({len(df)} yorum)")
    if "spoiler" in res:
        s = res["spoiler"]
        print(f"spoiler: AUC {s['auc']:.3f}  AP {s['ap']:.3f}  | esik {s['threshold']:.3f}: precision {s['precision']:.3f} "
              f"recall {s['recall']:.3f} F1 {s['f1']:.3f} (isaretlenen {s['flagged_rate']:.3f}, gercek oran {s['positive_rate']:.3f})")
    if "rating" in res:
        q = res["rating"]
        print(f"puan:    MAE {q['mae']:.3f}  RMSE {q['rmse']:.3f}  ±1 {q['within1']:.3f}  tam {q['exact']:.3f}  ({det.rating_decode})")
    if y is None and r is None:
        print("dosyada is_spoiler / rating yok: metrik hesaplanamadi")
    print("kisayol kontrolu:", ", ".join(f"{k}: {v:.2f}" for k, v in res["probe"].items()))


if __name__ == "__main__":
    main()
