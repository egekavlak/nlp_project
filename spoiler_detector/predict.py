"""Predict spoiler probability and rating for new reviews.

    python -m spoiler_detector.predict --text "The hero dies at the end." --text "Great acting!"
    python -m spoiler_detector.predict --input reviews.csv --output predictions.csv     # .txt / .csv / .jsonl
    python -m spoiler_detector.predict                                                   # interactive

From Python:
    from spoiler_detector import SpoilerDetector
    det = SpoilerDetector.load("models/spoiler_detector")
    det.predict(["The hero dies at the end."])
"""
import argparse
import json
import os

import pandas as pd

from .io import read_reviews
from .model import SpoilerDetector


def show(texts, preds):
    for t, p in zip(texts, preds):
        lab = "SPOILER" if p["is_spoiler"] else "spoiler degil"
        w = f"  [uyari: {', '.join(p['warnings'])}]" if p["warnings"] else ""
        print(f"{p['spoiler_probability']:.2f} {lab:<13} puan {p['rating']:>2} (beklenen {p['rating_expected']:.1f})  "
              f"{t[:80]}{'...' if len(t) > 80 else ''}{w}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/spoiler_detector")
    ap.add_argument("--text", action="append", help="a review (repeatable)")
    ap.add_argument("--input", help=".txt (one per line), .csv or .jsonl with a text column")
    ap.add_argument("--output", help="write predictions to .csv or .jsonl")
    ap.add_argument("--threshold", type=float, help="override the decision threshold")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = ap.parse_args()
    det = SpoilerDetector.load(a.model)
    print(f"model: {det.meta.get('selected', '?')} | esik {a.threshold or det.threshold:.3f} | egitim {det.meta.get('trained_at', '?')}")

    if a.text or a.input:
        texts = list(a.text or [])
        if a.input:
            texts += read_reviews(a.input).text.tolist()
        preds = det.predict(texts, a.threshold)
        if a.output:
            out = pd.DataFrame(preds).assign(text=texts)
            out["warnings"] = out.warnings.map(lambda w: ";".join(w))
            if a.output.endswith(".csv"):
                out.to_csv(a.output, index=False)
            else:
                out.to_json(a.output, orient="records", lines=True, force_ascii=False)
            print(f"{len(preds)} tahmin yazildi: {os.path.abspath(a.output)}")
        if a.json:
            print(json.dumps([dict(p, text=t) for t, p in zip(texts, preds)], indent=1, ensure_ascii=False))
        elif not a.output or len(texts) <= 20:
            show(texts, preds)
        return

    print("Yorum yaz (cikmak icin bos satir):")
    while True:
        try:
            t = input("> ").strip()
        except EOFError:
            break
        if not t:
            break
        show([t], det.predict([t], a.threshold))


if __name__ == "__main__":
    main()
