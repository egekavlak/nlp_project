"""Reading review files for evaluate.py / predict.py: .txt (one review per line), .csv, .json/.jsonl."""
import os

import pandas as pd

TEXT_COLUMNS = ("text", "review_text", "review")


def read_reviews(path: str) -> pd.DataFrame:
    """Returns a DataFrame with a 'text' column and, if present, 'is_spoiler' (0/1) and 'rating' (1-10)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".txt":
        with open(path, encoding="utf-8") as f:
            return pd.DataFrame({"text": [l.rstrip("\n") for l in f if l.strip()]})
    if ext == ".csv":
        df = pd.read_csv(path)
    elif ext in (".json", ".jsonl"):
        try:
            df = pd.read_json(path, lines=True)
        except ValueError:
            df = pd.read_json(path)
    else:
        raise ValueError(f"desteklenmeyen dosya turu: {ext} (.txt, .csv, .json, .jsonl)")
    col = next((c for c in TEXT_COLUMNS if c in df.columns), None)
    if col is None:
        raise ValueError(f"{path}: metin sutunu bulunamadi, beklenen: {TEXT_COLUMNS}")
    out = pd.DataFrame({"text": df[col].fillna("").astype(str)})
    if "is_spoiler" in df.columns:
        out["is_spoiler"] = df["is_spoiler"].map(lambda v: str(v).strip().lower() in ("1", "true", "yes")).astype(int)
    if "rating" in df.columns:
        out["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    return out
