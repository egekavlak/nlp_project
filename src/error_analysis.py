"""Error analysis with example reviews.

Needs the test texts exported by notebooks/colab_hata_analizi.ipynb (same split and order as the *_pred.npz files):
    python src/error_analysis.py --texts40 ~/Downloads/test_texts_40k.csv --texts150 ~/Downloads/test_texts_150k.csv \
        --out ~/Desktop/hoca_istenenler

Outputs
  14a_hata_oranlari        error rates by review length and by explicit spoiler warnings (40k, 256 tokens)
  14b_ornek_hatalar        confident false negatives / false positives of BiLSTM+Attn with review excerpts
  14c_512_duzeltilen       long spoiler reviews missed at 256 tokens and caught at 512 tokens (150k)
  hata_analizi_ornekler.md full texts of all examples
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from compare_figures import C256, C512, CAT, INK, INK2, REF, grid  # noqa: E402
from evalkit import best_threshold  # noqa: E402

WARN = re.compile(r"\bspoil(?:er|ers|ed|ing|s)?\b", re.I)


def load_runs(pattern):
    zs = [np.load(f) for f in sorted(glob.glob(pattern))]
    if not zs:
        raise FileNotFoundError(pattern)
    return zs


def ensemble(pattern):
    """Mean test probability over seeds + mean validation-tuned threshold; also returns rating preds of seed 42."""
    zs = load_runs(pattern)
    p = np.mean([z["p"] for z in zs], 0)
    thr = float(np.mean([best_threshold(z["val_ys"], z["val_p"]) for z in zs]))
    return p, thr, zs[0]


def check_alignment(df, z, name):
    ok = (len(df) == len(z["ys"]) and (df.is_spoiler.values == z["ys"]).all()
          and (df.rating.values - 1 == z["yr"]).all()
          and ("orig_len" not in z or (df.n_tokens.values == z["orig_len"]).all()))
    if not ok:
        raise SystemExit(f"{name}: test texts and predictions are NOT in the same order - stop.")
    print(f"{name}: alignment OK ({len(df)} reviews)")


def excerpt(t, n=330):
    t = re.sub(r"\s+", " ", str(t)).strip()
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " …"


def tail(t, n_words=256, n=260):
    """Text after the first ~n_words words (what a 256-token model never sees)."""
    w = re.sub(r"\s+", " ", str(t)).split(" ")
    rest = " ".join(w[n_words:])
    return ("… " + rest[:n].rsplit(" ", 1)[0] + " …") if rest else "(nothing)"


def text_figure(rows, title, out, name, width=118):
    """rows: list of (header, body). Renders a readable card list as an image."""
    lines = []
    for h, b in rows:
        if h:
            if lines:
                lines.append(("s", ""))
            lines.append(("h", h))
        for ln in textwrap.wrap(b, width):
            lines.append(("b", ln))
    fig_h = 0.55 + 0.165 * len(lines)
    fig = plt.figure(figsize=(9.5, fig_h))
    fig.text(0.01, 1 - 0.3 / fig_h, title, fontsize=10, weight="bold", color=INK, va="top")
    y = 1 - 0.62 / fig_h
    for kind, txt in lines:
        if kind == "h":
            fig.text(0.01, y, txt, fontsize=8, weight="bold", color=INK, va="top")
        elif kind == "b":
            fig.text(0.025, y, txt, fontsize=7.4, color="#333333", va="top", family="DejaVu Sans")
        y -= 0.165 / fig_h
    fig.savefig(f"{out}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def rates_figure(df, p, thr, p_tf, thr_tf, out):
    y = df.is_spoiler.values
    pred, pred_tf = p >= thr, p_tf >= thr_tf
    L = df.n_tokens.values
    bins = [(0, 100, "<100"), (100, 200, "100–199"), (200, 256, "200–255"), (256, 400, "256–399"), (400, 10 ** 9, "400+")]
    warn = df.review_text.str.contains(WARN).values
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    x = np.arange(len(bins))
    for k, (pp, lab, col) in enumerate(((pred, "BiLSTM+Attn (5-seed mean)", CAT[3]), (pred_tf, "TF-IDF + LR", REF))):
        fnr = [((~pp) & (y == 1) & (L >= lo) & (L < hi)).sum() / max(((y == 1) & (L >= lo) & (L < hi)).sum(), 1)
               for lo, hi, _ in bins]
        ax.bar(x + (k - 0.5) * 0.36, fnr, 0.34, color=col, label=lab)
        for xi, v in zip(x, fnr):
            ax.text(xi + (k - 0.5) * 0.36, v + 0.01, f"{v:.0%}", ha="center", fontsize=6.5, color=INK)
    ax.axvline(2.5, color=INK2, ls=":", lw=0.8)
    ax.set_ylim(0, 1.05)
    ax.text(2.58, 0.62, "text beyond 256 tokens\nis cut off for the neural model", fontsize=6.5,
            color=INK2, va="top")
    ax.set_xticks(x, [f"{b[2]}\n(n={((y == 1) & (L >= b[0]) & (L < b[1])).sum()} spoilers)" for b in bins], fontsize=7)
    ax.set_ylabel("Missed spoilers (false-negative rate)")
    ax.set_title("Which spoilers are missed? By review length (tokens)", fontsize=8.5, loc="left")
    ax.legend(fontsize=7, loc="upper left", ncol=2, frameon=False)
    grid(ax)
    ax = axs[1]
    groups = [("mentions 'spoiler'", warn), ("no mention", ~warn)]
    for k, (pp, lab, col) in enumerate(((pred, "BiLSTM+Attn", CAT[3]), (pred_tf, "TF-IDF + LR", REF))):
        rec = [(pp & (y == 1) & m).sum() / max(((y == 1) & m).sum(), 1) for _, m in groups]
        fpr = [(pp & (y == 0) & m).sum() / max(((y == 0) & m).sum(), 1) for _, m in groups]
        for j, (v1, v2) in enumerate(zip(rec, fpr)):
            ax.bar(j * 2.4 + k * 0.5, v1, 0.45, color=col, label=lab if j == 0 else None)
            ax.bar(j * 2.4 + 1.05 + k * 0.5, v2, 0.45, color=col, alpha=0.45)
            ax.text(j * 2.4 + k * 0.5, v1 + 0.015, f"{v1:.0%}", ha="center", fontsize=6.5)
            ax.text(j * 2.4 + 1.05 + k * 0.5, v2 + 0.015, f"{v2:.0%}", ha="center", fontsize=6.5)
    ax.set_xticks([0.25, 1.3, 2.65, 3.7], ["recall", "false alarm", "recall", "false alarm"], fontsize=6.5)
    for j, (g, m) in enumerate(groups):
        ax.text(j * 2.4 + 0.77, -0.2, f"{g}\n(n={m.sum()}, {y[m].mean():.0%} spoilers)", ha="center", fontsize=7,
                transform=ax.get_xaxis_transform(), color=INK)
    ax.set_ylim(0, 1.05)
    ax.set_title("Explicit warning words: a shortcut", fontsize=8.5, loc="left")
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    grid(ax)
    fig.savefig(f"{out}/14a_hata_oranlari.png", dpi=220, bbox_inches="tight")
    fig.savefig(f"{out}/14a_hata_oranlari.pdf", bbox_inches="tight")
    plt.close(fig)
    print("   14a_hata_oranlari")
    return {"warn_share": float(warn.mean()), "warn_spoiler_rate": float(y[warn].mean()),
            "nowarn_spoiler_rate": float(y[~warn].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts40", default=os.path.expanduser("~/Downloads/test_texts_40k.csv"))
    ap.add_argument("--texts150", default=os.path.expanduser("~/Downloads/test_texts_150k.csv"))
    ap.add_argument("--res", default=os.path.expanduser("~/Downloads/results_all"))
    ap.add_argument("--out", default=os.path.expanduser("~/Desktop/hoca_istenenler"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# Hata analizi: örnek yorumlar\n"]

    # ---------------- 40k, 256 tokens (main setting of the proposal)
    df = pd.read_csv(a.texts40)
    p, thr, z42 = ensemble("results_v2/bilstm_attn_glove_lam1_s4[2-6]_pred.npz")
    check_alignment(df, z42, "40k")
    b = np.load("results_v2/baselines_pred.npz")
    p_tf, thr_tf = b["tfidf_lr__p"], float(b["tfidf_lr__thr"])
    stats = rates_figure(df, p, thr, p_tf, thr_tf, a.out)
    print("   ", stats)
    y, r_true, r_pred = df.is_spoiler.values, df.rating.values, z42["r"] + 1
    d = df.assign(p=p, p_tf=p_tf, r_pred=r_pred, warn=df.review_text.str.contains(WARN))
    fn = d[(y == 1) & (p < thr)].sort_values("p").head(3)                       # confident misses
    fp = d[(y == 0) & (p >= thr)].sort_values("p", ascending=False).head(3)     # confident false alarms
    rows = []
    for kind, part in (("MISSED SPOILER (false negative)", fn), ("FALSE ALARM (false positive)", fp)):
        for _, rr in part.iterrows():
            h = (f"{kind}  ·  true: {'spoiler' if rr.is_spoiler else 'no spoiler'}  ·  p(spoiler) = {rr.p:.2f} "
                 f"(threshold {thr:.2f}; TF-IDF {rr.p_tf:.2f})  ·  {rr.n_tokens} tokens  ·  rating {rr.rating}, "
                 f"predicted {rr.r_pred}")
            rows.append((h, excerpt(rr.review_text)))
            md.append(f"## {kind} (idx {rr.idx})\n{h}\n\n> {rr.review_text}\n")
    text_figure(rows, "BiLSTM+Attention: most confident errors (40k test set, 256 tokens; excerpts = first ~330 characters)",
                a.out, "14b_ornek_hatalar")

    # ---------------- 150k: errors fixed by reading 512 tokens
    if os.path.exists(a.texts150):
        df2 = pd.read_csv(a.texts150)
        p256, t256, z256 = ensemble(f"{a.res}/results_v3/bilstm_attn_glove_lam1_s4[2-4]_pred.npz")
        p512, t512, _ = ensemble(f"{a.res}/results_v3_512/bilstm_attn_glove_lam1_s4[2-4]_pred.npz")
        check_alignment(df2, z256, "150k")
        y2 = df2.is_spoiler.values
        long_ = (df2.n_tokens > 300).values
        fix_m = (y2 == 1) & (p256 < t256) & (p512 >= t512)
        brk_m = (y2 == 1) & (p256 >= t256) & (p512 < t512)
        fixed = df2.assign(p256=p256, p512=p512)[fix_m & long_]
        nfix, nbrk = int((fix_m & long_).sum()), int((brk_m & long_).sum())
        print(f"    150k spoilers: fixed by 512 all={fix_m.sum()} long(>300)={nfix}; "
              f"broken by 512 all={brk_m.sum()} long={nbrk}; long spoilers={int(((y2 == 1) & long_).sum())}")
        md.append(f"150k, spoiler reviews >300 tokens: {nfix} missed at 256 but caught at 512, {nbrk} the reverse. "
                  f"All lengths: {int(fix_m.sum())} vs {int(brk_m.sum())}.\n")
        ex = fixed.assign(gain=fixed.p512 - fixed.p256).sort_values("gain", ascending=False).head(3)
        rows = []
        for _, rr in ex.iterrows():
            h = (f"SPOILER  ·  p(spoiler): 256 tokens {rr.p256:.2f} → 512 tokens {rr.p512:.2f}  ·  {rr.n_tokens} tokens  ·  "
                 f"rating {rr.rating}")
            rows.append((h, "START: " + excerpt(rr.review_text, 200)))
            rows.append(("", "AFTER ~256 WORDS (unseen by the 256-token model): " + tail(rr.review_text)))
            md.append(f"## Fixed by 512 tokens (idx {rr.idx})\n{h}\n\n> {rr.review_text}\n")
        text_figure(rows, f"Spoilers caught only with 512 tokens (150k test set; "
                          f"spoilers >300 tokens: {nfix} fixed, {nbrk} newly missed)", a.out, "14c_512_duzeltilen")
    open(f"{a.out}/hata_analizi_ornekler.md", "w").write("\n".join(md))
    print("   hata_analizi_ornekler.md")


if __name__ == "__main__":
    main()
