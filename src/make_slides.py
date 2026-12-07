"""Build report/NLP_Final_Presentation.pptx"""
import json

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

FIG = "results/figures/"
S = json.load(open("results/final_summary.json"))
NAVY, GREY, GREEN = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0x2E, 0x7D, 0x4F)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]


def tb(slide, x, y, w, h, text="", size=18, bold=False, color=GREY, align=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text, r.font.size, r.font.bold, r.font.color.rgb, r.font.name = text, Pt(size), bold, color, "Calibri"
    if align:
        p.alignment = align
    return tf


def bullets(slide, x, y, w, h, items, size=18):
    tf = tb(slide, x, y, w, h, "", size)
    first = True
    for it in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        head, _, rest = it.partition("|")
        if rest:
            r = p.add_run()
            r.text, r.font.bold, r.font.size, r.font.color.rgb, r.font.name = head, True, Pt(size), NAVY, "Calibri"
            r2 = p.add_run()
            r2.text, r2.font.size, r2.font.color.rgb, r2.font.name = rest, Pt(size), GREY, "Calibri"
        else:
            r = p.add_run()
            r.text, r.font.size, r.font.color.rgb, r.font.name = "• " + it, Pt(size), GREY, "Calibri"
        p.space_after = Pt(9)


def slide(title, n):
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(0.12))
    bar.fill.solid(), bar.line.fill.background()
    bar.fill.fore_color.rgb = NAVY
    tb(s, 0.6, 0.35, 12, 0.9, title, 30, True, NAVY)
    tb(s, 12.2, 7.0, 1, 0.4, str(n), 12, False, GREY, PP_ALIGN.RIGHT)
    return s


def pic(s, name, x, y, w=None, h=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return s.shapes.add_picture(FIG + name, Inches(x), Inches(y), **kw)


# 1 title
s = prs.slides.add_slide(blank)
bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
bg.fill.solid(), bg.line.fill.background()
bg.fill.fore_color.rgb = NAVY
tb(s, 0.9, 2.0, 11.5, 2.2, "From Word Vectors to Transformers", 44, True, RGBColor(255, 255, 255))
tb(s, 0.9, 3.4, 11.5, 1.2, "Multi-Task Spoiler Detection and Rating Prediction on IMDB Movie Reviews", 24, False, RGBColor(0xDC, 0xE6, 0xF1))
tb(s, 0.9, 5.4, 11.5, 0.6, "Erdoğan Ege Kavlak · Dilek Demir", 20, False, RGBColor(255, 255, 255))
tb(s, 0.9, 5.9, 11.5, 0.6, "NLP with Deep Learning · Final Project", 16, False, RGBColor(0xDC, 0xE6, 0xF1))

# 2 problem
s = slide("Problem: spoilers are hard to catch", 2)
bullets(s, 0.7, 1.5, 6.3, 5, [
    "Task|  from review text only, predict (1) spoiler yes/no and (2) the 1–10 rating",
    "Why hard|  context (“he dies at the end” vs. “the acting dies down”), long reviews, 26% spoilers, similar ratings (7 vs. 8)",
    "Goal|  compare MLP, BiLSTM, BiLSTM+Attention and a Transformer under identical conditions",
    "Extras|  Word2Vec vs. GloVe, multi-task benefit, attention maps",
], 20)
s.shapes.add_shape(1, Inches(7.5), Inches(1.7), Inches(5.2), Inches(3.6)).fill.solid()
box = s.shapes[-1]
box.fill.fore_color.rgb, box.line.fill.background = RGBColor(0xEE, 0xF3, 0xF9), None
tf = tb(s, 7.8, 1.9, 4.7, 3.3, "", 16)
tf.paragraphs[0].add_run().text = "Shared encoder → two heads"
tf.paragraphs[0].runs[0].font.bold, tf.paragraphs[0].runs[0].font.size, tf.paragraphs[0].runs[0].font.color.rgb = True, Pt(20), NAVY
for line in ["review text → [MLP | BiLSTM | BiLSTM+Attn | Transformer]", "↓", "spoiler head (sigmoid, BCE)", "rating head (10-way softmax, CE)", "", "L = L_spoiler + λ · L_rating   (λ = 1)"]:
    p = tf.add_paragraph()
    r = p.add_run()
    r.text, r.font.size, r.font.color.rgb = line, Pt(16), GREY

# 3 data
s = slide("Data: 573,913 reviews, imbalanced and long", 3)
pic(s, "data_exploration.png", 0.5, 1.4, w=12.3)
bullets(s, 0.7, 5.3, 12, 1.8, [
    "26.3% spoilers (never predicting “spoiler” = 73.7% accuracy → we report F1 and ROC-AUC)",
    "34% of reviews > 256 words; spoiler reviews are longer (335 vs. 232 words)",
    "40k-review stratified subset, 70/15/15 split, vocabulary from the training split only",
], 17)

# 4 models
s = slide("Four encoders, one protocol", 4)
rows = [("MLP", "mean-pooled word vectors → feed-forward", "3.01M"),
        ("BiLSTM", "final hidden states of both directions", "3.27M"),
        ("BiLSTM + Attention", "learned attention over all hidden states", "3.30M"),
        ("Transformer", "from scratch: 2 layers, 4 heads, positional encoding", "3.30M")]
tbl = s.shapes.add_table(5, 3, Inches(0.7), Inches(1.5), Inches(11.9), Inches(3)).table
for j, h in enumerate(["Model", "Idea", "Params"]):
    tbl.cell(0, j).text = h
for i, r in enumerate(rows, 1):
    for j, v in enumerate(r):
        tbl.cell(i, j).text = v
for i in range(5):
    for j in range(3):
        for p in tbl.cell(i, j).text_frame.paragraphs:
            for run in p.runs:
                run.font.size = Pt(18)
tbl.columns[0].width, tbl.columns[1].width, tbl.columns[2].width = Inches(3.2), Inches(7.2), Inches(1.5)
bullets(s, 0.7, 5.0, 12, 2, [
    "Same split, 256 tokens, GloVe init (fine-tuned), class-weighted loss, Adam, early stopping, clipping 1.0",
    "3 seeds (42/43/44) per model; seed changes subset, split and initialisation",
], 17)

# 5 results
s = slide("Result 1: BiLSTM+Attention is best, but margins are small", 5)
pic(s, "seeds_mean_std.png", 0.5, 1.35, w=12.3)
m = S["seeds"]
bullets(s, 0.7, 5.15, 12, 2.2, [
    f"BiLSTM+Attn:|  F1 {m['bilstm_attn']['spoiler_f1'][0]:.3f} ± {m['bilstm_attn']['spoiler_f1'][1]:.3f}, AUC {m['bilstm_attn']['spoiler_auc'][0]:.3f}, MAE {m['bilstm_attn']['rating_mae'][0]:.2f} — best on every metric",
    f"MLP:|  F1 {m['mlp']['spoiler_f1'][0]:.3f}, trains in ~1 min vs. ~18 min — a strong, cheap baseline",
    "Transformer:|  did not beat the MLP; overfits after ~4 epochs on 28k examples",
    "Differences between MLP / BiLSTM / Transformer are within seed noise",
], 17)

# 6 length
s = slide("Result 2: longer input helps more than a fancier model", 6)
pic(s, "max_len_256_vs_512.png", 0.4, 1.4, w=12.5)
bullets(s, 0.7, 5.1, 12, 2.2, [
    "512 tokens improves all three models on all metrics (AUC +0.014 / +0.019 / +0.021)",
    "Best system: BiLSTM+Attention @ 512 — F1 0.540, AUC 0.758, MAE 1.30",
    "Spoilers appear late and 34% of reviews exceed 256 words → truncation drops evidence (single seed; cost 2–4× time)",
], 17)

# 7 embeddings + multi-task
s = slide("Embeddings, multi-task learning and clipping", 7)
pic(s, "embedding_space.png", 0.4, 1.35, w=6.4)
pic(s, "multitask_vs_single.png", 6.9, 1.35, w=6.0)
bullets(s, 0.6, 4.3, 12.3, 3, [
    "Word2Vec (IMDB):|  “twist” → ending, payoff, foreshadowed; GloVe: “spoiler” → fenders, grille. GloVe wins generic analogies (4/5 vs. 3/5)",
    "Downstream:|  embedding choice barely changes F1/AUC (≤ 0.007) — likely because embeddings are fine-tuned",
    "Multi-task:|  adding the rating loss helped spoiler detection slightly (F1 +0.010 / +0.022); the tasks do not compete",
    "Clipping & λ:|  gradients never exploded (max norm 26), clipping made no difference; λ barely affects spoiler metrics, λ = 1 chosen on validation",
], 15)

# 8 attention
s = slide("Interpretability: what does attention look at?", 8)
pic(s, "attention_bilstm_attn_glove_lam1.0.png", 0.4, 1.3, w=8.3)
bullets(s, 8.9, 1.5, 4.1, 5.5, [
    "Spoiler warnings: “spoilers”, “spoiled” get most weight (p = 0.79)",
    "Plot words in a non-spoiler (“saving the world”, “asteroid”) cause a false alarm (p = 0.59)",
    "The model partly learns reviewers' own warnings, not plot understanding",
    "4 hand-picked examples; attention is only an approximate explanation",
], 16)

# 9 conclusion
s = slide("Conclusions and limitations", 9)
bullets(s, 0.7, 1.4, 6.0, 5.5, [
    "Conclusions",
    "BiLSTM+Attention is consistently best; MLP is a cheap, strong baseline",
    "Input length mattered more than architecture (256 → 512 tokens)",
    "Rating task helps spoiler detection slightly; clipping unnecessary",
    "Future: hierarchical / pre-trained encoders (BERT), full corpus, ordinal rating loss, sentence-level spoiler masking",
], 17)
bullets(s, 7.0, 1.4, 5.8, 5.5, [
    "Limitations",
    "Absolute scores are modest (best F1 0.54, AUC 0.76)",
    "Only 3 seeds; run-to-run noise ≈ 0.01 F1, even with a fixed seed",
    "512-token, multi-task and embedding results: single seed",
    "7% of the corpus, one dataset, fixed 0.5 threshold",
    "Training times measured on a shared laptop",
], 17)
for sh in list(s.shapes)[-2:]:
    sh.text_frame.paragraphs[0].runs[0].font.bold = True
    sh.text_frame.paragraphs[0].runs[0].font.color.rgb = NAVY
    sh.text_frame.paragraphs[0].runs[0].font.size = Pt(22)

prs.save("report/NLP_Final_Presentation.pptx")
print("saved")
