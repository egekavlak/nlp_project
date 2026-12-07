# From Word Vectors to Transformers: Multi-Task Spoiler Detection and Rating Prediction on IMDB Reviews

Team: Erdoğan Ege Kavlak (22091000298), Dilek Demir (22091050043)

Four encoders (MLP, BiLSTM, BiLSTM+Attention, Transformer from scratch) with a shared two-head
output (spoiler: sigmoid/BCE, rating 1–10: softmax/CE), loss `L = L_spoiler + λ·L_rating`.

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
Data (not in repo):
- IMDB Spoiler Dataset → https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset → put `IMDB_reviews.json` in `data/`
- GloVe 6B → https://nlp.stanford.edu/projects/glove/ → put `glove.6B.100d.txt` in `data/`

## Usage
```bash
python src/embedding_study.py                         # Word2Vec vs GloVe (intrinsic)
python src/train.py --model bilstm_attn --embedding glove
bash run_all.sh                                       # full set of experiments
python src/analyze.py table                           # comparison table
python src/analyze.py curves bilstm_glove_lam1.0 bilstm_glove_lam1.0_noclip
python src/analyze.py length mlp_glove_lam1.0 bilstm_attn_glove_lam1.0 transformer_glove_lam1.0
python src/analyze.py attention bilstm_attn_glove_lam1.0
```
Smoke test without the real data: `python src/make_sample_data.py data/sample.json`, then
`python src/train.py --model mlp --embedding random --data data/sample.json --n-samples 0 --epochs 2`.

## Layout
| file | purpose |
|---|---|
| `src/data.py` | load, clean, 40k stratified subset, 70/15/15 split, vocab (train only) |
| `src/embeddings.py` | own Word2Vec (skip-gram, neg. sampling) + GloVe matrix |
| `src/models.py` | the four encoders + multi-task heads |
| `src/train.py` | training (class weights, early stopping, clipping, grad-norm logging) and test metrics |
| `src/embedding_study.py` | analogies / nearest neighbours |
| `src/analyze.py` | table, curves, length breakdown, attention heat maps |

Timeline mapping: W1 `data.py` · W2 `embeddings.py`, `embedding_study.py`, MLP · W3 BiLSTM + clipping · W4 attention models · W5 `run_all.sh` · W6 `analyze.py` · W7 report.
