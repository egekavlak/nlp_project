#!/usr/bin/env bash
# Main comparison (Week 5): all four models, identical split / length / seed / early stopping.
set -e
PY=${PY:-.venv/bin/python}
EMB=${EMB:-glove}

for m in mlp bilstm bilstm_attn transformer; do
  $PY src/train.py --model $m --embedding $EMB
done

# Embedding study, extrinsic part (Model 1 and 2: own Word2Vec vs GloVe)
for m in mlp bilstm; do
  $PY src/train.py --model $m --embedding w2v
done

# Gradient study (BiLSTM with / without clipping)
$PY src/train.py --model bilstm --embedding $EMB --no-clip

# Single-task vs multi-task (best attention model, rating loss switched off)
$PY src/train.py --model bilstm_attn --embedding $EMB --lam 0

$PY src/analyze.py table
