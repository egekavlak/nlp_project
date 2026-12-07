#!/usr/bin/env bash
# Final experiments: 512-token study, lambda tuning (validation), extra seeds. Cheap runs first.
P=.venv/bin/python
C="--epochs 8 --patience 2"
run() { echo "##### $*"; $P -u src/train.py $C "$@" 2>&1 | grep --line-buffered -v "Exception ignored"; }

# 512-token study (does truncation hurt long, spoiler-heavy reviews?)
run --model mlp --embedding glove --max-len 512
run --model transformer --embedding glove --max-len 512

# lambda tuning on validation set (Transformer; lam=1 re-run with validation metrics recorded)
for l in 0.25 0.5 1.0 2.0; do run --model transformer --embedding glove --lam $l --tag lamtune_transformer_$l; done

# extra seeds (data subset + split + init change with the seed)
for s in 43 44; do
  run --model mlp --embedding glove --seed $s
  run --model transformer --embedding glove --seed $s
done

# expensive runs last
run --model bilstm_attn --embedding glove --max-len 512
for s in 43 44; do
  run --model bilstm_attn --embedding glove --seed $s
  run --model bilstm --embedding glove --seed $s
done
echo ALL_DONE
