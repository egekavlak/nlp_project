#!/usr/bin/env bash
# Remaining experiments (MLP glove/w2v done). Main comparison first, side studies after.
P=.venv/bin/python
C="--epochs 8 --patience 2"
for cfg in \
 "--model transformer --embedding glove" \
 "--model bilstm --embedding glove" \
 "--model bilstm_attn --embedding glove" \
 "--model transformer --embedding glove --lam 0" \
 "--model bilstm --embedding glove --no-clip --epochs 5" \
 "--model bilstm --embedding w2v --epochs 5" \
 "--model bilstm_attn --embedding glove --lam 0"; do
  echo "##### $cfg"; $P -u src/train.py $C $cfg 2>&1 | grep --line-buffered -v "Exception ignored"
done
echo ALL_DONE
