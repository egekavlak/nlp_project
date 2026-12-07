#!/usr/bin/env bash
# Remaining experiments after the 4-model main comparison. Run later with: nohup ./run_remaining.sh > results/run_remaining.log 2>&1 &
P=.venv/bin/python
C="--epochs 8 --patience 2"
for cfg in \
 "--model transformer --embedding glove --lam 0" \
 "--model bilstm --embedding glove --no-clip --epochs 5" \
 "--model bilstm --embedding w2v --epochs 5" \
 "--model bilstm_attn --embedding glove --lam 0"; do
  echo "##### $cfg"; $P -u src/train.py $C $cfg 2>&1 | grep --line-buffered -v "Exception ignored"
done
echo ALL_DONE
