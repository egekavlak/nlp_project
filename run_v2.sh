#!/usr/bin/env bash
# Rigorous protocol: ONE fixed split (split-seed 42) for every run, identical training budget
# (15 epochs, patience 3), 5 init/shuffle seeds, so runs are paired on the same test set.
# Resumable: finished runs (json present) are skipped.
P=${PY:-.venv/bin/python}
OUT=results_v2
C="--epochs 15 --patience 3 --split-seed 42 --out-dir $OUT"
run() {  # tag seed args...
  tag=$1; seed=$2; shift 2
  [ -f $OUT/${tag}_s${seed}.json ] && { echo "skip ${tag}_s${seed}"; return; }
  echo "##### ${tag}_s${seed} $(date +%T)"
  $P -u src/train.py $C --seed $seed --tag ${tag}_s${seed} "$@" 2>&1 | grep --line-buffered -v "Exception ignored"
}
for s in 42 43 44 45 46; do
  run mlp_glove_lam1          $s --model mlp --embedding glove --lam 1
  run mlp_glove_lam0          $s --model mlp --embedding glove --lam 0
  run transformer_glove_lam1  $s --model transformer --embedding glove --lam 1
  run transformer_glove_lam0  $s --model transformer --embedding glove --lam 0
  run bilstm_attn_glove_lam1  $s --model bilstm_attn --embedding glove --lam 1
  run bilstm_attn_glove_lam0  $s --model bilstm_attn --embedding glove --lam 0
  run bilstm_glove_lam1       $s --model bilstm --embedding glove --lam 1
  if [ $s -le 44 ]; then
    run mlp_w2v_lam1          $s --model mlp --embedding w2v --lam 1
    run bilstm_w2v_lam1       $s --model bilstm --embedding w2v --lam 1
  fi
done
echo V2_DONE
