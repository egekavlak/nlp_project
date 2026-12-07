#!/usr/bin/env bash
# Resume the rigorous protocol after a pause (finished runs are skipped).
sleep 3600
bash ./run_v2.sh >> results_v2_train.log 2>&1
