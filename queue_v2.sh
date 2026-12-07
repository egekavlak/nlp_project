#!/usr/bin/env bash
# Wait for the legacy run_final.sh to finish, then run the rigorous protocol.
while pgrep -f "run_final.sh" >/dev/null; do sleep 60; done
bash ./run_v2.sh > results_v2_train.log 2>&1
