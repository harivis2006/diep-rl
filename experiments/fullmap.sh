#!/usr/bin/env bash
# Does the goal-test result hold on a full-size map? Waits for round 6 (training and evaluation) to finish.
# Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f experiments/round6.sh > /dev/null || pgrep -f python/eval_goal.py > /dev/null; do sleep 15; done
go() { $PY python/eval_goal.py --field hard --map full --cand "$1=$2" --arenas 48 --seed 920001 --threads 8 --out "runs/evals/fullmap-$1.json" > "runs/evals/fullmap-$1.log" 2>&1; }
go g5-C models/g5-C.pt &
go HGXK3 models/HGXK3-cap.pt &
wait
grep -h KDR runs/evals/fullmap-*.log
