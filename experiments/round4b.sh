#!/usr/bin/env bash
# After round 4: the most-likely-action versions of its arms, and of g3-WA.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f experiments/round4.sh > /dev/null; do sleep 15; done
go() { $PY python/eval_goal.py --field hard --cand "$1=$2" --arenas 256 --seed 5150 --threads 4 --out "runs/evals/dev256-$1.json" > "runs/evals/dev256-$1.log" 2>&1; }
for n in g3-WA g4-D g4-E g4-F; do go ${n}_t0 "runs/$n/policy.pt@0" & done
go g3-WA_t0.25 runs/g3-WA/policy.pt@0.25 &
wait
