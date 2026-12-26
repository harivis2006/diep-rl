#!/usr/bin/env bash
# Confirmation of round 4 on seeds not used before. The candidate, g4-E at temperature 1, was picked from
# the seed 5150 results before any of these ran; g4-F is the second choice.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f python/eval_goal.py > /dev/null; do sleep 15; done
go() { $PY python/eval_goal.py --field hard --cand "$1=runs/$1/policy.pt" --arenas $2 --seed $3 --threads 5 --out "runs/evals/confirm-$1-$2-$3.json" > "runs/evals/confirm-$1-$2-$3.log" 2>&1; }
go g4-E 64 20261 &
go g4-E 64 910331 &
go g4-E 256 910332 &
go g4-F 256 910332 &
wait
