#!/usr/bin/env bash
# Fresh-seed check of round 11 and farming speed by tank (docs/training-log.md). Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
for n in g11-A g11-B; do
  $PY python/eval_score.py --cand $n=runs/$n/policy.pt --seed 930005 --threads 5 --out runs/evals/score-$n-930005.json > runs/evals/score-$n-930005.log 2>&1 &
done
$PY python/eval_builds.py --policy runs/g11-C/policy.pt --threads 6 --out runs/evals/builds-g11-C.json > runs/evals/builds-g11-C.log 2>&1 &
wait
