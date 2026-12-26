#!/usr/bin/env bash
# Score speed of every agent so far on the full-size map (python/eval_score.py). Lets round 7 finish training, then
# stops its kill/death evaluations, which the goal change of 2026-12-26 made obsolete. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f python/train_ppo.py > /dev/null; do sleep 5; done
pkill -f experiments/round7.sh; sleep 1; pkill -f python/eval_goal.py; sleep 3
go() { $PY python/eval_score.py --cand "$1=$2" --threads 5 --out "runs/evals/score-$1.json" > "runs/evals/score-$1.log" 2>&1; }
go R2 models/R2.pt & go g7-A runs/g7-A/policy.pt & go g7-B runs/g7-B/policy.pt & go g7-C runs/g7-C/policy.pt & wait
go large models/large.pt & go HGX models/HGX-anneal.pt & go g5-C models/g5-C.pt & go A models/branch-A.pt & wait
go HGXK3 models/HGXK3-cap.pt & go R1 runs/reward-R1/policy.pt & go g4-E models/g4-E.pt & go R2_t0.5 models/R2.pt@0.5 & wait
grep -h "net/h" runs/evals/score-*.log | sort -t'/' -k2
