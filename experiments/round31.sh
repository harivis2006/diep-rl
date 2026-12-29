#!/usr/bin/env bash
# Round 31 (docs/training-log.md): averaged weights, the frozen test on e29-A, and the finalists on one fresh seed. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
while pgrep -f experiments/round30.sh > /dev/null; do sleep 5; done
avg() { n=$1; shift; f=(); for m in "$@"; do f+=("runs/$m/policy.pt"); done; $PY tools/average.py "runs/$n/policy.pt" "${f[@]}"; }
avg s31-A d23Lc e29-A e30
avg s31-B e29-A e29-B
avg s31-C e29-A e29-B d30
ev e29-A 20261 & ev e29-A 930015 & ev s31-A 5150 & wait
ev s31-B 5150 & ev s31-C 5150 & hu s31-A g18-B 8 & wait
kd s31-B & kd s31-C & hu s31-B g18-B 8 & wait
ev d23Lc 930016 & ev e29-A 930016 & ev e29-B 930016 & wait
ev s31-A 930016 & ev s31-B 930016 & ev d26c 930016 & wait
