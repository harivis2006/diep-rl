#!/usr/bin/env bash
# Round 23 (docs/training-log.md): two specialists copied into one network, at the usual size and three times as large. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
P=runs/large/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h14/policy.pt,runs/h19/policy.pt,runs/g20-B/policy.pt,runs/g21-A/policy.pt,runs/g22-A/policy.pt
COMMON="--preset G-all --total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr 1e-4 --lr-floor 0
  --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --pool-active 8 --pool-fixed $P --kill-agents-only 1"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --init-from "runs/$2/policy.pt" --reward log_reward=0,w_score=0.001,w_death=30,w_kill=5,w_hold=0 > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
di() { n=$1; shift; mkdir -p "runs/$n"; $PY python/distill.py --teacher runs/g20-B/policy.pt --teacher-small runs/g22-A/policy.pt --phase G-all --agents 4096 --threads 6 \
         --device cuda --out "runs/$n/policy.pt" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
di d23-L --init runs/g21-A/policy.pt --lr 2e-4 --steps 100000000 & di d23-X --size xl --steps 150000000 & wait
ev d23-L 5150 & ev d23-X 5150 & kd d23-L & kd d23-X & wait
arm g23-L d23-L & arm g23-X d23-X & wait
ev g23-L 5150 & ev g23-X 5150 & kd g23-L & kd g23-X & wait
hu g23-L g18-B 8 & hu g23-X g18-B 8 & wait
hu g23-L h19 24 & hu g23-X h19 24 & wait
