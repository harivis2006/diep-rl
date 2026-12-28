#!/usr/bin/env bash
# Round 25 (docs/training-log.md): a stronger crowd specialist, a gentle polish of d23-L, and a more faithful copy. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
P=runs/large/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h14/policy.pt,runs/h19/policy.pt,runs/n24/policy.pt,runs/d23-L/policy.pt,runs/d23-L/policy.pt
COMMON="--total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr-floor 0
  --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --pool-active 8 --pool-fixed $P --kill-agents-only 1"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --init-from "runs/$2/policy.pt" --preset "$3" --lr "$4" --minibatches "$5" --reward log_reward=0,w_score=0.001,w_death=30,w_kill=5,w_hold=0 > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
di() { n=$1; shift; mkdir -p "runs/$n"; $PY python/distill.py --phase G-merge --agents 4096 --threads 6 \
         --device cuda --out "runs/$n/policy.pt" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
while pgrep -f experiments/round24.sh > /dev/null; do sleep 5; done
arm c25 c24 G-small 1e-4 16 & arm n25 d23-L G-score 3e-5 8 & wait
ev n25 5150 & kd c25 & hu n25 g18-B 8 & wait
di d25 --teacher runs/d23-L/policy.pt --teacher-small runs/c25/policy.pt --init runs/d23-L/policy.pt --lr 2e-4 --student-share 1.0 --steps 200000000
ev d25 5150 & kd d25 & hu d25 g18-B 8 & hu d25 h19 24 & wait
