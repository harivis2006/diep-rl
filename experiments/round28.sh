#!/usr/bin/env bash
# Round 28 (docs/training-log.md): the frozen test on d26 at half temperature, then a full-size specialist trained under attack by h27. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
P=runs/large/policy.pt,runs/h19/policy.pt,runs/h27/policy.pt,runs/h27/policy.pt,runs/h27/policy.pt,runs/n24/policy.pt,runs/d26c/policy.pt
COMMON="--total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr-floor 0
  --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --pool-active 8 --pool-fixed $P --kill-agents-only 1"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --init-from "runs/$2/policy.pt" --preset "$3" --lr "$4" --minibatches "$5" --reward log_reward=0,w_score=0.001,w_death="$6",w_kill=5,w_hold=0 > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
di() { n=$1; shift; mkdir -p "runs/$n"; $PY python/distill.py --phase G-all --pool-fixed "$P" --agents 4096 --threads 6 \
         --device cuda --out "runs/$n/policy.pt" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
mkdir -p runs/d26c && cp models/d26c.pt runs/d26c/policy.pt
ev d26c 20261 & ev d26c 930013 &
$PY python/eval_goal.py --cand d26c=runs/d26c/policy.pt --map small --seed 5150 --threads 5 --out runs/evals/goal-d26c-small-5150.json > runs/evals/goal-d26c-small-5150.log 2>&1 &
wait
hu d26c g18-B 8 & hu d26c h27 24 & wait
arm r28 d23-L G-score 1e-4 16 30
ev r28 5150 & hu r28 g18-B 8 & hu r28 h27 24 & wait
