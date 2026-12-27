#!/usr/bin/env bash
# Round 20 (docs/training-log.md): from g19-A, crowded fights and a faster start. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
P=runs/large/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h14/policy.pt,runs/h19/policy.pt,runs/g18-B/policy.pt,runs/g19-A/policy.pt,runs/g15-A/policy.pt
COMMON="--init-from runs/g19-A/policy.pt --total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr 1e-4 --lr-floor 0
  --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --pool-active 8 --pool-fixed $P --kill-agents-only 1 --reward log_reward=0,w_score=0.001,w_death=30,w_kill=5,w_hold=0"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --preset "$2" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-60.json" > "runs/evals/hunted-$1-$2-$3-60.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
arm g20-A G-crowd & arm g20-B G-start & wait
ev g20-A 5150 & ev g20-B 5150 & kd g20-A & wait
hu g20-A g18-B 8 & hu g20-B g18-B 8 & kd g20-B & wait
hu g20-A h19 24 & hu g20-B h19 24 & kd g19-A & wait
