#!/usr/bin/env bash
# Round 15 (docs/training-log.md): train g13-C against the hunter h14, and a second hunter. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 24 --minutes "${4:-60}" --threads 4 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
# before training: many hunters, strong rivals, and a four-hour match (no hunters)
hu g13-C h14 24 & hu g13-C g12-A 8 & hu g13-C h14 0 240 &
P=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h14/policy.pt,runs/h14/policy.pt,runs/h14/policy.pt
COMMON="--total-steps 200000000 --ent-coef 0.003 --agents 4096 --threads 5 --device cuda --amp --compile --lr 1e-4 --lr-floor 0
  --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16"
SCORE="--preset G-score --init-from runs/g13-C/policy.pt --opp-min-level 30 --gamma 0.9995 --pool-active 8 --pool-fixed $P"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g15-A $SCORE --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0 & a=$!
arm g15-B $SCORE --reward log_reward=0,w_score=0.001,w_death=100,w_kill=0,w_hold=0 & b=$!
arm h15 --preset H-wide --init-from runs/h14/policy.pt --gamma 0.999 --pool-active 1 --pool-fixed runs/g13-C/policy.pt --kill-agents-only 2 \
  --reward log_reward=0,w_score=0.0002,w_death=1,w_kill=30,w_hold=0 & c=$!
wait $a $b $c
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed 5150 --threads 5 --out "runs/evals/score-$1-5150.json" > "runs/evals/score-$1-5150.log" 2>&1; }
ev g15-A & ev g15-B & hu g13-C h15 24 & wait
hu g15-A h15 24 & hu g15-B h15 24 & hu g15-A h14 24 & hu g15-B h14 24 & wait
grep -h "net/h" runs/evals/score-g15-*.log; grep "net/h" runs/evals/hunted-*.log
