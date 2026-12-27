#!/usr/bin/env bash
# Round 16 (docs/training-log.md): from g15-A, two ways out of the plateau, plus a hunter for g15-A. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f frozen15.sh > /dev/null; do sleep 5; done
P=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h14/policy.pt,runs/h14/policy.pt,runs/h14/policy.pt
COMMON="--total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile --lr-floor 0
  --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16"
SCORE="--preset G-score --init-from runs/g15-A/policy.pt --opp-min-level 30 --gamma 0.9995 --pool-active 8 --pool-fixed $P
  --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g16-A $SCORE --lr 1e-4 --ent-coef 0.003 --open-upgrades 1 &
arm g16-B $SCORE --lr 3e-4 --ent-coef 0.005 &
arm h16 --preset H-hunt --init-from runs/h14/policy.pt --lr 1e-4 --ent-coef 0.003 --gamma 0.999 --pool-active 1 --pool-fixed runs/g15-A/policy.pt \
  --kill-agents-only 2 --reward log_reward=0,w_score=0.0002,w_death=1,w_kill=30,w_hold=0 &
wait
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed 5150 --threads 5 --out "runs/evals/score-$1-5150.json" > "runs/evals/score-$1-5150.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-60.json" > "runs/evals/hunted-$1-$2-$3-60.log" 2>&1; }
ev g16-A & ev g16-B & hu g15-A h16 24 & wait
hu g16-A h16 24 & hu g16-B h16 24 & wait
grep -h "net/h" runs/evals/score-g16-*.log; grep "net/h" runs/evals/hunted-*-h16-*.log
