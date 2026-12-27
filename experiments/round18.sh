#!/usr/bin/env bash
# Round 18 (docs/training-log.md): from g15-A, against strong rivals for the same shapes. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
$PY python/eval_supply.py --cand g15-A=runs/g15-A/policy.pt > runs/evals/supply-g15-A.log 2>&1 &
P=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/h14/policy.pt,runs/h16/policy.pt,runs/g15-A/policy.pt,runs/g15-A/policy.pt,runs/g13-C/policy.pt
COMMON="--preset G-score --init-from runs/g15-A/policy.pt --total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16
  --opp-min-level 30 --pool-active 8 --pool-fixed $P"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g18-A --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0 & a=$!
arm g18-B --reward log_reward=0,w_score=0.001,w_death=30,w_kill=5,w_hold=0 --kill-agents-only 1 & b=$!
wait $a $b
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed 5150 --threads 5 --out "runs/evals/score-$1-5150.json" > "runs/evals/score-$1-5150.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-60.json" > "runs/evals/hunted-$1-$2-$3-60.log" 2>&1; }
ev g18-A & ev g18-B & hu g15-A g15-A 8 & wait
hu g18-A g15-A 8 & hu g18-B g15-A 8 & wait
hu g18-A h16 24 & hu g18-B h16 24 & wait
grep -h "net/h" runs/evals/score-g18-*.log; grep "net/h" runs/evals/hunted-*-g15-A-8-60.log runs/evals/hunted-g18-*-h16-*.log
