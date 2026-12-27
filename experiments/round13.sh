#!/usr/bin/env bash
# Score round 13 (docs/training-log.md): from g12-A, the Octo Tank line. Waits for round 12. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
sc() { $PY python/eval_score.py --cand "$1=$2" --seed $3 --threads 5 --out "runs/evals/score-$1-$3.json" > "runs/evals/score-$1-$3.log" 2>&1; }
while pgrep -f experiments/round12.sh > /dev/null; do sleep 10; done
sc g12-A runs/g12-A/policy.pt 930006
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset G-score --total-steps 200000000 --init-from runs/g12-A/policy.pt --ent-coef 0.003 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0 --pool-active 6 --pool-fixed $POOL"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g13-A --gamma 0.999 --minibatches 16 &
arm g13-B --gamma 0.999 --minibatches 8 &
arm g13-C --gamma 0.9995 --minibatches 16 &
wait
for n in g13-A g13-B g13-C; do sc $n runs/$n/policy.pt 5150 & done
wait
grep -h "net/h" runs/evals/score-g13-*.log
