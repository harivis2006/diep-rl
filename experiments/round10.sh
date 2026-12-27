#!/usr/bin/env bash
# The score test on g9-C (fixed beforehand), then score round 10 (docs/training-log.md). Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
sc() { $PY python/eval_score.py --cand "$1=$2" --seed $3 --threads 5 --out "runs/evals/score-$1-$3.json" > "runs/evals/score-$1-$3.log" 2>&1; }
P=runs/g9-C/policy.pt
sc g9-C $P 20261 & sc g9-C $P 930003 & sc g9-C_t0.5 $P@0.5 5150 & sc g9-C_t0 $P@0 5150 & wait
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset G-score --init-from $P --total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --pool-active 6 --pool-fixed $POOL"
R=log_reward=0,w_score=0.001,w_kill=0,w_hold=0
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g10-A --gamma 0.999 --reward $R,w_death=5 &
arm g10-B --gamma 0.9995 --reward $R,w_death=5 &
arm g10-C --gamma 0.999 --reward $R,w_death=30 &
wait
for n in g10-A g10-B g10-C; do sc $n runs/$n/policy.pt 5150 & done
wait
grep -h "net/h" runs/evals/score-g9-C*.log runs/evals/score-g10-*.log
