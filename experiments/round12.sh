#!/usr/bin/env bash
# Score round 12 (docs/training-log.md): reset the build choices. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
sc() { $PY python/eval_score.py --cand "$1=$2" --seed $3 --threads 5 --out "runs/evals/score-$1-$3.json" > "runs/evals/score-$1-$3.log" 2>&1; }
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset G-score --total-steps 200000000 --minibatches 16 --open-upgrades 1 --agents 4096 --threads 5 --device cuda --amp --compile --gamma 0.999
  --lr 1e-4 --lr-floor 0 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0 --pool-active 6 --pool-fixed $POOL"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g12-A --init-from runs/g11-C/policy.pt --ent-coef 0.003 &
arm g12-B --init-from runs/g11-B/policy.pt --ent-coef 0.003 &
arm g12-C --init-from runs/g11-C/policy.pt --ent-coef 0.01 &
wait
for n in g12-A g12-B g12-C; do sc $n runs/$n/policy.pt 5150 & done
wait
grep -h "net/h" runs/evals/score-g12-*.log
