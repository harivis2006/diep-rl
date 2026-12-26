#!/usr/bin/env bash
# Confirmation of g5-C on fresh seeds, then goal round 6 (docs/training-log.md): from g5-C, less update noise /
# fully grown opponents. Waits for running evaluations. Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f python/eval_goal.py > /dev/null; do sleep 15; done
go() { $PY python/eval_goal.py --field hard --cand "$1=runs/$1/policy.pt" --arenas $2 --seed $3 --threads 5 --out "runs/evals/$4-$1-$2-$3.json" > "runs/evals/$4-$1-$2-$3.log" 2>&1; }
go g5-C 64 20261 confirm &
go g5-C 64 910334 confirm &
go g5-C 256 910335 confirm &
wait
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset E-goal --init-from runs/g5-C/policy.pt --total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000
  --reward w_kill=0,w_hold=0.01 --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --kick-skip aim
  --pool-active 6 --pool-fixed $POOL"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g6-A --minibatches 16 --opp-min-level 30 &
arm g6-B --minibatches 8 --opp-min-level 30 &
arm g6-C --minibatches 16 --opp-min-level 45 &
wait
for n in g6-A g6-B g6-C; do go $n 256 5150 dev256 & done
wait
grep -h KDR runs/evals/confirm-g5-C-*.log runs/evals/dev256-g6-*.log
