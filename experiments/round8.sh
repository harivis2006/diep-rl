#!/usr/bin/env bash
# Score round 8 (docs/training-log.md): from g7-A, faster scoring on full-size maps. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
sc() { $PY python/eval_score.py --cand "$1=$2" --seed $3 --threads 5 --out "runs/evals/score-$1-$3.json" > "runs/evals/score-$1-$3.log" 2>&1; }
sc g7-A runs/g7-A/policy.pt 930001 & sc R2 models/R2.pt 930001 & wait
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset F-fullmap --init-from runs/g7-A/policy.pt --total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --kick-skip aim --pool-active 6 --pool-fixed $POOL"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g8-A --reward w_kill=0,w_hold=0.01 &
arm g8-B --reward log_reward=0,w_score=0.001,w_death=5,w_kill=0,w_hold=0 &
arm g8-C --reward w_kill=0,w_hold=0.01 --ffa-time 3 &
wait
for n in g8-A g8-B g8-C; do sc $n runs/$n/policy.pt 5150 & done
wait
grep -h "net/h" runs/evals/score-*-930001.log runs/evals/score-g8-*.log
