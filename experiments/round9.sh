#!/usr/bin/env bash
# Score round 9 (docs/training-log.md): from g8-B, paid per point. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
sc() { $PY python/eval_score.py --cand "$1=$2" --seed $3 --threads 5 --out "runs/evals/score-$1-$3.json" > "runs/evals/score-$1-$3.log" 2>&1; }
sc g8-B runs/g8-B/policy.pt 930002
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--init-from runs/g8-B/policy.pt --total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --reward log_reward=0,w_score=0.001,w_death=5,w_kill=0,w_hold=0 --pool-active 6 --pool-fixed $POOL"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
KICK="--kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --kick-skip aim"
arm g9-A --preset F-fullmap --gamma 0.999 $KICK &
arm g9-B --preset F-fullmap --gamma 0.9995 $KICK &
arm g9-C --preset G-score --gamma 0.999 &
wait
for n in g9-A g9-B g9-C; do sc $n runs/$n/policy.pt 5150 & done
wait
grep -h "net/h" runs/evals/score-*-930002.log runs/evals/score-g9-*.log
