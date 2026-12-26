#!/usr/bin/env bash
# Goal round 5 (docs/training-log.md): from g4-E, more of the same / stronger fixed opponents / larger minibatches.
# Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
L=runs/large/policy.pt; K=runs/r4-HGXKanneal/policy.pt
OLD=$L,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,$K
STRONG=$L,$K,runs/g4-D/policy.pt,runs/g4-F/policy.pt
BASE="--preset E-goal --init-from runs/g4-E/policy.pt --total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --reward w_kill=0,w_hold=0.01 --kick-teacher $L --kick-coef 0.3 --kick-groups duel --kick-skip aim --pool-active 6"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g5-A --pool-fixed "$OLD" &
arm g5-B --pool-fixed "$STRONG" &
arm g5-C --pool-fixed "$OLD" --minibatches 16 &
wait
ev() { $PY python/eval_goal.py --field hard --cand "$1_t$2=runs/$1/policy.pt@$2" --arenas 256 --seed $3 --threads 5 --out "runs/evals/dev256-$1_t$2-$3.json" > "runs/evals/dev256-$1_t$2-$3.log" 2>&1; }
for t in 0 1; do
  for n in g5-A g5-B g5-C; do ev $n $t 5150 & done
  wait
done
for n in g4-D g4-E g4-F; do ev $n 0 910333 & done
wait
grep -h KDR runs/evals/dev256-*5150.log runs/evals/dev256-*910333.log
