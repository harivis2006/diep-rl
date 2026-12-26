#!/usr/bin/env bash
# Goal round 3 (docs/training-log.md): the test's own situation in training. Three arms from g1-O, then the
# 256-arena comparison test. Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
OUTSIDE=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset E-goal --init-from runs/g1-O/policy.pt --total-steps 150000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --pool-fixed $OUTSIDE --pool-active 6"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g3-W --reward w_kill=0,w_hold=0.01 &
arm g3-WD --reward w_kill=0,w_hold=0.01,w_death_base=1.0 &
arm g3-WA --reward w_kill=0,w_hold=0.01 --open-aim 0.05 --kick-skip aim &
wait
for n in g3-W g3-WD g3-WA; do
  $PY python/eval_goal.py --field hard --cand "$n=runs/$n/policy.pt" --arenas 256 --seed 5150 --threads 5 --out "runs/evals/dev256-$n.json" > "runs/evals/dev256-$n.log" 2>&1 &
done
wait
grep -h KDR runs/evals/dev256-*.log
