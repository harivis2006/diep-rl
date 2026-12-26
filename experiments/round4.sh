#!/usr/bin/env bash
# Goal round 4 (docs/training-log.md): a restart that does not shock the critic, with the aim-at-target
# actions. Waits for running evaluations first. Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f python/eval_goal.py > /dev/null; do sleep 15; done
OUTSIDE=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --reward w_kill=0,w_hold=0.01 --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --kick-skip aim
  --pool-fixed $OUTSIDE --pool-active 6"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g4-D --preset D-builds --init-from runs/g1-O/policy.pt --open-aim 0.05 &
arm g4-E --preset E-goal --init-from runs/g1-O/policy.pt --open-aim 0.05 &
arm g4-F --preset E-goal --init-from runs/g3-WA/policy.pt &
wait
for t in 1 0.5; do
  for n in g4-D g4-E g4-F; do
    $PY python/eval_goal.py --field hard --cand "${n}_t$t=runs/$n/policy.pt@$t" --arenas 256 --seed 5150 --threads 5 --out "runs/evals/dev256-${n}_t$t.json" > "runs/evals/dev256-${n}_t$t.log" 2>&1 &
  done
  wait
done
grep -h KDR runs/evals/dev256-*.log
