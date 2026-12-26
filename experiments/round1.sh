#!/usr/bin/env bash
# Goal round 1 (docs/training-log.md, 2026-12-26): four arms side by side, then each on the goal test.
# Run on the training instance from ~/diep-rl:  setsid nohup experiments/round1.sh > runs/round1.log 2>&1 &
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
BASE="--preset D-builds --init-from models/HGXK3-cap.pt --total-steps 150000000 --agents 4096 --threads 4 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000
  --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel"
OLDPOOL=runs/large/policy.pt,runs/reward-R1/policy.pt
REW=w_kill=0,w_hold=0.01
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g1-C --reward $REW --pool-fixed $OLDPOOL &
arm g1-O --reward $REW --pool-fixed $OLDPOOL --opp-min-level 30 &
arm g1-D --reward $REW,w_death_base=1.0 --pool-fixed $OLDPOOL &
arm g1-F --reward $REW --pool-fixed runs/large/policy.pt,models/HGXK3-cap.pt &
wait
for n in g1-C g1-O g1-D g1-F; do
  $PY python/eval_goal.py --field hard --cand "$n=runs/$n/policy.pt" --threads 4 --out "runs/evals/goal-hard-$n-20261.json" > "runs/evals/goal-hard-$n-20261.log" 2>&1 &
done
wait
grep -h KDR runs/evals/goal-hard-g1-*.log
