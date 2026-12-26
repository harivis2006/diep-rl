#!/usr/bin/env bash
# Goal round 2 (docs/training-log.md): four arms from g1-O side by side, then each on the goal test.
# Before them, g1-O and HGXK3 on a second seed. Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
goal() { $PY python/eval_goal.py --field hard --cand "$1=$2" --seed "$3" --threads 4 --out "runs/evals/goal-hard-$1-$3.json" > "runs/evals/goal-hard-$1-$3.log" 2>&1; }
goal g1-O runs/g1-O/policy.pt 777001 & goal HGXK3 models/HGXK3-cap.pt 777001 &
wait
BASE="--preset D-builds --init-from runs/g1-O/policy.pt --total-steps 150000000 --agents 4096 --threads 4 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --pool-fixed runs/large/policy.pt,runs/reward-R1/policy.pt"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g2-C --reward w_kill=0,w_hold=0.01 &
arm g2-D --reward w_kill=0,w_hold=0.01,w_death_base=1.0 &
arm g2-K --reward w_kill=0.25,w_hold=0.01 --kill-agents-only 1 &
arm g2-L --reward w_kill=0,w_hold=0.01 --ffa-time 4 &
wait
for n in g2-C g2-D g2-K g2-L; do goal $n runs/$n/policy.pt 20261 & done
wait
grep -H KDR runs/evals/goal-hard-*.log
