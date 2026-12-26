#!/usr/bin/env bash
# Goal round 7 (docs/training-log.md): make the agent hunt on full-size maps. Run from ~/diep-rl on the training instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
BASE="--preset F-fullmap --init-from runs/g5-C/policy.pt --total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0 --reward-scale 2.7 --gamma 0.999 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --kick-teacher runs/large/policy.pt --kick-coef 0.3 --kick-groups duel --kick-skip aim --pool-active 6 --pool-fixed $POOL"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $BASE --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g7-A --reward w_kill=0,w_hold=0.01 &
arm g7-B --reward w_kill=1,w_hold=0.01 --kill-agents-only 1 &
arm g7-C --reward w_kill=1,w_hold=0.002 --kill-agents-only 1 &
wait
ev() { n=$1; out=$2; shift 2; $PY python/eval_goal.py --field hard --cand "$n=runs/$n/policy.pt" --threads 5 --out "runs/evals/$out-$n.json" "$@" > "runs/evals/$out-$n.log" 2>&1; }
for n in g7-A g7-B g7-C; do ev $n fullmap --map full --arenas 48 --seed 920001 & done
wait
for n in g7-A g7-B g7-C; do ev $n dev256 --arenas 256 --seed 5150 & done
wait
grep -h KDR runs/evals/fullmap-g7-*.log runs/evals/dev256-g7-*.log
