#!/usr/bin/env bash
# Round 32 (docs/training-log.md): the crowd specialist c30 copied faithfully into e29-B, and a fresh hunter against e29-B. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
P=runs/large/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h19/policy.pt,runs/h27/policy.pt,runs/n24/policy.pt,runs/d23-L/policy.pt,runs/e29-A/policy.pt
mkdir -p runs/d32 runs/h32
$PY python/distill.py --phase G-merge --pool-fixed "$P" --agents 4096 --threads 6 --device cuda --out runs/d32/policy.pt \
  --teacher runs/e29-B/policy.pt --teacher-small runs/c30/policy.pt --init runs/e29-B/policy.pt --lr 2e-4 --student-share 1.0 --steps 200000000 > runs/d32/stdout.log 2>&1 &
$PY python/train_ppo.py --total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr 1e-4 --lr-floor 0 --ent-coef 0 \
  --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --out runs/h32 --name h32 --preset H-hunt --init-from runs/h27/policy.pt \
  --gamma 0.999 --pool-active 1 --pool-fixed runs/e29-B/policy.pt --kill-agents-only 2 --reward log_reward=0,w_score=0.0002,w_death=1,w_kill=30,w_hold=0 \
  > runs/h32/stdout.log 2>&1 &
wait
ev d32 5150 & kd d32 & hu d32 g18-B 8 & wait
hu d32 h27 24 & hu d32 h32 24 & hu e29-B h32 24 & wait
hu d26c h32 24 & hu s31-A h32 24 & wait
