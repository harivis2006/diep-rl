#!/usr/bin/env bash
# Round 19 (docs/training-log.md): g18-B's frozen test, then another turn of rivals and hunters. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-60.json" > "runs/evals/hunted-$1-$2-$3-60.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map "$2" --seed 5150 --out "runs/evals/goal-$1-$2-5150.json" > "runs/evals/goal-$1-$2-5150.log" 2>&1; }
ev g18-B 20261 & ev g18-B 930009 & wait
P=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/h14/policy.pt,runs/h16/policy.pt,runs/g18-B/policy.pt,runs/g18-B/policy.pt,runs/g15-A/policy.pt
COMMON="--total-steps 200000000 --agents 4096 --threads 5 --device cuda --amp --compile --lr 1e-4 --lr-floor 0 --ent-coef 0.003
  --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16"
SCORE="--preset G-score --init-from runs/g18-B/policy.pt --gamma 0.9995 --opp-min-level 30 --pool-active 8 --pool-fixed $P --kill-agents-only 1"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g19-A $SCORE --reward log_reward=0,w_score=0.001,w_death=30,w_kill=5,w_hold=0 &
arm g19-B $SCORE --reward log_reward=0,w_score=0.001,w_death=30,w_kill=15,w_hold=0 &
arm h19 --preset H-hunt --init-from runs/h16/policy.pt --gamma 0.999 --pool-active 1 --pool-fixed runs/g18-B/policy.pt --kill-agents-only 2 \
  --reward log_reward=0,w_score=0.0002,w_death=1,w_kill=30,w_hold=0 &
wait
ev g19-A 5150 & ev g19-B 5150 & hu g18-B g18-B 8 & wait
hu g19-A g18-B 8 & hu g19-B g18-B 8 & hu g18-B h19 24 & wait
hu g19-A h19 24 & hu g19-B h19 24 & wait
kd g18-B full & kd g18-B small & wait
grep "net/h" runs/evals/score-g18-B-*.log runs/evals/score-g19-*.log runs/evals/hunted-*-g18-B-8-60.log runs/evals/hunted-*-h19-*.log
