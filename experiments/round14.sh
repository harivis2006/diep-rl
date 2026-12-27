#!/usr/bin/env bash
# Round 14 (docs/training-log.md): from g13-C, plus the first hunter. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
while pgrep -f frozen13.sh > /dev/null; do sleep 5; done
make build/libdiep.so && ARENAS=0 experiments/shape_refill.sh x x 0 10
POOL=runs/large/policy.pt,runs/reward-R1/policy.pt,runs/r3-Hanneal/policy.pt,runs/r4-HGXKanneal/policy.pt
COMMON="--total-steps 200000000 --ent-coef 0.003 --agents 4096 --threads 5 --device cuda --amp --compile --lr 1e-4 --lr-floor 0
  --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16"
SCORE="--preset G-score --init-from runs/g13-C/policy.pt --opp-min-level 30 --gamma 0.9995 --pool-active 6 --pool-fixed $POOL
  --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0"
HUNT="--preset H-hunt --init-from runs/g11-C/policy.pt --open-upgrades 1 --gamma 0.999 --pool-active 1 --pool-fixed runs/g13-C/policy.pt
  --kill-agents-only 2 --reward log_reward=0,w_score=0.0002,w_death=1,w_kill=30,w_hold=0"
arm() { n=$1; shift; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm g14-A $SCORE &
DIEPSIM_LIB=$PWD/build/refill/vary.so arm g14-B $SCORE &
arm h14 $HUNT &
wait
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed 5150 --threads 5 --out "runs/evals/score-$1-5150.json" > "runs/evals/score-$1-5150.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter runs/h14/policy.pt --hunters "$2" --arenas 24 --threads 4 --out "runs/evals/hunted-$1-$2.json" > "runs/evals/hunted-$1-$2.log" 2>&1; }
ev g14-A & ev g14-B & hu g13-C 8 & wait
ARENAS=24 experiments/shape_refill.sh runs/g13-C/policy.pt g13-C 10 &
hu g14-A 8 & wait
experiments/shape_refill.sh runs/g14-A/policy.pt g14-A 10
experiments/shape_refill.sh runs/g14-B/policy.pt g14-B 10
grep -h "net/h" runs/evals/score-g14-*.log runs/evals/hunted-*.log runs/evals/refill-g1[34]-*.log
