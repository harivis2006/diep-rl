#!/usr/bin/env bash
# Round 24 (docs/training-log.md): better specialists, then copy them into the all-round agent d23-L. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
P=runs/large/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h14/policy.pt,runs/h19/policy.pt,runs/g20-B/policy.pt,runs/g20-B/policy.pt,runs/d23-L/policy.pt
COMMON="--total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr 1e-4 --lr-floor 0
  --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16 --opp-min-level 30
  --pool-active 8 --pool-fixed $P --kill-agents-only 1"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --init-from "runs/$2/policy.pt" --preset "$3" --reward log_reward=0,w_score=0.001,w_death=30,w_kill=5,w_hold=0 > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
di() { n=$1; shift; mkdir -p "runs/$n"; $PY python/distill.py --phase G-all --agents 4096 --threads 6 \
         --device cuda --out "runs/$n/policy.pt" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev d23-L 20261 & ev d23-L 930012 & wait
hu d23-L g18-B 8 & hu d23-L h19 24 & wait
arm n24 g20-B G-start & arm c24 g23-L G-small & wait
ev n24 5150 & kd c24 & hu n24 g18-B 8 & wait
# the better of g20-B and n24 teaches full-size play: hourly score in normal matches plus score among rivals
T=$(python3 - <<'P'
import json
s = lambda n: sum(json.load(open(f"runs/evals/{f}.json"))[0]["net_per_hour"] for f in (f"score-{n}-5150", f"hunted-{n}-g18-B-8-60"))
print(max(("g20-B", "n24"), key=s))
P
)
echo "full-size teacher: $T"
di d24 --teacher "runs/$T/policy.pt" --teacher-small runs/c24/policy.pt --init runs/d23-L/policy.pt --lr 2e-4 --steps 200000000
ev d24 5150 & kd d24 & hu d24 g18-B 8 & hu d24 h19 24 & wait
