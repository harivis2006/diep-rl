#!/usr/bin/env bash
# Round 30 (docs/training-log.md): both specialists again without the entropy bonus, then copied into one network. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
P=runs/large/policy.pt,runs/r4-HGXKanneal/policy.pt,runs/h19/policy.pt,runs/h27/policy.pt,runs/n24/policy.pt,runs/d26c/policy.pt,runs/e29-A/policy.pt
COMMON="--total-steps 200000000 --agents 4096 --threads 6 --device cuda --amp --compile --lr-floor 0
  --ent-coef 0 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --opp-min-level 30
  --pool-active 8 --pool-fixed $P --kill-agents-only 1"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --init-from "runs/$2/policy.pt" --preset "$3" --lr "$4" --minibatches "$5" --reward log_reward=0,w_score=0.001,w_death="$6",w_kill=5,w_hold=0 > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
ev() { $PY python/eval_score.py --cand "$1=runs/$1/policy.pt" --seed "$2" --threads 5 --out "runs/evals/score-$1-$2.json" > "runs/evals/score-$1-$2.log" 2>&1; }
hu() { $PY python/eval_hunted.py --cand "$1=runs/$1/policy.pt" --hunter "runs/$2/policy.pt" --hunters "$3" --arenas 48 --minutes "${4:-60}" --threads 5 \
         --out "runs/evals/hunted-$1-$2-$3-${4:-60}.json" > "runs/evals/hunted-$1-$2-$3-${4:-60}.log" 2>&1; }
kd() { $PY python/eval_goal.py --cand "$1=runs/$1/policy.pt" --map small --hours 1 --seed 5150 --threads 5 --out "runs/evals/goal1h-$1-small-5150.json" \
         > "runs/evals/goal1h-$1-small-5150.log" 2>&1; }
di() { n=$1; shift; mkdir -p "runs/$n"; $PY python/distill.py --phase G-all --pool-fixed "$P" --agents 4096 --threads 6 \
         --device cuda --out "runs/$n/policy.pt" "$@" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
$PY tools/cool.py runs/c25/policy.pt runs/c25c/policy.pt 0.5
$PY tools/cool.py runs/e29-B/policy.pt runs/e29Bc/policy.pt 0.5
kd e29Bc & kd c25c & wait
arm e30 e29-A G-score 5e-5 16 30 & arm c30 c25c G-small 5e-5 16 30 & wait
ev e30 5150 & hu e30 g18-B 8 & kd c30 & wait
# the better of e29-A and e30 teaches full-size play: normal score plus score among rivals
T=$(python3 - <<'P'
import json
s = lambda n: sum(json.load(open(f"runs/evals/{f}.json"))[0]["net_per_hour"] for f in (f"score-{n}-5150", f"hunted-{n}-g18-B-8-60"))
print(max(("e29-A", "e30"), key=s))
P
)
echo "full-size teacher: $T"
di d30 --teacher "runs/$T/policy.pt" --teacher-small runs/c30/policy.pt --init runs/e29-B/policy.pt --lr 1e-4 --student-share 1.0 --steps 200000000
ev d30 5150 & kd d30 & hu d30 g18-B 8 & wait
hu d30 h27 24 & hu e30 h27 24 & wait
