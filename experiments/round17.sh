#!/usr/bin/env bash
# Round 17 (docs/training-log.md): one specialist per tank, to find out whether any tank farms faster than the Octo Tank
# once a policy has trained on it. Run from ~/diep-rl on the instance.
set -u
PY=/opt/pytorch/bin/python
export PYTHONPATH=python
mkdir -p runs/evals
COMMON="--preset G-builds --init-from runs/g11-C/policy.pt --total-steps 150000000 --agents 4096 --threads 4 --device cuda --amp --compile
  --lr 1e-4 --lr-floor 0 --ent-coef 0.003 --gamma 0.9995 --reward-scale 2.7 --bootstrap-trunc 1 --ckpt-every 25000000 --minibatches 16
  --opp-min-level 30 --pool-active 2 --reward log_reward=0,w_score=0.001,w_death=30,w_kill=0,w_hold=0"
arm() { n=$1; mkdir -p "runs/$n"; $PY python/train_ppo.py $COMMON --out "runs/$n" --name "$n" --build-target "$2" > "runs/$n/stdout.log" 2>&1; echo "$(date -Is) $n exit $?"; }
arm s17-octo "Octo Tank" & arm s17-ttwin "Triple Twin" & arm s17-overlord "Overlord" & arm s17-necro "Necromancer" & wait
ev() { $PY python/eval_builds.py --policy "runs/$1/policy.pt" --build-target "$2" --arenas 24 --minutes 40 --threads 4 --out "runs/evals/builds-$1.json" \
         > "runs/evals/builds-$1.log" 2>&1; }
ev s17-octo "Octo Tank" & ev s17-ttwin "Triple Twin" & ev s17-overlord "Overlord" & ev s17-necro "Necromancer" & wait
grep "/h \[" runs/evals/builds-s17-*.log
