#!/usr/bin/env bash
# Copy the committed key policies into the runs/ paths the scripts expect
# (eval_ffa.py's panel, distill.py, resuming from the current best).
set -euo pipefail
cd "$(dirname "$0")/.."
put() { mkdir -p "runs/$2"; [ -f "runs/$2/policy.pt" ] || cp "models/$1.pt" "runs/$2/policy.pt"; }
put branch-A branch-A
put large large
put R2 reward-R2
put HGX-anneal r4-HGXanneal
echo "key policies in runs/: branch-A large reward-R2 r4-HGXanneal"
