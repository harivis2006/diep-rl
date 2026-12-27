#!/usr/bin/env bash
# Side measurement (docs/training-log.md): how the best agent's score depends on how fast destroyed shapes are replaced.
# Builds private copies of the simulator in which a destroyed shape comes back after a delay; src/ and the frozen test
# stay as they are, so these numbers are not test results. Usage: shape_refill.sh <policy.pt> <name> [seconds ...]
set -eu
POLICY=$1; NAME=$2; shift 2
PY=${PY:-/opt/pytorch/bin/python}; ARENAS=${ARENAS:-24}; MINUTES=${MINUTES:-60}; SEED=${SEED:-5150}
export PYTHONPATH=python
mkdir -p build/refill runs/evals
cp src/tankdefs.h src/vecenv.c build/refill/
python3 - <<'P'
s = open("src/diep.h").read()
old = "        if (!ref_get(e, e->shape_refs[i])) {\n"
new = old + """            /* a slot whose shape just died waits: it holds -2 - (tick at which it may refill) */
            if (e->shape_refs[i] >= 0) e->shape_refs[i] = -2 - (int)(e->tick + SHAPE_DELAY);
            if (e->shape_refs[i] < -1 && (int)e->tick < -2 - e->shape_refs[i]) continue;
"""
assert s.count(old) == 1
open("build/refill/diep.h", "w").write(s.replace(old, new))
P
for s in "${@:-0}"; do
  cc -O3 -shared -fPIC -DSHAPE_DELAY=$((s * 25)) -o "build/refill/delay$s.so" build/refill/vecenv.c -lm -lpthread
done
[ "$ARENAS" = 0 ] && exit 0
for s in "$@"; do
  DIEPSIM_LIB=$PWD/build/refill/delay$s.so $PY python/eval_score.py --cand "$NAME-refill${s}s=$POLICY" --arenas "$ARENAS" --minutes "$MINUTES" \
    --seed "$SEED" --threads 4 --out "runs/evals/refill-$NAME-${s}s.json" > "runs/evals/refill-$NAME-${s}s.log" 2>&1 &
done
wait
grep -h "net/h" runs/evals/refill-"$NAME"-*.log
