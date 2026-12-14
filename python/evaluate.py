"""Evaluate a run's checkpoints and rate them.

    python python/evaluate.py --run runs/<run>            # evaluate every checkpoint not yet evaluated
    python python/evaluate.py --run runs/<run> --redo     # start over

Each checkpoint plays a set of fixed-seed arenas containing one tank driven by
that checkpoint, up to two tanks driven by earlier checkpoints, and two
scripted bots (a hunter and a farmer). Tanks are ranked in each arena by the
score they earned, and all results so far are turned into ratings with
OpenSkill (Plackett-Luce), so the rating of a checkpoint is comparable across
the run and against the scripted bots.

Results go to <run>/eval/: matches.jsonl (raw results), summary.json (ratings
and per-checkpoint statistics, read by the monitor), status.json (progress),
and replays/step_<n>.rpl (one arena per checkpoint, playable in the viewer).
"""
import argparse
import json
import os
import time

import numpy as np

import diepsim as ds
from diepsim.match import run_match

ARENA = dict(arena_size=4000.0, n_shapes=70, n_bots=2, bot_kind="mixed", frameskip=4)
BOTS = ["bot:hunter", "bot:farmer"]


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def list_checkpoints(run_dir):
    """[(step, path)] sorted by step; falls back to policy.pt for runs without a checkpoints folder."""
    out = []
    cd = os.path.join(run_dir, "checkpoints")
    if os.path.isdir(cd):
        for f in sorted(os.listdir(cd)):
            if f.startswith("step_") and f.endswith(".pt"):
                out.append((int(f[5:-3]), os.path.join(cd, f)))
    if not out and os.path.exists(os.path.join(run_dir, "policy.pt")):
        step = 0
        try:
            step = int(json.load(open(os.path.join(run_dir, "status.json")))["steps"])
        except Exception:
            try:
                with open(os.path.join(run_dir, "log.csv")) as f:
                    step = int(float(f.read().strip().splitlines()[-1].split(",")[0]))
            except Exception:
                pass
        out.append((step, os.path.join(run_dir, "policy.pt")))
    return out


def read_matches(eval_dir):
    rows = []
    try:
        with open(os.path.join(eval_dir, "matches.jsonl")) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    except FileNotFoundError:
        pass
    return rows


def summarise(matches, minutes_default=3.0):
    """Ratings over all matches so far plus statistics for each evaluated checkpoint."""
    from openskill.models import PlackettLuce
    model = PlackettLuce()
    ratings = {}
    stats = {}
    for m in matches:
        minutes = m.get("minutes", minutes_default)
        focus = f"ckpt:{m['step']}"
        st = stats.setdefault(focus, dict(step=m["step"], arenas=0, gain=0.0, kills=0, deaths=0, beat_bots=0,
                                          place=0.0, bot_gain={b: 0.0 for b in BOTS}, minutes=0.0,
                                          replay=m.get("replay"), time=m.get("time")))
        for arena in m["arenas"]:
            ids = [r["who"] for r in arena]
            for i in ids:
                ratings.setdefault(i, model.rating(name=i))
            gains = [r["gain"] for r in arena]
            order = np.argsort(np.argsort([-g for g in gains])) + 1  # rank 1 = most score
            new = model.rate([[ratings[i]] for i in ids], ranks=[int(x) for x in order])
            for i, team in zip(ids, new):
                ratings[i] = team[0]
            me = arena[ids.index(focus)]
            st["arenas"] += 1
            st["minutes"] += minutes
            st["gain"] += me["gain"]; st["kills"] += me["kills"]; st["deaths"] += me["deaths"]
            st["place"] += float(order[ids.index(focus)])
            bots = [r for r in arena if str(r["who"]).startswith("bot:")]
            st["beat_bots"] += all(me["gain"] > b["gain"] for b in bots)
            for b in bots:
                st["bot_gain"][b["who"]] = st["bot_gain"].get(b["who"], 0.0) + b["gain"]
    cks = []
    for cid, st in sorted(stats.items(), key=lambda kv: kv[1]["step"]):
        n, mins = max(st["arenas"], 1), max(st["minutes"], 1e-9)
        r = ratings[cid]
        cks.append(dict(step=st["step"], rating=r.mu, sigma=r.sigma, arenas=st["arenas"],
                        score_per_min=st["gain"] / mins, kills=st["kills"] / n, deaths=st["deaths"] / n,
                        beat_bots=st["beat_bots"] / n, placement=st["place"] / n,
                        bots_score_per_min={b: g / mins for b, g in st["bot_gain"].items()},
                        replay=st["replay"], time=st["time"]))
    return dict(updated=time.time(), checkpoints=cks,
                bots={b: dict(rating=ratings[b].mu, sigma=ratings[b].sigma) for b in BOTS if b in ratings})


def evaluate_checkpoint(run_dir, step, path, older, arenas, minutes, seed, threads):
    """Play the arenas for one checkpoint; returns the match record."""
    from diepsim.policy import load_policy
    rng = np.random.default_rng(seed + step % 100003)
    opponents = []
    if older:
        opponents.append(older[-1])                      # the previous checkpoint
        if len(older) > 1:
            opponents.append(older[int(rng.integers(0, len(older) - 1))])  # and a random earlier one
    entries = [(step, path)] + opponents
    policies = [load_policy(p) for _, p in entries]
    assignment = np.tile(np.arange(len(entries)), (arenas, 1))
    for row in assignment:                                # vary which slot each policy spawns in
        rng.shuffle(row)
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(os.path.join(eval_dir, "replays"), exist_ok=True)
    replay = os.path.join(eval_dir, "replays", f"step_{step:012d}.rpl")
    arena = dict(ARENA)
    try:  # settings the run's policy expects, e.g. scripted builds
        arena.update(json.load(open(os.path.join(run_dir, "status.json"))).get("env_flags") or {})
    except (OSError, ValueError):
        pass
    results = run_match(policies, assignment, arena, seed, minutes, threads=threads, record=replay)
    labels = [f"ckpt:{s}" for s, _ in entries]
    for arena in results:
        for r in arena:
            if not isinstance(r["who"], str):
                r["who"] = labels[r["who"]]
    names = [f"{'this checkpoint' if s == step else 'earlier'} ({ds_fmt(s)} steps)" for s in
             [entries[k][0] for k in assignment[0]]] + ["hunter bot", "farmer bot"]
    _write(replay + ".json", dict(names=names, step=step, roles=["agent" if entries[k][0] == step else "rival"
                                                                 for k in assignment[0]] + ["bot", "bot"]))
    return dict(step=step, time=time.time(), minutes=minutes, seed=seed, arenas=results,
                replay=os.path.relpath(replay, os.path.dirname(os.path.dirname(os.path.abspath(run_dir)))))


def ds_fmt(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arenas", type=int, default=16)
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--every", type=int, default=0, help="only evaluate the first checkpoint in each block of this "
                                                        "many steps (and the latest); 0 = every checkpoint")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)

    run_dir = os.path.abspath(args.run)
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)
    if args.redo and os.path.exists(os.path.join(eval_dir, "matches.jsonl")):
        os.remove(os.path.join(eval_dir, "matches.jsonl"))
    matches = read_matches(eval_dir)
    done = {m["step"] for m in matches}
    cks = list_checkpoints(run_dir)
    if args.every > 0:
        keep, seen = [], set()
        for s, p in cks:
            if s // args.every not in seen or (s, p) == cks[-1]:
                seen.add(s // args.every)
                keep.append((s, p))
        cks = keep
    todo = [(s, p) for s, p in cks if s not in done]
    status = dict(state="running", pid=os.getpid(), total=len(todo), done=0, current=None, started=time.time(), error=None)
    _write(os.path.join(eval_dir, "status.json"), status)
    try:
        for i, (step, path) in enumerate(todo):
            status.update(current=step, done=i)
            _write(os.path.join(eval_dir, "status.json"), status)
            older = [(s, p) for s, p in cks if s < step and (s in done)]
            t0 = time.time()
            m = evaluate_checkpoint(run_dir, step, path, older, args.arenas, args.minutes, args.seed, args.threads)
            with open(os.path.join(eval_dir, "matches.jsonl"), "a") as f:
                f.write(json.dumps(m) + "\n")
            matches.append(m)
            done.add(step)
            _write(os.path.join(eval_dir, "summary.json"), summarise(matches))
            c = [c for c in summarise(matches)["checkpoints"] if c["step"] == step][0]
            print(f"checkpoint {step:>12,}: rating {c['rating']:5.1f}  score/min {c['score_per_min']:7.0f}  "
                  f"beat both bots in {c['beat_bots'] * 100:3.0f}% of arenas  ({time.time() - t0:.0f}s)", flush=True)
        status.update(state="idle", done=len(todo), current=None)
    except Exception as ex:
        status.update(state="failed", error=str(ex))
        raise
    finally:
        status["finished"] = time.time()
        _write(os.path.join(eval_dir, "status.json"), status)


if __name__ == "__main__":
    main()
