"""Compare candidate policies against one fixed baseline policy.

    python python/compare.py --base runs/x/policy.pt --cand A=runs/a/policy.pt --cand B=runs/b/policy.pt

Two tests for each candidate, every arena run on the same seeds for every candidate:
  free-for-all  one candidate tank, two baseline tanks, a hunter bot and a farmer bot.
                Reports the candidate's score gained over the match against the baselines' average,
                and how often it finishes first of the five.
  duel          the candidate against one baseline tank, nothing else but shapes.
                Reports fights won: candidate kills over baseline kills.
Prints a table and writes it as JSON with --out.
"""
import argparse
import json

import numpy as np

from diepsim import curriculum as cur
from diepsim.match import run_match
from diepsim.policy import load_policy

FFA = dict(arena_size=4000.0, n_shapes=70, n_bots=2, bot_kind="mixed", frameskip=4)


def ffa_test(cand, base, arenas, minutes, seed, threads, flags):
    rng = np.random.default_rng(seed)
    assignment = np.tile(np.array([0, 1, 1]), (arenas, 1))
    for row in assignment:
        rng.shuffle(row)
    res = run_match([cand, base], assignment, dict(FFA, **flags), seed, minutes, threads=threads)
    mine, theirs, first, kills, deaths, base_deaths = [], [], 0, 0, 0, []
    for arena in res:
        c = [r for r in arena if r["who"] == 0][0]
        b = [r["gain"] for r in arena if r["who"] == 1]
        mine.append(c["gain"])
        theirs.append(np.mean(b))
        first += c["gain"] >= max(r["gain"] for r in arena)
        kills += c["kills"]
        deaths += c["deaths"]
        base_deaths.append(np.mean([r["deaths"] for r in arena if r["who"] == 1]))
    return dict(ffa_score=float(np.mean(mine)), ffa_base_score=float(np.mean(theirs)),
                ffa_score_ratio=float(np.mean(mine) / max(np.mean(theirs), 1e-9)),
                ffa_first=first / arenas, ffa_kills=kills / arenas, ffa_deaths=deaths / arenas,
                ffa_base_deaths=float(np.mean(base_deaths)))


def duel_test(cand, base, arenas, minutes, seed, threads, flags):
    rng = np.random.default_rng(seed + 1)
    assignment = np.tile(np.array([0, 1]), (arenas, 1))
    for row in assignment:
        rng.shuffle(row)
    cfg = cur.scenario_config("duel_past")
    cfg = {k: v for k, v in cfg.items() if k not in ("n_agents",)}
    cfg.update(flags)
    res = run_match([cand, base], assignment, cfg, seed + 1, minutes, threads=threads)
    ck = sum(r["kills"] for a in res for r in a if r["who"] == 0)
    bk = sum(r["kills"] for a in res for r in a if r["who"] == 1)
    return dict(duel_kills=ck / arenas, duel_base_kills=bk / arenas, duel_fights_ratio=ck / max(bk, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", action="append", required=True, help="name=path; repeatable")
    ap.add_argument("--arenas", type=int, default=48)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scripted-builds", type=int, default=0, help="1 if the policies expect scripted builds")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    flags = dict(scripted_builds=args.scripted_builds)
    base = load_policy(args.base)
    cands = [("baseline itself", args.base)] + [tuple(c.split("=", 1)) for c in args.cand]
    rows = []
    for name, path in cands:
        pol = load_policy(path)
        r = dict(name=name, path=path)
        r.update(ffa_test(pol, base, args.arenas, args.minutes, args.seed, args.threads, flags))
        r.update(duel_test(pol, base, args.arenas, args.minutes, args.seed, args.threads, flags))
        rows.append(r)
        print(f"{name:22s} FFA score {r['ffa_score']:8.0f} vs baseline {r['ffa_base_score']:8.0f} "
              f"(x{r['ffa_score_ratio']:.2f}), first in {r['ffa_first'] * 100:3.0f}%, "
              f"deaths {r['ffa_deaths']:.2f} vs {r['ffa_base_deaths']:.2f} | "
              f"duel fights won x{r['duel_fights_ratio']:.2f} ({r['duel_kills']:.2f} vs {r['duel_base_kills']:.2f} kills/arena)",
              flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
