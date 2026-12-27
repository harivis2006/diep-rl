"""How an agent fares when some tanks do nothing but hunt it.

    python python/eval_hunted.py --cand g13-C=models/g13-C.pt --hunter runs/h14/policy.pt --hunters 8 --seed 5150

The match of eval_score.py (full-size map, 47 players, one hour from level 1) with some of the frozen agents'
seats given to a hunter policy trained against the candidate (phase H-hunt). A side measure, not a goal test.
"""
import argparse
import json
import os

import torch

import eval_goal as goal
import eval_score
from diepsim.policy import load_policy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", required=True, help="name=path; repeatable")
    ap.add_argument("--hunter", required=True)
    ap.add_argument("--hunters", type=int, default=8, help="hunter seats, taken evenly from the four frozen agents")
    ap.add_argument("--arenas", type=int, default=48)
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    assert args.hunters % len(goal.HARD) == 0, "--hunters must be a multiple of the number of frozen agents"
    dev, seats = torch.device(args.device), goal.FULL_SEATS - args.hunters // len(goal.HARD)
    goal.PANEL = [(n, p, seats, sha) for n, p, _, sha in goal.HARD]
    panel = goal.panel_policies(dev)
    if args.hunters:
        goal.PANEL = goal.PANEL + [("hunter", args.hunter, args.hunters, None)]
        panel = panel + [load_policy(args.hunter, dev)]
    rows = []
    for spec in args.cand:
        name, path = spec.split("=", 1)
        r = eval_score.evaluate(load_policy(path, dev), panel, {**goal.ARENA, **goal.FULL_MAP}, args.arenas, args.minutes,
                                args.seed, args.threads, dev)
        rows.append(dict(name=name, path=path, hunter=args.hunter, hunters=args.hunters, **r))
        lo, hi = r["net_ci90"]
        print(f"{name:14s} {args.hunters} hunters | net/h {r['net_per_hour']:,.0f} [{lo:,.0f}, {hi:,.0f}] | gross/h "
              f"{r['gross_per_hour']:,.0f} | {r['deaths_per_hour']:.2f} deaths/h | {r['kills_per_hour']:.1f} kills/h | "
              f"{r['seconds']:.0f}s", flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
