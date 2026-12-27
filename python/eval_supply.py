"""How much of the score within an agent's reach does it already collect?

    python python/eval_supply.py --cand g15-A=models/g15-A.pt --arenas 8 --minutes 40

Plays the match of eval_score.py and, once the match is past --skip minutes, adds up the value of every shape that
appears within a given distance of the candidate, and compares it with the points the candidate gains. A ratio near 1
means that it takes about as much as appears there, so only more shapes or a longer reach would raise its score.
New shapes are read twice a second, so shapes that appear and die in between are missed.
"""
import argparse

import numpy as np
import torch

import eval_goal as goal
from diepsim import ENT_COLS, PL_COLS
from diepsim.policy import load_policy
from eval_ffa import play

C, E = {c: i for i, c in enumerate(PL_COLS)}, {c: i for i, c in enumerate(ENT_COLS)}
K_TANK, K_SHAPE = 1, 5
REACH = [1000, 1500, 2000, 2500, 3000, 4000]
WORTH = np.array([10, 25, 130, 3000, 15, 25])      # points by shape kind: square, triangle, pentagon, alpha, crashers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, help="name=path")
    ap.add_argument("--arenas", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=35.0)
    ap.add_argument("--skip", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev, n = torch.device(args.device), args.arenas
    goal.PANEL = [(a, p, goal.FULL_SEATS, sha) for a, p, _, sha in goal.HARD]
    panel, assign = goal.panel_policies(dev), goal.seating(n, args.seed)
    slot = np.nonzero(assign == 0)[1]
    name, path = args.cand.split("=", 1)
    arena, every = {**goal.ARENA, **goal.FULL_MAP}, 3
    first = int(args.skip * 60 * goal.TPS / arena["frameskip"])
    seen, base = [None] * n, np.zeros(n)
    supply, gained, seconds, shots = np.zeros((n, len(REACH))), np.zeros(n), np.zeros(n), []

    def on_step(s, env):
        if s < first or s % every:
            return
        for i in range(n):
            e, p = env.export_state(i)
            total, q = p[slot[i], C["total_gain"]], e[e[:, E["kind"]] == K_SHAPE]
            now = set((q[:, E["id"]] * 65536 + q[:, E["gen"]]).astype(np.int64).tolist())
            me = e[(e[:, E["kind"]] == K_TANK) & (e[:, E["player"]] == slot[i])]
            if seen[i] is not None and len(me):
                key = (q[:, E["id"]] * 65536 + q[:, E["gen"]]).astype(np.int64)
                new = q[~np.isin(key, list(seen[i]))]
                d = np.hypot(new[:, E["x"]] - me[0, E["x"]], new[:, E["y"]] - me[0, E["y"]])
                w = WORTH[new[:, E["shape"]].astype(int)]
                supply[i] += [w[d < r].sum() for r in REACH]
                gained[i] += total - base[i]
                seconds[i] += every * arena["frameskip"] / goal.TPS
                if s % 300 == 0:
                    b = e[(e[:, E["player"]] == slot[i]) & (e[:, E["kind"]] != K_TANK) & (e[:, E["kind"]] != K_SHAPE)]
                    shots.extend(np.hypot(b[:, E["x"]] - me[0, E["x"]], b[:, E["y"]] - me[0, E["y"]]).tolist())
            seen[i], base[i] = now, total

    play([load_policy(path, dev)] + panel, assign, arena, args.seed, args.minutes, args.threads, dev, on_step=on_step)
    t = seconds.sum()
    print(f"{name}: gains {gained.sum() / t:.0f} points/s; bullets are up to {np.percentile(shots, 99):.0f} away (99th percentile)")
    for k, r in enumerate(REACH):
        print(f"  new shapes within {r}: {supply[:, k].sum() / t:.0f} points/s, ratio {gained.sum() / max(supply[:, k].sum(), 1):.2f}")
    print("  points/s gained by match:", (gained / np.maximum(seconds, 1)).round().astype(int).tolist())


if __name__ == "__main__":
    main()
