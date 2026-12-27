"""Which tanks farm fastest: one policy plays every seat of full-size free-for-alls with a random scripted build per life.

    python python/eval_builds.py --policy runs/g11-C/policy.pt --out builds.json

The policy should have been trained with scripted builds (phase G-builds). Points are credited to the tank being
driven when they are gained, and only at level 45, so slow and fast starts do not mix in. Rates are per hour of
play at level 45 on that tank. The 90% intervals resample whole arenas. All seats compete for the same shapes, so
compare tanks with each other and not with eval_score.py.
"""
import argparse
import json

import numpy as np
import torch

import eval_goal as goal
from diepsim import PL_COLS, TANK_NAMES
from diepsim.policy import load_policy
from eval_ffa import play

C = {c: i for i, c in enumerate(PL_COLS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--build-target", default="", help="tank every life heads for, by name (default: a random one per life)")
    ap.add_argument("--arenas", type=int, default=48)
    ap.add_argument("--minutes", type=float, default=40.0)
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    n = 45
    arena = {**goal.ARENA, **goal.FULL_MAP, "scripted_builds": 1,
             "build_target": TANK_NAMES.index(args.build_target) if args.build_target else -1}
    every = 25                                            # decision steps between samples: 4 seconds
    hours = every * arena["frameskip"] / goal.TPS / 3600
    shape = (args.arenas, len(TANK_NAMES))
    gain, time, deaths = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    last = {}

    def on_step(s, env):
        if s % every:
            return
        for i in range(args.arenas):
            pl = env.export_state(i)[1][:n].copy()
            if i in last:
                was = last[i]
                ok = was[:, C["level"]] >= 45
                t = was[:, C["tank"]].astype(int)
                np.add.at(gain[i], t[ok], (pl[:, C["total_gain"]] - was[:, C["total_gain"]])[ok])
                np.add.at(time[i], t[ok], hours)
                np.add.at(deaths[i], t[ok], (pl[:, C["deaths_total"]] - was[:, C["deaths_total"]])[ok])
            last[i] = pl

    play([load_policy(args.policy, dev)], np.zeros((args.arenas, n), int), arena, args.seed, args.minutes, args.threads,
         dev, on_step=on_step)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, args.arenas, (2000, args.arenas))
    rows = []
    for k in np.nonzero(time.sum(0) > 0)[0]:
        boot = gain[pick, k].sum(1) / np.maximum(time[pick, k].sum(1), 1e-9)
        rows.append(dict(tank=TANK_NAMES[k], id=int(k), points_per_hour=float(gain[:, k].sum() / time[:, k].sum()),
                         ci90=[float(x) for x in np.percentile(boot, [5, 95])], hours=float(time[:, k].sum()),
                         deaths_per_hour=float(deaths[:, k].sum() / time[:, k].sum())))
    rows.sort(key=lambda r: -r["points_per_hour"])
    for r in rows:
        print(f"{r['tank']:16s} {r['points_per_hour']:9,.0f}/h [{r['ci90'][0]:,.0f}, {r['ci90'][1]:,.0f}] | "
              f"{r['hours']:6.1f} h | {r['deaths_per_hour']:.2f} deaths/h", flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(policy=args.policy, arenas=args.arenas, minutes=args.minutes, seed=args.seed, tanks=rows), f, indent=1)


if __name__ == "__main__":
    main()
