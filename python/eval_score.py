"""Score speed: how fast one tank gains points in a full-size free-for-all.

    python python/eval_score.py --cand R2=models/R2.pt --seed 5150 --out score.json

One candidate per arena on the real map size (22,300 wide, 1,000 shapes, 47 players) against the frozen
agents and scripted bots of eval_goal.py. Everybody starts the match as a new level-1 tank.

  net/h     points gained per hour minus points lost by dying: the score held at the end / match length
  gross/h   points gained per hour, deaths ignored
  avg       time-averaged leaderboard score
  kills %   share of the gained points that came from kills (sampled every 4 seconds, so approximate)

THIS IS THE MAIN GOAL TEST, confirmed by the user on 2026-12-27 and frozen: at least 450,000 net points per
hour over 48 one-hour matches, on seed 20261 and again on a seed never used before. The opponents, the map,
the match length, the counting and the pass mark do not change without the user's approval.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import eval_goal as goal
from diepsim import PL_COLS
from diepsim.policy import load_policy
from eval_ffa import play

C = {c: i for i, c in enumerate(PL_COLS)}
GATE = dict(net_per_hour=450_000.0, arenas=48, minutes=60.0)


def evaluate(pol, panel, arena, arenas, minutes, seed, threads, device, temp=1.0):
    assign = goal.seating(arenas, seed)
    slot = np.nonzero(assign == 0)[1]
    n_agents = assign.shape[1]
    every = 25                                       # decision steps between samples: 4 seconds
    per_min = 60 * goal.TPS // arena["frameskip"]
    from_kills, last_kill, last_deaths = np.zeros(arenas), np.zeros(arenas), np.zeros(arenas)
    curve, end = [], {}
    steps = int(minutes * per_min)

    def on_step(s, env):
        final = s == steps - 1
        mark = (s + 1) % (5 * per_min) == 0
        if not (s % every == 0 or final or mark):
            return
        pl = np.stack([env.export_state(i)[1][:n_agents].copy() for i in range(arenas)])
        me = pl[np.arange(arenas), slot]
        died = me[:, C["deaths_total"]] > last_deaths
        from_kills[died] += last_kill[died]
        last_deaths[:], last_kill[:] = me[:, C["deaths_total"]], me[:, C["gain_kills"]]
        if mark or final:
            curve.append(((s + 1) / per_min, float(me[:, C["score"]].mean())))
        if final:
            from_kills[:] += last_kill
            end["pl"] = pl

    t0 = time.time()
    res = play([pol] + panel, assign, arena, seed, minutes, threads, device, temps=[temp] + [1.0] * len(panel),
               on_step=on_step)
    pl, h, cand = end["pl"], minutes / 60, assign == 0
    me = pl[np.arange(arenas), slot]
    net, gross = me[:, C["score"]] / h, me[:, C["total_gain"]] / h
    rng = np.random.default_rng(0)
    boot = net[rng.integers(0, arenas, (4000, arenas))].mean(1)
    out = dict(arenas=arenas, minutes=minutes, seed=seed, temperature=temp,
               net_per_hour=float(net.mean()), net_ci90=[float(x) for x in np.percentile(boot, [5, 95])],
               gross_per_hour=float(gross.mean()), avg_score=float(res["avg"][cand].mean()),
               kill_share=float(from_kills.sum() / max(me[:, C["total_gain"]].sum(), 1)),
               deaths_per_hour=float(me[:, C["deaths_total"]].mean() / h), kills_per_hour=float(me[:, C["kills_total"]].mean() / h),
               curve=curve, per_arena_net=net.tolist(), seconds=time.time() - t0)
    out["panel_net_per_hour"] = {n: float(pl[..., C["score"]][assign == j + 1].mean() / h)
                                 for j, (n, *_) in enumerate(goal.PANEL)}
    return out


def judge(r):
    """Adds to a result whether it is a full-size run of the test and whether it meets the pass mark."""
    r["full_size"] = bool(r["arenas"] >= GATE["arenas"] and r["minutes"] == GATE["minutes"])
    r["passes"] = bool(r["full_size"] and r["net_per_hour"] >= GATE["net_per_hour"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", required=True, help="name=path or name=path@temperature; repeatable")
    ap.add_argument("--arenas", type=int, default=GATE["arenas"])
    ap.add_argument("--minutes", type=float, default=GATE["minutes"])
    ap.add_argument("--seed", type=int, default=5150)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    goal.PANEL = [(n, p, goal.FULL_SEATS, sha) for n, p, _, sha in goal.HARD]
    arena = {**goal.ARENA, **goal.FULL_MAP}
    panel, rows = goal.panel_policies(dev), []
    for spec in args.cand:
        name, path = spec.split("=", 1)
        path, temp = (path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])) if "@" in path else (path, 1.0)
        r = evaluate(load_policy(path, dev), panel, arena, args.arenas, args.minutes, args.seed, args.threads, dev, temp)
        judge(r)
        rows.append(dict(name=name, path=path, **r))
        verdict = ("PASSES" if r["passes"] else "does not pass") if r["full_size"] else "not a full run of the test"
        lo, hi = r["net_ci90"]
        print(f"{name:14s} net/h {r['net_per_hour']:,.0f} [{lo:,.0f}, {hi:,.0f}] | gross/h {r['gross_per_hour']:,.0f} | "
              f"avg {r['avg_score']:,.0f} | kills {r['kill_share']:.0%} of points | {r['kills_per_hour']:.1f} kills/h | "
              f"{r['deaths_per_hour']:.2f} deaths/h | {verdict} | {r['seconds']:.0f}s", flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
