"""The goal test: kill/death ratio and survival in long free-for-all matches.

    python python/eval_goal.py --cand HGX=models/HGX-anneal.pt --seed 20261 --out goal.json

One candidate tank per arena plays a 3-hour free-for-all against opponents that never change:
two tanks each of the four panel policies, one scripted hunter and one scripted farmer. There is
only ever one candidate in an arena, so it never scores against copies of itself (when a panel
policy is itself the candidate, its two panel seats are ordinary opponents).

Kills are split by who was killed, because the scripted bots are easy kills and respawn at once:
a tank can collect any number of them without being good at fighting. For every candidate:

  KDR       kills of panel tanks / all deaths, pooled over the arenas. Bot kills do not count.
  KDR all   the same with bot kills included, for comparison
  deaths/h  deaths per hour of game time, from any cause
  no death  share of arenas in which the candidate never died
  score     time-averaged leaderboard score

THIS TEST IS THE YARDSTICK, confirmed by the user on 2026-12-26 and frozen. The field, the bots, the
maps, the counting and the pass numbers below do not change without their approval. A candidate
passes when it meets GATE on both maps, each on seed 20261 and on a seed never used before:

    python python/eval_goal.py --cand X=models/X.pt --seed 20261 --out small.json              # 64 arenas
    python python/eval_goal.py --cand X=models/X.pt --seed 20261 --map full --out full.json    # 48 arenas

  small  5,000 wide, two seats per frozen agent
  full   22,300 wide (the real free-for-all size), 11 seats per frozen agent, 47 players; here it
         must also kill enough frozen agents per hour, so an agent that only hides does not pass

The confirmed field is "hard": large, R2, HGX and HGXK3. "standard" is the first draft's field, kept
to reproduce old results; it can no longer pass. The panel files are
checked against fixed hashes, so a replaced weight file is an error and not a silent change.
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

import diepsim as ds
from diepsim import PL_COLS
from diepsim.policy import load_policy
from eval_ffa import play

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# name, weights, seats per arena, sha256 of the file
PANEL = [
    ("A", "models/branch-A.pt", 2, "47efe504b5447c418bf9927f610f2795d4ad99c3a95c886dbdedc69e3c8ccaf2"),
    ("large", "models/large.pt", 2, "6b4712b19c92a0d88fcbd0fae608b8e1c5136948fd2bab2de1cda79810c5235d"),
    ("R2", "models/R2.pt", 2, "4283cfd9d286e9e8125f007635ce8a3c10754961b3cce35e61df18aa54f89dce"),
    ("HGX", "models/HGX-anneal.pt", 2, "0d0f11445c86debb3298907fe85aa3055778f2244b732301723fd964557588c3"),
]
# 9 agents and "mixed" bots: slot 9 is a hunter, slot 10 a farmer (the simulator picks by slot % 3)
ARENA = dict(arena_size=5000.0, n_shapes=90, n_bots=2, bot_kind="mixed", frameskip=4, rand_level_frac=0.0)
BOTS = ["hunter", "farmer"]
# The goal test's second map: real size, 47 players. 45 agents, so the bot slots still give a hunter and a farmer.
FULL_MAP = dict(arena_size=22300.0, n_shapes=1000, max_entities=8192)
FULL_SEATS = 11
# The panel networks have an input that counts the kills of the current life without a limit. Trained on
# lives of minutes, they break down after an hour of kills (docs/training-log.md, 2026-12-26), which would
# leave a long match full of broken opponents. Cutting that input off at 20 kills keeps them at full strength.
PANEL_KILL_CAP = 2.0
TPS = 25
GATE = dict(small=dict(kdr=20.0, deaths_per_hour=0.5, kills_per_hour=0.0, arenas=64, hours=3.0),
            full=dict(kdr=20.0, deaths_per_hour=0.5, kills_per_hour=5.0, arenas=48, hours=3.0))


# A field without the easy tank (A) and with the best fighter so far, HGXK3.
# The confirmed field of the goal test.
HARD = PANEL[1:] + [("HGXK3", "models/HGXK3-cap.pt", 2, "c834d0a8742082152c5d690639251371f1f4b9d3f5696f0a9b379e77163dea19")]


def panel_policies(device):
    out = []
    for name, path, _, sha in PANEL:
        path = os.path.join(ROOT, path)
        with open(path, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != sha:
                raise SystemExit(f"{path} is not the frozen panel file for {name}")
        pol = load_policy(path, device)
        pol.kill_cap.fill_(PANEL_KILL_CAP)
        out.append(pol)
    return out


def seating(arenas, seed):
    """[arenas, 9] of policy numbers: 0 the candidate, 1.. the panel, shuffled per arena."""
    seats = [0] + [1 + j for j, (_, _, c, _) in enumerate(PANEL) for _ in range(c)]
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(seats) for _ in range(arenas)])


def ratio_ci(kills, deaths, rng, n=4000):
    """90% interval of pooled kills / deaths, resampling whole arenas."""
    idx = rng.integers(0, len(kills), (n, len(kills)))
    r = kills[idx].sum(1) / np.maximum(deaths[idx].sum(1), 1)
    return [float(np.percentile(r, 5)), float(np.percentile(r, 95))]


def snap_aim(obs, actions, rows, width=1.0):
    """Experiment: when a chosen aim direction is within `width` direction steps of one of the 4 nearest
    tanks (or else shapes), aim at that target exactly. Shows what finer aim is worth without training."""
    step = 2 * np.pi / ds.N_AIM_DIRS
    a = actions[rows, 1]
    ang = a * step
    best = np.full(len(rows), width * step)
    new = a.copy()
    for base, f, first in ((ds.OBS_SELF, ds.TANK_F, 0),
                           (ds.OBS_SELF + ds.K_TANKS * ds.TANK_F + ds.K_PROJ * ds.PROJ_F, ds.SHAPE_F, 4)):
        found = new != a
        for k in range(4):
            e = obs[rows, base + k * f:base + (k + 1) * f]
            off = np.abs((np.arctan2(e[:, 1], e[:, 0]) - ang + np.pi) % (2 * np.pi) - np.pi)
            hit = (e[:, -1] > 0) & (off < best) & ~found
            best[hit], new[hit] = off[hit], ds.N_AIM_DIRS + first + k
    actions[rows, 1] = np.where(a < ds.N_AIM_DIRS, new, a)


def evaluate(pol, panel, arenas, hours, seed, threads, device, temp=1.0, progress=False, snap=False):
    assign = seating(arenas, seed)
    slot = np.nonzero(assign == 0)[1]                    # the candidate's slot in each arena
    victims = [n for n, *_ in PANEL] + BOTS
    # kind of every player slot per arena: 0 the candidate, 1.. index into victims + 1
    kind = np.concatenate([assign, np.tile(len(PANEL) + 1 + np.arange(len(BOTS)), (arenas, 1))], 1)
    per_hour = int(3600 * TPS / ARENA["frameskip"])
    marks = []                                           # running totals at the end of every hour
    rows = np.arange(arenas) * assign.shape[1] + slot    # the candidate's rows in the flat agent buffers
    lives = []                                           # [arena, minute of death, minutes lived, killer] per death
    born = np.zeros(arenas)
    credit = np.zeros((arenas, assign.shape[1] + len(BOTS)), int)
    t0 = time.time()

    def snapshot(env):
        by = np.zeros((arenas, len(victims)))
        killers = np.zeros(len(victims) + 1)             # who the candidate died to; last: shapes or nobody
        deaths = np.zeros(arenas)
        for i in range(arenas):
            km = env.kill_matrix(i)
            _, pl = env.export_state(i)
            deaths[i] = pl[slot[i], PL_COLS.index("deaths_total")]
            by[i] = [km[slot[i], kind[i] == v + 1].sum() for v in range(len(victims))]
            killers[:-1] += [km[kind[i] == v + 1, slot[i]].sum() for v in range(len(victims))]
        killers[-1] = deaths.sum() - killers[:-1].sum()
        return dict(by=by, deaths=deaths, killers=killers)

    last = int(hours * 60 * 60 * TPS / ARENA["frameskip"]) - 1

    def on_step(s, env):
        for i in np.nonzero(env.terminals[rows])[0]:
            now = env.kill_matrix(i)[:, slot[i]]
            who = np.nonzero(now > credit[i])[0]
            credit[i] = now
            t = (s + 1) * ARENA["frameskip"] / TPS / 60
            lives.append([int(i), round(t, 2), round(t - born[i], 2),
                          victims[kind[i][who[0]] - 1] if len(who) else "shapes or uncredited"])
            born[i] = t
        if (s + 1) % per_hour == 0 or s == last:
            marks.append(snapshot(env))
        if progress and (s + 1) % (per_hour // 6) == 0:
            m = snapshot(env)
            k, d = m["by"][:, :len(PANEL)].sum(), m["deaths"].sum()
            print(f"  {(s + 1) / per_hour:4.2f} h: panel kills {k:.0f}, bot kills {m['by'].sum() - k:.0f}, "
                  f"deaths {d:.0f} ({time.time() - t0:.0f}s)", flush=True)

    res = play([pol] + panel, assign, ARENA, seed, hours * 60, threads, device,
               temps=[temp] + [1.0] * len(panel), on_step=on_step,
               fix_actions=(lambda o, a: snap_aim(o, a, rows)) if snap else None)
    end = marks[-1]
    pk, bk, d = end["by"][:, :len(PANEL)].sum(1), end["by"][:, len(PANEL):].sum(1), end["deaths"]
    total_h, rng = arenas * hours, np.random.default_rng(0)
    cand = assign == 0
    out = dict(
        arenas=arenas, hours=hours, seed=seed,
        panel_kills=float(pk.sum()), bot_kills=float(bk.sum()), deaths=float(d.sum()),
        kdr=float(pk.sum() / max(d.sum(), 1)), kdr_ci90=ratio_ci(pk, d, rng),
        kdr_all=float((pk + bk).sum() / max(d.sum(), 1)),
        panel_kills_per_hour=float(pk.sum() / total_h), deaths_per_hour=float(d.sum() / total_h),
        no_death=float((d == 0).mean()),
        avg_score=float(res["avg"][cand].mean()), best_score=float(res["best"][cand].mean()),
        kills_of={v: float(x) for v, x in zip(victims, end["by"].sum(0))},
        killed_by={v: float(x) for v, x in zip(victims + ["shapes or uncredited"], end["killers"])},
        panel={n: dict(kills_per_hour=float(res["kills"][assign == j + 1].mean() / hours),
                       deaths_per_hour=float(res["deaths"][assign == j + 1].mean() / hours),
                       avg_score=float(res["avg"][assign == j + 1].mean())) for j, (n, *_) in enumerate(PANEL)},
        after_each_hour=[dict(panel_kills=float(m["by"][:, :len(PANEL)].sum()), deaths=float(m["deaths"].sum()))
                         for m in marks],
        per_arena=dict(panel_kills=pk.tolist(), bot_kills=bk.tolist(), deaths=d.tolist(),
                       avg_score=res["avg"][cand].tolist()),
        lives=lives, seconds=time.time() - t0)
    return out


def judge(r, field, map_name):
    """Adds to a result whether it is a full-size run of the confirmed test, and whether it meets that map's numbers."""
    g = GATE[map_name]
    r["field"], r["map"] = field, map_name
    r["full_size"] = bool(field == "hard" and r["arenas"] >= g["arenas"] and r["hours"] >= g["hours"])
    r["passes"] = bool(r["full_size"] and r["kdr"] >= g["kdr"] and r["deaths_per_hour"] <= g["deaths_per_hour"]
                       and r["panel_kills_per_hour"] >= g["kills_per_hour"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", required=True, help="name=path or name=path@temperature; repeatable")
    ap.add_argument("--arenas", type=int, default=None, help="default: the test's size for the map")
    ap.add_argument("--hours", type=float, default=3.0, help="game time per match")
    ap.add_argument("--seed", type=int, default=20261, help="20261 is for choosing; confirm on a seed never used before")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--progress", action="store_true", help="print running totals every 10 game minutes")
    ap.add_argument("--out", default=None)
    ap.add_argument("--snap", action="store_true", help="experiment: snap the candidate's aim to nearby targets")
    ap.add_argument("--field", default="hard", choices=["standard", "hard"], help="hard: the confirmed field; standard: the first draft")
    ap.add_argument("--map", default="small", choices=["small", "full"], help="the test needs both")
    args = ap.parse_args()
    args.arenas = args.arenas or GATE[args.map]["arenas"]
    global PANEL
    if args.field == "hard":
        PANEL = HARD
    if args.map == "full":
        ARENA.update(FULL_MAP)
        PANEL = [(n, p, FULL_SEATS, sha) for n, p, _, sha in PANEL]
    dev = torch.device(args.device)
    panel = panel_policies(dev)
    rows = []
    for spec in args.cand:
        name, path = spec.split("=", 1)
        path, temp = (path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])) if "@" in path else (path, 1.0)
        r = evaluate(load_policy(path, dev), panel, args.arenas, args.hours, args.seed, args.threads, dev, temp,
                     args.progress, args.snap)
        rows.append(dict(name=name, path=path, temperature=temp, **r))
        lo, hi = r["kdr_ci90"]
        judge(rows[-1], args.field, args.map)
        verdict = ("PASSES" if rows[-1]["passes"] else "does not pass") + f" the {args.map} map" if rows[-1]["full_size"] \
            else "not a full run of the test"
        print(f"{name:14s} KDR {r['kdr']:.2f} [{lo:.2f}, {hi:.2f}] (with bot kills {r['kdr_all']:.2f}) | "
              f"deaths/h {r['deaths_per_hour']:.2f} | panel kills/h {r['panel_kills_per_hour']:.2f} | "
              f"no death {r['no_death']:.0%} | avg score {r['avg_score']:.0f} | {verdict} | {r['seconds']:.0f}s", flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
