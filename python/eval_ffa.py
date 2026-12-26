"""Measure policies on the goal itself: leaderboard score and survival in free-for-all.

    python python/eval_ffa.py --cand R2=runs/reward-R2/policy.pt --cand X=runs/x/policy.pt --out e.json

compare.py counts score *earned* over a match, across lives, so a tank that dies often but
farms fast looks good. The leaderboard shows the score a tank holds right now, which a death
mostly wipes out. This script samples every tank's current score every few seconds and reports:

  avg score     current score averaged over the match (the time-averaged leaderboard score)
  best score    the highest score the tank held at any moment of the match
  deaths        per tank per match
  kills         per tank per match

Two tests, the same seeds for every candidate:
  ffa     10-tank free-for-all (the training "small_ffa" arena): 2 candidate tanks among a fixed
          panel of 3 branch-A tanks (the small teacher), 3 "large" tanks (the strongest duellist)
          and 2 R2 tanks (the best FFA scorer so far), plus a hunter and a farmer bot.
  hunted  the candidate alone against the "large" duellist in a duel arena: does it survive
          and does it win fights when something comes for it.
"""
import argparse
import json
import time

import numpy as np
import torch

from diepsim import PL_COLS, VecEnv
from diepsim import curriculum as cur
from diepsim.policy import load_policy, masked_logits

_P = {c: i for i, c in enumerate(PL_COLS)}
PANEL = [("A", "runs/branch-A/policy.pt", 3), ("large", "runs/large/policy.pt", 3), ("R2", "runs/reward-R2/policy.pt", 2)]
FFA = dict(arena_size=5000.0, n_shapes=90, n_bots=2, bot_kind="mixed", frameskip=4, rand_level_frac=0.0)


def play(policies, assignment, cfg, seed, minutes, threads, device, sample_every=25, temps=None,
         on_step=None, fix_actions=None):
    """Run every arena; returns per-tank arrays: who, avg score, best score, deaths, kills.

    on_step(s, env), if given, is called after every decision step s (0-based), to watch a match.
    fix_actions(obs, actions), if given, may change the numpy actions in place before they are played."""
    assignment = np.asarray(assignment)
    n_envs, n_agents = assignment.shape
    env = VecEnv(n_envs=n_envs, threads=threads, seed=seed, **dict(cfg, n_agents=n_agents, max_ticks=0))
    obs = env.reset(seed=seed)
    flat = assignment.reshape(-1)
    rows = [np.nonzero(flat == k)[0] for k in range(len(policies))]
    steps = int(minutes * 60 * 25 / env.config.frameskip)
    gen = torch.Generator(device=device).manual_seed(seed)
    sums = np.zeros((n_envs, n_agents))
    best = np.zeros((n_envs, n_agents))
    n = 0
    for s in range(steps):
        o = torch.from_numpy(obs).to(device)
        m = torch.from_numpy(env.masks).to(device)
        acts = torch.zeros((len(flat), len(env.actions[0])), dtype=torch.long, device=device)
        with torch.no_grad():
            for k, (pol, r) in enumerate(zip(policies, rows)):
                if len(r) == 0:
                    continue
                ri = torch.from_numpy(r).to(device)
                logits, _ = pol(o[ri])
                logits = masked_logits([l.float() for l in logits], m[ri])
                temp = temps[k] if temps else 1.0
                if temp == 0:     # always the most likely action
                    acts[ri] = torch.stack([l.argmax(-1) for l in logits], 1)
                    continue
                logits = [l / temp for l in logits]
                a = torch.stack([torch.multinomial(torch.softmax(l, -1), 1, generator=gen).squeeze(1) for l in logits], 1)
                acts[ri] = a
        np.copyto(env.actions, acts.cpu().numpy().astype(np.int32))
        if fix_actions:
            fix_actions(obs, env.actions)
        obs, *_ = env.step(env.actions)
        if s % sample_every == 0:
            for i in range(n_envs):
                _, pl = env.export_state(i)
                sc = pl[:n_agents, _P["score"]]
                sums[i] += sc
                best[i] = np.maximum(best[i], sc)
            n += 1
        if on_step:
            on_step(s, env)
    deaths = np.zeros((n_envs, n_agents))
    kills = np.zeros((n_envs, n_agents))
    for i in range(n_envs):
        _, pl = env.export_state(i)
        deaths[i] = pl[:n_agents, _P["deaths_total"]]
        kills[i] = pl[:n_agents, _P["kills_total"]]
    env.close()
    return dict(who=assignment, avg=sums / max(n, 1), best=best, deaths=deaths, kills=kills)


def summarise(res, k):
    sel = res["who"] == k
    # per-arena means: tanks in one arena are not independent, so the standard error is over arenas
    per_arena = np.array([res["avg"][i][sel[i]].mean() for i in range(len(sel)) if sel[i].any()])
    return dict(avg_score=float(res["avg"][sel].mean()), median_avg_score=float(np.median(res["avg"][sel])),
                avg_score_se=float(per_arena.std(ddof=1) / np.sqrt(len(per_arena))), per_arena=per_arena.tolist(),
                best_score=float(res["best"][sel].mean()), deaths=float(res["deaths"][sel].mean()),
                kills=float(res["kills"][sel].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", action="append", required=True, help="name=path or name=path@temperature (0 = always "
                                                                    "the most likely action); repeatable")
    ap.add_argument("--arenas", type=int, default=128)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device(args.device)
    panel = [load_policy(p, dev) for _, p, _ in PANEL]
    duellist = panel[1]
    # ffa seating: slot 0 = candidate, 1.. = panel members; the same shuffled seating for every candidate
    seats = [0, 0] + [1 + j for j, (_, _, c) in enumerate(PANEL) for _ in range(c)]
    rng = np.random.default_rng(args.seed)
    ffa_assign = np.array([rng.permutation(seats) for _ in range(args.arenas)])
    duel_cfg = {k: v for k, v in cur.scenario_config("duel_past").items() if k not in ("n_agents", "max_ticks")}
    duel_assign = np.array([rng.permutation([0, 1]) for _ in range(args.arenas)])
    rows = []
    for spec in args.cand:
        name, path = spec.split("=", 1)
        path, temp = (path.rsplit("@", 1)[0], float(path.rsplit("@", 1)[1])) if "@" in path else (path, 1.0)
        t0 = time.time()
        pol = load_policy(path, dev)
        ffa = play([pol] + panel, ffa_assign, FFA, args.seed, args.minutes, args.threads, dev,
                   temps=[temp] + [1.0] * len(panel))
        duel = play([pol, duellist], duel_assign, duel_cfg, args.seed + 1, args.minutes, args.threads, dev, temps=[temp, 1.0])
        r = dict(name=name, path=path, temperature=temp, ffa=summarise(ffa, 0),
                 panel={pn: summarise(ffa, 1 + j) for j, (pn, _, _) in enumerate(PANEL)},
                 hunted=summarise(duel, 0), hunter=summarise(duel, 1))
        f, h, hb = r["ffa"], r["hunted"], r["hunter"]
        r["ffa"]["avg_vs_A"] = f["avg_score"] / max(r["panel"]["A"]["avg_score"], 1e-9)
        rows.append(r)
        if rows[0] is not r:   # paired difference to the first candidate, arena by arena (same seeds and seating)
            d = np.array(f["per_arena"]) - np.array(rows[0]["ffa"]["per_arena"])
            f["diff_vs_first"], f["diff_vs_first_se"] = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
        h["duellist_deaths"] = hb["deaths"]
        pair = f" vs first {f['diff_vs_first']:+6.0f} ±{f['diff_vs_first_se']:.0f}" if "diff_vs_first" in f else ""
        print(f"{name:14s} FFA avg score {f['avg_score']:7.0f} ±{f['avg_score_se']:.0f}{pair} (x{f['avg_vs_A']:.2f} of A, median {f['median_avg_score']:6.0f}) "
              f"best {f['best_score']:7.0f} deaths {f['deaths']:.2f} kills {f['kills']:.2f} | "
              f"hunted: dies {h['deaths']:.2f} kills duellist {hb['deaths']:.2f} "
              f"avg score {h['avg_score']:6.0f} | {time.time() - t0:.0f}s", flush=True)
        if args.out:
            with open(args.out, "w") as fo:
                json.dump(rows, fo, indent=1)


if __name__ == "__main__":
    main()
