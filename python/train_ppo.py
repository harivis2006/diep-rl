"""Minimal PPO for diepsim (CleanRL-style, single file).

Entity-structured policy: per-type entity MLPs with masked max/mean pooling,
a shared trunk, one categorical head per action dimension, and action masks
on the stat and tank-upgrade heads. Runs on CPU or Apple MPS; for real runs
use a CUDA box (or port the env into PufferLib's trainer).

Farming gate (step 3 of the plan):
    python python/train_ppo.py --preset farm --total-steps 30_000_000
compares the agents' score gained per minute alive against the scripted
nearest-shape farmer bots sharing the same arenas.
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import diepsim as ds
from diepsim.policy import Policy, act, masked_logits  # noqa: F401 (re-exported)
from diepsim.runlog import RunLogger

PRESETS = {
    # small arenas full of shapes; agents share them with scripted farmer bots
    "farm": dict(arena_size=4000.0, n_shapes=70, n_agents=4, n_bots=2, bot_kind="farmer",
                 w_score=0.01, w_kill=0.0, w_death=1.0, max_ticks=25 * 60 * 4, frameskip=4),
    # first combat stage: hunters and farmers, kill bonus on
    "ladder": dict(arena_size=5000.0, n_shapes=70, n_agents=4, n_bots=4, bot_kind="mixed",
                   w_score=0.01, w_kill=1.0, w_death=1.0, max_ticks=25 * 60 * 6, frameskip=4),
}


class RunningStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self):
        return float(np.sqrt(self.var) + 1e-8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="farm", choices=list(PRESETS))
    ap.add_argument("--total-steps", type=int, default=20_000_000)
    ap.add_argument("--n-envs", type=int, default=96)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="run directory (default runs/<preset>-<time>)")
    ap.add_argument("--name", default=None, help="display name in the monitor")
    ap.add_argument("--log-every", type=int, default=5, help="iterations between log points")
    ap.add_argument("--ckpt-every", type=int, default=2_000_000, help="steps between checkpoints")
    ap.add_argument("--resume", default=None, help="run directory to continue (loads its policy.pt and step count; "
                                                   "the optimizer starts fresh)")
    args = ap.parse_args()
    start_step = 0
    if args.resume:
        import json
        args.out = args.resume
        try:
            start_step = int(json.load(open(os.path.join(args.resume, "status.json")))["steps"])
        except (OSError, ValueError, KeyError):
            start_step = 0
    if args.out is None:
        args.out = os.path.join("runs", f"{args.preset}-{time.strftime('%m%d-%H%M%S')}")

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() - args.threads))
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    env = ds.VecEnv(n_envs=args.n_envs, threads=args.threads, seed=args.seed, **PRESETS[args.preset])
    N, T = env.num_agents, args.horizon
    policy = Policy().to(dev)
    if args.resume:
        policy.load_state_dict(torch.load(os.path.join(args.resume, "policy.pt"), map_location=dev))
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    n_params = sum(p.numel() for p in policy.parameters())
    run = RunLogger(args.out, dict(vars(args), env=PRESETS[args.preset]), args.total_steps, name=args.name,
                    start_step=start_step, extra=dict(preset=args.preset, n_params=n_params, agents=N, device=str(dev),
                               torch=torch.__version__, obs_size=ds.OBS_SIZE, action_dims=ds.ACTION_DIMS))
    print(f"preset {args.preset}: {args.n_envs} arenas x {env.n_agents} agents = {N} agents, "
          f"{n_params:,} params, device {dev}")

    obs_b = torch.zeros((T, N, ds.OBS_SIZE), device=dev)
    mask_b = torch.zeros((T, N, ds.MASK_SIZE), dtype=torch.uint8, device=dev)
    act_b = torch.zeros((T, N, ds.N_HEADS), dtype=torch.long, device=dev)
    logp_b = torch.zeros((T, N), device=dev)
    val_b = torch.zeros((T, N), device=dev)
    rew_b = torch.zeros((T, N), device=dev)
    done_b = torch.zeros((T, N), device=dev)
    ret_rms, ret_acc = RunningStd(), np.zeros(N)

    obs = torch.from_numpy(env.reset(seed=args.seed).copy()).to(dev)
    masks = torch.from_numpy(env.masks.copy()).to(dev)
    steps, t0, it = start_step, time.time(), 0
    next_ckpt = (start_step // args.ckpt_every + 1) * args.ckpt_every
    t_log, s_log = t0, start_step
    seen_tanks = set()
    agg = {"agents": [], "bots": []}
    try:
        while steps < args.total_steps:
            it += 1
            frac = 1 - steps / args.total_steps
            for g in opt.param_groups:
                g["lr"] = args.lr * frac
            policy.eval()
            for t in range(T):
                with torch.no_grad():
                    a, logp, _, v = act(policy, obs, masks)
                obs_b[t], mask_b[t], act_b[t], logp_b[t], val_b[t] = obs, masks, a, logp, v
                o, r, term, trunc, m = env.step(a.cpu().numpy())
                done = np.logical_or(term, trunc)
                ret_acc = ret_acc * args.gamma + r
                ret_rms.update(ret_acc)
                ret_acc[done] = 0
                rew_b[t] = torch.from_numpy(r / ret_rms.std).to(dev)
                done_b[t] = torch.from_numpy(done.astype(np.float32)).to(dev)
                obs = torch.from_numpy(o.copy()).to(dev)
                masks = torch.from_numpy(m.copy()).to(dev)
            steps += T * N
            with torch.no_grad():
                _, _, _, next_v = act(policy, obs, masks)
                adv = torch.zeros_like(rew_b)
                last = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv = next_v if t == T - 1 else val_b[t + 1]
                    nonterm = 1.0 - done_b[t]
                    delta = rew_b[t] + args.gamma * nv * nonterm - val_b[t]
                    last = delta + args.gamma * args.lam * nonterm * last
                    adv[t] = last
                ret = adv + val_b

            policy.train()
            B = T * N
            fo, fm, fa = obs_b.reshape(B, -1), mask_b.reshape(B, -1), act_b.reshape(B, -1)
            flp, fadv, fret, fval = logp_b.reshape(B), adv.reshape(B), ret.reshape(B), val_b.reshape(B)
            mb = B // args.minibatches
            kls, clipfracs, gnorms = [], [], []
            for _ in range(args.epochs):
                perm = torch.randperm(B, device=dev)
                for k in range(args.minibatches):
                    idx = perm[k * mb:(k + 1) * mb]
                    _, newlogp, ent, v = act(policy, fo[idx], fm[idx], fa[idx])
                    ratio = (newlogp - flp[idx]).exp()
                    a_ = fadv[idx]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    v_clip = fval[idx] + (v - fval[idx]).clamp(-args.clip, args.clip)
                    vl = 0.5 * torch.max((v - fret[idx]) ** 2, (v_clip - fret[idx]) ** 2).mean()
                    loss = pg + args.vf_coef * vl - args.ent_coef * ent.mean()
                    opt.zero_grad()
                    loss.backward()
                    gnorms.append(float(nn.utils.clip_grad_norm_(policy.parameters(), 0.5)))
                    opt.step()
                    with torch.no_grad():
                        lr_ = newlogp - flp[idx]
                        kls.append(float(((ratio - 1) - lr_).mean()))
                        clipfracs.append(float(((ratio - 1).abs() > args.clip).float().mean()))

            lg = env.log()
            for k in agg:
                if lg[k]["lives"] > 0:
                    agg[k].append(lg[k])
            if it % args.log_every == 0:
                def mean(key, who):
                    xs = agg[who][-20:]
                    w = sum(x["lives"] for x in xs)
                    return sum(x[key] * x["lives"] for x in xs) / w if w else float("nan")
                now = time.time()
                sps = (steps - s_log) / max(now - t_log, 1e-9)
                t_log, s_log = now, steps
                var_y = float(fret.var())
                ev = float(1 - (fret - fval).var() / var_y) if var_y > 0 else float("nan")
                with torch.no_grad():
                    lg_, _ = policy(fo[:4096])
                    head_ent = [float(torch.distributions.Categorical(logits=l).entropy().mean())
                                for l in masked_logits(lg_, fm[:4096])]
                m = {
                    "game/score_per_min.agent": mean("score_per_min", "agents"),
                    "game/score_per_min.scripted bot": mean("score_per_min", "bots"),
                    "game/peak_score.agent": mean("peak_score", "agents"),
                    "game/peak_score.scripted bot": mean("peak_score", "bots"),
                    "game/level_at_death.agent": mean("level", "agents"),
                    "game/level_at_death.scripted bot": mean("level", "bots"),
                    "game/life_seconds.agent": mean("life_ticks", "agents") / 25,
                    "game/life_seconds.scripted bot": mean("life_ticks", "bots") / 25,
                    "game/kills_per_life.agent": mean("kills", "agents"),
                    "game/kills_per_life.scripted bot": mean("kills", "bots"),
                    "game/return_per_life": mean("return", "agents"),
                    "ppo/approx_kl": float(np.mean(kls)),
                    "ppo/clip_fraction": float(np.mean(clipfracs)),
                    "ppo/explained_variance": ev,
                    "ppo/policy_loss": pg.item(),
                    "ppo/value_loss": vl.item(),
                    "ppo/grad_norm": float(np.mean(gnorms)),
                    "ppo/learning_rate": opt.param_groups[0]["lr"],
                    "ppo/value_estimate": float(fval.mean()),
                    "ppo/reward_scale": ret_rms.std,
                    "entropy/total": ent.mean().item(),
                    "perf/steps_per_second": sps,
                }
                for hname, he in zip(ds.HEAD_NAMES, head_ent):
                    m[f"entropy/by_head.{hname}"] = he
                beh = env.behaviour()
                for who, tag in (("agents", "agent"), ("bots", "scripted bot")):
                    b = beh[who]
                    life = max(b["life_ticks"], 1.0)
                    if b["lives"] <= 0:
                        continue
                    m[f"behaviour/time_with_enemy_on_screen.{tag}"] = b["near_ticks"] / life
                    m[f"behaviour/time_firing.{tag}"] = b["fire_ticks"] / life
                    m[f"behaviour/time_moving.{tag}"] = b["move_ticks"] / life
                    m[f"behaviour/damage_dealt_per_min.{tag}"] = b["dmg_dealt"] / life * 1500
                    m[f"behaviour/damage_taken_per_min.{tag}"] = b["dmg_taken"] / life * 1500
                    gain = b["gain_shapes"] + b["gain_kills"]
                    m[f"behaviour/score_share_from_kills.{tag}"] = b["gain_kills"] / gain if gain > 0 else 0.0
                b = beh["agents"]
                if b["lives"] > 0:
                    for cause, cnt in b["cause"].items():
                        m[f"behaviour/how_lives_end.{cause}"] = cnt / b["lives"]
                    for sname, pts in zip(ds.STAT_NAMES, b["stats"]):
                        m[f"build/stat_points_per_life.{sname}"] = pts / b["lives"]
                    m["build/unspent_stat_points"] = b["unspent"] / b["lives"]
                    for tid, cnt in enumerate(b["tanks"]):
                        if cnt / b["lives"] >= 0.02:
                            seen_tanks.add(tid)
                    for tid in sorted(seen_tanks):
                        m[f"build/tank_class_at_end_of_life.{ds.TANK_NAMES[tid]}"] = b["tanks"][tid] / b["lives"]
                run.metrics(steps, m)
                print(f"{steps / 1e6:7.2f}M steps {sps:8,.0f}/s | score/min agent {m['game/score_per_min.agent']:6.0f} "
                      f"bot {m['game/score_per_min.scripted bot']:6.0f} | lvl {m['game/level_at_death.agent']:4.1f} | "
                      f"life {m['game/life_seconds.agent']:5.1f}s | kl {m['ppo/approx_kl']:.4f} | "
                      f"ent {m['entropy/total']:.2f}", flush=True)
            if steps >= next_ckpt:
                run.checkpoint(steps, policy.state_dict())
                next_ckpt += args.ckpt_every
    except KeyboardInterrupt:
        print("stopping: saving a final checkpoint")
        run.checkpoint(steps, policy.state_dict())
        run.finish("stopped")
        return
    run.checkpoint(steps, policy.state_dict())
    run.finish("finished")
    print("saved", os.path.join(args.out, "policy.pt"))


if __name__ == "__main__":
    main()
