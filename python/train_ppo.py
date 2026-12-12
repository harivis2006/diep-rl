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
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import diepsim as ds

PRESETS = {
    # small arenas full of shapes; agents share them with scripted farmer bots
    "farm": dict(arena_size=4000.0, n_shapes=70, n_agents=4, n_bots=2, bot_kind="farmer",
                 w_score=0.01, w_kill=0.0, w_death=1.0, max_ticks=25 * 60 * 4, frameskip=4),
    # first combat stage: hunters and farmers, kill bonus on
    "ladder": dict(arena_size=5000.0, n_shapes=70, n_agents=4, n_bots=4, bot_kind="mixed",
                   w_score=0.01, w_kill=1.0, w_death=1.0, max_ticks=25 * 60 * 6, frameskip=4),
}


class Policy(nn.Module):
    def __init__(self, hidden=256, ent=64):
        super().__init__()
        self.self_enc = nn.Sequential(nn.Linear(ds.OBS_SELF, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
        self.tank_enc = nn.Sequential(nn.Linear(ds.TANK_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.proj_enc = nn.Sequential(nn.Linear(ds.PROJ_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.shape_enc = nn.Sequential(nn.Linear(ds.SHAPE_F, ent), nn.ReLU(), nn.Linear(ent, ent), nn.ReLU())
        self.trunk = nn.Sequential(nn.Linear(128 + 6 * ent, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(hidden, d) for d in ds.ACTION_DIMS])
        self.value = nn.Linear(hidden, 1)
        for h in self.heads:
            nn.init.orthogonal_(h.weight, 0.01)
            nn.init.zeros_(h.bias)
        nn.init.orthogonal_(self.value.weight, 1.0)

    @staticmethod
    def pool(x, mask):
        m = mask.unsqueeze(-1)
        mx = (x * m - (1 - m) * 1e4).amax(1)
        mx = torch.where(mask.any(1, keepdim=True), mx, torch.zeros_like(mx))
        mean = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return torch.cat([mx, mean], -1)

    def split(self, obs):
        o = 0
        s = obs[:, :ds.OBS_SELF]; o += ds.OBS_SELF
        t = obs[:, o:o + ds.K_TANKS * ds.TANK_F].view(-1, ds.K_TANKS, ds.TANK_F); o += ds.K_TANKS * ds.TANK_F
        p = obs[:, o:o + ds.K_PROJ * ds.PROJ_F].view(-1, ds.K_PROJ, ds.PROJ_F); o += ds.K_PROJ * ds.PROJ_F
        h = obs[:, o:o + ds.K_SHAPES * ds.SHAPE_F].view(-1, ds.K_SHAPES, ds.SHAPE_F)
        return s, t, p, h

    def forward(self, obs):
        s, t, p, h = self.split(obs)
        z = torch.cat([self.self_enc(s),
                       self.pool(self.tank_enc(t), t[..., -1]),
                       self.pool(self.proj_enc(p), p[..., -1]),
                       self.pool(self.shape_enc(h), h[..., -1])], -1)
        z = self.trunk(z)
        return [hd(z) for hd in self.heads], self.value(z).squeeze(-1)


def masked_logits(logits, masks):
    out = list(logits)
    ns = ds.ACTION_DIMS[5]
    out[5] = logits[5].masked_fill(masks[:, :ns] == 0, -1e9)
    out[6] = logits[6].masked_fill(masks[:, ns:ns + ds.ACTION_DIMS[6]] == 0, -1e9)
    return out


def act(policy, obs, masks, actions=None):
    logits, value = policy(obs)
    logits = masked_logits(logits, masks)
    dists = [torch.distributions.Categorical(logits=l) for l in logits]
    if actions is None:
        actions = torch.stack([d.sample() for d in dists], 1)
    logp = torch.stack([d.log_prob(actions[:, i]) for i, d in enumerate(dists)], 1).sum(1)
    ent = torch.stack([d.entropy() for d in dists], 1).sum(1)
    return actions, logp, ent, value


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
    ap.add_argument("--out", default="runs/farm")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() - args.threads))
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    env = ds.VecEnv(n_envs=args.n_envs, threads=args.threads, seed=args.seed, **PRESETS[args.preset])
    N, T = env.num_agents, args.horizon
    policy = Policy().to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    print(f"preset {args.preset}: {args.n_envs} arenas x {env.n_agents} agents = {N} agents, "
          f"{sum(p.numel() for p in policy.parameters()):,} params, device {dev}")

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
    log_f = open(os.path.join(args.out, "log.csv"), "w", newline="")
    writer = csv.writer(log_f)
    writer.writerow(["steps", "sps", "agent_score_per_min", "bot_score_per_min", "agent_peak", "bot_peak",
                     "agent_level", "agent_kills", "life_ticks", "return", "pg_loss", "v_loss", "entropy"])
    steps, t0, it = 0, time.time(), 0
    agg = {"agents": [], "bots": []}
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
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()

        lg = env.log()
        for k in agg:
            if lg[k]["lives"] > 0:
                agg[k].append(lg[k])
        if it % 5 == 0:
            def mean(key, who):
                xs = agg[who][-20:]
                w = sum(x["lives"] for x in xs)
                return sum(x[key] * x["lives"] for x in xs) / w if w else float("nan")
            sps = steps / (time.time() - t0)
            row = [steps, int(sps), mean("score_per_min", "agents"), mean("score_per_min", "bots"),
                   mean("peak_score", "agents"), mean("peak_score", "bots"), mean("level", "agents"),
                   mean("kills", "agents"), mean("life_ticks", "agents"), mean("return", "agents"),
                   pg.item(), vl.item(), ent.mean().item()]
            writer.writerow(row)
            log_f.flush()
            print(f"{steps / 1e6:7.2f}M steps {sps:8,.0f}/s | score/min agent {row[2]:6.0f} bot {row[3]:6.0f} | "
                  f"peak agent {row[4]:6.0f} bot {row[5]:6.0f} | lvl {row[6]:4.1f} | life {row[8] / 25:5.1f}s | "
                  f"ent {row[12]:.2f}", flush=True)
        if it % 100 == 0:
            torch.save(policy.state_dict(), os.path.join(args.out, "policy.pt"))
    torch.save(policy.state_dict(), os.path.join(args.out, "policy.pt"))
    print("saved", os.path.join(args.out, "policy.pt"))


if __name__ == "__main__":
    main()
