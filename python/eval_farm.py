"""Farming gate eval: one agent per arena with scripted farmer bots, so agent
score comes from shapes and bots rather than from other copies of itself."""
import sys
import numpy as np, torch
import diepsim as ds
from train_ppo import PRESETS, Policy, act

def run(policy, n_agents, steps=1500, seed=99):
    cfg = dict(PRESETS["farm"]); cfg.update(n_agents=n_agents, n_bots=2, max_ticks=25 * 60 * 3)
    env = ds.VecEnv(n_envs=64, threads=6, seed=seed, **cfg)
    obs = env.reset(seed=seed); rng = np.random.default_rng(seed)
    logs = {"agents": [], "bots": []}
    for _ in range(steps):
        if policy is None: a = ds.random_actions(env.masks, rng)
        else:
            with torch.no_grad(): a = act(policy, torch.from_numpy(obs.copy()), torch.from_numpy(env.masks.copy()))[0].numpy()
        obs, *_ = env.step(a)
        lg = env.log()
        for k in logs:
            if lg[k]["lives"]: logs[k].append(lg[k])
    def agg(xs, key):
        w = sum(x["lives"] for x in xs); return sum(x[key] * x["lives"] for x in xs) / w
    for k in logs:
        xs = logs[k]
        print(f"  {k:6s} score/min {agg(xs,'score_per_min'):7.0f}  peak {agg(xs,'peak_score'):7.0f}  "
              f"life {agg(xs,'life_ticks')/25:6.1f}s  kills/life {agg(xs,'kills'):.2f}  lives {int(sum(x['lives'] for x in xs))}")

pol = Policy(); pol.load_state_dict(torch.load(sys.argv[1], map_location="cpu")); pol.eval()
print("random policy, 1 agent + 2 farmer bots per arena:"); run(None, 1)
print("trained policy, 1 agent + 2 farmer bots per arena:"); run(pol, 1)
