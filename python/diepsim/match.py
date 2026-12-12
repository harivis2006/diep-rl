"""Play matches between several policies and scripted bots in the same arenas.

Used by the evaluator and available to anything else that needs head-to-head
games. Each agent slot in each arena is assigned one policy (or None for
random actions); results come back per tank.
"""
import numpy as np
import torch

from . import N_HEADS, PL_COLS, VecEnv, random_actions
from .policy import masked_logits

_P = {c: i for i, c in enumerate(PL_COLS)}
BOT_NAMES = {0: "farmer", 1: "hunter", 2: "random", 3: "idle"}


def act_multi(policies, assignment, obs, masks, rng, greedy=False):
    """Actions for every agent row. assignment[i] is the index into `policies` for row i."""
    out = np.zeros((len(obs), N_HEADS), dtype=np.int32)
    for k, pol in enumerate(policies):
        rows = np.nonzero(assignment == k)[0]
        if len(rows) == 0:
            continue
        if pol is None:
            out[rows] = random_actions(masks[rows], rng)
            continue
        with torch.no_grad():
            logits, _ = pol(torch.from_numpy(obs[rows]))
            logits = masked_logits(logits, torch.from_numpy(masks[rows]))
            if greedy:
                a = torch.stack([l.argmax(-1) for l in logits], 1)
            else:
                a = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in logits], 1)
        out[rows] = a.numpy()
    return out


def run_match(policies, assignment, config, seed, minutes, threads=1, record=None, greedy=False):
    """Run len(assignment) arenas for `minutes` of game time.

    assignment: int array [n_arenas, n_agents], indexes into `policies`.
    Returns one list per arena of dicts: who (policy index, or 'bot:<kind>'), score gained,
    kills, deaths. Score gained counts everything earned over the match, across lives.
    """
    assignment = np.asarray(assignment)
    n_envs, n_agents = assignment.shape
    cfg = dict(config, n_agents=n_agents, max_ticks=0)
    env = VecEnv(n_envs=n_envs, threads=threads, seed=seed, **cfg)
    if record:
        env.record(record, seed)
    obs = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    flat = assignment.reshape(-1)
    steps = int(minutes * 60 * 25 / env.config.frameskip)
    for _ in range(steps):
        a = act_multi(policies, flat, obs.copy(), env.masks.copy(), rng, greedy)
        obs, *_ = env.step(a)
    if record:
        env.stop_record()
    results = []
    for i in range(n_envs):
        _, players = env.export_state(i)
        rows = []
        for pi, p in enumerate(players):
            who = int(assignment[i, pi]) if pi < n_agents else "bot:" + BOT_NAMES.get(int(p[_P["bot_kind"]]), "bot")
            rows.append(dict(who=who, gain=float(p[_P["total_gain"]]), kills=int(p[_P["kills_total"]]),
                             deaths=int(p[_P["deaths_total"]])))
        results.append(rows)
    env.close()
    return results
