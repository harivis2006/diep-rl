"""Optional PettingZoo ParallelEnv wrapper around one diepsim arena.

Slower than VecEnv (Python dicts every step); meant for debugging, trying
other libraries, and sharing the environment. Requires `pip install pettingzoo
gymnasium`.
"""
import numpy as np

from . import ACTION_DIMS, OBS_SIZE, VecEnv

try:
    from gymnasium import spaces
    from pettingzoo import ParallelEnv
except ImportError as exc:  # pragma: no cover
    raise ImportError("pettingzoo_env needs `pip install pettingzoo gymnasium`") from exc


class DiepParallelEnv(ParallelEnv):
    metadata = {"name": "diepsim_ffa_v0"}

    def __init__(self, **config):
        self._env = VecEnv(n_envs=1, **config)
        self.possible_agents = [f"player_{i}" for i in range(self._env.n_agents)]
        self.agents = list(self.possible_agents)

    def observation_space(self, agent):
        return spaces.Box(-np.inf, np.inf, (OBS_SIZE,), np.float32)

    def action_space(self, agent):
        return spaces.MultiDiscrete(ACTION_DIMS)

    def reset(self, seed=None, options=None):
        obs = self._env.reset(seed=seed or 0)
        self.agents = list(self.possible_agents)
        infos = {a: {"action_mask": self._env.masks[i].copy()} for i, a in enumerate(self.agents)}
        return {a: obs[i].copy() for i, a in enumerate(self.agents)}, infos

    def step(self, actions):
        acts = np.stack([np.asarray(actions[a], dtype=np.int32) for a in self.possible_agents])
        obs, rew, term, trunc, masks = self._env.step(acts)
        # players respawn after death, so agents never leave the arena; a
        # terminal flag marks the end of one life (one RL episode).
        o = {a: obs[i].copy() for i, a in enumerate(self.agents)}
        r = {a: float(rew[i]) for i, a in enumerate(self.agents)}
        te = {a: bool(term[i]) for i, a in enumerate(self.agents)}
        tr = {a: bool(trunc[i]) for i, a in enumerate(self.agents)}
        info = {a: {"action_mask": masks[i].copy()} for i, a in enumerate(self.agents)}
        return o, r, te, tr, info
