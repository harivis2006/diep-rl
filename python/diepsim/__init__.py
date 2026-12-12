"""Python bindings for diepsim (ctypes over build/libdiep.{so,dylib}).

VecEnv runs n_envs arenas with n_agents controlled players each and exposes
flat numpy buffers shaped [n_envs * n_agents, ...], the layout PufferLib and
CleanRL-style trainers expect. Stepping happens entirely in C.

    env = VecEnv(n_envs=64, n_agents=4, n_bots=4)
    obs = env.reset(seed=0)
    obs, rew, term, trunc, masks = env.step(actions)   # actions: int32 [N, N_HEADS]
"""
import ctypes
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_LIBNAME = "libdiep.dylib" if sys.platform == "darwin" else "libdiep.so"


class DiepConfig(ctypes.Structure):
    _fields_ = [
        ("arena_size", ctypes.c_float),
        ("n_shapes", ctypes.c_int),
        ("n_agents", ctypes.c_int),
        ("n_bots", ctypes.c_int),
        ("bot_kind", ctypes.c_int),
        ("max_entities", ctypes.c_int),
        ("frameskip", ctypes.c_int),
        ("max_ticks", ctypes.c_int),
        ("spawn_level", ctypes.c_int),
        ("allow_unsupported_upgrades", ctypes.c_int),
        ("w_score", ctypes.c_float),
        ("w_kill", ctypes.c_float),
        ("w_death", ctypes.c_float),
        ("w_health", ctypes.c_float),
        ("w_damage", ctypes.c_float),
        ("parity_mode", ctypes.c_int),
    ]


BOT_KINDS = {"farmer": 0, "hunter": 1, "random": 2, "idle": 3, "mixed": 4}


def _load():
    path = os.environ.get("DIEPSIM_LIB", os.path.join(_ROOT, "build", _LIBNAME))
    lib = ctypes.CDLL(path)
    P = ctypes.c_void_p
    lib.vec_create.restype = P
    lib.vec_create.argtypes = [ctypes.c_int, ctypes.POINTER(DiepConfig), ctypes.c_uint64]
    lib.vec_set_buffers.argtypes = [P] + [P] * 6
    lib.vec_reset.argtypes = [P, ctypes.c_uint64]
    lib.vec_step.argtypes = [P]
    lib.vec_set_threads.argtypes = [P, ctypes.c_int]
    lib.vec_get_log.argtypes = [P, P]
    lib.vec_record.argtypes = [P, ctypes.c_char_p, ctypes.c_uint64]
    lib.vec_record.restype = ctypes.c_int
    lib.vec_stop_record.argtypes = [P]
    lib.vec_hash.argtypes = [P, ctypes.c_int]
    lib.vec_hash.restype = ctypes.c_uint64
    lib.vec_free.argtypes = [P]
    lib.diep_get_default_config.argtypes = [ctypes.POINTER(DiepConfig)]
    lib.diep_tank_name.restype = ctypes.c_char_p
    if lib.diep_config_size() != ctypes.sizeof(DiepConfig):
        raise RuntimeError("DiepConfig layout mismatch between Python and C; rebuild libdiep")
    return lib


_lib = _load()
OBS_SIZE = _lib.diep_obs_size()
MASK_SIZE = _lib.diep_mask_size()
N_HEADS = _lib.diep_n_heads()
ACTION_DIMS = [_lib.diep_action_dim(h) for h in range(N_HEADS)]
HEAD_NAMES = ["move", "aim", "aim_dist", "fire", "repel", "stat", "upgrade"]
TANK_NAMES = [_lib.diep_tank_name(i).decode() for i in range(_lib.diep_n_tank_ids())]
LOG_FIELDS = ["lives", "return", "life_ticks", "peak_score", "kills", "level", "score_per_min"]
_layout = (ctypes.c_int * 7)()
_lib.diep_obs_layout(_layout)
OBS_SELF, K_TANKS, TANK_F, K_PROJ, PROJ_F, K_SHAPES, SHAPE_F = list(_layout)


def default_config(**overrides):
    c = DiepConfig()
    _lib.diep_get_default_config(ctypes.byref(c))
    for k, v in overrides.items():
        if k == "bot_kind" and isinstance(v, str):
            v = BOT_KINDS[v]
        setattr(c, k, v)
    return c


class VecEnv:
    def __init__(self, n_envs=16, threads=1, seed=0, **config):
        self.config = default_config(**config)
        self.n_envs = n_envs
        self.n_agents = self.config.n_agents
        self.num_agents = n_envs * self.n_agents
        self._ptr = _lib.vec_create(n_envs, ctypes.byref(self.config), seed)
        if not self._ptr:
            raise ValueError("invalid config")
        _lib.vec_set_threads(self._ptr, threads)
        N = self.num_agents
        self.observations = np.zeros((N, OBS_SIZE), dtype=np.float32)
        self.actions = np.zeros((N, N_HEADS), dtype=np.int32)
        self.rewards = np.zeros(N, dtype=np.float32)
        self.terminals = np.zeros(N, dtype=np.uint8)
        self.truncations = np.zeros(N, dtype=np.uint8)
        self.masks = np.zeros((N, MASK_SIZE), dtype=np.uint8)
        bufs = [self.observations, self.actions, self.rewards, self.terminals, self.truncations, self.masks]
        _lib.vec_set_buffers(self._ptr, *[b.ctypes.data for b in bufs])
        self._seed = seed

    def reset(self, seed=None):
        _lib.vec_reset(self._ptr, self._seed if seed is None else seed)
        return self.observations

    def step(self, actions):
        np.copyto(self.actions, np.asarray(actions, dtype=np.int32).reshape(self.actions.shape))
        _lib.vec_step(self._ptr)
        return self.observations, self.rewards, self.terminals, self.truncations, self.masks

    def log(self):
        """Per-life stats since the last call: {'agents': {...}, 'bots': {...}}."""
        out = np.zeros(14, dtype=np.float32)
        _lib.vec_get_log(self._ptr, out.ctypes.data)
        return {"agents": dict(zip(LOG_FIELDS, out[:7].tolist())),
                "bots": dict(zip(LOG_FIELDS, out[7:].tolist()))}

    def record(self, path, seed):
        """Record env 0 from the next reset(seed) on; open the file with `viewer replay`."""
        return _lib.vec_record(self._ptr, path.encode(), seed)

    def stop_record(self):
        _lib.vec_stop_record(self._ptr)

    def state_hash(self, i=0):
        return _lib.vec_hash(self._ptr, i)

    def close(self):
        if self._ptr:
            _lib.vec_free(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


def random_actions(masks, rng):
    """Uniform random actions that respect the stat and upgrade masks."""
    N = masks.shape[0]
    a = np.stack([rng.integers(0, d, N) for d in ACTION_DIMS], axis=1).astype(np.int32)
    stat_ok = masks[np.arange(N), a[:, 5]]
    a[:, 5] = np.where(stat_ok, a[:, 5], 0)
    upg_ok = masks[np.arange(N), ACTION_DIMS[5] + a[:, 6]]
    a[:, 6] = np.where(upg_ok, a[:, 6], 0)
    return a
