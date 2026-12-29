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
        ("log_reward", ctypes.c_int),
        ("score_scale", ctypes.c_float),
        ("w_death_base", ctypes.c_float),
        ("scripted_builds", ctypes.c_int),
        ("build_target", ctypes.c_int),
        ("rand_level_frac", ctypes.c_float),
        ("rand_level_min", ctypes.c_int),
        ("rand_level_max", ctypes.c_int),
        ("rand_level_spread", ctypes.c_int),
        ("bot_aim_bins", ctypes.c_int),
        ("bot_every", ctypes.c_int),
        ("w_hold", ctypes.c_float),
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
    lib.vec_step_multi.argtypes = [ctypes.POINTER(P), ctypes.c_int, ctypes.c_int]
    lib.vec_get_log.argtypes = [P, P]
    lib.vec_record.argtypes = [P, ctypes.c_char_p, ctypes.c_uint64]
    lib.vec_record.restype = ctypes.c_int
    lib.vec_stop_record.argtypes = [P]
    lib.vec_hash.argtypes = [P, ctypes.c_int]
    lib.vec_hash.restype = ctypes.c_uint64
    lib.vec_free.argtypes = [P]
    I, Fl = ctypes.c_int, ctypes.c_float
    lib.vec_view_begin.argtypes = [P, I]
    lib.vec_view_tick.argtypes = [P, I, I]
    lib.vec_view_end.argtypes = [P, I]
    lib.vec_env_info.argtypes = [P, I, P]
    lib.vec_export_state.argtypes = [P, I, P, I, P]
    lib.vec_export_state.restype = I
    lib.vec_kill_matrix.argtypes = [P, I, P]
    lib.vec_player_last_dmg_tick.argtypes = [P, I, I]
    lib.vec_set_manual.argtypes = [P, I, I, I]
    lib.vec_set_input.argtypes = [P, I, I, Fl, Fl, Fl, Fl, I, I]
    lib.vec_player_upgrade_stat.argtypes = [P, I, I, I]
    lib.vec_player_upgrade_tank.argtypes = [P, I, I, I]
    lib.diep_tank_info.argtypes = [I, P]
    lib.diep_barrel_info.argtypes = [I, I, P]
    lib.diep_turret_info.argtypes = [I, P]
    lib.diep_projectile_barrel_info.argtypes = [I, P]
    lib.vec_get_behaviour.argtypes = [P, P]
    lib.vec_set_groups.argtypes = [P, P]
    lib.vec_set_opponent_level.argtypes = [P, I]
    lib.vec_set_kill_agents_only.argtypes = [P, I]
    lib.diep_level_score.argtypes = [I]
    lib.diep_level_score.restype = Fl
    lib.diep_view_half_w.restype = Fl
    lib.diep_view_half_h.restype = Fl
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
N_AIM_DIRS = _lib.diep_n_aim_dirs()        # aim actions 0..N_AIM_DIRS-1 are fixed directions; then 4 nearest tanks, 4 nearest shapes
HEAD_NAMES = ["move", "aim", "aim_dist", "fire", "repel", "stat", "upgrade"]
TANK_NAMES = [_lib.diep_tank_name(i).decode() for i in range(_lib.diep_n_tank_ids())]
LOG_FIELDS = ["lives", "return", "life_ticks", "peak_score", "kills", "level", "score_per_min"]
_layout = (ctypes.c_int * 8)()
_lib.diep_obs_layout(_layout)
# OBS_BUILD: where the scripted build starts inside the self block (on flag, 8 target stats, target tank one-hot)
OBS_SELF, K_TANKS, TANK_F, K_PROJ, PROJ_F, K_SHAPES, SHAPE_F, OBS_BUILD = list(_layout)


# half-size of what a player sees, in world units, is VIEW_HALF_W / fov by VIEW_HALF_H / fov
VIEW_HALF_W, VIEW_HALF_H = _lib.diep_view_half_w(), _lib.diep_view_half_h()
ENT_F = _lib.diep_export_ent_f()
PL_F = _lib.diep_export_pl_f()
MAX_PLAYERS = _lib.diep_max_players()
# column names of the exported state tables (see vec_export_state in src/vecenv.c)
ENT_COLS = ["id", "gen", "kind", "shape", "sides", "player", "team", "x", "y", "vx", "vy", "angle", "size",
            "health", "max_health", "dmg", "opacity", "death_frame", "flashing", "shiny", "last_dmg_tick"]
PL_COLS = (["active", "is_agent", "bot_kind", "ent", "tank", "level", "score", "stats_avail"]
           + [f"stat{i}" for i in range(8)] + [f"lim{i}" for i in range(8)]
           + ["move_speed", "reload_time", "fov", "scale", "mx", "my", "fire", "repel", "cam_x", "cam_y", "zoomed",
              "kills", "life_ticks", "shoot_pos0", "shoot_reload0", "drones", "max_drones", "spawn_tick",
              "mvx", "mvy", "ep_return", "peak_score", "dmg_dealt", "dmg_taken", "total_gain", "kills_total",
               "deaths_total", "near_ticks", "fire_ticks", "move_ticks", "gain_kills", "death_cause",
               # auto turrets (see tank_table()[id]["turrets"]): how many, the angle of the ring the
               # Auto 3/5 turrets sit on, and the world angle each turret barrel points at
               "n_turrets", "turret_rot"] + [f"turret_angle{i}" for i in range(5)]
           # scripted build of this life: on flag, target tank id (-1 none), target points per stat
           + ["build_on", "build_tank"] + [f"build_stat{i}" for i in range(8)])
MAX_TURRETS = 5
BEH_SCALARS = ["lives", "dmg_dealt", "dmg_taken", "near_ticks", "fire_ticks", "move_ticks", "life_ticks",
               "gain_shapes", "gain_kills", "peace_ticks"]
DEATH_CAUSES = ["survived", "rammed by a tank", "shot by a tank", "killed by a shape"]
# entity kinds; swarm drones, claimed (Necromancer) squares and minions behave like drones,
# rockets and skimmers like bullets that carry barrels of their own (see projectile_barrels())
KINDS = ["none", "tank", "bullet", "trap", "drone", "shape", "swarm", "necro_square", "minion", "rocket", "skimmer"]
assert len(KINDS) == _lib.diep_n_kinds()
DRONE_KINDS = (4, 6, 7, 8)
BULLET_KINDS = (2, 9, 10)
# barrel types in tank_table(): what a barrel fires
BARREL_TYPES = ["bullet", "trap", "drone", "swarm", "necro_square", "minion", "rocket", "skimmer"]
SHAPES = ["square", "triangle", "pentagon", "alpha_pentagon", "crasher_small", "crasher_large"]
STAT_NAMES = ["Movement Speed", "Reload", "Bullet Damage", "Bullet Penetration", "Bullet Speed", "Body Damage",
              "Max Health", "Health Regen"]


def tank_table():
    """Tank and barrel geometry for drawing: a list indexed by tank id.

    A tank with auto turrets has "turrets": count, ring (True for Auto 3/5), offset, base_size,
    barrel_size, barrel_width. Turret i is centred on the body, or for ring turrets at
    offset * body radius from it in direction 2*pi*i/count + turret_rot. Its base is a circle of
    radius base_size * scale and its barrel (barrel_size by barrel_width, times scale) points
    along turret_angle<i>; turret_rot, turret_angle<i> and scale are player columns (PL_COLS).
    """
    out = []
    buf = (ctypes.c_float * 16)()
    bb = (ctypes.c_float * 9)()
    tb = (ctypes.c_float * 6)()
    for i in range(_lib.diep_n_tank_ids()):
        _lib.diep_tank_info(i, buf)
        v = list(buf)
        if not v[0]:
            out.append(None)
            continue
        barrels = []
        for b in range(int(v[14])):
            _lib.diep_barrel_info(i, b, bb)
            barrels.append(dict(angle=bb[0], offset=bb[1], distance=bb[2], size=bb[3], width=bb[4], type=int(bb[5]), bullet_speed=bb[8]))
        _lib.diep_turret_info(i, tb)
        turrets = dict(count=int(tb[0]), ring=bool(tb[1]), offset=tb[2], base_size=tb[3], barrel_size=tb[4],
                       barrel_width=tb[5]) if tb[0] else None
        out.append(dict(id=i, name=TANK_NAMES[i], supported=bool(v[1]), level_req=int(v[2]),
                        upgrades=[int(u) for u in v[4:4 + int(v[3])]], field_factor=v[12], sides=int(v[13]),
                        base_size=v[15], barrels=barrels, turrets=turrets))
    return out


def projectile_barrels():
    """Barrels drawn on minions, rockets and skimmers, keyed by kind name.

    Each barrel starts at the projectile's centre and points along the entity's angle + "angle".
    Its length is size * r / 50 for a projectile of radius r; its width is width * r / 50 when
    width_scales is set and width otherwise.
    """
    out = {}
    buf = (ctypes.c_float * 6)()
    for kind, name in enumerate(KINDS):
        n = _lib.diep_projectile_barrel_info(kind, buf)
        if n:
            out[name] = [dict(angle=buf[4 + k], size=buf[1], width=buf[2], width_scales=bool(buf[3])) for k in range(n)]
    return out


def level_scores():
    return [_lib.diep_level_score(l) for l in range(46)]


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
        """Per-life stats since the last call: {'agents': {...}, 'bots': {...}, 'opponents': {...}}.

        'opponents' are the agent slots marked with set_groups (empty unless that was called)."""
        out = np.zeros(21, dtype=np.float32)
        _lib.vec_get_log(self._ptr, out.ctypes.data)
        return {"agents": dict(zip(LOG_FIELDS, out[:7].tolist())),
                "bots": dict(zip(LOG_FIELDS, out[7:14].tolist())),
                "opponents": dict(zip(LOG_FIELDS, out[14:].tolist()))}

    def set_groups(self, pattern):
        """Log some agent slots separately: pattern[a] = 1 puts agent slot a of every arena in the
        'opponents' group of log() and behaviour() (used for frozen past versions of the policy)."""
        pat = np.zeros(self.n_agents, dtype=np.uint8)
        pat[:len(pattern)] = pattern
        _lib.vec_set_groups(self._ptr, pat.ctypes.data)

    def set_opponent_level(self, min_level):
        """Agents of group 1 (see set_groups) start every life at a random level from min_level to 45."""
        _lib.vec_set_opponent_level(self._ptr, int(min_level))

    def set_kill_agents_only(self, on=True):
        """Pay w_kill for killing agents (learners or frozen opponents) but not scripted bots; 2: only for
        killing group-1 agents (see set_groups)."""
        _lib.vec_set_kill_agents_only(self._ptr, int(on))

    def behaviour(self):
        """What agents and scripted bots did over the lives finished since the last call.

        Returns {'agents': {...}, 'bots': {...}, 'opponents': {...}} with raw totals: lives, damage, ticks with another
        tank on screen / firing / moving, score from shapes and from kills, deaths by cause,
        stat points by stat, and a tank-class histogram at the end of each life."""
        n = _lib.diep_beh_size()
        out = np.zeros(3 * n, dtype=np.float32)
        _lib.vec_get_behaviour(self._ptr, out.ctypes.data)

        def unpack(a):
            k = len(BEH_SCALARS)
            d = dict(zip(BEH_SCALARS, a[:k].tolist()))
            d["cause"] = dict(zip(DEATH_CAUSES, a[k:k + 4].tolist()))
            d["stats"] = a[k + 4:k + 12].tolist()
            d["unspent"] = float(a[k + 12])
            d["tanks"] = a[k + 13:].tolist()
            return d
        return {"agents": unpack(out[:n]), "bots": unpack(out[n:2 * n]), "opponents": unpack(out[2 * n:])}

    def record(self, path, seed):
        """Record env 0 from the next reset(seed) on; open the file with `viewer replay`."""
        return _lib.vec_record(self._ptr, path.encode(), seed)

    def stop_record(self):
        _lib.vec_stop_record(self._ptr)

    # ---- viewer / bridge API (one arena at a time) ----
    def view_begin(self, actions, i=0):
        """Apply this decision's actions to arena i; follow with frameskip view_tick calls and view_end."""
        np.copyto(self.actions, np.asarray(actions, dtype=np.int32).reshape(self.actions.shape))
        _lib.vec_view_begin(self._ptr, i)

    def view_tick(self, k, i=0):
        _lib.vec_view_tick(self._ptr, i, k)

    def view_end(self, i=0):
        _lib.vec_view_end(self._ptr, i)
        return self.observations, self.rewards, self.terminals, self.truncations, self.masks

    def info(self, i=0):
        out = np.zeros(6, dtype=np.float32)
        _lib.vec_env_info(self._ptr, i, out.ctypes.data)
        return dict(tick=int(out[0]), n_players=int(out[1]), half=float(out[2]), max_ticks=int(out[3]),
                    frameskip=int(out[4]), n_entities=int(out[5]))

    def export_state(self, i=0):
        """(entities [n, ENT_F], players [n_players, PL_F]) float32 tables; see ENT_COLS / PL_COLS."""
        cap = self.config.max_entities
        if not hasattr(self, "_ent_buf"):
            self._ent_buf = np.zeros((cap, ENT_F), dtype=np.float32)
            self._pl_buf = np.zeros((MAX_PLAYERS, PL_F), dtype=np.float32)
        n = _lib.vec_export_state(self._ptr, i, self._ent_buf.ctypes.data, cap, self._pl_buf.ctypes.data)
        npl = self.config.n_agents + self.config.n_bots
        return self._ent_buf[:n], self._pl_buf[:npl]

    def kill_matrix(self, i=0):
        """[killer, victim] kill counts between the players of arena i since it was reset."""
        npl = self.config.n_agents + self.config.n_bots
        out = np.zeros((npl, npl), dtype=np.int32)
        _lib.vec_kill_matrix(self._ptr, i, out.ctypes.data)
        return out

    def last_dmg_tick(self, pi, i=0):
        return _lib.vec_player_last_dmg_tick(self._ptr, i, pi)

    def set_manual(self, pi, on=True, i=0):
        _lib.vec_set_manual(self._ptr, i, pi, int(on))

    def set_input(self, pi, mvx, mvy, mx, my, fire, repel, i=0):
        _lib.vec_set_input(self._ptr, i, pi, mvx, mvy, mx, my, int(fire), int(repel))

    def upgrade_stat(self, pi, stat, i=0):
        return _lib.vec_player_upgrade_stat(self._ptr, i, pi, stat)

    def upgrade_tank(self, pi, idx, i=0):
        return _lib.vec_player_upgrade_tank(self._ptr, i, pi, idx)

    def state_hash(self, i=0):
        return _lib.vec_hash(self._ptr, i)

    def close(self):
        if self._ptr:
            _lib.vec_free(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


def step_many(envs, threads):
    """Step several VecEnvs together on one set of threads (their action buffers must already be
    filled). Results are in each env's own buffers."""
    arr = (ctypes.c_void_p * len(envs))(*[e._ptr for e in envs])
    _lib.vec_step_multi(arr, len(envs), threads)


def random_actions(masks, rng):
    """Uniform random actions that respect the stat and upgrade masks."""
    N = masks.shape[0]
    a = np.stack([rng.integers(0, d, N) for d in ACTION_DIMS], axis=1).astype(np.int32)
    stat_ok = masks[np.arange(N), a[:, 5]]
    a[:, 5] = np.where(stat_ok, a[:, 5], 0)
    upg_ok = masks[np.arange(N), ACTION_DIMS[5] + a[:, 6]]
    a[:, 6] = np.where(upg_ok, a[:, 6], 0)
    return a
