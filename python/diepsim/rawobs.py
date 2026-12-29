"""Build agent observations and action masks from raw game state.

The C simulator writes observations itself (write_obs in src/diep.h). This
module computes the same vector from the exported state tables instead, so a
policy can be driven by any source that can produce those tables, such as a
diepcustom server (see bridge/). tests/test_app.py checks it against the C
observations.

    ents     float array [n, len(ENT_COLS)]
    players  float array [n_players, len(PL_COLS)]
"""
import math

import numpy as np

from . import (ACTION_DIMS, BULLET_KINDS, DRONE_KINDS, VIEW_HALF_H, VIEW_HALF_W, ENT_COLS, K_PROJ, K_SHAPES, K_TANKS, MASK_SIZE, OBS_BUILD, OBS_SELF, OBS_SIZE, PL_COLS, PROJ_F,
               SHAPE_F, TANK_F, N_AIM_DIRS, tank_table)

E = {c: i for i, c in enumerate(ENT_COLS)}
P = {c: i for i, c in enumerate(PL_COLS)}
_TANKS = tank_table()
REGEN_BOOST_TICKS = 750
K_TANK, K_BULLET, K_TRAP, K_DRONE, K_SHAPE = 1, 2, 3, 4, 5
N_AIM_TANKS = 4       # aim-at-target actions: first the 4 nearest tanks, then the 4 nearest shapes
ST_BULLET_SPEED = 4
DRONE_BARRELS = (2, 3, 4, 5)  # barrel types that make drones, swarms, claimed squares, minions


def _tank(tid):
    t = _TANKS[int(tid)] if 0 <= int(tid) < len(_TANKS) else None
    return t or _TANKS[0]


def _visible(ents, p, t):
    """Which entities player row p, whose tank is entity row t, sees on its screen."""
    hw, hh = VIEW_HALF_W / p[P["fov"]], VIEW_HALF_H / p[P["fov"]]
    ex, ey, es = ents[:, E["x"]], ents[:, E["y"]], ents[:, E["size"]]
    vis = (np.abs(ex - p[P["cam_x"]]) - es <= hw) & (np.abs(ey - p[P["cam_y"]]) - es <= hh)
    vis &= ents[:, E["id"]] != t[E["id"]]
    return vis & ~((ents[:, E["opacity"]] <= 0) & (ents[:, E["death_frame"]] < 0))


def _nearest(ents, t, mask, k):
    """Indices of the k entities in mask closest to entity row t, and all squared distances."""
    d2 = (ents[:, E["x"]] - t[E["x"]]) ** 2 + (ents[:, E["y"]] - t[E["y"]]) ** 2
    idx = np.nonzero(mask)[0]
    return idx[np.argsort(d2[idx], kind="stable")[:k]], d2


def aim_target(ents, players, pi, aim):
    """What an aim-at-target action follows: (entity id or -1, bullet speed to lead it by or 0 for no lead).

    Aim actions from N_AIM_DIRS on point at the k-th nearest tank or shape on screen, in the order of the
    observation. The caller keeps the mouse on that entity until the next decision, as aim_follow in
    src/diep.h does: where a bullet fired now would meet it, or on the entity itself without lead.
    """
    p = players[pi]
    k = int(aim) - N_AIM_DIRS
    rows = ents[ents[:, E["id"]] == p[P["ent"]]]
    if k < 0 or p[P["ent"]] < 0 or len(rows) == 0:
        return -1, 0.0
    t = rows[0]
    kind = K_TANK
    if k >= N_AIM_TANKS:
        k, kind = k - N_AIM_TANKS, K_SHAPE
    idx, _ = _nearest(ents, t, _visible(ents, p, t) & (ents[:, E["kind"]] == kind), k + 1)
    if k >= len(idx):
        return -1, 0.0
    barrels = _tank(p[P["tank"]])["barrels"]
    lead = 0.0
    if barrels and barrels[0]["type"] not in DRONE_BARRELS:      # drones chase the mouse: no lead
        lead = (20 + 3 * p[P[f"stat{ST_BULLET_SPEED}"]]) * barrels[0]["bullet_speed"] + 15
    return int(ents[idx[k], E["id"]]), float(lead)


def build_obs(ents, players, pi, tick, half, max_ticks=0):
    """Observation for player index pi (float32 [OBS_SIZE]); zeros when that player is dead."""
    o = np.zeros(OBS_SIZE, dtype=np.float32)
    p = players[pi]
    ent_id = int(p[P["ent"]])
    if ent_id < 0 or len(ents) == 0:
        return o
    rows = ents[ents[:, E["id"]] == ent_id]
    if len(rows) == 0:
        return o
    t = rows[0]
    td = _tank(p[P["tank"]])
    alive = players[:, P["ent"]] >= 0
    scores = players[:, P["score"]]
    top = float(scores[alive].max()) if alive.any() else 0.0
    others = alive.copy()
    others[pi] = False
    rank = int((scores[others] > p[P["score"]]).sum())
    n_alive = int(alive.sum())
    x, y, vx, vy = t[E["x"]], t[E["y"]], t[E["vx"]], t[E["vy"]]
    s = o
    s[0] = 1.0
    s[1] = t[E["health"]] / t[E["max_health"]]
    s[2] = t[E["max_health"]] / 500.0
    s[3] = p[P["level"]] / 45.0
    s[4] = math.log1p(p[P["score"]]) / 10.0
    s[5] = x / half
    s[6] = y / half
    s[7] = vx / 20.0
    s[8] = vy / 20.0
    s[9] = t[E["size"]] / 100.0
    s[10] = p[P["fov"]]
    s[11] = p[P["stats_avail"]] / 33.0
    for k in range(8):
        lim = p[P[f"lim{k}"]]
        s[12 + k] = p[P[f"stat{k}"]] / lim if lim else 0
        s[20 + k] = lim / 10.0
    s[28] = min(p[P["shoot_pos0"]] / max(p[P["shoot_reload0"]], 1e-3), 2.0) if td["barrels"] else 0
    s[29] = t[E["opacity"]]
    s[30] = t[E["flashing"]]
    s[31] = rank / (n_alive - 1) if n_alive > 1 else 0
    s[32] = math.log1p(top) / 10.0
    s[33] = p[P["move_speed"]] / 5.0
    s[34] = p[P["reload_time"]] / 15.0
    s[35] = 1.0 if (tick - t[E["last_dmg_tick"]]) >= REGEN_BOOST_TICKS else 0.0
    s[36] = p[P["drones"]] / 8.0
    s[37] = p[P["max_drones"]] / 8.0
    s[38] = p[P["kills"]] / 10.0
    s[39] = tick / max_ticks if max_ticks else 0
    s[40 + int(p[P["tank"]])] = 1.0
    if p[P["build_on"]]:
        s[OBS_BUILD] = 1.0
        for k in range(8):
            s[OBS_BUILD + 1 + k] = p[P[f"build_stat{k}"]] / 10.0
        s[OBS_BUILD + 9 + int(p[P["build_tank"]])] = 1.0

    vis = _visible(ents, p, t)
    kind = ents[:, E["kind"]]
    off = OBS_SELF
    idx, d2 = _nearest(ents, t, vis & (kind == K_TANK), K_TANKS)
    for i, j in enumerate(idx):
        c = ents[j]
        q = o[off + i * TANK_F: off + (i + 1) * TANK_F]
        cp = players[int(c[E["player"]])] if 0 <= int(c[E["player"]]) < len(players) else None
        cd = _tank(cp[P["tank"]]) if cp is not None else _TANKS[0]
        q[0] = (c[E["x"]] - x) / 1000.0; q[1] = (c[E["y"]] - y) / 1000.0; q[2] = math.sqrt(d2[j]) / 2000.0
        q[3] = (c[E["vx"]] - vx) / 20.0; q[4] = (c[E["vy"]] - vy) / 20.0
        q[5] = c[E["size"]] / 100.0; q[6] = c[E["health"]] / c[E["max_health"]]; q[7] = c[E["max_health"]] / 500.0
        q[8] = (cp[P["level"]] if cp is not None else 1) / 45.0
        q[9] = math.cos(c[E["angle"]]); q[10] = math.sin(c[E["angle"]])
        q[11] = c[E["opacity"]]; q[12] = c[E["dmg"]] / 20.0
        q[13] = (len(cd["barrels"]) + (cd["turrets"]["count"] if cd["turrets"] else 0)) / 8.0
        q[14] = float(any(b["type"] in DRONE_BARRELS for b in cd["barrels"])); q[15] = 1.0
    off += K_TANKS * TANK_F
    proj = vis & (kind != K_TANK) & (kind != K_SHAPE) & (ents[:, E["team"]] != t[E["team"]])
    idx, d2 = _nearest(ents, t, proj, K_PROJ)
    for i, j in enumerate(idx):
        c = ents[j]
        q = o[off + i * PROJ_F: off + (i + 1) * PROJ_F]
        q[0] = (c[E["x"]] - x) / 1000.0; q[1] = (c[E["y"]] - y) / 1000.0; q[2] = math.sqrt(d2[j]) / 2000.0
        q[3] = (c[E["vx"]] - vx) / 20.0; q[4] = (c[E["vy"]] - vy) / 20.0
        q[5] = c[E["size"]] / 50.0; q[6] = c[E["dmg"]] / 50.0; q[7] = c[E["health"]] / 50.0
        q[8] = c[E["kind"]] in BULLET_KINDS; q[9] = c[E["kind"]] == K_TRAP; q[10] = c[E["kind"]] in DRONE_KINDS
        q[11] = 1.0
    off += K_PROJ * PROJ_F
    idx, d2 = _nearest(ents, t, vis & (kind == K_SHAPE), K_SHAPES)
    for i, j in enumerate(idx):
        c = ents[j]
        q = o[off + i * SHAPE_F: off + (i + 1) * SHAPE_F]
        sh = int(c[E["shape"]])
        q[0] = (c[E["x"]] - x) / 1000.0; q[1] = (c[E["y"]] - y) / 1000.0; q[2] = math.sqrt(d2[j]) / 2000.0
        q[3] = (c[E["vx"]] - vx) / 20.0; q[4] = (c[E["vy"]] - vy) / 20.0
        q[5] = c[E["size"]] / 100.0; q[6] = c[E["health"]] / c[E["max_health"]]
        q[7] = math.log1p(c[E["max_health"]]) / 8.0
        q[8] = sh == 0; q[9] = sh == 1; q[10] = sh in (2, 3); q[11] = sh in (4, 5); q[12] = 1.0
    return o


def build_mask(players, pi):
    """Stat and tank-upgrade masks for player index pi (uint8 [MASK_SIZE])."""
    m = np.zeros(MASK_SIZE, dtype=np.uint8)
    ns = ACTION_DIMS[5]
    m[0] = 1
    m[ns] = 1
    p = players[pi]
    if p[P["ent"]] < 0 or p[P["build_on"]]:
        return m
    for k in range(8):
        m[1 + k] = p[P["stats_avail"]] > 0 and p[P[f"stat{k}"]] < p[P[f"lim{k}"]]
    for u, to in enumerate(supported_upgrades(p[P["tank"]])[:ACTION_DIMS[6] - 1]):
        m[ns + 1 + u] = _TANKS[to]["level_req"] <= p[P["level"]]
    return m


def supported_upgrades(tank_id):
    """Tank ids a tank can upgrade to, in the order the upgrade action head indexes them."""
    return list(_tank(tank_id)["upgrades"])
