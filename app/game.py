"""Live game sessions for the viewer: one arena stepped tick by tick on the server
and streamed to the browser over a WebSocket.

Modes:
    bots     scripted bots only
    policy   agents driven by a checkpoint (or random actions when none is given)
    play     you control player 0; other agents use the checkpoint
    replay   re-run a recorded .rpl file (seed + config + actions)
"""
import asyncio
import ctypes
import json
import os
import struct
import time

import numpy as np

import diepsim as ds

TPS = 25
# entity columns sent to the browser, by name (see ds.ENT_COLS)
SEND_COLS = ["id", "kind", "shape", "sides", "player", "x", "y", "vx", "vy", "angle", "size", "health",
             "max_health", "opacity", "death_frame", "flashing", "shiny"]
_SEND_IDX = [ds.ENT_COLS.index(c) for c in SEND_COLS]
HEADER_F = 12

VIEW_PRESETS = {
    "small":  dict(arena_size=4000.0, n_shapes=70, n_agents=4, n_bots=4),
    "medium": dict(arena_size=8000.0, n_shapes=220, n_agents=8, n_bots=8),
    "duel":   dict(arena_size=2500.0, n_shapes=20, n_agents=2, n_bots=0),
    "full":   dict(arena_size=22300.0, n_shapes=1000, n_agents=24, n_bots=24),
}


def read_replay(path):
    """Returns (seed, DiepConfig, actions[steps, n_agents, N_HEADS])."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"DIEPRPL1":
        raise ValueError("not a diepsim replay")
    seed = struct.unpack_from("<Q", data, 8)[0]
    size = ctypes.sizeof(ds.DiepConfig)
    cfg = ds.DiepConfig.from_buffer_copy(data[16:16 + size])
    acts = np.frombuffer(data, dtype=np.int32, offset=16 + size)
    na = max(cfg.n_agents, 1)
    steps = acts.size // (na * ds.N_HEADS)
    return seed, cfg, acts[:steps * na * ds.N_HEADS].reshape(steps, na, ds.N_HEADS).copy()


class GameSession:
    def __init__(self, ws, store):
        self.ws, self.store = ws, store
        self.env = None
        self.policy = None
        self.task = None
        self.speed, self.paused, self.step_once = 1.0, False, False
        self.follow = 0
        self.view = None            # (cx, cy, half_w, half_h) or None for everything
        self.inputs = dict(mvx=0.0, mvy=0.0, mx=0.0, my=0.0, fire=0, repel=0)
        self.greedy = False
        self.insight_on = True

    # ---- setup ----
    async def start(self, msg):
        await self.stop()
        mode = msg.get("mode", "bots")
        self.mode = mode
        self.replay_actions, self.replay_i = None, 0
        seed = int(msg.get("seed") or (time.time_ns() % 2**31))
        cfg = dict(VIEW_PRESETS[msg.get("arena", "small")])
        for k in ("arena_size", "n_shapes", "n_agents", "n_bots", "spawn_level"):
            if msg.get(k) is not None:
                cfg[k] = type(ds.default_config().__getattribute__(k))(msg[k])
        cfg["bot_kind"] = msg.get("bot_kind", "mixed")
        if mode == "bots":
            cfg["n_agents"] = 0
            cfg["n_bots"] = max(cfg["n_bots"], 2)
        if mode == "play":
            cfg["n_agents"] = max(cfg["n_agents"], 1)
        policy_path = None
        if msg.get("run") and mode in ("policy", "play"):
            policy_path = self.store.path(msg["run"], *(msg.get("checkpoint") or "policy.pt").split("/"))
            if not os.path.isfile(policy_path):
                policy_path = None
        if mode == "play" and policy_path is None:
            cfg["n_agents"] = 1
        if mode == "replay":
            seed, rc, self.replay_actions = read_replay(self._replay_path(msg["file"]))
            cfg = {name: getattr(rc, name) for name, _ in ds.DiepConfig._fields_}
        else:
            cfg.update(max_ticks=0, frameskip=4)
            players = cfg["n_agents"] + cfg["n_bots"]
            cfg["max_entities"] = max(2048, cfg["n_shapes"] * 2 + players * 150)
        if cfg["n_agents"] + cfg["n_bots"] > ds.MAX_PLAYERS:
            raise ValueError(f"at most {ds.MAX_PLAYERS} players")
        self.policy = None
        if policy_path:
            from diepsim.policy import load_policy
            self.policy = load_policy(policy_path)
        self.policy_label = (f"{msg['run']} / {msg.get('checkpoint') or 'policy.pt'}" if policy_path else None)
        self.env = ds.VecEnv(n_envs=1, seed=seed, **cfg)
        self.env.reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.human = 0 if mode == "play" else -1
        if self.human >= 0:
            self.env.set_manual(self.human, True)
        self.follow = 0
        self.k = 0
        self.last_reward = np.zeros(max(self.env.n_agents, 1), dtype=np.float32)
        na, nb = self.env.n_agents, self.env.config.n_bots
        names, roles = [], []
        for i in range(na + nb):
            if i == self.human:
                names.append("you"); roles.append("human")
            elif i < na:
                names.append(f"agent {i + 1}"); roles.append("agent" if self.policy or mode == "replay" else "random")
            else:
                names.append(f"bot {i - na + 1}"); roles.append("bot")
        await self.ws.send_text(json.dumps(dict(
            type="start", mode=mode, seed=seed, names=names, roles=roles, n_agents=na, n_bots=nb,
            arena_size=float(self.env.config.arena_size), frameskip=int(self.env.config.frameskip),
            policy=self.policy_label, human=self.human, cols=SEND_COLS,
            replay_steps=(len(self.replay_actions) if self.replay_actions is not None else None))))
        self.task = asyncio.create_task(self._loop())

    def _replay_path(self, rel):
        root = os.path.dirname(self.store.dir)
        p = os.path.abspath(os.path.join(root, rel))
        if not p.startswith(root + os.sep) or not p.endswith(".rpl") or not os.path.isfile(p):
            raise ValueError("unknown replay")
        return p

    async def stop(self):
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
            self.task = None
        if self.env:
            self.env.close()
            self.env = None

    # ---- stepping ----
    def _decide(self):
        """Choose this decision's actions; returns the insight dict for the followed agent (or None)."""
        env = self.env
        na = env.n_agents
        if na == 0:
            return np.zeros((0, ds.N_HEADS), dtype=np.int32), None
        insight = None
        if self.replay_actions is not None:
            if self.replay_i >= len(self.replay_actions):
                return None, None
            a = self.replay_actions[self.replay_i]
            self.replay_i += 1
            return a, None
        if self.policy is None:
            return ds.random_actions(env.masks, self.rng), None
        import torch
        from diepsim.policy import masked_logits
        with torch.no_grad():
            obs = torch.from_numpy(env.observations.copy())
            masks = torch.from_numpy(env.masks.copy())
            logits, value = self.policy(obs)
            logits = masked_logits(logits, masks)
            probs = [torch.softmax(l, -1) for l in logits]
            if self.greedy:
                a = torch.stack([p.argmax(-1) for p in probs], 1)
            else:
                a = torch.stack([torch.multinomial(p, 1).squeeze(1) for p in probs], 1)
        a = a.numpy().astype(np.int32)
        f = self.follow
        if self.insight_on and 0 <= f < na and f != self.human:
            o = env.observations[f]
            seen = []
            off = ds.OBS_SELF
            for kind, k, nf in (("tank", ds.K_TANKS, ds.TANK_F), ("proj", ds.K_PROJ, ds.PROJ_F),
                                ("shape", ds.K_SHAPES, ds.SHAPE_F)):
                block = o[off:off + k * nf].reshape(k, nf)
                for row in block[block[:, -1] > 0]:
                    seen.append([kind, round(float(row[0]) * 1000, 1), round(float(row[1]) * 1000, 1)])
                off += k * nf
            insight = dict(type="insight", player=f, value=float(value[f]), reward=float(self.last_reward[f]),
                           action=a[f].tolist(), heads=ds.HEAD_NAMES,
                           probs=[[round(float(x), 4) for x in p[f]] for p in probs], seen=seen)
        return a, insight

    def _tick(self):
        """Advance one game tick. Returns (insight or None, finished)."""
        env = self.env
        fs = int(env.config.frameskip)
        insight = None
        if self.k == 0:
            a, insight = self._decide()
            if a is None:
                return None, True
            env.view_begin(a)
        if self.human >= 0:
            i = self.inputs
            env.set_input(self.human, i["mvx"], i["mvy"], i["mx"], i["my"], i["fire"], i["repel"])
        env.view_tick(self.k)
        self.k += 1
        if self.k >= fs:
            _, rew, *_ = env.view_end()
            if len(rew):
                self.last_reward = rew.copy()
            self.k = 0
        return insight, False

    def _frame(self):
        env = self.env
        ents, players = env.export_state()
        info = env.info()
        sel = ents
        if self.view is not None and len(ents):
            cx, cy, hw, hh = self.view
            x, y, s = ents[:, 7], ents[:, 8], ents[:, 12]
            sel = ents[(np.abs(x - cx) - s < hw) & (np.abs(y - cy) - s < hh)]
        body = sel[:, _SEND_IDX] if len(sel) else np.zeros((0, len(_SEND_IDX)), dtype=np.float32)
        header = np.array([info["tick"], len(body), len(players), info["half"], self.speed, float(self.paused),
                           self.follow, len(ents), self.replay_i, ds.PL_F, len(_SEND_IDX), 0], dtype=np.float32)
        return header.tobytes() + np.ascontiguousarray(body).tobytes() + np.ascontiguousarray(players).tobytes()

    async def _loop(self):
        next_t = time.perf_counter()
        try:
            await self.ws.send_bytes(self._frame())
            while True:
                if self.paused and not self.step_once:
                    await asyncio.sleep(0.05)
                    next_t = time.perf_counter()
                    continue
                per_frame = max(1, round(self.speed / 1.25)) if self.speed > 1.25 else 1
                finished = False
                for _ in range(per_frame):
                    insight, finished = self._tick()
                    if insight:
                        await self.ws.send_text(json.dumps(insight))
                    if finished:
                        break
                self.step_once = False
                await self.ws.send_bytes(self._frame())
                if finished:
                    await self.ws.send_text(json.dumps(dict(type="end")))
                    return
                next_t += per_frame / (TPS * self.speed)
                delay = next_t - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                else:
                    if delay < -0.5:
                        next_t = time.perf_counter()
                    await asyncio.sleep(0)
        except asyncio.CancelledError:
            raise
        except Exception as ex:  # connection closed or a stepping error
            try:
                await self.ws.send_text(json.dumps(dict(type="error", message=str(ex))))
            except Exception:
                pass

    # ---- messages from the browser ----
    async def handle(self, msg):
        t = msg.get("type")
        if t == "start":
            try:
                await self.start(msg)
            except Exception as ex:
                await self.ws.send_text(json.dumps(dict(type="error", message=str(ex))))
        elif t == "speed":
            self.speed = float(min(max(msg["value"], 0.1), 32))
        elif t == "pause":
            self.paused = bool(msg["value"])
        elif t == "step":
            self.step_once = True
        elif t == "follow":
            self.follow = int(msg["player"])
        elif t == "view":
            self.view = None if msg.get("all") else (float(msg["x"]), float(msg["y"]), float(msg["hw"]), float(msg["hh"]))
        elif t == "greedy":
            self.greedy = bool(msg["value"])
        elif t == "input" and self.env is not None:
            for k in ("mvx", "mvy", "mx", "my"):
                self.inputs[k] = float(msg.get(k, 0))
            self.inputs["fire"] = int(bool(msg.get("fire")))
            self.inputs["repel"] = int(bool(msg.get("repel")))
        elif t == "upgrade_stat" and self.env is not None and self.human >= 0:
            self.env.upgrade_stat(self.human, int(msg["stat"]))
        elif t == "upgrade_tank" and self.env is not None and self.human >= 0:
            self.env.upgrade_tank(self.human, int(msg["idx"]))
