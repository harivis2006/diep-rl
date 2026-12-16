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
    "duel_bot": dict(arena_size=2500.0, n_shapes=20, n_agents=1, n_bots=1),
    "full":   dict(arena_size=22300.0, n_shapes=1000, n_agents=24, n_bots=24),
}


def read_replay(path):
    """Returns (seed, DiepConfig, actions[steps, n_agents, N_HEADS])."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] not in (b"DIEPRPL2", b"DIEPRPL3"):
        raise ValueError("not a diepsim replay")
    seed = struct.unpack_from("<Q", data, 8)[0]
    size = ctypes.sizeof(ds.DiepConfig)
    if data[:8] == b"DIEPRPL2":     # before w_hold, the last config field
        size -= ctypes.sizeof(ctypes.c_float)
    cfg = ds.DiepConfig.from_buffer_copy(data[16:16 + size] + bytes(ctypes.sizeof(ds.DiepConfig) - size))
    acts = np.frombuffer(data, dtype=np.int32, offset=16 + size)
    na = max(cfg.n_agents, 1)
    steps = acts.size // (na * ds.N_HEADS)
    return seed, cfg, acts[:steps * na * ds.N_HEADS].reshape(steps, na, ds.N_HEADS).copy()


def write_replay(path, seed, cfg, actions):
    """Write a recording in the same format the simulator's own recorder uses."""
    with open(path, "wb") as f:
        f.write(b"DIEPRPL3")
        f.write(struct.pack("<Q", int(seed)))
        f.write(bytes(cfg))
        for a in actions:
            f.write(np.ascontiguousarray(a, dtype=np.int32).tobytes())


class GameSession:
    def __init__(self, ws, store):
        self.ws, self.store = ws, store
        self.env = None
        self.policies = []
        self.task = None
        self.speed, self.paused, self.step_once = 1.0, False, False
        self.follow = 0
        self.view = None            # (cx, cy, half_w, half_h) or None for everything
        self.inputs = dict(mvx=0.0, mvy=0.0, mx=0.0, my=0.0, fire=0, repel=0)
        self.greedy = False
        self.insight_on = True
        self.seek_to = None

    # ---- setup ----
    def _load(self, run, ckpt):
        if not run:
            return None, None
        path = self.store.path(run, *(ckpt or "policy.pt").split("/"))
        if not os.path.isfile(path):
            return None, None
        from diepsim.policy import load_policy
        return load_policy(path), f"{run} / {ckpt or 'policy.pt'}"

    async def start(self, msg):
        await self.stop()
        mode = msg.get("mode", "bots")
        self.mode = mode
        self.fixed = False               # True when the action log is a finished recording
        self.log, self.pos = [], 0       # one action array per decision; pos = decisions applied so far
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
        pol_a, label_a = (None, None)
        pol_b, label_b = (None, None)
        if mode in ("policy", "play"):
            pol_a, label_a = self._load(msg.get("run"), msg.get("checkpoint"))
            if pol_a is not None:
                pol_b, label_b = self._load(msg.get("rival_run"), msg.get("rival_checkpoint"))
        if mode == "play" and pol_a is None:
            cfg["n_agents"] = 1
        if pol_a is not None:      # the settings this policy was trained with (e.g. scripted builds)
            cfg.update(self.store.env_flags(msg.get("run")))
        names = roles = None
        if mode == "replay":
            path = self._replay_path(msg["file"])
            seed, rc, acts = read_replay(path)
            self.log, self.fixed = list(acts), True
            cfg = {name: getattr(rc, name) for name, _ in ds.DiepConfig._fields_}
            try:
                with open(path + ".json") as f:
                    side = json.load(f)
                names, roles = side.get("names"), side.get("roles")
            except (OSError, ValueError):
                pass
        else:
            cfg.update(max_ticks=0, frameskip=4)
            players = cfg["n_agents"] + cfg["n_bots"]
            cfg["max_entities"] = max(2048, cfg["n_shapes"] * 2 + players * 150)
        if cfg["n_agents"] + cfg["n_bots"] > ds.MAX_PLAYERS:
            raise ValueError(f"at most {ds.MAX_PLAYERS} players")
        self.policies = [pol_a, pol_b]
        self.policy_label = label_a if not label_b else f"{label_a}  vs  {label_b}"
        self.env = ds.VecEnv(n_envs=1, seed=seed, **cfg)
        self.env.reset(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.human = 0 if mode == "play" else -1
        if self.human >= 0:
            self.env.set_manual(self.human, True)
        self.follow = 0
        self.k = 0
        na, nb = self.env.n_agents, self.env.config.n_bots
        self.last_reward = np.zeros(max(na, 1), dtype=np.float32)
        # which policy drives each agent slot: 0 = main, 1 = rival (alternating when a rival is set)
        self.assign = np.array([(i % 2 if pol_b is not None else 0) for i in range(na)], dtype=np.int64)
        if self.human >= 0 and na:
            self.assign[0] = -1
        if names is None:
            names, roles = [], []
            for i in range(na + nb):
                if i == self.human:
                    names.append("you"); roles.append("human")
                elif i < na:
                    if pol_a is None:
                        names.append(f"agent {i + 1}"); roles.append("random")
                    elif pol_b is not None:
                        side = self.assign[i]
                        names.append(f"{'B' if side else 'A'} {i // 2 + 1}"); roles.append("rival" if side else "agent")
                    else:
                        names.append(f"agent {i + 1}"); roles.append("agent")
                else:
                    names.append(f"bot {i - na + 1}"); roles.append("bot")
        self.names, self.roles = names, roles
        await self.ws.send_text(json.dumps(dict(
            type="start", mode=mode, seed=seed, names=names, roles=roles, n_agents=na, n_bots=nb,
            arena_size=float(self.env.config.arena_size), frameskip=int(self.env.config.frameskip),
            policy=self.policy_label, human=self.human, cols=SEND_COLS, versus=pol_b is not None,
            can_seek=self.human < 0, fixed=self.fixed, replay_steps=(len(self.log) if self.fixed else None))))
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
    def _forward(self):
        """Run the policies on the current observations: (sampled actions, probabilities, values) or None."""
        env = self.env
        if env.n_agents == 0 or all(p is None for p in self.policies):
            return None
        import torch
        from diepsim.policy import masked_logits
        na = env.n_agents
        acts = ds.random_actions(env.masks, self.rng)
        probs_out, values = [None] * na, np.zeros(na, dtype=np.float32)
        obs, masks = env.observations.copy(), env.masks.copy()
        for k, pol in enumerate(self.policies):
            rows = np.nonzero(self.assign == k)[0]
            if pol is None or len(rows) == 0:
                continue
            with torch.no_grad():
                logits, value = pol(torch.from_numpy(obs[rows]))
                probs = [torch.softmax(l, -1) for l in masked_logits(logits, torch.from_numpy(masks[rows]))]
                if self.greedy:
                    a = torch.stack([p.argmax(-1) for p in probs], 1)
                else:
                    a = torch.stack([torch.multinomial(p, 1).squeeze(1) for p in probs], 1)
            acts[rows] = a.numpy()
            for j, r in enumerate(rows):
                probs_out[r] = [p[j] for p in probs]
                values[r] = float(value[j])
        return acts, probs_out, values

    def _decide(self):
        """This decision's actions (from the log when replaying or rewound) and the insight for the followed tank."""
        env = self.env
        na = env.n_agents
        fwd = None
        if self.pos < len(self.log):
            a = self.log[self.pos]
            if self.insight_on and not self.fixed:
                fwd = self._forward()
        elif self.fixed:
            return None, None
        else:
            fwd = self._forward()
            a = fwd[0] if fwd else (ds.random_actions(env.masks, self.rng) if na else np.zeros((0, ds.N_HEADS), dtype=np.int32))
            self.log.append(np.array(a, dtype=np.int32))
        self.pos += 1
        insight = None
        f = self.follow
        if fwd and self.insight_on and 0 <= f < na and fwd[1][f] is not None:
            o = env.observations[f]
            seen = []
            off = ds.OBS_SELF
            for kind, k, nf in (("tank", ds.K_TANKS, ds.TANK_F), ("proj", ds.K_PROJ, ds.PROJ_F),
                                ("shape", ds.K_SHAPES, ds.SHAPE_F)):
                block = o[off:off + k * nf].reshape(k, nf)
                for row in block[block[:, -1] > 0]:
                    seen.append([kind, round(float(row[0]) * 1000, 1), round(float(row[1]) * 1000, 1)])
                off += k * nf
            insight = dict(type="insight", player=f, value=float(fwd[2][f]), reward=float(self.last_reward[f]),
                           action=[int(x) for x in a[f]], heads=ds.HEAD_NAMES,
                           probs=[[round(float(x), 4) for x in p] for p in fwd[1][f]], seen=seen)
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

    def _seek(self, pos):
        """Jump to decision `pos` by replaying the logged actions from the start (the simulator is deterministic)."""
        pos = int(max(0, min(pos, len(self.log))))
        env = self.env
        env.reset(seed=self.seed)
        for i in range(pos):
            env.step(self.log[i])
        self.pos, self.k = pos, 0

    def _save(self, name):
        root = os.path.dirname(self.store.dir)
        d = os.path.join(root, "replays")
        os.makedirs(d, exist_ok=True)
        safe = "".join(c for c in (name or "game") if c.isalnum() or c in "-_ ").strip().replace(" ", "-") or "game"
        path = os.path.join(d, f"{safe}-{time.strftime('%m%d-%H%M%S')}.rpl")
        write_replay(path, self.seed, self.env.config, self.log)
        with open(path + ".json", "w") as f:
            json.dump(dict(names=self.names, roles=self.roles, policy=self.policy_label), f)
        return os.path.relpath(path, root)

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
                           self.follow, len(ents), self.pos, ds.PL_F, len(_SEND_IDX), len(self.log)], dtype=np.float32)
        return header.tobytes() + np.ascontiguousarray(body).tobytes() + np.ascontiguousarray(players).tobytes()

    async def _loop(self):
        next_t = time.perf_counter()
        ended = False
        try:
            await self.ws.send_bytes(self._frame())
            while True:
                if self.seek_to is not None:
                    target, self.seek_to = self.seek_to, None
                    await asyncio.to_thread(self._seek, target)
                    ended = False
                    await self.ws.send_text(json.dumps(dict(type="seeked", pos=self.pos)))
                    await self.ws.send_bytes(self._frame())
                    next_t = time.perf_counter()
                    continue
                if ended or (self.paused and not self.step_once):
                    await asyncio.sleep(0.05)
                    next_t = time.perf_counter()
                    continue
                per_frame = max(1, round(self.speed / 1.25)) if self.speed > 1.25 else 1
                for _ in range(per_frame):
                    insight, ended = self._tick()
                    if insight:
                        await self.ws.send_text(json.dumps(insight))
                    if ended:
                        break
                self.step_once = False
                await self.ws.send_bytes(self._frame())
                if ended:   # a recording reached its end: stay connected so the user can rewind
                    await self.ws.send_text(json.dumps(dict(type="end")))
                    continue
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
        elif t == "seek" and self.env is not None and self.human < 0:
            self.seek_to = int(msg["pos"])
        elif t == "save" and self.env is not None and self.human < 0:
            try:
                await self.ws.send_text(json.dumps(dict(type="saved", file=self._save(msg.get("name")))))
            except Exception as ex:
                await self.ws.send_text(json.dumps(dict(type="error", message=str(ex))))
        elif t == "input" and self.env is not None:
            for k in ("mvx", "mvy", "mx", "my"):
                self.inputs[k] = float(msg.get(k, 0))
            self.inputs["fire"] = int(bool(msg.get("fire")))
            self.inputs["repel"] = int(bool(msg.get("repel")))
        elif t == "upgrade_stat" and self.env is not None and self.human >= 0:
            self.env.upgrade_stat(self.human, int(msg["stat"]))
        elif t == "upgrade_tank" and self.env is not None and self.human >= 0:
            self.env.upgrade_tank(self.human, int(msg["idx"]))
