"""HTTP + WebSocket API for the monitor and viewer. All state lives in the runs directory."""
import json
import os
import shutil
import subprocess
import time

import psutil
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import diepsim as ds

from .game import VIEW_PRESETS, GameSession
from .runs import ROOT, RunStore

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app = FastAPI(title="diep-rl monitor")
store: RunStore = None


def configure(runs_dir):
    global store
    store = RunStore(runs_dir)


@app.on_event("startup")
async def _start_auto_eval():
    import asyncio

    async def loop():
        while True:
            await asyncio.sleep(10)
            try:
                await asyncio.to_thread(store.auto_eval_tick)
            except Exception:
                pass
    asyncio.create_task(loop())


def _presets():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_ppo", os.path.join(ROOT, "python", "train_ppo.py"))
    try:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.PRESETS
    except Exception:
        return {}


@app.get("/api/meta")
def meta():
    return dict(tanks=ds.tank_table(), projectile_barrels=ds.projectile_barrels(), level_scores=ds.level_scores(), stat_names=ds.STAT_NAMES,
                kinds=ds.KINDS, shapes=ds.SHAPES, pl_cols=ds.PL_COLS, head_names=ds.HEAD_NAMES,
                action_dims=ds.ACTION_DIMS, obs_size=ds.OBS_SIZE, view_presets=VIEW_PRESETS,
                train_presets=_presets(), view_half=[ds.VIEW_HALF_W, ds.VIEW_HALF_H], aim_dists=[150, 400, 800, 1500], max_players=ds.MAX_PLAYERS)


@app.get("/api/runs")
def runs():
    return store.list()


def _run(fn, *a, **k):
    try:
        return fn(*a, **k)
    except KeyError:
        raise HTTPException(404, "no such run")


@app.get("/api/runs/{run_id}")
def run_detail(run_id: str):
    return _run(store.detail, run_id)


@app.get("/api/runs/{run_id}/metrics")
def run_metrics(run_id: str, since: int = 0):
    rows = _run(store.metrics, run_id, since)
    return dict(since=since, rows=rows, status=store.status(run_id))


@app.get("/api/runs/{run_id}/log")
def run_log(run_id: str, lines: int = 200):
    return dict(lines=_run(store.log_tail, run_id, min(lines, 2000)))


class Launch(BaseModel):
    preset: str
    total_steps: int
    name: str | None = None
    agents: int | None = None
    threads: int | None = None
    device: str | None = None


@app.post("/api/runs")
def launch(req: Launch):
    if req.preset not in _presets():
        raise HTTPException(400, "unknown preset")
    return dict(id=store.launch(req.preset, req.total_steps, req.name, req.agents, req.threads, req.device))


class Phase(BaseModel):
    phase: str


@app.post("/api/runs/{run_id}/phase")
def set_phase(run_id: str, body: Phase):
    return dict(ok=_run(store.set_phase, run_id, body.phase))


@app.post("/api/runs/{run_id}/stop")
def stop(run_id: str):
    return dict(stopped=_run(store.stop, run_id))


class Notes(BaseModel):
    text: str


@app.put("/api/runs/{run_id}/notes")
def set_notes(run_id: str, body: Notes):
    _run(store.set_notes, run_id, body.text)
    return dict(ok=True)


@app.post("/api/runs/{run_id}/delete")
def delete_run(run_id: str):
    return dict(deleted=_run(store.delete, run_id))


class Resume(BaseModel):
    total_steps: int


@app.post("/api/runs/{run_id}/resume")
def resume_run(run_id: str, body: Resume):
    return dict(resumed=_run(store.resume, run_id, body.total_steps))


@app.get("/api/runs/{run_id}/eval")
def run_eval(run_id: str):
    return _run(store.eval_info, run_id)


@app.post("/api/runs/{run_id}/eval")
def start_eval(run_id: str, redo: bool = False):
    return dict(started=_run(store.launch_eval, run_id, redo))


class Settings(BaseModel):
    auto_eval: bool | None = None


@app.get("/api/settings")
def get_settings():
    return dict(store.settings(), eval_running=store.eval_running())


@app.post("/api/settings")
def set_settings(body: Settings):
    return store.settings({k: v for k, v in body.model_dump().items() if v is not None})


@app.get("/api/replays")
def replays():
    out = []
    root = os.path.dirname(store.dir)
    for base in (store.dir, os.path.join(root, "build"), os.path.join(root, "replays")):
        for dp, _, files in os.walk(base):
            for f in files:
                if f.endswith(".rpl"):
                    p = os.path.join(dp, f)
                    if os.sep + ".trash" + os.sep in p:
                        continue
                    out.append(dict(file=os.path.relpath(p, root), size=os.path.getsize(p), time=os.path.getmtime(p)))
    out.sort(key=lambda r: -r["time"])
    return out


_gpu_cache = (0, None)


def _gpus():
    global _gpu_cache
    if time.time() - _gpu_cache[0] < 5:
        return _gpu_cache[1]
    gpus = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                 "--format=csv,noheader,nounits"], timeout=3).decode()
            for line in out.strip().splitlines():
                n, u, mu, mt, temp = [x.strip() for x in line.split(",")]
                gpus.append(dict(name=n, util=float(u), mem_used=float(mu), mem_total=float(mt), temp=float(temp)))
        except Exception:
            pass
    _gpu_cache = (time.time(), gpus)
    return gpus


@app.get("/api/system")
def system():
    vm = psutil.virtual_memory()
    return dict(cpu=psutil.cpu_percent(interval=None), cores=psutil.cpu_count(), per_core=psutil.cpu_percent(percpu=True),
                mem_used=vm.used, mem_total=vm.total, load=os.getloadavg()[0], gpus=_gpus(), time=time.time())


# ---- diepcustom bridge: raw game state in, one action per agent out ----
_bridge = dict(key=None, policy=None, last=None)


class BridgeState(BaseModel):
    tick: int
    half: float
    n_agents: int
    ents: list[list[float]]
    players: list[list[float]]
    run: str | None = None
    checkpoint: str | None = None


def _bridge_policy(run, ckpt):
    if not run:
        for r in store.list():
            if r["n_checkpoints"]:
                run = r["id"]
                break
    if not run:
        return None, None
    ckpt = ckpt or "policy.pt"
    path = store.path(run, *ckpt.split("/"))
    key = (path, os.path.getmtime(path))
    if _bridge["key"] != key:
        from diepsim.policy import load_policy
        _bridge.update(key=key, policy=load_policy(path))
    return _bridge["policy"], f"{run} / {ckpt}"


@app.post("/api/bridge/act")
def bridge_act(state: BridgeState):
    import numpy as np
    import torch
    from diepsim import rawobs
    from diepsim.policy import masked_logits
    try:
        policy, label = _bridge_policy(state.run, state.checkpoint)
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "no such run or checkpoint")
    ents = np.asarray(state.ents, dtype=np.float32).reshape(-1, ds.ENT_F)
    rows = [list(r) + [0.0] * (ds.PL_F - len(r)) for r in state.players]  # the bridge sends the first 48 columns
    players = np.asarray(rows, dtype=np.float32).reshape(-1, ds.PL_F)
    n = min(state.n_agents, len(players))
    obs = np.stack([rawobs.build_obs(ents, players, i, state.tick, state.half) for i in range(n)])
    masks = np.stack([rawobs.build_mask(players, i) for i in range(n)])
    if policy is None:
        a = ds.random_actions(masks, np.random.default_rng())
    else:
        with torch.no_grad():
            logits, _ = policy(torch.from_numpy(obs))
            logits = masked_logits(logits, torch.from_numpy(masks))
            a = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in logits], 1).numpy()
    out = []
    for i in range(n):
        ups = rawobs.supported_upgrades(players[i, ds.PL_COLS.index("tank")])
        u = int(a[i, 6]) - 1
        aim_id, lead = rawobs.aim_target(ents, players, i, a[i, 1])
        out.append(dict(move=int(a[i, 0]), aim=int(a[i, 1]), aim_id=aim_id, lead_speed=lead, aim_dist=int(a[i, 2]), fire=int(a[i, 3]),
                        repel=int(a[i, 4]), stat=int(a[i, 5]) - 1, upgrade_to=(ups[u] if 0 <= u < len(ups) else -1)))
    _bridge["last"] = dict(time=time.time(), tick=state.tick, agents=n, policy=label, entities=len(ents),
                           players=len(players))
    return dict(actions=out, policy=label)


@app.get("/api/bridge/status")
def bridge_status():
    return _bridge["last"] or {}


@app.websocket("/ws/game")
async def game_ws(ws: WebSocket):
    await ws.accept()
    session = GameSession(ws, store)
    try:
        while True:
            await session.handle(json.loads(await ws.receive_text()))
    except WebSocketDisconnect:
        pass
    finally:
        await session.stop()


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"), headers={"Cache-Control": "no-cache"})


class _FreshStatic(StaticFiles):
    """Static files that the browser re-checks on every load, so an updated app is picked up at once."""
    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        r.headers["Cache-Control"] = "no-cache"
        return r


app.mount("/static", _FreshStatic(directory=STATIC), name="static")
