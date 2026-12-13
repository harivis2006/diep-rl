"""Tests for the viewer/bridge layer: per-tick stepping, state export, raw-state observations, run logging."""
import json
import os
import tempfile

import numpy as np

import diepsim as ds
from diepsim import rawobs


def test_view_stepping_matches_step():
    cfg = dict(n_agents=3, n_bots=4, arena_size=4000.0, n_shapes=60)
    a, b = ds.VecEnv(n_envs=1, seed=3, **cfg), ds.VecEnv(n_envs=1, seed=3, **cfg)
    a.reset(3); b.reset(3)
    rng = np.random.default_rng(0)
    for _ in range(300):
        act = ds.random_actions(a.masks, rng)
        a.step(act)
        b.view_begin(act)
        for k in range(b.config.frameskip):
            b.view_tick(k)
        b.view_end()
        assert a.state_hash() == b.state_hash()
        assert np.array_equal(a.observations, b.observations)
    print("ok per-tick stepping is identical to step()")


def test_rawobs_matches_c():
    cfg = dict(n_agents=6, n_bots=6, arena_size=3500.0, n_shapes=70, spawn_level=30)
    env = ds.VecEnv(n_envs=1, seed=11, **cfg)
    env.reset(11)
    rng = np.random.default_rng(1)
    worst, checked = 0.0, 0
    for step in range(400):
        env.step(ds.random_actions(env.masks, rng))
        if step % 7:
            continue
        ents, players = env.export_state()
        info = env.info()
        for pi in range(env.n_agents):
            o = rawobs.build_obs(ents, players, pi, info["tick"], info["half"], info["max_ticks"])
            c = env.observations[pi]
            # entity slots can be ordered differently only when two distances tie exactly
            worst = max(worst, float(np.abs(o - c).max()))
            assert np.allclose(o, c, atol=2e-4), (step, pi, np.abs(o - c).argmax(), np.abs(o - c).max())
            assert np.array_equal(rawobs.build_mask(players, pi), env.masks[pi])
            checked += 1
    print(f"ok raw-state observations match the simulator ({checked} checks, max diff {worst:.1e})")


def test_manual_input():
    env = ds.VecEnv(n_envs=1, seed=5, n_agents=1, n_bots=0, arena_size=3000.0, n_shapes=10, max_ticks=0)
    env.reset(5)
    env.set_manual(0, True)
    ents, players = env.export_state()
    x0 = ents[ents[:, 0] == players[0, ds.PL_COLS.index("ent")]][0, 7]
    for _ in range(20):
        env.view_begin(np.zeros((1, ds.N_HEADS), dtype=np.int32))
        for k in range(4):
            env.set_input(0, 1.0, 0.0, 0.0, 0.0, 0, 0)
            env.view_tick(k)
        env.view_end()
    ents, players = env.export_state()
    x1 = ents[ents[:, 0] == players[0, ds.PL_COLS.index("ent")]][0, 7]
    assert x1 > x0 + 100, (x0, x1)
    print("ok manual input moves the tank")


def test_runlog_and_store():
    import subprocess, sys
    with tempfile.TemporaryDirectory() as d:
        code = ("from diepsim.runlog import RunLogger\n"
                f"r = RunLogger({os.path.join(d, 'r1')!r}, dict(a=1), 100, name='t')\n"
                "r.metrics(50, {'game/x.agent': 1.5, 'ppo/kl': float('nan')})\nr.finish()\n")
        subprocess.check_call([sys.executable, "-c", code], env=dict(os.environ))
        from app.runs import RunStore
        st = RunStore(d)
        runs = st.list()
        assert len(runs) == 1 and runs[0]["status"]["state"] == "finished"
        rows = st.metrics("r1")
        assert rows[0]["step"] == 50 and rows[0]["ppo/kl"] is None
    print("ok run logging round-trips through the monitor's reader")


def test_match_and_ratings():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
    import evaluate
    from diepsim.match import run_match
    res = run_match([None, None], np.array([[0, 1], [1, 0]]), evaluate.ARENA, seed=3, minutes=0.5)
    assert len(res) == 2 and len(res[0]) == 4 and {r["who"] for r in res[0][2:]} == {"bot:hunter", "bot:farmer"}
    labels = {0: "ckpt:200", 1: "ckpt:100"}
    for arena in res:
        for r in arena:
            if not isinstance(r["who"], str):
                r["who"] = labels[r["who"]]
    s = evaluate.summarise([dict(step=200, minutes=0.5, arenas=res)])
    assert s["checkpoints"][0]["step"] == 200 and "bot:hunter" in s["bots"]
    b = ds.VecEnv(n_envs=1, seed=1, n_agents=2, n_bots=2).behaviour()
    assert set(b) == {"agents", "bots"} and len(b["agents"]["stats"]) == 8
    print("ok matches between policies and bots produce results and ratings")


def test_replay_roundtrip_and_seek():
    from app.game import read_replay, write_replay
    cfg = dict(n_agents=2, n_bots=2, arena_size=3000.0, n_shapes=40, max_ticks=0)
    env = ds.VecEnv(n_envs=1, seed=21, **cfg)
    env.reset(21)
    rng = np.random.default_rng(2)
    log, hashes = [], []
    for _ in range(120):
        a = ds.random_actions(env.masks, rng)
        log.append(a.copy())
        env.step(a)
        hashes.append(env.state_hash())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "g.rpl")
        write_replay(path, 21, env.config, log)
        seed, rc, acts = read_replay(path)
        assert seed == 21 and rc.n_agents == 2 and len(acts) == 120 and np.array_equal(acts[7], log[7])
    env.reset(21)          # rewinding = reset and replay the logged actions
    for i in range(60):
        env.step(log[i])
    assert env.state_hash() == hashes[59]
    print("ok recordings round-trip and rewinding reproduces the same state")


if __name__ == "__main__":
    test_match_and_ratings()
    test_replay_roundtrip_and_seek()
    test_view_stepping_matches_step()
    test_rawobs_matches_c()
    test_manual_input()
    test_runlog_and_store()
    print("all app tests passed")
