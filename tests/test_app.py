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


def follow(ents, players, pi, act):
    """The mouse position the bridge computes for an aim-at-target action (preTick in bridge/AgentBridge.ts), or None."""
    aid, lead = rawobs.aim_target(ents, players, pi, act)
    E, P = rawobs.E, rawobs.P
    if aid < 0:
        return None
    c, t = ents[ents[:, E["id"]] == aid][0], ents[ents[:, E["id"]] == players[pi, P["ent"]]][0]
    if c[E["death_frame"]] >= 0 or c[E["opacity"]] <= 0:
        return None
    x, y = c[E["x"]], c[E["y"]]
    for _ in range(2 if lead else 0):
        ticks = np.hypot(x - t[E["x"]], y - t[E["y"]]) / lead
        x, y = c[E["x"]] + c[E["vx"]] * ticks, c[E["y"]] + c[E["vy"]] * ticks
    return x, y


def test_rawobs_aim_targets_match_c():
    """Aim-at-target actions worked out from raw state put the mouse where the simulator puts it."""
    env = ds.VecEnv(n_envs=1, seed=4, n_agents=8, n_bots=4, arena_size=3000.0, n_shapes=60, spawn_level=45)
    env.reset(4)
    rng = np.random.default_rng(2)
    P, hits, kept, worst = rawobs.P, 0, 0, 0.0
    tanks = set()
    for _ in range(400):
        ents, players = (a.copy() for a in env.export_state())
        act = ds.random_actions(env.masks, rng)
        act[:, 1] = rng.integers(ds.N_AIM_DIRS, ds.ACTION_DIMS[1], len(act))
        env.view_begin(act)
        after = env.export_state()[1]
        for pi in range(env.n_agents):
            if players[pi, P["ent"]] < 0 or act[pi, 6] or act[pi, 5]:     # an upgrade changes the bullet speed at once
                continue
            m = follow(ents, players, pi, act[pi, 1]) or (players[pi, P["mx"]], players[pi, P["my"]])
            worst = max(worst, abs(m[0] - after[pi, P["mx"]]), abs(m[1] - after[pi, P["my"]]))
            hits += rawobs.aim_target(ents, players, pi, act[pi, 1])[0] >= 0
            kept += rawobs.aim_target(ents, players, pi, act[pi, 1])[0] < 0
            tanks.add(int(players[pi, P["tank"]]))
        for k in range(env.config.frameskip):
            env.view_tick(k)
        env.view_end()
    assert worst < 0.05 and hits > 500 and kept > 20 and len(tanks) > 10, (worst, hits, kept, len(tanks))
    print(f"ok aim-at-target actions match the simulator ({hits} targets, {len(tanks)} tanks, max diff {worst:.1e})")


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
    assert set(b) == {"agents", "bots", "opponents"} and len(b["agents"]["stats"]) == 8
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


def test_training_options():
    """Scripted builds, random start levels, the log reward and separate logging of past-self slots."""
    P = {c: i for i, c in enumerate(ds.PL_COLS)}
    env = ds.VecEnv(n_envs=8, seed=5, n_agents=4, n_bots=2, arena_size=4000.0, n_shapes=70, max_ticks=25 * 60,
                    log_reward=1, w_score=1.0, w_kill=0.25, scripted_builds=1, rand_level_frac=0.5)
    env.set_groups([0, 0, 1, 1])
    obs = env.reset()
    rng = np.random.default_rng(0)
    assert np.all(obs[:, ds.OBS_BUILD] == 1) and np.allclose(obs[:, ds.OBS_BUILD + 1:ds.OBS_BUILD + 9].sum(1), 3.3, atol=1e-4)
    levels, rewards = [], []
    for t in range(600):
        _, r, _, _, m = env.step(ds.random_actions(env.masks, rng))
        rewards.append(r.copy())
        assert m[:, 1:9].sum() == 0 and m[:, 10:].sum() == 0, "stat and upgrade actions must be masked off"
        if t % 100 == 0:
            for i in range(8):
                for p in env.export_state(i)[1]:
                    if p[P["ent"]] >= 0:
                        levels.append(p[P["level"]])
                        if p[P["level"]] >= 45:
                            assert int(p[P["tank"]]) == int(p[P["build_tank"]]), "a level-45 tank must have reached its target class"
                            assert p[P["stats_avail"]] == 0
    assert max(levels) > 30 and min(levels) < 10, "start levels should be spread out"
    assert np.abs(np.array(rewards)).max() < 12, "log rewards stay small"
    lg = env.log()
    assert lg["agents"]["lives"] > 0 and lg["opponents"]["lives"] > 0
    # raw-state observations still match with a build in the observation
    ents, players = env.export_state(0)
    info = env.info(0)
    for pi in range(4):
        o = rawobs.build_obs(ents, players, pi, info["tick"], info["half"], info["max_ticks"])
        assert np.abs(o[:ds.OBS_SELF] - env.observations[pi][:ds.OBS_SELF]).max() < 1e-5
        assert np.array_equal(rawobs.build_mask(players, pi), env.masks[pi])
    # duels: both tanks start within the spread of one base level
    duel = ds.VecEnv(n_envs=32, seed=1, n_agents=2, n_bots=0, arena_size=2500.0, n_shapes=20, scripted_builds=1,
                     rand_level_frac=1.0, rand_level_spread=6)
    duel.reset()
    gaps = [abs(pl[0][P["level"]] - pl[1][P["level"]]) for pl in (duel.export_state(i)[1] for i in range(32))]
    assert max(gaps) <= 12
    print("ok scripted builds, random start levels, log reward and past-self logging")


def test_curriculum():
    """Every phase builds, steps, and reports per arena type; the pool of past selves drives its slots."""
    import torch
    from diepsim import curriculum as cur
    from diepsim.policy import Policy
    pool = cur.OpponentPool(size=3, n_active=2, seed=0)
    for step in (0, 10, 20, 30, 40):
        pool.add(step, Policy().state_dict())
    assert [s for s, _ in pool.candidates()] == [0, 20, 30, 40], "first checkpoint stays as an anchor"
    for phase in cur.PHASES:
        assert abs(sum(cur.PHASES[phase]["mix"].values()) - 1) < 1e-6
        env = cur.MultiEnv(phase, agents=64, threads=2, seed=3)
        obs, masks = env.reset()
        assert len(set(env.learner_rows) & set(env.past_rows)) == 0
        assert len(env.learner_rows) + len(env.past_rows) == env.n_rows
        a = cur.new_actions(env.n_rows)
        rng = np.random.default_rng(0)
        for _ in range(20):
            a[env.learner_rows] = ds.random_actions(masks[env.learner_rows], rng)
            pool.act(obs, masks, env.past_rows, env.past_arena, a)
            obs, r, term, trunc, masks = env.step(a)
        assert np.isfinite(obs).all() and np.isfinite(r).all()
        by_group, beh = env.logs()
        assert set(by_group) == {g for g, s in cur.group_shares(phase).items() if s > 0}
        env.close()
    print("ok every phase builds and steps; past selves fill their slots")


if __name__ == "__main__":
    test_match_and_ratings()
    test_replay_roundtrip_and_seek()
    test_view_stepping_matches_step()
    test_rawobs_matches_c()
    test_rawobs_aim_targets_match_c()
    test_manual_input()
    test_runlog_and_store()
    test_training_options()
    test_curriculum()
    print("all app tests passed")
