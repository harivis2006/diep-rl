"""Python binding smoke tests: shapes, determinism, masks, threads, throughput."""
import time

import numpy as np

import diepsim as ds


def run(env, steps, seed):
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    total = 0.0
    for _ in range(steps):
        a = ds.random_actions(env.masks, rng)
        obs, rew, term, trunc, masks = env.step(a)
        assert np.isfinite(obs).all() and np.isfinite(rew).all()
        assert masks[:, 0].all() and masks[:, ds.ACTION_DIMS[5]].all()
        total += float(rew.sum())
    return total, env.state_hash(0)


def main():
    env = ds.VecEnv(n_envs=8, n_agents=4, n_bots=4, seed=1)
    assert env.observations.shape == (32, ds.OBS_SIZE)
    r1, h1 = run(env, 300, 5)
    r2, h2 = run(env, 300, 5)
    assert h1 == h2 and r1 == r2, "same seed must reproduce"
    print(f"ok determinism via python (hash {h1:x})")

    env4 = ds.VecEnv(n_envs=8, n_agents=4, n_bots=4, seed=1, threads=4)
    r3, h3 = run(env4, 300, 5)
    assert h3 == h1 and r3 == r1, "threaded stepping must match single-threaded"
    print("ok threads give identical results")
    env4.close()

    env.reset(seed=6)
    a = np.zeros((env.num_agents, ds.N_HEADS), np.int32)
    a[:, 3] = 1
    for _ in range(3000):
        env.step(a)
    kills = 0
    for i in range(env.n_envs):
        km, (_, pl) = env.kill_matrix(i), env.export_state(i)
        assert (km.sum(1) == pl[:, ds.PL_COLS.index("kills_total")]).all(), "kill matrix rows must add up to kills"
        assert (km.sum(0) <= pl[:, ds.PL_COLS.index("deaths_total")]).all(), "no more credited kills than deaths"
        kills += km.sum()
    assert kills > 0
    print(f"ok kill matrix ({kills} kills)")

    env.set_groups([0, 0, 1, 1])
    env.set_opponent_level(30)
    env.reset(seed=6)
    lv = np.array([env.export_state(i)[1][:4, ds.PL_COLS.index("level")] for i in range(env.n_envs)])
    assert (lv[:, 2:] >= 30).all() and (lv[:, :2] < 30).all(), "only group-1 agents start high"
    env.set_opponent_level(0)
    print("ok opponent start level")

    hunt = ds.VecEnv(n_envs=16, seed=3, n_agents=4, n_bots=2, arena_size=1500.0, n_shapes=5, max_ticks=0, log_reward=0,
                     w_score=0.0, w_death=0.0, w_death_base=0.0, w_kill=1.0)
    hunt.set_groups([0, 0, 1, 1])
    hunt.set_kill_agents_only(2)
    hunt.reset(seed=3)
    rng, paid = np.random.default_rng(3), 0.0
    for _ in range(3000):
        paid += float(hunt.step(ds.random_actions(hunt.masks, rng))[1].sum())
    km = sum(hunt.kill_matrix(i)[:4] for i in range(16))
    assert paid == km[:, 2:4].sum() and 0 < paid < km.sum(), "mode 2 pays only for killing group-1 agents"
    hunt.close()
    print(f"ok kill reward for prey only ({int(paid)} of {km.sum()} kills)")

    log = env.log()
    print("ok log agents", {k: round(v, 2) for k, v in log["agents"].items()})
    print("ok log bots  ", {k: round(v, 2) for k, v in log["bots"].items()})
    env.close()

    for threads in (1, 8):
        env = ds.VecEnv(n_envs=64, n_agents=8, n_bots=0, seed=3, threads=threads)
        env.reset()
        a = np.zeros((env.num_agents, ds.N_HEADS), np.int32)
        a[:, 3] = 1
        t0 = time.time()
        n = 0
        while time.time() - t0 < 3:
            a[:, 1] = (a[:, 1] + 1) % 32
            env.step(a)
            n += 1
        dt = time.time() - t0
        print(f"throughput threads={threads}: {n * env.num_agents / dt:,.0f} agent-steps/s "
              f"({n * env.n_envs * env.config.frameskip / dt:,.0f} game ticks/s)")
        env.close()
    goal_test_is_frozen()
    print("python tests passed")


def goal_test_is_frozen():
    """The user confirmed these on 2026-12-26. Do not edit them to make this pass: a change needs their approval."""
    import eval_goal as g
    assert g.GATE == dict(small=dict(kdr=20.0, deaths_per_hour=0.5, kills_per_hour=0.0, arenas=64, hours=3.0),
                          full=dict(kdr=20.0, deaths_per_hour=0.5, kills_per_hour=5.0, arenas=48, hours=3.0))
    assert [(n, seats, sha[:8]) for n, _, seats, sha in g.HARD] == [
        ("large", 2, "6b4712b1"), ("R2", 2, "4283cfd9"), ("HGX", 2, "0d0f1144"), ("HGXK3", 2, "c834d0a8")]
    assert g.ARENA == dict(arena_size=5000.0, n_shapes=90, n_bots=2, bot_kind="mixed", frameskip=4, rand_level_frac=0.0)
    assert g.FULL_MAP == dict(arena_size=22300.0, n_shapes=1000, max_entities=8192) and g.FULL_SEATS == 11
    assert g.BOTS == ["hunter", "farmer"] and g.PANEL_KILL_CAP == 2.0
    base = dict(arenas=64, hours=3.0, kdr=20.0, deaths_per_hour=0.5, panel_kills_per_hour=1.0)
    for change, field, where, want in [({}, "hard", "small", True), ({}, "hard", "full", False),
                                       (dict(panel_kills_per_hour=5.0), "hard", "full", True),
                                       (dict(kdr=19.9), "hard", "small", False), (dict(deaths_per_hour=0.51), "hard", "small", False),
                                       (dict(arenas=63), "hard", "small", False), ({}, "standard", "small", False)]:
        r = {**base, **change}
        g.judge(r, field, where)
        assert r["passes"] == want, (change, field, where)
    print("ok goal test frozen")

    # the main goal test, confirmed on 2026-12-27; it uses the field and the full-size map checked above
    import eval_score as sc
    assert sc.GATE == dict(net_per_hour=450_000.0, arenas=48, minutes=60.0)
    for net, arenas, minutes, want in [(450_000, 48, 60, True), (449_999, 48, 60, False), (500_000, 47, 60, False),
                                       (500_000, 48, 30, False)]:
        r = dict(net_per_hour=net, arenas=arenas, minutes=minutes)
        sc.judge(r)
        assert r["passes"] == want, (net, arenas, minutes)
    print("ok score test frozen")


if __name__ == "__main__":
    main()
