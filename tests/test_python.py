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
    print("python tests passed")


if __name__ == "__main__":
    main()
