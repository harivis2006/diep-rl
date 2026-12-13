"""Play a trained policy (or random actions) in one arena and record a replay.

    python python/record.py --policy runs/<run>/policy.pt --arena small_ffa --out build/game.rpl --minutes 3
    ./build/viewer replay build/game.rpl

Also prints the per-life stats of agents and scripted bots for that game.
"""
import argparse

import numpy as np
import torch

import diepsim as ds
from diepsim import curriculum as cur
from diepsim.policy import Policy, act, masked_logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--arena", default="small_ffa", choices=list(cur.SCENARIOS), help="arena type from the curriculum")
    ap.add_argument("--learned-builds", action="store_true", help="the policy picks its own upgrades (phase D)")
    ap.add_argument("--out", default="build/game.rpl")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--greedy", action="store_true", help="take the most likely action")
    args = ap.parse_args()

    cfg = cur.scenario_config(args.arena, scripted_builds=0 if args.learned_builds else 1)
    cfg["max_ticks"] = 0
    env = ds.VecEnv(n_envs=1, seed=args.seed, **cfg)
    policy = None
    if args.policy:
        policy = Policy()
        policy.load_state_dict(torch.load(args.policy, map_location="cpu"))
        policy.eval()
    env.record(args.out, args.seed)
    obs = env.reset(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    steps = int(args.minutes * 60 * 25 / env.config.frameskip)
    for _ in range(steps):
        if policy is None:
            a = ds.random_actions(env.masks, rng)
        else:
            with torch.no_grad():
                o = torch.from_numpy(obs.copy())
                m = torch.from_numpy(env.masks.copy())
                if args.greedy:
                    logits, _ = policy(o)
                    a = torch.stack([l.argmax(-1) for l in masked_logits(logits, m)], 1).numpy()
                else:
                    a = act(policy, o, m)[0].numpy()
        obs, *_ = env.step(a)
    env.stop_record()
    print("recorded", args.out, f"({steps} decisions, {args.minutes} min)")
    print(env.log())


if __name__ == "__main__":
    main()
