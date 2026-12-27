"""PPO trainer for diepsim (single file, CleanRL-style).

Trains one policy on a mix of arena types (farming, duels, small and full
free-for-all) that shifts from phase to phase; see python/diepsim/curriculum.py.
In every arena some tanks are the learner, some are frozen past versions of it,
and some are scripted bots. Only the learner's tanks produce training data.

    python python/train_ppo.py --preset A-control --total-steps 50_000_000

The phase advances on its own when its gate is met (--no-auto-advance to turn
that off), or when the monitor (or you) writes {"phase": "<name>"} to
control.json in the run directory.

Runs on CPU or Apple MPS; for long runs use a CUDA box.
"""
import argparse
import json
import os
import signal
import time

import numpy as np
import torch
import torch.nn as nn

import diepsim as ds
from diepsim import curriculum as cur
from diepsim.policy import SIZES, Policy, act, load_policy, masked_logits, policy_from_state_dict  # noqa: F401 (re-exported)
from diepsim.runlog import RunLogger

# what the monitor's "New run" form offers: the phase to start in
PRESETS = {name: dict(about=ph["about"], mix=ph["mix"], gate=ph["gate"]) for name, ph in cur.PHASES.items()}


class RunningStd:
    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x):
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        d = bm - self.mean
        tot = self.count + bc
        self.mean += d * bc / tot
        self.var = (self.var * self.count + bv * bc + d * d * self.count * bc / tot) / tot
        self.count = tot

    @property
    def std(self):
        return float(np.sqrt(self.var) + 1e-8)


class Gate:
    """Decides when a phase's exit condition has held for long enough.

    Works on the statistics of the last `window` log points:
      A-control  learner >= farmer bot on score from shapes per minute and on life length, in farming arenas
      B-combat   in duels, learner wins 15% more fights than past selves and at least as many as
                 the hunter bot (fights won = kills of the other tank, per scenario)
    Later phases are advanced by hand.
    """

    def __init__(self, window=20):
        self.window = window
        self.hist = []

    def reset(self):
        self.hist = []
        self.beh = []
        self.scen = []

    def update(self, phase, by_group, beh_by_group=None, by_scenario=None):
        self.hist.append(by_group)
        self.hist = self.hist[-self.window:]
        self.scen = (getattr(self, "scen", []) + [by_scenario or {}])[-self.window:]
        srows = lambda sc, who: [r for h in self.scen for r in h.get(sc, {}).get(who, [])]

        def fights(sc, other):          # agent kills over the other side's kills, in one duel scenario
            return _ratio(cur.total(srows(sc, "agents"), "kills"), cur.total(srows(sc, other), "kills"))
        self.beh = (getattr(self, "beh", []) + [beh_by_group or {}])[-self.window:]

        def shapes_per_min(g, who):     # score from shapes per minute alive
            gain = sum(h[g][who]["gain_shapes"] for h in self.beh if g in h)
            ticks = sum(h[g][who]["life_ticks"] for h in self.beh if g in h)
            return gain / ticks * 1500 if ticks else float("nan")
        rows = lambda g, who: [r for h in self.hist for r in h.get(g, {}).get(who, [])]
        vals = {}
        if phase == "A-control":
            a, b = rows("farm", "agents"), rows("farm", "bots")
            vals["score_vs_farmer_bot"] = _ratio(shapes_per_min("farm", "agents"), shapes_per_min("farm", "bots"))
            vals["survival_vs_farmer_bot"] = _ratio(cur.weighted_mean(a, "life_ticks"), cur.weighted_mean(b, "life_ticks"))
            need = {"score_vs_farmer_bot": 1.0, "survival_vs_farmer_bot": 1.0}
        elif phase == "B-combat":
            vals["fights_vs_past_selves"] = fights("duel_past", "opponents")
            vals["fights_vs_hunter_bot"] = fights("duel_bot", "bots")
            need = {"fights_vs_past_selves": 1.15, "fights_vs_hunter_bot": 1.0}
        else:
            return {}, False
        full = len(self.hist) >= self.window
        ok = full and all(vals[k] == vals[k] and vals[k] >= need[k] for k in need)
        return {k: v / need[k] for k, v in vals.items()}, ok


def _ratio(a, b):
    return a / b if b and b == b and a == a else float("nan")


def read_control(run_dir):
    try:
        with open(os.path.join(run_dir, "control.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _stop(signum, frame):
    raise KeyboardInterrupt


def main():
    # Save a final checkpoint on Ctrl-C or `kill`. A process started in the background by a
    # non-interactive shell inherits SIGINT as ignored, so both handlers are set explicitly.
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="A-control", choices=list(cur.PHASES), help="phase to start in")
    ap.add_argument("--total-steps", type=int, default=50_000_000)
    ap.add_argument("--agents", type=int, default=768, help="learning tanks across all arenas (approximate)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--minibatches", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.001)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--max-grad-norm", type=float, default=0.5)
    ap.add_argument("--lr-floor", type=float, default=0.0, help="the learning rate decays linearly to this "
                                                                 "fraction of --lr by --total-steps")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="mixed precision on CUDA (faster; off by default)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the network (faster on CUDA after a "
                                                           "warm-up of about a minute)")
    ap.add_argument("--reward", default="", help="override reward settings, e.g. log_reward=0,w_score=0.01,w_death=1 "
                                                 "(keys: log_reward, w_score, score_scale, w_death, w_death_base, w_kill, w_hold)")
    ap.add_argument("--build-target", default="", help="with a scripted-builds phase: the tank every life heads for, by name")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None, help="run directory (default runs/<phase>-<time>)")
    ap.add_argument("--name", default=None, help="display name in the monitor")
    ap.add_argument("--log-every", type=int, default=5, help="iterations between log points")
    ap.add_argument("--ckpt-every", type=int, default=2_000_000, help="steps between checkpoints; each one also "
                                                                      "joins the pool of past selves")
    ap.add_argument("--pool-size", type=int, default=16, help="past selves kept (plus the first checkpoint)")
    ap.add_argument("--pool-active", type=int, default=4, help="past selves in play at any one time")
    ap.add_argument("--pool-fame-every", type=int, default=0, help="also keep the first checkpoint of every block of "
                                                                   "this many steps in the pool for good (0 = off)")
    ap.add_argument("--pool-fixed", default="", help="comma-separated policy files that are always among the active "
                                                    "past selves (same network size as the learner)")
    ap.add_argument("--opp-min-level", type=int, default=0, help="in free-for-all arenas past selves start every life "
                                                               "at a random level from this one to 45 (0 = off)")
    ap.add_argument("--kill-agents-only", type=int, default=0, help="1: the kill reward (w_kill) is not paid for "
                                                                 "scripted bots; 2: paid only for killing frozen opponents")
    ap.add_argument("--ffa-time", type=float, default=1.0, help="multiplies the time limit of free-for-all arenas")
    ap.add_argument("--bootstrap-trunc", type=int, default=0, help="1: when an arena resets on its time limit, "
                                                                 "bootstrap from the value instead of treating it as a death")
    ap.add_argument("--kick-teacher", default=None, help="kickstarting: a policy whose action choices the learner is "
                                                         "pulled towards (KL loss) in the arena groups of --kick-groups")
    ap.add_argument("--kick-coef", type=float, default=0.1, help="weight of the kickstarting KL loss")
    ap.add_argument("--kick-groups", default="duel", help="comma-separated arena groups the kickstarting loss applies to")
    ap.add_argument("--kick-skip", default="", help="comma-separated action heads left out of the kickstarting loss, "
                                                    "e.g. aim (a teacher without the aim-at-target actions would unteach them)")
    ap.add_argument("--open-aim", type=float, default=0.0, help="start a checkpoint that has never used the aim-at-target "
                                                              "actions with about this total probability on them")
    ap.add_argument("--open-upgrades", type=int, default=0, help="1: with --init-from, reset the stat and tank-upgrade choices to "
                                                                 "even odds, so a policy that settled on one build tries the others")
    ap.add_argument("--reward-scale", type=float, default=0.0, help="divide rewards by this fixed number instead of a "
                                                                  "running estimate that starts too small (0 = estimate). Set it to the "
                                                                  "last ppo/reward_scale of the run --init-from came from")
    ap.add_argument("--pool-resample", type=int, default=1_000_000, help="steps between re-picking the active past selves")
    ap.add_argument("--no-auto-advance", action="store_true", help="never change phase without control.json")
    ap.add_argument("--min-phase-steps", type=int, default=5_000_000, help="steps a phase must run before its gate can pass")
    ap.add_argument("--size", default="small", choices=list(SIZES), help="network size for a new run (a resumed "
                                                                         "or --init-from run keeps its own)")
    ap.add_argument("--init-from", default=None, help="start a new run from these weights (e.g. a distilled "
                                                      "policy.pt) instead of a fresh network")
    ap.add_argument("--resume", default=None, help="run directory to continue (loads its policy.pt, step count, "
                                                   "phase and past selves; the optimizer starts fresh)")
    args = ap.parse_args()
    for kv in filter(None, args.reward.split(",")):
        k, v = kv.split("=")
        if k not in cur.REWARD:
            ap.error(f"unknown reward setting {k}")
        cur.REWARD[k] = type(cur.REWARD[k])(float(v))
    if args.build_target:
        cur.BUILD_TARGET = ds.TANK_NAMES.index(args.build_target)
    start_step, phase = 0, args.preset
    if args.resume:
        args.out = args.resume
        try:
            st = json.load(open(os.path.join(args.resume, "status.json")))
            start_step = int(st["steps"])
            phase = st.get("phase") or phase
        except (OSError, ValueError, KeyError):
            start_step = 0
        if phase not in cur.PHASES:
            phase = args.preset
    if args.out is None:
        args.out = os.path.join("runs", f"{args.preset}-{time.strftime('%m%d-%H%M%S')}")

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() - args.threads))
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    init = os.path.join(args.resume, "policy.pt") if args.resume else args.init_from
    if init:
        policy = policy_from_state_dict(torch.load(init, map_location=dev), dev)
    else:
        policy = Policy(**SIZES[args.size]).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    n_params = sum(p.numel() for p in policy.parameters())
    run = RunLogger(args.out, dict(vars(args), reward=cur.REWARD), args.total_steps, name=args.name,
                    start_step=start_step,
                    extra=dict(preset=args.preset, n_params=n_params, net=dict(policy.config), agents=args.agents, device=str(dev),
                               torch=torch.__version__, obs_size=ds.OBS_SIZE, action_dims=ds.ACTION_DIMS,
                               curriculum=dict(phases=PRESETS, order=cur.PHASE_ORDER)))
    pool = cur.OpponentPool(args.pool_size, args.pool_active, args.seed, device=dev,
                            fame_every=args.pool_fame_every,
                            fixed=[f for f in args.pool_fixed.split(",") if f])
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda")
    net = torch.compile(policy) if args.compile else policy     # same weights; `policy` is what gets saved
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.resume:
        pool.load_dir(os.path.join(args.out, "checkpoints"))
    steps = start_step
    if not pool.members:
        run.checkpoint(steps, policy.state_dict())      # the starting policy is the first past self
        pool.add(steps, policy.state_dict())
    gate = Gate()
    control_seen = read_control(args.out).get("t")
    T = args.horizon

    def open_phase(name, why):
        """Build the arenas of a phase and everything sized by its number of learning tanks."""
        nonlocal phase
        phase = name
        env = cur.MultiEnv(name, agents=args.agents, threads=args.threads, seed=args.seed + steps % 100003,
                           opp_min_level=args.opp_min_level, kill_agents_only=args.kill_agents_only,
                           ffa_time=args.ffa_time)
        N = len(env.learner_rows)
        b = dict(obs=torch.zeros((T, N, ds.OBS_SIZE), device=dev),
                 mask=torch.zeros((T, N, ds.MASK_SIZE), dtype=torch.uint8, device=dev),
                 act=torch.zeros((T, N, ds.N_HEADS), dtype=torch.long, device=dev),
                 logp=torch.zeros((T, N), device=dev), val=torch.zeros((T, N), device=dev),
                 rew=torch.zeros((T, N), device=dev), done=torch.zeros((T, N), device=dev))
        env.reset()
        flags = cur.phase_env_flags(name)
        run.set_info(phase=name, phase_started=steps, phase_about=cur.PHASES[name]["about"],
                     phase_gate=cur.PHASES[name]["gate"], env_flags=flags, arenas=env.describe())
        run.event("phase", f"phase {name}: {why}", phase=name, arenas=env.describe())
        gate.reset()
        print(f"phase {name} ({why}): " + ", ".join(f"{d['arenas']} x {d['scenario']}" for d in env.describe())
              + f" = {N} learning tanks, {env.n_rows - N} past-self tanks")
        return env, N, b

    env, N, buf = open_phase(phase, "resumed" if args.resume else "start")
    if args.open_aim > 0:
        nd = ds.N_AIM_DIRS
        with torch.no_grad():
            lg, _ = policy(torch.from_numpy(env.obs[env.learner_rows][:4096]).to(dev))
            level = torch.logsumexp(lg[1][:, :nd].float(), -1).mean()
            policy.heads[1].weight[nd:] = 0
            policy.heads[1].bias[nd:] = level + float(np.log(args.open_aim / (1 - args.open_aim) / (ds.ACTION_DIMS[1] - nd)))
            p = torch.softmax(policy(torch.from_numpy(env.obs[env.learner_rows][:4096]).to(dev))[0][1].float(), -1)
        print(f"aim-at-target actions opened: {float(p[:, nd:].sum(-1).mean()):.3f} of the probability")
    if args.open_upgrades:
        with torch.no_grad():
            for name in ("stat", "upgrade"):
                h = policy.heads[ds.HEAD_NAMES.index(name)]
                h.weight.zero_()
                h.bias.zero_()
        print("stat and tank-upgrade choices reset to even odds")
    print(f"{n_params:,} params, device {dev}")
    ret_rms, ret_acc = RunningStd(), np.zeros(N)

    teacher = load_policy(args.kick_teacher, dev) if args.kick_teacher else None
    kick_groups = set(args.kick_groups.split(","))
    kick_skip = set(filter(None, args.kick_skip.split(",")))

    def kick_rows():
        """Per learning tank: 1 if its arena group gets the kickstarting loss (in rollout-buffer order)."""
        g = np.zeros(env.n_rows, dtype=bool)
        for p in env.parts:
            g[p["lo"]:p["hi"]] = p["group"] in kick_groups
        return torch.from_numpy(np.tile(g[env.learner_rows], T)).to(dev)
    fk = kick_rows() if teacher is not None else None

    def row_tensors():
        return (torch.from_numpy(env.learner_rows).to(dev), torch.from_numpy(env.past_rows).to(dev),
                torch.from_numpy(env.past_arena).to(dev),
                torch.zeros((env.n_rows, ds.N_HEADS), dtype=torch.long, device=dev))
    L, PR, PA, act_all = row_tensors()
    t0, it = time.time(), 0
    next_ckpt = (steps // args.ckpt_every + 1) * args.ckpt_every
    next_resample = steps + args.pool_resample
    phase_start = steps
    t_log, s_log = t0, steps
    seen_tanks = set()
    spent = {"simulator": 0.0, "choosing actions": 0.0, "past selves": 0.0, "weight updates": 0.0}
    m_time = {}
    agg = {"agents": [], "bots": []}
    try:
        while steps < args.total_steps:
            it += 1
            frac = 1 - steps / args.total_steps
            for g in opt.param_groups:
                g["lr"] = args.lr * max(frac, args.lr_floor)
            policy.eval()
            obs_np, mask_np = env.obs, env.masks
            for t in range(T):
                tm0 = time.perf_counter()
                obs_all = torch.from_numpy(obs_np).to(dev)     # copy everything, pick rows on the device
                masks_all = torch.from_numpy(mask_np).to(dev)
                obs, masks = obs_all[L], masks_all[L]
                with torch.no_grad(), amp:
                    a, logp, _, v = act(net, obs, masks)
                buf["obs"][t], buf["mask"][t], buf["act"][t], buf["logp"][t], buf["val"][t] = obs, masks, a, logp, v
                act_all[L] = a
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                tm1 = time.perf_counter()
                pool.act_t(obs_all, masks_all, PR, PA, act_all, amp)
                actions = act_all.cpu().numpy().astype(np.int32)
                tm2 = time.perf_counter()
                obs_np, r, term, trunc, mask_np = env.step(actions)
                tm3 = time.perf_counter()
                spent["choosing actions"] += tm1 - tm0
                spent["past selves"] += tm2 - tm1
                spent["simulator"] += tm3 - tm2
                r = r[env.learner_rows]
                done = np.logical_or(term, trunc)[env.learner_rows]
                ret_acc = ret_acc * args.gamma + r
                ret_rms.update(ret_acc)
                ret_acc[done] = 0
                r_t = torch.from_numpy((r / (args.reward_scale or ret_rms.std)).astype(np.float32)).to(dev)
                if args.bootstrap_trunc:
                    # the arena reset on its time limit, not a death: the next observation belongs to a
                    # new arena, so stand in this state's own value for the one that was cut off
                    cut = torch.from_numpy(np.logical_and(trunc, np.logical_not(term))[env.learner_rows]).to(dev)
                    r_t = torch.where(cut, r_t + args.gamma * buf["val"][t].float(), r_t)
                buf["rew"][t] = r_t
                buf["done"][t] = torch.from_numpy(done.astype(np.float32)).to(dev)
            steps += T * N
            obs = torch.from_numpy(obs_np).to(dev)[L]
            masks = torch.from_numpy(mask_np).to(dev)[L]
            rew_b, val_b, done_b = buf["rew"], buf["val"], buf["done"]
            with torch.no_grad():
                with amp:
                    _, _, _, next_v = act(net, obs, masks)
                adv = torch.zeros_like(rew_b)
                last = torch.zeros(N, device=dev)
                for t in reversed(range(T)):
                    nv = next_v if t == T - 1 else val_b[t + 1]
                    nonterm = 1.0 - done_b[t]
                    delta = rew_b[t] + args.gamma * nv * nonterm - val_b[t]
                    last = delta + args.gamma * args.lam * nonterm * last
                    adv[t] = last
                ret = adv + val_b

            policy.train()
            tm_u = time.perf_counter()
            B = T * N
            fo, fm, fa = buf["obs"].reshape(B, -1), buf["mask"].reshape(B, -1), buf["act"].reshape(B, -1)
            flp, fadv, fret, fval = buf["logp"].reshape(B), adv.reshape(B), ret.reshape(B), val_b.reshape(B)
            mb = B // args.minibatches
            kls, clipfracs, gnorms, kicks = [], [], [], []
            for _ in range(args.epochs):
                perm = torch.randperm(B, device=dev)
                for k in range(args.minibatches):
                    idx = perm[k * mb:(k + 1) * mb]
                    with amp:
                        _, newlogp, ent, v = act(net, fo[idx], fm[idx], fa[idx])
                    ratio = (newlogp - flp[idx]).exp()
                    a_ = fadv[idx]
                    a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                    pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1 - args.clip, 1 + args.clip)).mean()
                    v_clip = fval[idx] + (v - fval[idx]).clamp(-args.clip, args.clip)
                    vl = 0.5 * torch.max((v - fret[idx]) ** 2, (v_clip - fret[idx]) ** 2).mean()
                    loss = pg + args.vf_coef * vl - args.ent_coef * ent.mean()
                    if teacher is not None:
                        sel = idx[fk[idx]]
                        if len(sel):
                            with torch.no_grad(), amp:
                                tl, _ = teacher(fo[sel])
                            with amp:
                                sl, _ = net(fo[sel])
                            tl = masked_logits([l.float() for l in tl], fm[sel])
                            sl = masked_logits([l.float() for l in sl], fm[sel])
                            kl = sum((torch.softmax(t_, -1) * (torch.log_softmax(t_, -1) - torch.log_softmax(s_, -1))).sum(-1)
                                     for h, t_, s_ in zip(ds.HEAD_NAMES, tl, sl) if h not in kick_skip).mean()
                            loss = loss + args.kick_coef * kl * len(sel) / len(idx)
                            kicks.append(float(kl))
                    opt.zero_grad()
                    loss.backward()
                    gnorms.append(float(nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)))
                    opt.step()
                    with torch.no_grad():
                        lr_ = newlogp - flp[idx]
                        kls.append(float(((ratio - 1) - lr_).mean()))
                        clipfracs.append(float(((ratio - 1).abs() > args.clip).float().mean()))

            if dev.type == "cuda":
                torch.cuda.synchronize()
            spent["weight updates"] += time.perf_counter() - tm_u
            by_group, beh = env.logs()
            for who in agg:
                agg[who].append([r for g in by_group.values() for r in g[who]])
                agg[who] = agg[who][-20:]
            gate_vals, gate_ok = gate.update(phase, by_group, env.beh_by_group, env.by_scenario)
            if it % args.log_every == 0:
                def mean(key, who):
                    return cur.weighted_mean([r for rows in agg[who] for r in rows], key)

                def spm(who):
                    return cur.score_per_min([r for rows in agg[who] for r in rows])
                now = time.time()
                wall = max(now - t_log, 1e-9)
                for k, v in spent.items():      # where the wall-clock time went since the last log point
                    m_time[f"perf/time_share.{k}"] = v / wall
                    spent[k] = 0.0
                m_time["perf/time_share.everything else"] = max(0.0, 1 - sum(m_time.values()))
                sps = (steps - s_log) / max(now - t_log, 1e-9)
                t_log, s_log = now, steps
                var_y = float(fret.var())
                ev = float(1 - (fret - fval).var() / var_y) if var_y > 0 else float("nan")
                with torch.no_grad():
                    lg_, _ = policy(fo[:4096])
                    head_ent = [float(torch.distributions.Categorical(logits=l).entropy().mean())
                                for l in masked_logits(lg_, fm[:4096])]
                m = {
                    "game/score_per_min.agent": spm("agents"),
                    "game/score_per_min.scripted bot": spm("bots"),
                    "game/peak_score.agent": mean("peak_score", "agents"),
                    "game/peak_score.scripted bot": mean("peak_score", "bots"),
                    "game/level_at_death.agent": mean("level", "agents"),
                    "game/level_at_death.scripted bot": mean("level", "bots"),
                    "game/life_seconds.agent": mean("life_ticks", "agents") / 25,
                    "game/life_seconds.scripted bot": mean("life_ticks", "bots") / 25,
                    "game/kills_per_life.agent": mean("kills", "agents"),
                    "game/kills_per_life.scripted bot": mean("kills", "bots"),
                    "game/return_per_life": mean("return", "agents"),
                    "ppo/approx_kl": float(np.mean(kls)),
                    "ppo/kick_kl": float(np.mean(kicks)) if kicks else float("nan"),
                    "ppo/clip_fraction": float(np.mean(clipfracs)),
                    "ppo/explained_variance": ev,
                    "ppo/policy_loss": pg.item(),
                    "ppo/value_loss": vl.item(),
                    "ppo/grad_norm": float(np.mean(gnorms)),
                    "ppo/learning_rate": opt.param_groups[0]["lr"],
                    "ppo/value_estimate": float(fval.mean()),
                    "ppo/reward_scale": ret_rms.std,
                    "entropy/total": ent.mean().item(),
                    "perf/steps_per_second": sps,
                    "curriculum/phase_number": cur.PHASE_ORDER.index(phase) + 1,
                    "curriculum/past_selves_in_pool": len(pool.candidates()),
                }
                m.update(m_time)
                m_time = {}
                for g, share in cur.group_shares(phase).items():
                    m[f"curriculum/share_of_learning_tanks.{cur.GROUP_TITLES[g]}"] = share
                for k, v in gate_vals.items():
                    m[f"curriculum/gate_progress.{k}"] = v     # 1.0 = this part of the gate is met
                # the same life statistics, split by arena type and by who drives the tank
                for g, rows in by_group.items():
                    for who, tag in (("agents", "agent"), ("opponents", "past self"), ("bots", "scripted bot")):
                        if not rows[who]:
                            continue
                        m[f"arena_{g}/score_per_min.{tag}"] = cur.score_per_min(rows[who])
                        m[f"arena_{g}/life_seconds.{tag}"] = cur.weighted_mean(rows[who], "life_ticks") / 25
                        m[f"arena_{g}/kills_per_life.{tag}"] = cur.weighted_mean(rows[who], "kills")
                        bg = env.beh_by_group[g][who]
                        if bg["life_ticks"] > 0:
                            m[f"arena_{g}/score_from_shapes_per_min.{tag}"] = bg["gain_shapes"] / bg["life_ticks"] * 1500
                with torch.no_grad():
                    m["behaviour/aim_at_target_share.agent"] = float((fa[:, 1] >= ds.N_AIM_DIRS).float().mean())
                for hname, he in zip(ds.HEAD_NAMES, head_ent):
                    m[f"entropy/by_head.{hname}"] = he
                for who, tag in (("agents", "agent"), ("opponents", "past self"), ("bots", "scripted bot")):
                    b = beh[who]
                    life = max(b["life_ticks"], 1.0)
                    if b["lives"] <= 0:
                        continue
                    m[f"behaviour/time_with_enemy_on_screen.{tag}"] = b["near_ticks"] / life
                    m[f"behaviour/time_firing.{tag}"] = b["fire_ticks"] / life
                    m[f"behaviour/time_moving.{tag}"] = b["move_ticks"] / life
                    m[f"behaviour/damage_dealt_per_min.{tag}"] = b["dmg_dealt"] / life * 1500
                    m[f"behaviour/damage_taken_per_min.{tag}"] = b["dmg_taken"] / life * 1500
                    gain = b["gain_shapes"] + b["gain_kills"]
                    m[f"behaviour/score_share_from_kills.{tag}"] = b["gain_kills"] / gain if gain > 0 else 0.0
                    # time spent close to another tank long after either last hurt the other
                    m[f"behaviour/truce_time.{tag}"] = b["peace_ticks"] / life
                b = beh["agents"]
                if b["lives"] > 0:
                    for cause, cnt in b["cause"].items():
                        m[f"behaviour/how_lives_end.{cause}"] = cnt / b["lives"]
                    for sname, pts in zip(ds.STAT_NAMES, b["stats"]):
                        m[f"build/stat_points_per_life.{sname}"] = pts / b["lives"]
                    m["build/unspent_stat_points"] = b["unspent"] / b["lives"]
                    for tid, cnt in enumerate(b["tanks"]):
                        if cnt / b["lives"] >= 0.02:
                            seen_tanks.add(tid)
                    for tid in sorted(seen_tanks):
                        m[f"build/tank_class_at_end_of_life.{ds.TANK_NAMES[tid]}"] = b["tanks"][tid] / b["lives"]
                run.metrics(steps, m)
                print(f"{steps / 1e6:7.2f}M steps {sps:8,.0f}/s | {phase} | score/min agent "
                      f"{m['game/score_per_min.agent']:6.0f} bot {m['game/score_per_min.scripted bot']:6.0f} | "
                      f"lvl {m['game/level_at_death.agent']:4.1f} | life {m['game/life_seconds.agent']:5.1f}s | "
                      f"kl {m['ppo/approx_kl']:.4f} | ent {m['entropy/total']:.2f}", flush=True)

            if steps >= next_ckpt:
                run.checkpoint(steps, policy.state_dict())
                pool.add(steps, policy.state_dict())
                next_ckpt += args.ckpt_every
            if steps >= next_resample:
                pool.resample()
                next_resample += args.pool_resample

            # phase changes: asked for through control.json, or the gate has held long enough
            want, why = None, None
            ctl = read_control(args.out)
            if ctl.get("t") != control_seen:
                control_seen = ctl.get("t")
                if ctl.get("phase") in cur.PHASES and ctl["phase"] != phase:
                    want, why = ctl["phase"], "set by hand"
            idx = cur.PHASE_ORDER.index(phase)
            if (want is None and gate_ok and not args.no_auto_advance and idx + 1 < len(cur.PHASE_ORDER)
                    and steps - phase_start >= args.min_phase_steps):
                want, why = cur.PHASE_ORDER[idx + 1], f"gate met: {cur.PHASES[phase]['gate']}"
            if want is not None:
                run.checkpoint(steps, policy.state_dict())      # the policy as it left the phase
                pool.add(steps, policy.state_dict())
                env.close()
                env, N, buf = open_phase(want, why)
                ret_acc = np.zeros(N)
                L, PR, PA, act_all = row_tensors()
                fk = kick_rows() if teacher is not None else None
                phase_start = steps
                agg = {"agents": [], "bots": []}
    except KeyboardInterrupt:
        print("stopping: saving a final checkpoint")
        run.checkpoint(steps, policy.state_dict())
        run.finish("stopped")
        return
    run.checkpoint(steps, policy.state_dict())
    run.finish("finished")
    print("saved", os.path.join(args.out, "policy.pt"))


if __name__ == "__main__":
    main()
