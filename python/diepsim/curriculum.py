"""The training curriculum: arena types, phases, and the pool of past selves.

Training never switches from one kind of arena to another. Every phase is a
*mix* of arena types, and moving to the next phase only changes the shares, so
earlier skills keep being practised.

    SCENARIOS   what one arena of each type looks like and who drives its tanks
    PHASES      the share of learning tanks each arena type gets in each phase
    MultiEnv    all the arenas of one phase behind a single step() call
    OpponentPool  frozen past versions of the policy that fill the "past self" slots

Tanks in an arena are driven by one of three controllers:
    learner     the network being trained; only these rows are used for learning
    past self   a frozen earlier checkpoint (no learning; gives the learner varied opponents)
    scripted    the simulator's built-in bots
"""
import contextlib
import os

import numpy as np
import torch

from . import ACTION_DIMS, MASK_SIZE, N_HEADS, OBS_SIZE, VecEnv, random_actions, step_many
from .policy import act, masked_logits, policy_from_state_dict

# Reward used everywhere, so value estimates carry over between arena types:
# change in log(1 + score/100), a death that costs the log score lost plus 0.5,
# and a kill bonus of 0.25 that is never worth more than dying would cost.
REWARD = dict(log_reward=1, w_score=1.0, score_scale=100.0, w_death=0.25, w_death_base=0.25, w_kill=0.25, w_hold=0.0)  # see docs/reward-tests.md

BUILD_TARGET = -1    # with scripted builds: the tank every life heads for (-1: a random one per life)

# learners / past selves / scripted bots per arena, and the simulator settings.
SCENARIOS = {
    "farm": dict(group="farm", learners=4, past=0, bots=2, bot_kind="farmer",
                 arena_size=4000.0, n_shapes=70, max_ticks=25 * 60 * 4, rand_level_frac=0.4),
    # duels: both tanks start within a few levels of each other, with shapes around, same reward
    "duel_self": dict(group="duel", learners=2, past=0, bots=0,
                      arena_size=2500.0, n_shapes=20, max_ticks=25 * 90, rand_level_frac=1.0, rand_level_spread=6),
    "duel_past": dict(group="duel", learners=1, past=1, bots=0,
                      arena_size=2500.0, n_shapes=20, max_ticks=25 * 90, rand_level_frac=1.0, rand_level_spread=6),
    "duel_bot": dict(group="duel", learners=1, past=0, bots=1, bot_kind="hunter",
                     arena_size=2500.0, n_shapes=20, max_ticks=25 * 90, rand_level_frac=1.0, rand_level_spread=6),
    "small_ffa": dict(group="small_ffa", learners=7, past=2, bots=1, bot_kind="mixed",
                      arena_size=5000.0, n_shapes=90, max_ticks=25 * 60 * 6, rand_level_frac=0.4),
    # the goal test's situation: a few learners who start small (and come back small after a death) among
    # frozen opponents that are always level 45, for longer than the other arenas
    "outclassed": dict(group="small_ffa", learners=3, past=6, bots=2, bot_kind="mixed", opp_level=45,
                       arena_size=5000.0, n_shapes=90, max_ticks=25 * 60 * 20, rand_level_frac=0.0),
    "ffa_16": dict(group="full_ffa", learners=11, past=3, bots=2, bot_kind="mixed",
                   arena_size=9000.0, n_shapes=250, max_ticks=25 * 60 * 10, rand_level_frac=0.4, max_entities=4096),
    "ffa_32": dict(group="full_ffa", learners=22, past=6, bots=4, bot_kind="mixed",
                   arena_size=14000.0, n_shapes=550, max_ticks=25 * 60 * 10, rand_level_frac=0.4, max_entities=6144),
    "ffa_48": dict(group="full_ffa", learners=34, past=9, bots=5, bot_kind="mixed",
                   arena_size=22300.0, n_shapes=1000, max_ticks=25 * 60 * 10, rand_level_frac=0.4, max_entities=8192),
    # the first minutes of a real match: everybody starts at level 1 and the match ends after six minutes
    "start_48": dict(group="full_ffa", learners=34, past=9, bots=5, bot_kind="mixed", opp_level=0,
                     arena_size=22300.0, n_shapes=1000, max_ticks=25 * 60 * 6, rand_level_frac=0.0, max_entities=8192),
    # hunters (learners, mostly starting at level 30 to 45) against level-45 copies of the agent they hunt
    "hunt": dict(group="full_ffa", learners=16, past=6, bots=4, bot_kind="mixed", opp_level=45,
                 arena_size=11000.0, n_shapes=350, max_ticks=25 * 60 * 10, rand_level_frac=0.7, rand_level_min=30,
                 max_entities=4096),
    # the same hunt closer to a real match: a larger map, and half the hunters start each life at level 1
    "hunt_wide": dict(group="full_ffa", learners=22, past=4, bots=6, bot_kind="mixed", opp_level=45,
                      arena_size=16000.0, n_shapes=650, max_ticks=25 * 60 * 10, rand_level_frac=0.5, max_entities=6144),
}
GROUPS = ["farm", "duel", "small_ffa", "full_ffa"]
GROUP_TITLES = {"farm": "farming", "duel": "duels", "small_ffa": "small free-for-all", "full_ffa": "full free-for-all"}

# Share of learning tanks per arena type. Builds are scripted until phase D.
PHASES = {
    "A-control": dict(
        about="Learn to move, aim and farm. Mostly farming arenas; a little fighting so it is not new later.",
        mix={"farm": 0.80, "duel_bot": 0.10, "small_ffa": 0.10}, scripted_builds=1,
        gate="matches the farmer bot on score from shapes per minute and on survival time in farming arenas"),
    "B-combat": dict(
        about="Learn to fight. Half duels (against itself, past selves and a hunter bot), plus small free-for-alls.",
        mix={"duel_self": 0.25, "duel_past": 0.17, "duel_bot": 0.08, "small_ffa": 0.30, "farm": 0.20}, scripted_builds=1,
        gate="in duels, wins 15% more fights than past selves and at least as many as the hunter bot (kills over deaths dealt)"),
    "C-ffa": dict(
        about="Free-for-all at every size, with duels and farming kept in the mix.",
        mix={"small_ffa": 0.50, "ffa_16": 0.10, "ffa_32": 0.10, "ffa_48": 0.10,
             "duel_self": 0.05, "duel_past": 0.03, "duel_bot": 0.02, "farm": 0.10}, scripted_builds=1,
        gate="evaluation rating stops rising and the truce measure stays near zero (advance by hand)"),
    "D-builds": dict(
        about="Same arenas as C, but the policy now picks its own stat points and tank upgrades.",
        mix={"small_ffa": 0.50, "ffa_16": 0.10, "ffa_32": 0.10, "ffa_48": 0.10,
             "duel_self": 0.05, "duel_past": 0.03, "duel_bot": 0.02, "farm": 0.10}, scripted_builds=0,
        gate="last phase of the original curriculum (advance by hand)"),
    "E-goal": dict(
        about="Built around the goal test: half the learners are small tanks among level-45 opponents.",
        mix={"outclassed": 0.50, "small_ffa": 0.15, "ffa_16": 0.10, "ffa_32": 0.05, "ffa_48": 0.05,
             "duel_self": 0.05, "duel_past": 0.03, "duel_bot": 0.02, "farm": 0.05}, scripted_builds=0,
        gate="last phase"),
    "F-fullmap": dict(
        about="Mostly full-size maps, so the agent has to go and find its fights.",
        mix={"ffa_48": 0.45, "ffa_32": 0.10, "ffa_16": 0.10, "outclassed": 0.15, "small_ffa": 0.05,
             "duel_self": 0.05, "duel_past": 0.03, "duel_bot": 0.02, "farm": 0.05}, scripted_builds=0,
        gate="last phase"),
    "G-score": dict(
        about="Only free-for-alls at the real density, most of them on the full-size map of the score test.",
        mix={"ffa_48": 0.80, "ffa_32": 0.15, "farm": 0.05}, scripted_builds=0,
        gate="last phase"),
    "G-builds": dict(
        about="G-score with a random scripted build every life, to learn which tanks can farm fastest.",
        mix={"ffa_48": 0.80, "ffa_32": 0.15, "farm": 0.05}, scripted_builds=1,
        gate="last phase"),
    "G-crowd": dict(
        about="G-score with a quarter of small, crowded arenas, where the agent cannot avoid fights.",
        mix={"ffa_48": 0.60, "ffa_32": 0.10, "small_ffa": 0.10, "outclassed": 0.15, "farm": 0.05}, scripted_builds=0,
        gate="last phase"),
    "G-start": dict(
        about="G-score with half of the matches cut to the first six minutes, for a faster climb to level 45.",
        mix={"ffa_48": 0.45, "start_48": 0.50, "farm": 0.05}, scripted_builds=0,
        gate="last phase"),
    "G-all": dict(
        about="Full-size matches, match starts and crowded arenas together.",
        mix={"ffa_48": 0.40, "start_48": 0.20, "small_ffa": 0.10, "outclassed": 0.25, "farm": 0.05}, scripted_builds=0,
        gate="last phase"),
    "G-small": dict(
        about="Only small crowded arenas: a specialist for close fights, to be copied into the main agent by distill.py.",
        mix={"outclassed": 0.70, "small_ffa": 0.30}, scripted_builds=0,
        gate="last phase"),
    "G-merge": dict(
        about="For distill.py with two teachers: most learners in crowded arenas, where a copy loses skill fastest.",
        mix={"ffa_48": 0.30, "start_48": 0.10, "outclassed": 0.50, "small_ffa": 0.10}, scripted_builds=0,
        gate="last phase"),
    "H-hunt": dict(
        about="Hunters that are only paid for killing one frozen agent (use --kill-agents-only 2 and --pool-fixed).",
        mix={"hunt": 1.0}, scripted_builds=0,
        gate="last phase"),
    "H-wide": dict(
        about="H-hunt on a larger map, with half the hunters starting each life at level 1.",
        mix={"hunt_wide": 0.7, "hunt": 0.3}, scripted_builds=0,
        gate="last phase"),
}
PHASE_ORDER = list(PHASES)


def scenario_config(name, scripted_builds=1, frameskip=4):
    """Simulator settings for one arena of this type (keyword arguments for VecEnv)."""
    sc = SCENARIOS[name]
    cfg = {k: v for k, v in sc.items() if k not in ("group", "learners", "past", "bots", "opp_level")}
    cfg.update(REWARD, build_target=BUILD_TARGET)
    cfg.update(n_agents=sc["learners"] + sc["past"], n_bots=sc["bots"], frameskip=frameskip,
               scripted_builds=scripted_builds)
    return cfg


def phase_env_flags(phase):
    """Settings a policy trained in this phase expects wherever it is run (viewer, evaluation)."""
    return dict(scripted_builds=PHASES[phase]["scripted_builds"])


def group_shares(phase):
    out = {g: 0.0 for g in GROUPS}
    for name, w in PHASES[phase]["mix"].items():
        out[SCENARIOS[name]["group"]] += w
    return out


class MultiEnv:
    """All arenas of one phase. Rows are every agent slot of every arena, in a fixed order.

    learner_rows   indexes of rows driven by the learner
    past_rows      indexes of rows driven by past selves, with past_arena giving a global
                   arena number for each (all past-self tanks in one arena share an opponent)
    """

    def __init__(self, phase, agents=768, threads=4, seed=1, frameskip=4, opp_min_level=0,
                 kill_agents_only=0, ffa_time=1.0):
        self.phase, self.threads = phase, threads
        ph = PHASES[phase]
        self.parts = []
        learner, past, past_arena = [], [], []
        row, arena0 = 0, 0
        for k, (name, share) in enumerate(ph["mix"].items()):
            sc = SCENARIOS[name]
            n_arenas = max(1, int(round(share * agents / sc["learners"])))
            cfg = scenario_config(name, ph["scripted_builds"], frameskip)
            if sc["group"] in ("small_ffa", "full_ffa"):
                cfg["max_ticks"] = int(cfg["max_ticks"] * ffa_time)
            env = VecEnv(n_envs=n_arenas, threads=min(threads, n_arenas), seed=seed + 1009 * k, **cfg)
            env.set_kill_agents_only(kill_agents_only)
            na = env.n_agents
            env.set_groups([0] * sc["learners"] + [1] * sc["past"])
            if sc["group"] in ("small_ffa", "full_ffa"):     # duels keep their matched levels
                env.set_opponent_level(sc.get("opp_level", opp_min_level))
            for a in range(n_arenas):
                base = row + a * na
                learner.extend(range(base, base + sc["learners"]))
                past.extend(range(base + sc["learners"], base + na))
                past_arena.extend([arena0 + a] * sc["past"])
            self.parts.append(dict(name=name, group=sc["group"], env=env, lo=row, hi=row + n_arenas * na,
                                   arenas=n_arenas, learners=n_arenas * sc["learners"]))
            row += n_arenas * na
            arena0 += n_arenas
        self.n_rows = row
        self.learner_rows = np.array(learner, dtype=np.int64)
        self.past_rows = np.array(past, dtype=np.int64)
        self.past_arena = np.array(past_arena, dtype=np.int64)
        self.obs = np.zeros((row, OBS_SIZE), dtype=np.float32)
        self.masks = np.zeros((row, MASK_SIZE), dtype=np.uint8)
        self.rewards = np.zeros(row, dtype=np.float32)
        self.terminals = np.zeros(row, dtype=np.uint8)
        self.truncations = np.zeros(row, dtype=np.uint8)
        self.seed = seed

    def _gather(self):
        for p in self.parts:
            e = p["env"]
            self.obs[p["lo"]:p["hi"]] = e.observations
            self.masks[p["lo"]:p["hi"]] = e.masks
            self.rewards[p["lo"]:p["hi"]] = e.rewards
            self.terminals[p["lo"]:p["hi"]] = e.terminals
            self.truncations[p["lo"]:p["hi"]] = e.truncations

    def reset(self):
        for k, p in enumerate(self.parts):
            p["env"].reset(seed=self.seed + 1009 * k)
        self._gather()
        return self.obs, self.masks

    def step(self, actions):
        for p in self.parts:
            np.copyto(p["env"].actions, actions[p["lo"]:p["hi"]])
        step_many([p["env"] for p in self.parts], self.threads)
        self._gather()
        return self.obs, self.rewards, self.terminals, self.truncations, self.masks

    def logs(self):
        """Per arena group: {'agents': ..., 'opponents': ..., 'bots': ...} life statistics since the last
        call, as (lives-weighted) sums that `merge_logs` can average, plus behaviour totals for all learners."""
        by_group = {}
        beh = None
        self.beh_by_group = {}      # behaviour totals per arena group, from the same call
        self.by_scenario = {}       # the same life statistics per scenario (duel_past, duel_bot, ...)
        for p in self.parts:
            lg = p["env"].log()
            g = by_group.setdefault(p["group"], {w: [] for w in ("agents", "opponents", "bots")})
            sc = self.by_scenario.setdefault(p["name"], {w: [] for w in ("agents", "opponents", "bots")})
            for who in g:
                if lg[who]["lives"] > 0:
                    g[who].append(lg[who])
                    sc[who].append(lg[who])
            b = p["env"].behaviour()
            beh = b if beh is None else _add_beh(beh, b)
            self.beh_by_group[p["group"]] = b if p["group"] not in self.beh_by_group else _add_beh(self.beh_by_group[p["group"]], b)
        return by_group, beh

    def describe(self):
        return [dict(scenario=p["name"], group=p["group"], arenas=p["arenas"], learners=p["learners"]) for p in self.parts]

    def close(self):
        for p in self.parts:
            p["env"].close()


def _add_beh(a, b):
    out = {}
    for who in a:
        x, y = a[who], b[who]
        d = {}
        for k, v in x.items():
            if isinstance(v, dict):
                d[k] = {kk: vv + y[k][kk] for kk, vv in v.items()}
            elif isinstance(v, list):
                d[k] = [p + q for p, q in zip(v, y[k])]
            else:
                d[k] = v + y[k]
        out[who] = d
    return out


def weighted_mean(rows, key):
    """Mean of a per-life statistic over several log() results, weighted by lives."""
    w = sum(r["lives"] for r in rows)
    return sum(r[key] * r["lives"] for r in rows) / w if w else float("nan")


def total(rows, key):
    """Sum of a per-life statistic over several log() results (e.g. total kills)."""
    return sum(r[key] * r["lives"] for r in rows)


def score_per_min(rows):
    """Score gained per minute alive over several log() results (weighted by time alive)."""
    t = sum(r["life_ticks"] * r["lives"] for r in rows)
    return sum(r["score_per_min"] * r["life_ticks"] * r["lives"] for r in rows) / t if t else float("nan")


class OpponentPool:
    """Frozen past versions of the policy.

    Holds the most recent `size` checkpoints plus the first one (an anchor that never drops
    out, so forgetting how to beat an early version costs reward). With fame_every > 0 it also
    keeps a "hall of fame": the first checkpoint in every block of fame_every steps, never
    dropped, so the pool spans the whole run instead of only its recent past. `active` is the
    handful currently placed in arenas; `resample` picks a new handful.
    """

    def __init__(self, size=16, n_active=4, seed=0, device="cpu", fame_every=0, fixed=()):
        self.size, self.n_active, self.device = size, n_active, torch.device(device)
        self.fame_every = fame_every
        # Fixed opponents (e.g. an aggressive earlier policy): always active, never dropped.
        self.fixed = [(-1 - k, self._freeze(torch.load(f, map_location="cpu"))) for k, f in enumerate(fixed)]
        self.fame = {}             # step block -> (step, Policy)
        self.members = []          # (step, Policy), oldest first
        self.anchor = None
        self.active = []           # (step, Policy)
        self.rng = np.random.default_rng(seed)

    def _freeze(self, state_dict):
        pol = policy_from_state_dict({k: v.detach().clone() for k, v in state_dict.items()}, self.device)
        pol.eval()
        for p in pol.parameters():
            p.requires_grad_(False)
        return pol

    def add(self, step, state_dict):
        entry = (int(step), self._freeze(state_dict))
        if self.anchor is None:
            self.anchor = entry
        if self.fame_every > 0 and int(step) // self.fame_every not in self.fame:
            self.fame[int(step) // self.fame_every] = entry
        self.members.append(entry)
        if len(self.members) > self.size:
            self.members.pop(0)
        if not self.active:
            self.resample()

    def load_dir(self, ckpt_dir):
        """Refill from a run's checkpoints folder (used when resuming)."""
        files = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("step_") and f.endswith(".pt")) \
            if os.path.isdir(ckpt_dir) else []
        keep = files[:1] + [f for f in files[-self.size:] if f not in files[:1]]
        if self.fame_every > 0:     # first checkpoint of every block, then the recent ones
            first, seen = [], set()
            for f in files:
                b = int(f[5:-3]) // self.fame_every
                if b not in seen:
                    seen.add(b)
                    first.append(f)
            keep = first + [f for f in keep if f not in first]
            keep.sort(key=lambda f: int(f[5:-3]))
        for f in keep:
            self.add(int(f[5:-3]), torch.load(os.path.join(ckpt_dir, f), map_location="cpu"))

    def candidates(self):
        out = list(self.members)
        if self.anchor is not None and all(s != self.anchor[0] for s, _ in out):
            out.insert(0, self.anchor)
        for e in self.fame.values():
            if all(s != e[0] for s, _ in out):
                out.append(e)
        return sorted(out, key=lambda e: e[0])

    def resample(self):
        c = self.candidates()
        if not c:
            self.active = list(self.fixed)
            return
        n = max(self.n_active - len(self.fixed), 0)
        idx = self.rng.choice(len(c), size=n, replace=len(c) < n)
        self.active = list(self.fixed) + [c[i] for i in idx]

    def act(self, obs, masks, past_rows, past_arena, out):
        """Fill out[past_rows] with actions from the active past selves (random if the pool is empty)."""
        if len(past_rows) == 0:
            return
        if not self.active:
            out[past_rows] = random_actions(masks[past_rows], self.rng)
            return
        slot = past_arena % len(self.active)
        for k, (_, pol) in enumerate(self.active):
            rows = past_rows[slot == k]
            if len(rows) == 0:
                continue
            with torch.no_grad():
                logits, _ = pol(torch.from_numpy(obs[rows]).to(self.device))
                logits = masked_logits([l.float() for l in logits], torch.from_numpy(masks[rows]).to(self.device))
                a = torch.stack([torch.distributions.Categorical(logits=l).sample() for l in logits], 1)
            out[rows] = a.cpu().numpy()


def _pool_act_t(self, obs, masks, past_rows, past_arena, out, amp=None):
    """As act(), but everything stays on the training device: obs and masks are tensors for all
    rows, past_rows / past_arena are index tensors, and actions are written into the tensor `out`."""
    if len(past_rows) == 0:
        return
    if not self.active:
        dims = torch.tensor(ACTION_DIMS, device=out.device)
        a = (torch.rand((len(past_rows), N_HEADS), device=out.device) * dims).long()
        a[:, 5:] = 0                      # no stat or upgrade choices from a random opponent
        out[past_rows] = a
        return
    # One batched pass per network size among the active past selves: the weights of one size are stacked
    # and the network is vmapped over them, with each one's rows padded to the same count.
    key = (id(past_rows), tuple(st for st, _ in self.active))
    if getattr(self, "_batch_key", None) != key:
        from torch.func import stack_module_state
        slot = past_arena % len(self.active)
        sizes = {}
        for k, (_, pol) in enumerate(self.active):
            rows = past_rows[slot == k]
            if len(rows):
                sizes.setdefault(tuple(sorted(pol.config.items())), []).append((pol, rows))
        self._batches = []
        for members in sizes.values():
            K, M = len(members), max(len(rows) for _, rows in members)
            idx = torch.zeros((K, M), dtype=torch.long, device=out.device)
            valid = torch.zeros((K, M), dtype=torch.bool, device=out.device)
            for k, (_, rows) in enumerate(members):
                idx[k, :len(rows)] = rows
                idx[k, len(rows):] = past_rows[0]
                valid[k, :len(rows)] = True
            params, buffers = stack_module_state([pol for pol, _ in members])
            self._batches.append((idx, valid, params, buffers, members[0][0]))
        self._batch_key = key
    from torch.func import functional_call, vmap
    for idx, valid, params, buffers, base in self._batches:
        K, M = idx.shape
        with torch.no_grad():
            with amp if amp is not None else contextlib.nullcontext():
                logits, _ = vmap(lambda p, b, x: functional_call(base, (p, b), (x,)))(params, buffers, obs[idx])
            logits = masked_logits([l.float().reshape(K * M, -1) for l in logits], masks[idx].reshape(K * M, -1))
            a = torch.stack([(torch.log_softmax(l, -1) - torch.log(-torch.log(torch.rand_like(l).clamp_min(1e-20)))).argmax(-1)
                             for l in logits], 1)
        v = valid.reshape(-1)
        out[idx.reshape(-1)[v]] = a[v]


OpponentPool.act_t = _pool_act_t


def new_actions(n_rows):
    return np.zeros((n_rows, N_HEADS), dtype=np.int32)
