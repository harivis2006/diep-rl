# Build the simulator, then outplay humans

The route with the strongest evidence is to write your own fast headless diep.io simulator in C, train a small recurrent policy with PPO against a mixed population of current, past, scripted and specialist opponents, and measure it against consenting humans on a self-hosted diepcustom server running the real-style client. Pure AlphaGo-style self-play is the wrong template: no real-time, partially observable, many-player game has been beaten with tree search, and latest-versus-latest self-play is known to cycle and collapse. Nobody has published a learned diep.io agent with any measured result against humans, and no reusable RL environment for the game exists, so a project that reports reproducible numbers would be the first. The compute fits comfortably inside a $1k cloud budget, because a C simulator makes billions of steps cost tens of dollars; the scarce resource is your engineering time, which I estimate at four to seven months. Two limits need stating up front. First, "beat any human" is not a guarantee anyone can give in a many-player free-for-all: there is no unexploitability result for such games, and even OpenAI Five lost to 29 teams. Second, diep.io's rules page, added in October 2026, makes every kind of bot a permanent-ban offence and states no exemption for sandbox or custom lobbies. You asked for public-server play to be covered and said you accept the ban risk; this plan leaves public-server deployment out, because doing it would require defeating the game's anti-cheat and would put a program in lobbies with players who never agreed to face one, and it therefore contains no guidance on getting past anti-cheat, Turnstile, proof-of-work or bot detection. Human evaluation happens on your own server instead.

Throughout, claims are marked by evidence level. **Verified** means the researchers read it on a primary page. **Estimate** means a number extrapolated from related work. **Untested synthesis** means a design assembled from parts that each worked elsewhere but have never been combined for diep.io.

## Nobody has shown a learned diep.io agent that works

**No paper, thesis or preprint on reinforcement learning for diep.io was found** (verified by search; Reddit and YouTube are poorly indexed, so absence there is weak evidence). What exists is a handful of zero-star hobby repositories. The most complete is autoDiep, a PPO self-play project in the author's own Python "diep-style" game rather than diep.io itself. Its best reported run averaged place 4.21 of 10 against nine scripted bots, and its stated target of 3.0 is not reported as reached ([autoDiep](https://github.com/natephunt/autoDiep)). Two other repositories contain DQN code or an empty training script with no results ([Diep-io-Bot](https://github.com/f26401004/Diep-io-Bot), [diep-ai](https://github.com/cosyntxd/diep-ai)). The only learning project ever wired to the real client is a 2017 NEAT script using screen capture and OCR, with only the movement outputs active and nothing reported ([diep_learning](https://raw.githubusercontent.com/rohittavare/diep_learning/master/code.py)).

autoDiep's documented failures are the most useful prior art for this exact genre. Its agents learned to hide rather than fight, two mutually hiding bots could both count as winners, scripted bots proved too weak to benchmark FFA, and picking the best of many noisy checkpoint scores turned out optimistically biased ([autoDiep](https://github.com/natephunt/autoDiep)). Each of those is designed against in the plan below.

The neighbouring literature points the same way. In agar.io, deep RL beat a greedy bot at pellet collection, but in the fighting scenario "all algorithms fail to outperform this bot" ([Wiehe et al. 2018](https://arxiv.org/abs/1809.05763)). The 2025–2026 AgarCL benchmark found that DQN, PPO and SAC still struggle on the full non-episodic game ([AgarCL](https://arxiv.org/abs/2505.18347)). Farming is the easy part; combat is where learned agents have failed. Diep.io adds projectile dodging, lead-aiming, heterogeneous classes and stat allocation, none of which that work addresses.

Scripted tooling for the live game is mature for farming and thin for combat. No public bot documents measured dodging or PvP performance, which is where a learned agent would add something. Human records are a poor benchmark: the community archive's top scores of roughly 6.1–6.2 million, mostly Overlord, are multi-hour runs, and the researchers could only see them in search snippets because the archive itself would not load ([WRA top 100](https://wra.spade-squad.com/top100), unverified).

## One faithful replica exists, and no usable RL environment

**diepcustom is the only open clone that reimplements diep.io's actual entity model, wire protocol, tank definitions and reverse-engineered physics** (verified). Everything else is an arras.io server with different balance, a loose "inspired-by" game, or abandoned.

| Project | What it is | Licence | Status (12 Dec 2026) | Use in this plan |
|---|---|---|---|---|
| [diepcustom](https://github.com/ABCxFF/diepcustom) | TypeScript reimplementation of the diep.io backend; ships a matching client | AGPL-3.0 | Active, 235 commits | Behaviour reference and human-evaluation server |
| [diepindepth](https://github.com/ABCxFF/diepindepth) | Reverse-engineering docs: physics, stats, protocol | Apache-2.0 | No longer actively worked on | Source of constants for your own simulator |
| [open-source-arras](https://github.com/open-source-arras/open-source-arras) | arras.io private server | MIT | Active beta | None; a different game |
| [polyfight](https://github.com/Altanis/polyfight) | Rust diep clone with 1v1 and ELO | No licence | Dormant since mid-2025 | Reading only; not legally reusable |
| [autoDiep](https://github.com/natephunt/autoDiep) | Python PPO self-play in a home-made game | No licence | Days old | Design ideas only |
| [PufferLib](https://github.com/PufferAI/PufferLib) | C environment suite and PPO trainer | MIT | Active | Simulator template and trainer |

diepcustom runs at 25 ticks per second, caps players at level 45, defines 53 tanks, and implements FFA, team modes, bosses and shape spawning ([config.ts](https://github.com/ABCxFF/diepcustom/blob/main/src/config.ts), [TankDefinitions.json](https://github.com/ABCxFF/diepcustom/blob/main/src/Const/TankDefinitions.json)). Its stat and movement formulas match the independently documented values in diepindepth, such as 10% velocity loss per tick and max health of 50 + 2(L−1) + 20P ([physics notes](https://github.com/ABCxFF/diepindepth/blob/main/physics/README.txt), [stats](https://github.com/ABCxFF/diepindepth/blob/main/extras/stats.md)).

It has three limits. Its loop is a wall-clock `setInterval` that only ticks when a client is connected, so it is not a fast training environment as shipped ([Game.ts](https://github.com/ABCxFF/diepcustom/blob/main/src/Game.ts)); no throughput figure is published. It is pinned to one older client build, so it replicates classic diep.io rather than the late-2026 live game with its Tank Editor, auras and Celestials mode. And no source measures how closely its bullet penetration, knockback or shape-spawn distributions match the real game.

**No packaged Gym, PettingZoo, PufferLib or JAX environment for diep.io exists** (verified: GitHub searches for the obvious terms return zero repositories). One attempt to add a deterministic C++ RL core to diepcustom was closed unmerged in June 2026, and that fork is no longer public ([PR #196](https://github.com/ABCxFF/diepcustom/pull/196)). The recommendation follows: write a new simulator under your own licence, taking constants from the Apache-licensed diepindepth docs and using diepcustom as a parity oracle rather than copying its code. AGPL attaches to any port of diepcustom's code that you distribute or serve over a network.

## What the game's rules say, and why public servers are out

The live game is owned by 3AM Experiences and under heavy development ([Wikipedia](https://en.wikipedia.org/wiki/Diep.io)). On 6 October 2026 it added an in-game rules page, which the researchers read directly on 12 December 2026 ([diep.io](https://diep.io)). Its content is plain.

**Bots are a permanent ban.** The rule covers "tanks run by a program instead of a player", and says every kind counts, including farmbots, automated farming and aimbots. Blocking or tampering with the anti-cheat is a separate permanent ban, as is multiboxing. Any other script that "presses keys, moves, aims or fires for you" earns escalating bans. The preamble says that just having such a tool installed and running can be punished even when it is not in use.

**No exemption is stated for sandbox or custom lobbies.** Sandbox now holds you and one friend and carries the full admin panel, including built-in bot tanks, but the rules page carves out nothing for programmatic agents there. It directs uncertain cases to the official Discord. A third-party script author reports that the server sends an anti-cheat script and that accounts or networks can be banned ([Diep-Client](https://github.com/middleclicker/Diep-Client)). The formal Terms of Service text could not be retrieved, so any further clause is unknown.

The game also runs layered anti-automation checks, documented historically in diepindepth and visible in the current page source. This report records that they exist and goes no further. Public-server deployment is left out of the plan for that reason: it cannot be done without defeating those checks, it breaks a rule whose penalty the operator has made explicit, and the cost falls on other players as well as on your account. The Rocket League community saw this when its Nexto bot was used to cheat in ranked play ([PC Gamer](https://www.pcgamer.com/uh-oh-people-are-now-using-a-machine-learning-bot-to-cheat-in-rocket-league)).

The real game would be useless for training anyway. It advances at about 25 decisions per second per instance, roughly 90,000 steps an hour, which is four to six orders of magnitude slower than a C simulator (estimate).

**The recommended human-evaluation route is a self-hosted diepcustom server with its bundled client and invited players who know they are facing an agent.** It uses the same wire protocol and rendering pipeline as classic diep.io, carries no rules exposure, and lets you record everything. If you want a result on the official service, the only clean path is written permission from the developers, which the rules page itself invites you to ask for.

## PPO with an opponent population beats AlphaGo-style self-play

AlphaGo's recipe pairs self-play with tree search in a two-player, perfect-information, turn-based game. Diep.io FFA is none of those. Every human-level result in a real-time, partially observable, multi-agent video game used model-free actor-critic learning with a recurrent policy, shaped rewards and an opponent population: OpenAI Five and Hide-and-Seek with PPO, DeepMind's Quake agents with IMPALA, the Honor of Kings system, Rocket League bots and the Neural MMO winners ([OpenAI Five](https://arxiv.org/abs/1912.06680), [FTW](https://ar5iv.labs.arxiv.org/html/1807.01281), [JueWu](https://arxiv.org/abs/2011.12692), [Neural MMO 2023](https://arxiv.org/html/2508.12524v1)). Search appears only in turn-based games or in discrete out-of-game choices such as hero drafting. Model-based methods buy sample efficiency, which is worth little when you own a simulator that produces a million steps a second (untested reasoning, not a cited result).

Naive latest-versus-latest self-play has documented failure modes: it cycles in non-transitive games and settles in local optima ([self-play survey](https://arxiv.org/html/2408.01072v4)). The fixes form a cost ladder.

| Method | Evidence | Cost | Verdict for this project |
|---|---|---|---|
| Latest-vs-latest self-play | Cycles and collapses; autoDiep's hiding equilibrium | Lowest | Do not use alone |
| Past-checkpoint pool (80% latest, 20% older) | OpenAI Five | Low | Start here |
| Scripted and reward-variant opponents in every arena | FTW and Neural MMO population results | Low | Add from day one |
| Prioritised sampling and exploiters | AlphaStar; exploiters degrade late in training | Medium | Add if cross-play shows cycling |
| Full league or PSRO | StarCraft-scale; guarantees only for two-player zero-sum | Very high | Out of budget and unnecessary |
| MCTS or MuZero for control | No real-time multiplayer result | High | Avoid |

The many-player setting changes what "optimal" means. In two-player zero-sum games a Nash strategy is safe against anyone; "no such guarantee exists for multiplayer games" ([MacQueen & Wright](https://arxiv.org/abs/2310.11518)). The practical objective is therefore to maximise score against the distribution of opponents you will actually meet, and to evaluate empirically. Two FFA-specific hazards follow. Copies of one shared policy can learn tacit non-aggression, which humans then break; and kingmaking makes single results noisy. Filling each arena with heterogeneous policies addresses the first, and large evaluation samples address the second (both by analogy; no study quantifies collusion in a real-time FFA arena).

The best-evidenced route to robustness against human habits is anchoring to human data, as AlphaStar and the Diplomacy agents did ([Diplodocus](https://arxiv.org/pdf/2210.05492)). Diep.io has no replay corpus, so population diversity is the fallback, with human play on your own server as a later source of data.

The small-budget precedent is strong. The top Neural MMO 2023 entry scored about four times the baseline after eight hours on one RTX 4090, and every top-five team kept PPO and won through input normalisation, reward shaping, action masking and an LSTM rather than architecture changes ([Neural MMO 2023](https://arxiv.org/html/2508.12524v1)).

## The plan: six phases from simulator to human trials

The whole design below is untested synthesis. Each component is proven somewhere; the combination has never been run on diep.io.

### Phase 0: stand up the reference and the parity harness

Run diepcustom locally, play it, and build a tool that feeds recorded input sequences to it and logs entity trajectories. These golden traces become the acceptance test for your simulator. The Rocket League transfer study shows why this comes first: precise skills failed catastrophically when a single physics constant was off, while coarse skills transferred ([Pleines et al. 2022](https://ar5iv.labs.arxiv.org/html/2205.05061)).

### Phase 1: write a C simulator of classic FFA

Write a single-threaded C core in the PufferLib Ocean style: circle collisions on a spatial hash, shapes, bullets, drones, traps, levelling to 45, stat points, and the class tree. Ocean environments simulate at over a million steps per second per core, and about half that code came from contributors with no prior RL experience ([PufferLib 2.0](https://rlj.cs.umass.edu/2025/papers/RLJ_RLC_2025_151.pdf)). JAX is a poor fit because it requires static shapes and its authors note difficulty with variable agent counts ([JaxMARL](https://arxiv.org/html/2311.10090v5)). A reasonable target is 100,000 to 1,000,000 agent-steps per second per core (estimate; no benchmark exists for a diep-like workload). Start with a handful of classes covering the main archetypes and widen later. Record seed plus action stream so any episode replays deterministically, and build the viewer from the same code.

### Phase 2: observation, action and network design

Give the agent only what a human sees. The server sends entities inside a camera rectangle that depends on level and tank; the diepcustom formula is `0.55 × fieldFactor / 1.01^((level−1)/2)` ([Camera.ts](https://github.com/ABCxFF/diepcustom/blob/main/src/Native/Camera.ts)). The observation is a self vector plus padded lists of the nearest visible tanks, bullets and shapes, each with egocentric position, relative velocity, size, health and type, plus the leaderboard and minimap information a player has. The critic sees full state during training; Hide-and-Seek found that an omniscient value function was critical ([Baker et al.](https://ar5iv.labs.arxiv.org/html/1909.07528)).

Actions are factored discrete heads: nine-way movement, 32 to 64 aim bins with a fine-offset head for sniping classes, fire, secondary fire, and masked low-frequency heads for stat and class upgrades. Decide every four ticks, about 6 Hz. Build in human-comparable limits from the start: an observation delay giving 150–250 ms total reaction time and a cap on aim slew rate. OpenAI Five reacted in 217 ms on average, and DeepMind's Quake agents stayed ahead of humans even with 375 ms of added delay ([OpenAI Five](https://arxiv.org/pdf/1912.06680), [FTW](https://ar5iv.labs.arxiv.org/html/1807.01281)), so the handicap costs little and makes the result defensible.

The network is per-type entity MLPs, max or mean pooling, a recurrent core and the heads, at roughly 0.5 to 5 million parameters. Move to masked self-attention only if pooling plateaus; the Neural MMO co-winner found transformers gave no significant gain ([Neural MMO 2023](https://arxiv.org/html/2508.12524v1)).

### Phase 3: training curriculum and opponent population

Train with PufferLib's PPO, shared parameters, very large batches, and a discount of 0.995 to 0.999. At 6 Hz a discount of 0.99 sees only about 16 seconds ahead, too short for levelling. Stage one is farming and survival against scripted bots, with a gate: the agent must beat a nearest-shape farmer on XP per minute. Stage two is the scripted ladder, from random movement through predictive-aim farmers to chasers and rammers. Stage three is population play. Each arena holds a majority of the current policy, about 20% past checkpoints following OpenAI Five's ratio, a few scripted bots, and reward variants tuned aggressive, defensive and farming. Samples from frozen opponents are masked out of the loss. No source gives a tested mix ratio for many-player arenas, so treat these numbers as a starting point for a sweep.

Reward is per-agent score gain plus a kill bonus and a death penalty, with potential-based health shaping. Watch farming-versus-hunting time and damage sources continuously, because passive farming and hiding are the known degenerate outcomes. Tune reward weights by sweep or population selection against the true objective rather than by hand, as the Quake agents did.

Handle builds in two steps. A build is 33 points over eight stats plus a class path (the 33-point figure is from a community wiki snippet, unverified). Let PPO choose end-to-end first. If class coverage stalls, sample a target build per episode and condition the policy on it; if that stalls, train class specialists and distil them, the curriculum that converged for Honor of Kings where direct self-play did not ([JueWu](https://ar5iv.labs.arxiv.org/html/2011.12692)). Add exploiters only if the cross-play matrix shows cycling.

### Phase 4: evaluation and strategy insight

Keep a frozen gauntlet of checkpoints, scripted bots and specialists. Rank by placement and score across thousands of fixed-seed arenas with a multiplayer rating, and report score per minute, survival time, kills and deaths with confidence intervals. Re-evaluate any selected checkpoint on fresh seeds and run several training seeds; Neural MMO found seed search raised scores without raising ability. Scores against scripted bots understate and misstate strength, so the unseen-opponent gauntlet is the number that matters.

Strategy insight comes from four instruments. A score predictor fitted over build-conditioned episodes ranks builds, the analogue of the Honor of Kings draft model. A cross-play matrix between class specialists exposes counters and rock-paper-scissors structure. Evolved reward weights show what the agents came to value. Behaviour statistics over training show engagement ranges, target choice and when to farm or hunt. These findings describe your simulator's classic rule set and need re-checking before anyone treats them as true of the live game.

### Phase 5: transfer to the real client on your own server

Bridge the policy to your diepcustom server, first by injecting inputs server-side and then through the bundled client in a browser you automate, so the agent experiences real rendering and network timing. Before that, train with randomised action delay, observation jitter and a few percent of noise on physics constants. Then invite players who know they are facing an agent, across a range of skill, and play many FFA sessions with the reaction limits on. If you modify diepcustom and serve it to others, AGPL requires you to offer them the modified source. This phase yields the first human-versus-agent measurement for the game, and recorded human games can later anchor training.

### Budget, timeline and risks

A rented RTX 5090 had a median price of $0.67 per hour on 10 December 2026 ([GetDeploying](https://getdeploying.com/gpus/nvidia-rtx-5090)). Everything else in this table is an estimate.

| Phase | Solo effort | Cloud spend |
|---|---|---|
| 0. Reference and parity harness | 1–2 weeks | $0 |
| 1. C simulator | 5–8 weeks | $0–20 |
| 2. Interface and network | 1–2 weeks | $10–30 |
| 3. Curriculum, sweeps, population training | 6–10 weeks | $300–500 |
| 4. Evaluation and insight runs | 2–3 weeks | $50–150 |
| 5. Transfer and human trials | 3–4 weeks | $20–50 server hosting |
| Total | 4–7 months | $400–750, leaving a reserve |

At an assumed 500,000 agent-steps per second, 10 billion steps take about six hours and cost about $4, and 100 billion take about 56 hours and cost about $37. The only step-count brackets in the literature are 1 billion for Rocket League community bots and 640 billion for Neural MMO 3 on six RTX 4090s, and neither was benchmarked against expert humans in an FFA arena. Check the CPU allocation on any rental, because the simulator wants 16 to 32 fast cores.

The main risks, in rough order of likelihood, are these. The simulator takes longer than planned or drifts from the reference; parity tests are the control. Self-play settles into hiding, passivity or non-aggression; heterogeneous arenas and behaviour metrics are the control. Combat never surpasses scripted opponents, as happened in agar.io; the staged ladder with gates makes that visible early. The agent wins in simulation and loses to humans who find a hole, as 29 teams did against OpenAI Five; exploiters and human trials are the control, and "beats most invited players" is the honest claim available. Finally, the result is about classic diep.io on a clone. The live game has diverged, and whether its core formulas are unchanged is unverified.

### Decisions that remain open for you

The first is how you define success now that public lobbies are out: a win rate against invited players on your server, a time-to-top-of-leaderboard measure, or something else. The second is whether to ask the diep.io developers on their Discord for written permission to run an agent in a private sandbox, which is the only route to a result on the official service. The third is fidelity target: classic diepcustom rules only, or added effort to track features of the 2026 game. The fourth is class scope for the first version: one strong class, a handful of archetypes, or the whole tree. The fifth is licensing: an independent simulator under a licence you choose, or a faster start by porting diepcustom code and accepting AGPL. The sixth is how hard to handicap the agent, since reaction delay and aim-speed caps decide whether a win reads as skill or as machine reflexes. The seventh is where human testers come from and what they are told. The eighth is whether to rent compute throughout or develop locally and rent only for sweeps and long runs.

## Conclusion

The research changes the shape of the problem. The question was framed as a choice of training algorithm, but the algorithm is the settled part: PPO with a recurrent policy and a mixed opponent population has every relevant precedent behind it, and a thousand dollars buys far more steps than the project will need. The unsettled parts are the simulator's fidelity and the meaning of the result. A faithful, fast, permissively licensed diep simulator does not exist, so building one is both the main cost and the main contribution, and it would be useful to others whatever your agent achieves.

On the result: a policy that tops a self-hosted server full of informed human players, under human reaction limits, would be the first measured human-versus-agent outcome for this game and a sound basis for strategy claims about classic diep.io. It would not prove superiority on the live service, and no training method can promise a win against every human in a many-player free-for-all. If a result on the official game matters to you, the developers' permission is the path, and the open decisions above are ordered so that the question gets asked early.
