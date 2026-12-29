# Training log

What was tried, what it showed and what changed as a result. Newest at the bottom.
Reward variants are in [reward-tests.md](reward-tests.md).

## 2026-12-13: why phase A barely learns

After 40M steps with every reward variant, the policy was still close to random:

| Action choice | Randomness after 40M steps | Fully random |
|---|---|---|
| aim (32 directions) | 3.45 | 3.47 |
| move (9 options) | 2.03–2.18 | 2.20 |
| aim distance (4) | 1.385 | 1.386 |
| repel (2) | 0.69 | 0.69 |
| fire (2) | 0.60–0.62 | 0.69 |

(Randomness is the entropy of each action choice, in nats.)

The other settings logged at the same time:

- **Size of each update:** KL per update fell from about 0.001 to 0.0001–0.0005, and the share of
  samples hitting the PPO clip was about 0.1%. Updates are tiny.
- **Gradient clipping:** gradient sizes were 0.05–0.12, far under the 0.5 clip, so clipping isn't
  what holds updates back.
- **Learning rate:** it decays linearly to zero over the run, so a 40M-step test averages half of
  `--lr`.
- **Value function:** explained variance was 0.78–0.90, so the value function is fine.

### Can the network aim at all?

Supervised test (`aimtest.py`, kept with the session scratch files): about 49k observations from
random play, with the label "direction of the nearest shape" in 32 bins. Adam at 1e-3, batches
of 1024.

| Network | 300 updates | 1,000 | 3,000 |
|---|---|---|---|
| current (pooled entities only) | 69% within one bin | 92% | 96% |
| plus the nearest entities' raw features, in order | 100% | 100% | 100% |

The network can represent aiming. Pooling hides which entity is closest, though, so it learns
much more slowly. **Change:** the trunk now also gets the raw features of the nearest 2 tanks,
4 projectiles and 4 shapes (`ORDERED` in `python/diepsim/policy.py`). Older checkpoints still
load.

So the main problem is the size of the RL updates, not what the network can represent. Next:
a sweep of learning rate, minibatches, entropy bonus and gradient clip.

## 2026-12-13: settings sweep (40M steps each, phase A, mild-death reward, new network)

| Run | Shapes/min, start → end | Life (s) | Aim randomness | Move randomness | KL per update | Clip share | Speed |
|---|---|---|---|---|---|---|---|
| old network, old settings (rw2-mild-death) | 496 → 737 | 39 | 3.44 | 2.03 | 0.0008 | 0.1% | 159k/s |
| base (lr 3e-4, 8 mb, bonus 0.01) | 390 → 698 | 58 | 3.33 | 1.95 | 0.0012 | 0.2% | 161k/s |
| lr 1e-3 | 491 → 669 | 61 | 3.31 | 1.81 | 0.0022 | 1.2% | 161k/s |
| lr 3e-3 | 467 → 731 | 65 | 3.31 | 1.79 | 0.0030 | 2.5% | 161k/s |
| lr 1e-3, 32 mb | 471 → 702 | 60 | 3.29 | 1.77 | 0.0036 | 3.2% | 125k/s |
| lr 1e-3, bonus 0.001 | 546 → 796 | 65 | **2.57** | **1.30** | 0.0028 | 1.8% | 160k/s |
| **lr 1e-3, 32 mb, bonus 0.001** | 528 → **890** | 61 | 2.84 | 1.52 | 0.0046 | 4.6% | 124k/s |
| lr 3e-3, 32 mb, bonus 0.001, clip 1.0 | 573 → 833 | 60 | 3.00 | 1.53 | 0.0067 | 8.2% | 125k/s |

The scripted bot made 2,600–3,000 shapes per minute in every run.

- The exploration bonus mattered most. At 0.01, applied to the sum of all seven action
  choices' randomness, it held the policy near random. At 0.001 the aim and move choices
  finally sharpen.
- A higher learning rate or more minibatches make updates bigger (KL up to 0.005–0.007) but
  help farming only a little on their own.
- **New defaults:** lr 1e-3, 32 minibatches, entropy bonus 0.001. More minibatches cost about
  22% in speed, because the update step is a bigger share of each iteration.
- Every run is still at about a third of the bot's farming rate after 40M steps. Next: longer
  runs.

## 2026-12-13: reward check, 200M steps each (new defaults)

| Steps | mild-death: shapes/min (bot) | life s (bot) | kills | aim randomness | linear: shapes/min (bot) | total score/min | life s (bot) | kills | aim randomness |
|---|---|---|---|---|---|---|---|---|---|
| 20M | 721 (2,960) | 64 (39) | 0.4 | 3.26 | 797 (2,750) | 1,750 | 37 (41) | 0.5 | 3.34 |
| 100M | 1,030 (2,790) | 81 (28) | 1.2 | 2.35 | 1,170 (2,650) | 4,390 | 39 (34) | 1.2 | 2.69 |
| 200M | 1,170 (2,830) | 82 (21) | 1.7 | 1.24 | 1,210 (2,480) | 4,470 | 42 (32) | 1.2 | 1.74 |

- Both still improving at 200M, at about the same rate on shapes.
- mild-death lives twice as long; linear gets far more total score from kills. **Keeping
  mild-death.**
- Both learned to hunt the scripted bots in the farm arena (bot life falls from about 40 s to
  20–30 s). Farm arenas aren't free of combat, and that's fine.
- Phase A gate at 200M (mild-death): farming 0.67 of the bot's rate (the gate's own 20-point
  window), survival 5.6× the bot's.
- The main run continues from `runs/long-mild-death` with auto-advance on.

## 2026-12-13: phase A plateau, moved to phase B by hand at 424M steps

After resuming at 200M, the learning rate jumped from 2e-4 (the end of the first run's decay)
back to about 9e-4. Updates got large (KL 0.03–0.04) and the policy became *more* random (aim
randomness 1.24 → 1.86). From 200M to 424M:

- Farming stayed flat or dipped: 1,170 → about 1,070 shapes/min, against the bot's 2,830.
  The gate's farming part fell from 0.67 to 0.59.
- Total score was above the bot's (about 3,200–3,300 against 2,830 per minute, much of it
  from hunting the bots) and life was about 4.7× the bot's.

**Decision:** move on to phase B rather than wait on the farming gate.

- The agent controls its tank well enough to out-score and outlive the bot. It just prefers
  hunting to farming as efficiently as a bot that does nothing else.
- Phase B keeps 20% farm arenas, so farming practice continues.
- Restarted at lr 3e-4 (floor 0.2) to calm the updates; KL is back to about 0.009.

If farming stays weak, the next things to try are a farming-only reward in the farm arenas,
or an aim-at-entity action.

## 2026-12-13: phase B plateau, and what the agent is actually doing (1.6B steps)

From about 670M to 1.6B steps the old phase B gate (score per minute in duels) didn't move: about 0.93
against past selves (needs 1.0 = 15% more) and about 0.79 against the hunter bot. Total randomness of the
policy fell to about 1.6, so it has settled.

**Is the action interface the limit?** No. With a test setting, the scripted farming bot was
made to aim in the agent's 32 directions and decide only every 4 ticks:

| Bot aim | Bot decides every | Farm shapes/min | Duel-arena score/min |
|---|---|---|---|
| exact | 2 ticks (normal) | 3,248 | 1,224 |
| 32 directions | 2 ticks | 2,940 | 1,257 |
| exact | 4 ticks | 2,923 | 1,690 |
| 32 directions | 4 ticks | 2,963 | 1,351 |

That costs the bot only about 10% on farming; the agent is at about 37% of the bot. (Settings:
`bot_aim_bins`, `bot_every` in `DiepConfig`; the default leaves the bot unchanged.)

**What the agent does instead** (last 10 log points, all arenas unless noted):

| | Agent | Scripted bots |
|---|---|---|
| Peak score per life | 6,300 | 4,140 |
| Score per minute alive | 2,280 | 2,530 |
| Life length | 64 s | 17 s |
| Kills per life in duels | 0.34 | 0.16 (hunter bot), 0.17 (past selves) |
| Life length in duels | 38 s | 23 s (hunter bot), 34 s (past selves) |
| Time firing | 78% | 99% |

It plays safe and lives about four times as long, as the log reward with a death cost asks.
It reaches a higher score per life and gets about twice the kills of either opponent in duels.
But it fires less and farms slower per minute, so a score-per-minute gate reads it as losing.

**Change:** the phase B gate now judges duels on fights won: the agent's kills over the
opponent's kills, per scenario (`duel_past` against past selves, `duel_bot` against the hunter
bot). Thresholds are unchanged (1.15 and 1.0). Score per minute is still logged.
The main run restarted on this code at 1.645B steps.

## 2026-12-14: phase B passed, now in phase C (1.66B steps)

With the fights-won gate, phase B passed straight away. Over the gate window the agent beat
past selves about 3:1 (2.7× the 1.15 needed) and the hunter bot about 3.6:1. The past-self pool
includes the first checkpoint (20M) as an anchor, which inflates the first ratio somewhat. The
phase C ratings are the better measure.

**Incident:** the stop signal sent before the gate change didn't stop the old trainer, so for
a few minutes two trainers wrote to the same run folder. Speed fell to about 93k/s, and a few
interleaved lines ended up in metrics.jsonl and checkpoints near 1.65B. The old process was
killed; from now on, check with `pgrep` that a stop really happened before resuming.

Phase C (free-for-all at every size) started at about 1.66B and runs at about 122k steps/s.
Its exit is decided by hand, once evaluation ratings stop rising and the truce measure stays
near zero. Checkpoints are being rated every 100M steps (`evaluate.py --every 100000000`).

## 2026-12-14: ratings plateau since about 700M; moved to phase D at 2.05B

The quick ratings (16 arenas × 3 min) were too noisy to read. Re-rated every 100M checkpoint
with 48 arenas × 10 min (`--arenas 48 --minutes 10`; about 45 s per checkpoint):

| Steps | Rating | Score/min | Beat both bots |
|---|---|---|---|
| 0 | 10.6 | 744 | 6% |
| 100M | 43.9 | 4,849 | 33% |
| 200M | 52.1 | 6,253 | 52% |
| 300M | 43.9 | 4,738 | 40% |
| 400M | 46.6 | 5,457 | 48% |
| 500M | 47.4 | 5,925 | 60% |
| 600M | 49.1 | 5,815 | 65% |
| 700M | 52.5 | 6,749 | 77% |
| 800M | 53.5 | 5,760 | 77% |
| 900M | 51.3 | 5,087 | 73% |
| 1.0B | 51.5 | 5,716 | 73% |
| 1.1B | 50.7 | 6,398 | 79% |
| 1.2B | 53.3 | 5,229 | 77% |
| 1.3B | 47.5 | 5,662 | 77% |
| 1.4B | 43.7 | 4,967 | 73% |
| 1.5B | 43.2 | 5,431 | 71% |
| 1.6B | 52.5 | 6,176 | 79% |
| 1.7B (phase C) | 43.2 | 5,762 | 69% |
| 1.8B (phase C) | 47.1 | 5,861 | 81% |

The agent improves until about 700M, then stays flat (rating 43–53, beating both bots in
70–80% of arenas) through phase B and the start of phase C. Phase C's exit rule is "ratings
stop rising", so the run moved to phase D (learned builds) by hand at 2.05B.

Likely reasons for the plateau, in the order to try them:

1. **Exploration has collapsed.** Total randomness is about 1.0, from 8 at the start; the agent
   has stopped trying new things.
2. **Small network.** 267k parameters; similar projects use millions.
3. **Weak self-play opponents.** The past-self pool only holds the last 320M steps plus the
   first checkpoint, all from the plateau.

## 2026-12-14: cheap-fix branches (200M steps each from 2.14B)

Three branches from the phase D checkpoint at 2.14B steps, 200M steps each, all at a flat
learning rate of 1e-4:

- **A**: unchanged (control).
- **B**: exploration bonus raised from 0.001 to 0.005.
- **C**: as B, plus a hall of fame in the opponent pool (one checkpoint per 100M steps kept
  for the whole run, 6 active opponents).

Randomness at the end: A 0.45, B 0.61, C 0.63 (per-head totals). KL stayed near 0.01 in all three.

`compare.py`, each branch against the frozen 2.12B checkpoint, 64 arenas × 10 min:

| Candidate | FFA score ratio | First in FFA | Duel fights-won ratio |
|---|---|---|---|
| baseline vs itself | 0.96 | 23% | 0.93 |
| A unchanged | 0.98 | 28% | 2.32 |
| B more exploration | 1.09 | 45% | 0.84 |
| C exploration + hall of fame | 1.03 | 34% | 0.74 |

The baseline-against-itself row shows how noisy 64 arenas are. B looks better in FFA and A
looks much better in duels; neither is clear. Re-ran with 256 arenas:

| Candidate | FFA score ratio | First in FFA | Duel fights-won ratio |
|---|---|---|---|
| baseline vs itself | 0.96 | 30% | 0.86 |
| A unchanged | 1.08 | 44% | 1.21 |
| B more exploration | 1.12 | 51% | 0.91 |
| C exploration + hall of fame | 1.04 | 35% | 0.83 |

Then B head to head against A (A as the baseline, 256 arenas): FFA ratio 1.02, first in 38%
(29% for A against itself), duel fights-won ratio 0.71 (1.07 for A against itself).

Conclusions:

- **All three branches beat the 2.12B baseline.** Control branch A improved too, so most of
  the gain comes from the lower, flat learning rate (1e-4), not from the extra exploration.
- **More exploration (B)** gives a small FFA edge at most and loses duels to A.
- **The hall of fame (C)** is the weakest of the three; older opponents seem to waste
  training time.
- **A wins.** It continues at lr 1e-4 to 2.94B, then every 100M checkpoint is re-rated
  (48 arenas × 10 min) to check whether the rating is rising again.

## 2026-12-14: branch A continued to 2.94B; ratings flat since phase D started

All 100M checkpoints of branch A (which holds the main run's history) re-rated together,
48 arenas × 10 min:

| Steps | Rating | Score/min | Beat both bots |
|---|---|---|---|
| 700M | 56.1 | 4,586 | 65% |
| 1.0B | 52.4 | 3,716 | 77% |
| 1.5B | 48.2 | 3,741 | 79% |
| 2.0B | 53.4 | 4,338 | 90% |
| 2.1B (phase D, learned builds) | 81.2 | 7,757 | 100% |
| 2.2B | 78.6 | 6,826 | 100% |
| 2.3B (branch point area) | 79.2 | 6,778 | 100% |
| 2.5B | 74.9 | 7,097 | 100% |
| 2.7B | 79.1 | 7,244 | 100% |
| 2.9B | 79.7 | 7,199 | 100% |
| 2.94B | 77.7 | 7,226 | 100% |

(Ratings are relative to the field rated together, so they are not comparable with the earlier
table.) The big jump is at the start of phase D: learned builds, not the learning rate. After
it, the rating is flat at 75–81 for 800M steps, and every checkpoint beats both scripted bots
in every arena. The cheap fixes are used up; the next step is a bigger network.

## 2026-12-14/15: large network (1.3M parameters), distilled from branch A, 1B steps

`distill.py` copied branch A (2.94B, small network) into the large network: 60M steps, the
student picking up to 75% of the actions. KL to the teacher fell from 3.9 to 1.3 (still
falling). Against the teacher, 128 arenas: FFA score ratio 1.01, first in 33% (teacher against
itself: 1.00 / 34%), but duel kills 0.23 vs 1.47 per arena.

Then PPO from the copy (`--init-from`), phase D, lr 1e-4 flat, 1B steps at about 106k
steps/s (the small network runs at about 118k). Against the teacher, 256 arenas:

| Candidate | FFA score ratio | First in FFA | Duel fights-won ratio |
|---|---|---|---|
| teacher vs itself | 1.00 | 32% | 0.68 |
| large, 1B steps | 0.91 | 17% | 2.86 |

Ratings of the large run's checkpoints (48 arenas × 10 min, rated among themselves):

| Steps | Rating | Score/min |
|---|---|---|
| 0 (distilled copy) | 50.8 | 8,802 |
| 100M | 50.3 | 6,870 |
| 200M | 45.6 | 6,327 |
| 400M | 34.6 | 5,797 |
| 600M | 48.3 | 6,413 |
| 800M | 39.0 | 5,824 |
| 1.0B | 39.1 | 5,829 |

The large network became a much better duellist (nearly 3× the teacher's fight wins) but a
worse FFA scorer: its score per minute fell steadily from the distilled copy's. Phase D is
already 80% FFA arenas, so the arena mix does not explain it. Training against its own past
selves seems to reward fighting over farming, and the bigger network is better at learning
that.

## 2026-12-15: goal set to FFA score and survival; reward branches on the large network

The user chose leaderboard score and long survival in FFA as the goal (not winning fights).
Three 200M-step branches from the distilled large network (`runs/large-distilled.pt`),
lr 1e-4 flat, compared with the small teacher (branch A, 2.94B) over 256 arenas × 10 min.
Deaths are per tank per 10-minute FFA match.

| Candidate | FFA score ratio | First in FFA | Deaths (vs baseline) | Duel fights-won ratio |
|---|---|---|---|---|
| teacher vs itself | 0.98 | 30% | 0.44 vs 0.38 | 0.45 |
| copy before training | 1.00 | 35% | 0.40 vs 0.38 | 1.05 |
| R1 control (w_kill 0.25) | 0.99 | 30% | 0.61 vs 0.33 | 0.78 |
| **R2 no kill reward** | **1.07** | **54%** | 0.41 vs 0.34 | 0.17 |
| R3 no kill reward, death ×2 | 0.97 | 26% | **0.29** vs 0.34 | 0.25 |

- **The kill reward is what pulled the agent toward fighting.** R1 dies 50% more often than
  the others; dropping the kill reward (R2) gives the best FFA score by a clear margin.
- **A stronger death penalty (R3)** gives the fewest deaths but a lower score: too cautious.
- **R2 continues** to 1B steps (`runs/reward-R2`); then compared again and rated.

## 2026-12-15: R2 continued to 1B steps

Same compare (256 arenas × 10 min vs branch A, the small teacher):

| Candidate | FFA score ratio | First in FFA | Deaths (vs baseline) | Duel fights-won ratio |
|---|---|---|---|---|
| teacher vs itself | 1.00 | 36% | 0.38 vs 0.35 | 0.77 |
| R2 200M | 1.08 | 56% | 0.41 vs 0.33 | 0.24 |
| **R2 1B** | **1.07** | **51%** | **0.27** vs 0.36 | 0.03 |

- **Score gain held but did not grow** from 200M to 1B (×1.07–1.08).
- **Survival improved**: deaths fell by a third (0.41 → 0.27 per match), now below the teacher.
- **It no longer fights**: duel kills near zero. It survives by avoiding tanks, not beating them.
- Checkpoint ratings every 100M wander between 48 and 58 with no trend; score/min 6.7k–7.5k.

R2 1B (`runs/reward-R2/policy.pt`) is the current best for the FFA-score goal.
More steps with this reward have stopped paying off; the next gain needs a change
(e.g. a survival-time reward term, or evaluating against stronger, aggressive opponents,
since a non-fighter may be exploitable by human players who hunt it).

## 2026-12-16: overnight plan (written before running anything)

**What we measure.** compare.py counts score *earned* across lives, so dying often costs little
in it. The goal is the leaderboard: the score a tank holds, and keeping it. New `eval_ffa.py`
samples each tank's current score every 4 s over 10-minute matches and reports the time-averaged
score, the best score held, deaths and kills, in a 10-tank FFA against a fixed panel (3 branch A,
3 `large` duellists, 2 R2) and in a duel against the `large` duellist ("hunted"). Primary metric:
FFA time-averaged score. The ranking of R1/R2/R3 may change under it (R3 died least).

**Why R2 plateaued, in theory.**
- Each life is its own episode (death is terminal) and γ = 0.995 at 6.25 decisions/s is a ~32 s
  horizon, while lives last 2-4 minutes. Score more than ~30 s away barely counts, so dying
  costs only the small explicit penalty (0.25 × log score lost + 0.25).
- The log score is concave: at a high score, further gains are small in log terms, so a rich
  tank has little to lose by dying. Yet that is exactly when the leaderboard cares most.
- Scripted hunters are not a threat (they live 3-6 s against the agent), and the past-self pool
  is all R2 copies that avoid fights, so the policy never meets real aggression. Avoiding fights
  then costs nothing, and the duelling skill fades on states it stops visiting
  (forgetting on unvisited states: Wołczyk et al. 2024).

**Round 1 arms** (each 150M steps from R2 1B, phase D, lr 1e-4 flat, time-limit bootstrapping on):
- C control: R2 settings unchanged.
- G horizon: γ 0.999 (~160 s). Predicts fewer deaths; may still undervalue high scores (concavity).
- H holding reward: + 0.01/s × log(1 + score/100) while alive (pays for *having* score, so a
  death costs more the richer the tank). Directly the time-averaged leaderboard objective.
  Predicts the largest gain in time-averaged score.
- X aggressive opponents: the `large` duellist and R1 (trained with a kill reward) always among
  the active past selves (a fixed "exploiter" set, after the AlphaStar league). Predicts better
  "hunted" survival and some duelling back.
Then: combine what helps, run longer, and if duelling stays gone, add a KL term to the duellist
on duel arenas (kickstarting, Schmitt et al. 2018).

## 2026-12-16: overnight results (eval_ffa.py, 10-min matches)

All runs start from R2 1B, phase D, lr 1e-4 flat, time-limit bootstrapping. "vs R2" is the
paired per-arena difference in time-averaged score (± one standard error, over arenas).
Deaths are per tank per 10 minutes. "Hunted" is a duel against the `large` duellist:
duellist deaths vs candidate deaths.

**Existing policies under the new measure** (128 arenas): R2 1B is the best (×2.48 of A, 4.5
deaths); R2 at 200M ×2.29, R3 ×2.19, `large` ×1.69, R1 ×1.41, A ×0.96. The old measure ranked
`large` below A; on the leaderboard measure it is far above. More R2 training *did* help
(200M → 1B: +22% time-averaged score), which the old measure missed. R2 loses duels about 1:5.

**Round 1** (150M each, 128 arenas): control −2.1k ±1.1k vs R2 (fine-tuning with a fresh pool
of R2 copies loses a little), holding reward +1.1k ±1.1k, γ 0.999 +0.0k ±1.0k (deaths 4.5 → 3.7),
aggressive opponents +1.3k ±1.0k (deaths 3.5). All three beat the control by 2-3k. None
restored duelling (aggressive opponents alone: still about 1:10 in the hunted test).

**Round 2** (256 arenas):

| Run | vs R2 | Deaths | Hunted (duellist deaths vs own) |
|---|---|---|---|
| R2 1B | — | 4.42 | 0.68 vs 4.04 |
| H (w_hold 0.01) 150M | +1.7k ±0.8k | 3.78 | 0.45 vs 3.79 |
| H 300M | +1.8k ±0.7k | 4.32 | 0.54 vs 3.30 |
| H 375M | +1.3k ±0.9k | 4.71 | 0.56 vs 3.78 |
| w_hold 0.02 | −0.4k ±0.7k | 4.47 | 0.57 vs 3.58 |
| w_hold 0.005 | +0.4k ±0.8k | 4.68 | 0.59 vs 4.01 |
| HGX: hold + γ 0.999 + aggressive opponents, 300M | **+2.6k ±0.7k** | **1.60** | 0.55 vs 3.33 |
| HK: hold + kickstarting to `large` on duels (λ 0.1) | +1.1k ±0.7k | 2.41 | **2.98 vs 2.87** |

- The holding reward helps (about +8%); 0.01 is the right strength (half and double both lose
  the gain); it saturates by 150-300M steps.
- The three levers add up: HGX cuts FFA deaths by 64% and has the best average score.
- Kickstarting restores duelling (from 1:6 to even) and also halves FFA deaths. Rewarded
  fighting (X) did not: the skill had to be taught back, not re-discovered, consistent with
  forgetting on unvisited states.
- Sampling temperature (H 300M): 0.7 +0.95k ±0.8k, 0.4 +0.5k, greedy +0.7k vs temperature 1.
  Small and not significant.

**Round 3-4** (256 arenas, 10-min matches, vs R2 1B):

| Run | vs R2 | Deaths | Hunted |
|---|---|---|---|
| H 300M then lr annealed to 0 over 100M | **+3.7k ±0.7k** | 3.07 | 0.64 vs 3.50 |
| HX: hold + aggressive opponents (no γ change) | −0.6k ±0.7k | 4.43 | 0.71 vs 3.00 |
| HGX annealed (100M) | +2.7k ±0.6k | **1.11** | 0.34 vs 2.74 |
| HGXK: HGX + kickstarting λ 0.1, 300M | −0.3k ±0.6k | 1.73 | 2.30 vs 2.30 |
| HGXK3: λ 0.3 | −1.8k ±0.6k | 2.12 | 3.55 vs 3.34 |

- Annealing the learning rate to 0 is a large late gain (H: +1.8k → +3.7k).
- The long horizon is what makes the holding reward cut deaths: hold + aggressive opponents
  without it does nothing; with it (HGX), deaths fall 4×.
- Kickstarting buys duelling at the cost of FFA score; the stronger the pull, the better the
  duels and the lower the score.

**Final check: 30-minute matches, a fresh seed (9001), 256 arenas.** The 10-minute match caps
what a long life is worth (every tank starts at 0), and the candidates were chosen on seed
4242, so this is the unbiased comparison.

| Policy | Avg score | vs R2 1B | Best held | Deaths / 30 min | Hunted (duellist deaths vs own) |
|---|---|---|---|---|---|
| R2 1B | 46.2k | — | 122k | 12.0 | 1.7 vs 15.5 |
| H annealed | 60.3k | +14.1k ±1.5k (+30%) | 148k | 9.1 | 1.5 vs 15.6 |
| **HGX annealed** | **69.1k** | **+22.8k ±1.4k (+49%)** | 148k | **3.5** | 1.0 vs 12.4 |
| HGXK annealed | 46.9k | +0.7k ±1.2k | 119k | 4.6 | 3.8 vs 12.7 |
| HGXK3 annealed | 50.6k | +4.4k ±1.2k (+9%) | 126k | 4.3 | 7.3 vs 10.3 |

**New best for the goal: `runs/r4-HGXanneal/policy.pt`** (R2 1B + 300M with w_hold 0.01,
γ 0.999, the `large` duellist and R1 always in the opponent pool, then 100M with the learning
rate annealed to 0). It dies 3.4× less than R2 and holds 49% more score on average over 30
minutes. It still loses duels badly when hunted; HGXK3 is the most balanced alternative
(fights back nearly evenly) at a much lower score.

**Next:** close the gap between HGX (survival) and HGXK3 (fighting): kickstarting only on
the "hunted" situations rather than all duel arenas, or a decaying λ; anneal γ further
(0.9995) since longer horizons kept paying; and test against human play in the viewer.

## 2026-12-26: the goal test, and an input that broke agents in long lives

New goal: kill/death ratio above 20 while staying alive for hours. The test is `python/eval_goal.py`:
one candidate per arena in the small free-for-all (5000 units, 90 shapes), two seats for each of four
frozen agents, one hunter and one farmer bot, 64 arenas × 3 hours. **KDR counts kills of the frozen
agents only**; every death counts. **The pass numbers and the field are proposed, not yet confirmed by
the user:** KDR ≥ 20 and ≤ 0.5 deaths per hour, on seed 20261 and again on a fresh seed.

**Bot kills would make the test meaningless.** Bots respawn at once and are about 90% of all kills. With
them, HGXK3 has a KDR near 300 or higher.

**The kills input.** HGX died more and more as matches went on: against the repaired field below, 571
deaths in the first hour, 931 in the second and 1,137 in the third, over 64 arenas. One input is "kills this life / 10", with no limit.
Lives in training last minutes, so the networks never saw large values. Fed 100 (1,000 kills), HGX's
action choices are all near 100% certain and its value estimate goes from 3 to 14. Cutting the input off at 2.0
(20 kills), with no training, is now part of the checkpoint (`kill_cap` in `policy.py`). The frozen
opponents have the same fault, so the test caps theirs as well; otherwise the field would be half
broken after an hour and the test too easy.

Results against that repaired field (seed 20261 unless noted; brackets are 90% intervals over arenas):

| Agent | Field | KDR | Deaths/h | Agent kills/h | Never died | Avg score |
|---|---|---|---|---|---|---|
| HGX, no cap | standard | 1.23 [1.02, 1.49] | 13.74 | 16.8 | 0% | 77k |
| HGX, cap | standard | 28.1 [19.1, 46.4] | 0.92 | 25.9 | 42% | 503k |
| HGX, cap, seed 777001 | standard | 35.4 [21.9, 70.4] | 0.72 | 25.5 | 64% | 527k |
| large, cap | standard | 1.60 [1.27, 2.05] | 22.65 | 36.2 | 0% | 139k |
| **HGXK3, cap** | standard | 60.7 [37.4, 118] | 0.43 | 26.2 | 62% | 377k |
| **HGXK3, cap, seed 777001** | standard | 28.7 [15.2, 92.0] | 1.02 | 29.2 | 70% | 379k |
| HGXK3, cap | hard | 5.76 [3.77, 9.58] | 0.80 | 4.6 | 34% | 291k |
| HGX, cap | hard | 2.65 [1.94, 3.78] | 2.11 | 5.6 | 22% | 318k |

- **Standard field:** branch A, large, R2, HGX. HGXK3 meets both numbers on the first seed and misses
  the death limit on the fresh one. Two thirds of its kills are branch A, the weak small network.
- **Hard field (proposed for the goal):** HGXK3 instead of branch A.
- **HGXK3 is the best agent for this goal**, not HGX: being able to fight cuts deaths in long matches.
- **How it dies, standard field:** almost only early. On seed 20261, 79 of 83 deaths came in the first
  20 minutes. Most deaths are streaks: 68 of 83 lives that ended had lasted under 2 minutes, and two arenas
  hold 38 of the 83. A tank that dies comes back at level 22 or lower among level-45 tanks and is
  killed again. In the hard field first deaths also come later (63 of 153 deaths in the second hour).
- `eval_ffa.py`'s arena has two farmer bots, not a hunter and a farmer as its text says: the bot type
  goes by slot number, and its first bot is slot 10. Left as it is so old numbers stay comparable.

### Goal round 1: plan (written before running)

Every arm starts from HGXK3 with the cap, with its own settings (holding reward 0.01, no kill reward,
γ 0.999, kickstarting to `large` in duels at 0.3), 150M steps, learning rate 1e-4 falling to 0. One change per arm
(`experiments/round1.sh`):

- **g1-C** control. The learner now trains with the cap in place. Predicts little change.
- **g1-O** past selves in free-for-alls start every life at level 30–45. Practises being the weaker
  tank. Predicts fewer death streaks, so the largest drop in deaths per hour.
- **g1-D** fixed cost of a death 0.25 → 1.0. Predicts fewer deaths but also fewer kills.
- **g1-F** HGXK3 replaces R1 among the opponents that are always in play. Predicts better results
  against strong fighters. Caution: HGXK3 and `large` are also in the test field, so a gain here may
  be specific to them; check a winner against agents outside the field (H annealed, HGXK).

Measured on the hard field, seed 20261, then a fresh seed for the winner. Main number: KDR; also
deaths per hour, agent kills per hour and average score. With one training seed per arm and wide
intervals, only large differences count.

### Goal round 1: results (hard field, seed 20261, 64 arenas × 3 h)

| Arm | KDR | Deaths/h | Agent kills/h | Never died | Avg score |
|---|---|---|---|---|---|
| HGXK3 (start) | 5.76 [3.77, 9.58] | 0.80 | 4.6 | 34% | 291k |
| g1-C control | 4.62 [3.16, 7.25] | 0.82 | 3.8 | 38% | 266k |
| **g1-O strong opponents** | **10.55 [7.49, 16.10]** | **0.40** | 4.2 | 55% | 284k |
| g1-D death cost 1.0 | 5.91 [3.59, 11.49] | 0.79 | 4.7 | 59% | 296k |
| g1-F HGXK3 as opponent | 3.10 [2.34, 4.26] | 0.99 | 3.1 | 23% | 239k |

- **Practising as the weaker tank works, in the way predicted:** deaths halve, and lives under 2 minutes
  fall from 106 (control) to 42. Kills per hour stay the same.
- **A higher death cost** leaves total deaths alone, but fewer arenas have any (26 against 40): it avoids
  the first death and then dies in streaks. It may add to g1-O.
- **Training against HGXK3 made things worse,** even though HGXK3 is in the test field.
- One training seed per arm. g1-O's interval does not overlap the control's.

### Goal round 2: plan (written before running)

First g1-O and HGXK3 on seed 777001. Then four arms from g1-O, all with its strong opponents, 150M
steps with the learning rate falling to 0 (`experiments/round2.sh`). The target needs about twice the KDR.

- **g2-C** control: more of the same. Predicts a small gain at most.
- **g2-D** fixed death cost 1.0. Predicts more arenas without a death and few streaks.
- **g2-K** kill reward 0.25, paid only for killing agents, not bots. Predicts more agent kills per hour
  and more deaths. An earlier kill reward cost score, but it had no holding reward, no long horizon,
  and also paid for bots.
- **g2-L** free-for-all arenas four times longer (24 and 40 minutes). Many deaths come after the first 20
  minutes, beyond anything training has shown. Predicts fewer of those.

### Goal round 2: results, and a correction to round 1

On a second seed (777001, hard field) **g1-O did not beat its starting point**: KDR 4.99 [3.04, 9.65] and
0.79 deaths/h, against 6.99 [4.91, 10.79] and 0.80 for HGXK3. The 64-arena test is too noisy to rank
agents: most deaths come in streaks, so a few arenas decide the result. Round 1's ranking should not
have been read as a win from one seed.

Round 2 on seed 20261, 64 arenas:

| Arm (from g1-O) | KDR | Deaths/h | Agent kills/h |
|---|---|---|---|
| g2-C control | 3.70 [2.34, 6.45] | 1.01 | 3.7 |
| g2-D death cost 1.0 | 3.24 [2.24, 4.94] | 0.94 | 3.1 |
| g2-K kill reward, agents only | 3.77 [2.73, 5.49] | 1.11 | 4.2 |
| g2-L arenas 4× longer | 2.52 [1.77, 3.93] | 1.44 | 3.6 |

None helped, and none of the predictions held.

**Comparison test from now on:** the same test with 256 arenas, seed 5150 (about 36 minutes for four agents
at once). The 64-arena gate stays as proposed.

| Agent, 256 arenas, seed 5150 | KDR | Deaths/h | Agent kills/h | Never died |
|---|---|---|---|---|
| HGXK3 | 6.25 [5.23, 7.57] | 0.79 | 4.9 | 39% |
| HGXK3, aim snapped to targets | 6.90 [5.82, 8.31] | 0.72 | 5.0 | 41% |
| **g1-O** | **7.30 [5.86, 9.41]** | **0.59** | 4.3 | 48% |
| g2-C | 3.36 [2.79, 4.14] | 1.02 | 3.4 | 39% |

- g1-O has a quarter fewer deaths than HGXK3 here and fewer kills. The KDR intervals overlap: a small gain
  at best. Another 150M steps of the same training (g2-C) made it clearly worse.
- **Exact aim is not the bottleneck.** The simulator now has aim-at-target actions (nearest 4 tanks,
  led; nearest 4 shapes). In a test shootout they gave 179 kills against 154 for the nearest of the 32
  directions. Snapping HGXK3's aim to targets without training moved the KDR within the noise.
- **Death streaks are the bottleneck.** HGXK3's 603 deaths are 235 separate events; the rest are deaths
  within 2 minutes of coming back, up to 23 in a row. One death per event would give a KDR near 16, and g1-O near 17.

### Goal round 3: plan (written before running)

In training, 7 of 10 tanks in a small free-for-all are learners, so a tank that comes back small mostly
meets its own kind. In the test it meets eight mature opponents. New arena type `outclassed`: 3
learners who start at level 1 and come back by the game's rule, 6 frozen opponents always at level 45, 2 bots,
20 minutes. New phase `E-goal` gives it half the learners. Always-present opponents are `large`, R1, H annealed
and HGXK; the last three are not in the test field. From g1-O, 150M steps, learning rate falling to 0; g2-C is the
control (`experiments/round3.sh`):

- **g3-W** the new phase. Predicts much shorter death streaks.
- **g3-WD** the same with a fixed death cost of 1.0, because each death in a streak costs a small tank
  almost nothing now. Predicts the fewest deaths.
- **g3-WA** the same as g3-W with the aim-at-target actions opened. Predicts more kills than g3-W.

### Goal round 3: results (hard field, seed 5150, 256 arenas)

| Agent | KDR | Deaths/h | Agent kills/h | Never died | Separate death events | Entropy at the end |
|---|---|---|---|---|---|---|
| g1-O (start) | 7.30 [5.86, 9.41] | 0.59 | 4.3 | 48% | 191 | 3.4 |
| g2-C (control) | 3.36 [2.79, 4.14] | 1.02 | 3.4 | 39% | 286 | 3.7 |
| g3-W outclassed arenas | 3.47 [2.82, 4.33] | 0.93 | 3.3 | 31% | 320 | 4.7 |
| g3-WD plus death cost 1.0 | 2.03 [1.77, 2.35] | 1.18 | 2.4 | 11% | 480 | 4.8 |
| g3-WA plus aim-at-target | 6.57 [5.30, 8.30] | 0.65 | 4.2 | 46% | 232 | 4.9 |

- The outclassed arenas alone did nothing over the control. The death cost made things worse again.
- **The aim-at-target actions roughly double the KDR once they are trained** (g3-WA against g3-W). The
  agent uses them for over half its aiming. That only makes up for what the training itself lost.
- **Continuing training makes a finished agent worse.** A likely reason is in the logs of every run that starts
  from another run's weights: rewards are divided by a running estimate that restarts at about 0.8 and only
  reaches 2.7 after some 15M steps. The critic was trained at 2.7, so its values are over three times too small for the
  rewards it sees, just when the learning rate is highest. The policy's randomness jumps in that window
  (g2-C: 2.4 to 3.8 in 6M steps). Rounds 1 to 3, and the restarts for annealing before them, all had this.

### Goal round 4: plan (written before running)

First, g1-O, g3-WA and HGXK3 with less random action choice (temperature 0.5, and 0 for g1-O).

Then three arms of 200M steps with a fixed reward scale of 2.7 and no entropy bonus (both changed together, to
get a recipe that works first), and the aim-at-target actions (`experiments/round4.sh`):

- **g4-D** from g1-O, the old arena mix (phase D). **g4-E** from g1-O, phase E-goal. **g4-F** from g3-WA, phase E-goal.

Predicts no early jump in randomness, and all three above their starting points. If they still fall below, the
cause is something else (noise in the updates is the next suspect: larger batches).

**Less random action choice (measured before round 4; 256 arenas, seed 5150, hard field):**

| Agent | Temperature 1 | 0.5 | 0 (most likely action) |
|---|---|---|---|
| HGXK3 | 6.25 [5.23, 7.57], 0.79 deaths/h | 8.25 [6.86, 10.16], 0.64 | |
| g1-O | 7.30 [5.86, 9.41], 0.59 | 10.58 [8.59, 13.18], 0.49 | **12.64 [9.93, 16.49], 0.51** |
| g3-WA | 6.57 [5.30, 8.30], 0.65 | **13.02 [10.53, 16.28], 0.48** | |

The largest gain so far, with no training. The agents sample every action, 6 times a second, and
the random choices cost both deaths and kills. The frozen opponents keep temperature 1, as always. In
December's short score test the same change was not significant.

Correction to the round 3 notes: the total entropy also swings with the time since the arenas were last
reset, because all arenas of one type start together. Round 4 shows swings of the same size with a fixed reward scale.
So the early jump is not evidence that the critic was shocked. Whether the fixed scale helps has to be read from the results.

### Goal round 4: results (hard field, seed 5150, 256 arenas; the seed used to pick the winner)

| Agent | Temperature | KDR | Deaths/h | Agent kills/h | Never died | Score |
|---|---|---|---|---|---|---|
| g1-O (start of D and E) | 1 | 7.30 [5.86, 9.41] | 0.59 | 4.3 | 48% | |
| g4-D: old arena mix | 1 | 15.73 [11.91, 22.01] | 0.46 | 7.29 | 63% | 471k |
| g4-D | 0.5 | 25.20 [19.51, 33.47] | 0.31 | 7.71 | 68% | 478k |
| **g4-E: E-goal from g1-O** | 1 | **29.23 [23.21, 37.92]** | 0.36 | 10.39 | 60% | 453k |
| g4-E | 0.5 | 25.34 [20.21, 32.48] | 0.42 | 10.59 | 57% | 403k |
| g4-F: E-goal from g3-WA | 1 | 26.79 [21.51, 34.15] | 0.27 | 7.32 | 61% | 453k |
| g4-F | 0.5 | 25.41 [20.62, 32.17] | 0.30 | 7.51 | 59% | 433k |

- All three are far above their starting points, as predicted. The recipe changed several things at once (fixed reward
  scale, no entropy bonus, aim-at-target opened), so this does not say which one mattered.
- A lower temperature no longer helps E and F at 0.5; without the entropy bonus they already act less randomly.
- **Not confirmed yet.** These are the matches the winner was picked on, and round 1's gain vanished on a second
  seed. The candidate (g4-E, temperature 1) was fixed before the confirmation in `experiments/confirm4.sh` started.
- Caveat: `large` is in the hard field and was also in round 4's training pool. R2, HGX and HGXK3-cap were not.

**How g4-E plays** (12 arenas, first 12 minutes, statistics rather than watched replays; HGXK3-cap for comparison):

- Same build as before: Sprayer, all points in reload, bullet damage, penetration, speed and health regen, none in movement.
- 42% of its aiming uses the nearest-tank actions and 20% the nearest-shape actions.
- It stands still more (32% of actions against 14%) and spends over half its time pressed against the arena border.
  So does HGXK3-cap. The border is not a simulator quirk: tanks can go 200 units past the edge in diepcustom
  too, and the `arena_edge` parity check covers it. It is a real strategy (nothing can come from behind),
  but it may work less well against humans who know to look there.

**Where the KDR comes from** (kills / deaths against each opponent, same 256-arena matches, temperature 1; about 6 of
g4-E's 272 deaths and 3 to 27 of the others' had no credited killer):

| Agent | large | R2 | HGX | HGXK3-cap |
|---|---|---|---|---|
| HGXK3 (baseline) | 1140 / 191 = 6.0 | 2249 / 107 = 21 | 255 / 107 = 2.4 | 125 / 158 = 0.8 (a copy of itself) |
| g4-D | 2015 / 129 = 16 | 3006 / 57 = 53 | 374 / 79 = 4.7 | 204 / 77 = 2.6 |
| g4-E | 2774 / 78 = 36 | 4351 / 50 = 87 | 534 / 78 = 6.8 | 321 / 60 = 5.4 |
| g4-F | 1879 / 69 = 27 | 3295 / 35 = 94 | 261 / 50 = 5.2 | 190 / 50 = 3.8 |

- **The pooled KDR is carried by the two weaker opponents:** 89% of g4-E's kills are of large and R2, which die most
  often. Against the two strongest it wins about 5 to 7 to 1, not 20. It improved against all four.
- **Most victims are fresh tanks.** In a small sample (24 arenas, first 12 minutes only, 77 kills) the median victim was
  level 16 and 28 seconds into its life, 36% had lived under 15 seconds and 1% were level 45. Over all opponents alive,
  the median level was 38. Killing small tanks is normal in diep.io and is what the test counts, but it is not
  evidence that g4-E beats strong, fully grown players. Full matches and later minutes still need the same measurement.
- For later rounds: report the split for every agent, and add fights against level 45 opponents as a target.

### Goal round 4: confirmation (hard field, temperature 1, seeds not used to pick)

| Agent | Seed | Arenas | KDR | Deaths/h | Both proposed numbers? |
|---|---|---|---|---|---|
| g4-E | 20261 | 64 | 13.76 [7.68, 30.27] | 0.72 | **no** |
| g4-E | 910331 | 64 | 28.73 [20.19, 43.65] | 0.29 | yes |
| g4-E | 910332 | 256 | 22.68 [18.63, 28.04] | 0.45 | yes |
| g4-F | 910332 | 256 | 22.33 [18.17, 28.06] | 0.33 | yes |

- **g4-E does not pass the proposed test**, which needs both 64-arena seeds. All 384 arenas together: KDR 21.0,
  0.47 deaths/h. That is just over the line, so any one 64-arena run is close to a coin flip.
- The gain over the baseline (6.25, 0.79) is real this time: every seed is far above it. The selection result (29.2) was
  optimistic, as expected of a pick.
- Do not retry seeds until one passes. The aim is an agent far enough above 20 to pass on any seed.

Most likely action (temperature 0), seed 5150, 256 arenas, selection only: g4-E 35.87 [28.97, 45.68], 0.32 deaths/h;
g4-F 31.84 [26.10, 39.63], 0.24; g4-D 29.93 [23.07, 40.34], 0.27; g3-WA 17.79, 0.45 (at 0.25: 14.46, 0.49). All three
round 4 agents score higher than at temperature 1, though the intervals overlap.

### Goal round 5: plan (written before running)

Hypotheses: (1) the recipe has not levelled off, (2) the agent is weak against strong players because few of its
training opponents are strong, (3) noise in the updates limits it. All arms start from g4-E and use the round 4 E-goal recipe
for 200M steps (`experiments/round5.sh`):

- **g5-A** control: the same recipe again.
- **g5-B** stronger fixed opponents: `large`, HGXK, g4-D, g4-F instead of `large`, R1, H-anneal, HGXK.
- **g5-C** half as many minibatches (16), so each update averages twice the data.

R2, HGX and HGXK3-cap stay out of training, so the hard field remains mostly unseen (`large` is in the pool, and HGXK is a
close relative of HGXK3). Evaluation: seed 5150, 256 arenas, temperatures 1 and 0, with the split by opponent. The
round 4 pick at temperature 0 (g4-E) also gets a fresh seed, 910333, next to g4-D and g4-F.

Predicts B gains most against HGX and HGXK3-cap (6.8 and 5.4 now), and A a little overall. If A falls below g4-E, more
steps of this recipe are not the way.

### Goal round 5: results (hard field, seed 5150, 256 arenas; selection seed)

| Agent | Temp. | KDR | Deaths/h | Agent kills/h | Never died | Score | large | R2 | HGX | HGXK3-cap |
|---|---|---|---|---|---|---|---|---|---|---|
| g4-E (start) | 1 | 29.23 [23.21, 37.92] | 0.36 | 10.39 | 60% | 453k | 36 | 87 | 6.8 | 5.4 |
| g5-A same recipe | 1 | 30.90 [24.21, 40.12] | 0.31 | 9.45 | 66% | 465k | 30 | 99 | 7.8 | 8.1 |
| g5-A | 0 | 27.95 [21.42, 37.97] | 0.35 | 9.75 | 66% | 419k | 25 | 105 | 7.8 | 6.3 |
| g5-B stronger fixed opponents | 1 | 17.41 [14.68, 20.94] | 0.55 | 9.59 | 37% | 355k | 21 | 48 | 3.3 | 6.7 |
| g5-B | 0 | 15.95 [13.51, 18.90] | 0.64 | 10.24 | 30% | 300k | 18 | 52 | 4.2 | 4.1 |
| **g5-C half the minibatches** | 1 | **39.20 [30.52, 51.93]** | 0.23 | 9.14 | 70% | 478k | 38 | 103 | 12.2 | 7.8 |
| g5-C | 0 | 39.74 [32.34, 50.22] | 0.25 | 9.99 | 63% | 443k | 44 | 113 | 9.3 | 7.6 |

(The last four columns are kills per death against that opponent.)

- **Twice the data per update (g5-C) is the best arm**, mostly by dying less. Its interval overlaps g5-A's, so this needs
  the fresh seeds. It also changed the number of updates (half as many), so "less noise" and "fewer steps" are not separated.
- **The prediction for B was wrong.** Stronger fixed opponents made it worse, against HGX most of all (3.3 from 6.8).
  Note that B also dropped R1 and H-anneal from the pool, so the cause may be the lost variety.
- A is about level with g4-E: more of the same recipe gives little.
- Against the two strongest opponents the best is still about 8 to 12 to 1, well below 20.

### Goal round 6: plan (written before running)

First the confirmation of g5-C. Fixed now, before any of it runs: temperature 1, seeds 20261 and 910334 (64 arenas each,
the proposed rule), and 910335 (256 arenas). 20261 has been used on earlier candidates; 910334 and 910335 never.

Then three arms of 200M steps from g5-C, all with g5-C's settings and pool (`experiments/round6.sh`):

- **g6-A** control: the same again (16 minibatches).
- **g6-B** 8 minibatches: twice the data per update again.
- **g6-C** past selves in free-for-all arenas always at level 45 (`--opp-min-level 45`, was 30), to train against grown tanks.

Predicts B above A if noise is the limit; C better against HGX and HGXK3-cap. Evaluation: temperature 1, seed 5150, 256 arenas.

### g5-C confirmation: passes both proposed numbers on both seeds

Hard field, temperature 1, all fixed before the runs. The test itself is still a proposal the user has not confirmed.

| Seed | Arenas | KDR | Deaths/h | Never died | Score | KDR after hours 1, 2, 3 |
|---|---|---|---|---|---|---|
| 20261 | 64 | 28.31 [17.68, 53.48] | 0.30 | 64% | 466k | 17.4, 24.4, 28.3 |
| 910334 | 64 | 49.06 [32.47, 82.34] | 0.18 | 69% | 495k | 34.3, 43.7, 49.1 |
| 910335 | 256 | 37.66 [29.74, 48.95] | 0.23 | 66% | 482k | 26.5, 35.4, 37.7 |

All 384 arenas: 10,137 kills, 273 deaths, KDR 37.1, 0.24 deaths/h. By opponent (kills / deaths): large 3773/97 = 39,
R2 5381/56 = 96, HGX 560/61 = 9.2, HGXK3-cap 423/40 = 10.6. On seed 20261 the lower end of the interval is
still below 20. 20261 was also used on earlier candidates; the other two seeds were new.

Round 4 agents at temperature 0 on a fresh seed (910333, 256 arenas): g4-E 31.47, 0.38; g4-D 24.83, 0.31; g4-F 23.69, 0.30.

**What the kills look like** (24 kills from 6 arenas, first 14 minutes; frames of six in `docs/img/g5-C-kills.png`,
g5-C blue, victim red):

- No sign of a simulator bug: ordinary bullets, long range, g5-C at full health.
- **It camps in the corner.** 17 of the 24 kills were from the outer corner of the arena and 20 from a wall. After minute 8
  it spends 44% of its time in a corner and 82% at a wall (10 arenas, 8 minutes). HGXK3-cap does the same (56%, 87%), so training did
  not invent it.
- **That may be what the test rewards:** the arena is 5,000 wide, so a corner reaches much of the map and victims
  keep coming. The real free-for-all map is 22,300 wide. Whether the KDR holds there has not been measured, and passing this test
  does not show it. That is the next measurement.

### Full-size map check: plan (written before running)

`eval_goal.py --map full` (not part of the goal test, which is unchanged): map 22,300 wide, 1,000 shapes, 47 players (the candidate,
11 seats for each of the four hard-field agents, hunter, farmer), 48 arenas × 3 h, seed 920001, for g5-C and HGXK3-cap
(`experiments/fullmap.sh`, after round 6). Predicts fewer kills per hour, since a corner sees less traffic, and a KDR well
below 37 for g5-C but still above HGXK3-cap.

### Goal round 6: results (hard field, seed 5150, 256 arenas, temperature 1)

| Agent | KDR | Deaths/h | Agent kills/h | Never died | Score | large | R2 | HGX | HGXK3-cap |
|---|---|---|---|---|---|---|---|---|---|
| g5-C (start) | 39.20 [30.52, 51.93] | 0.23 | 9.14 | 70% | 478k | 38 | 103 | 12.2 | 7.8 |
| g6-A control | 42.80 [35.20, 52.23] | 0.23 | 9.70 | 62% | 462k | 38 | 190 | 10.6 | 8.7 |
| g6-B 8 minibatches | 35.95 [27.28, 49.70] | 0.24 | 8.75 | 70% | 464k | 43 | 95 | 8.8 | 7.4 |
| g6-C opponents level 45 | 38.12 [30.03, 50.48] | 0.24 | 9.13 | 70% | 483k | 32 | 150 | 10.7 | 9.2 |

No arm differs from g5-C beyond the noise. Neither prediction held. This recipe has levelled off, so g5-C stays the best.

### Full-size map: results. The agent hides

22,300 wide, 47 players, 48 arenas × 3 h, seed 920001 (not the goal test):

| Agent | Agent kills | Deaths | Agent kills/h | Deaths/h | Bot kills/h | Score |
|---|---|---|---|---|---|---|
| g5-C | 8 | 1 | 0.06 | 0.007 | 11.5 | 171k |
| HGXK3-cap | 10 | 11 | 0.07 | 0.08 | 14.0 | 171k |

- **The goal-test result does not carry over.** On the real map size g5-C almost never dies and almost never fights: one
  kill of another agent every 18 hours. A KDR from 8 kills and 1 death means nothing. In the small arena opponents come to its corner; here they do not.
- Its score is also below the opponents', except HGXK3-cap (171k against 165k to 324k).
- So the small-arena test alone would accept an agent that only defends. A full-size-map condition with a minimum number of
  kills per hour is proposed to the user as an addition; the small-arena numbers are unchanged.

### Goal round 7: plan (written before running)

Hypothesis: the agent hides because nothing pays it to hunt. A kill has been worth at most 0.25, about 4 seconds of the holding reward
at 100k score, and only 5% of learners train on full-size maps. Three arms of 200M steps from g5-C, with its settings and a new phase
`F-fullmap` (45% of learners on full-size maps; `experiments/round7.sh`):

- **g7-A** full-size maps only, no kill reward.
- **g7-B** plus a kill reward of 1.0 for agents, not bots (capped at what dying would cost, as always).
- **g7-C** plus the same kill reward and a fifth of the holding reward (0.002).

Evaluation: goal test (seed 5150, 256 arenas) and the full map (seed 920001, 48 arenas), temperature 1. Predicts A changes little, B hunts more,
C most, with more deaths in both. The question is whether kills rise faster than deaths.

### 2026-12-26: the goal test is confirmed and frozen

The user chose "small arena plus full-size map" at 22:19 UTC: KDR at least 20 and at most 0.5 deaths/h on both maps, plus at least 5 kills
of frozen agents per hour on the full-size map. Three details were not spelled out in the question and were set here, then reported to them:
the field is the harder one (large, R2, HGX, HGXK3-cap); the full map uses 48 arenas; both maps need seed 20261 and a fresh seed.
Round 7 was already training by then, with its plan and evaluation unchanged. No agent passes yet: g5-C passes the small arena and fails the full map.

### 2026-12-26 22:21 UTC: the goal is now score speed

The user, minutes after confirming the kill/death test: "It should be an active agent that farms points quickly. That should be the ultimate goal: to increase
score as quickly as possible. All other things are instrumental (it can't die, killing other agents). But the main goal should be getting score as
quickly as possible in real ffa". The kill/death test stays in the repo unchanged as a side measure.

**Measure (proposal, to be confirmed):** `python/eval_score.py`, the full-size map with 47 players, one candidate per arena, everybody starting at level 1.
Main number: net points per hour, which is points gained minus points lost by dying. It counts deaths exactly as much as they cost.
In the three-hour full-map matches the old R2 averaged 324k points, `large` 258k, HGX 229k, and g5-C and HGXK3-cap about 171k and 165k. So the round 1 to 6 line
is the wrong starting point for this goal.

**Plan:** measure every agent, 48 arenas × 60 minutes, seed 5150 (`experiments/score_baseline.sh`). Round 7 finishes training, because g7-A (full-size maps, no kill
reward) is also a first try at this goal, but its kill/death evaluations are dropped. Predicts R2 first among the old agents and g7-A above g5-C.

### Score speed: baseline of every agent (full-size map, 48 arenas × 60 min, seed 5150)

| Agent | Net points/h | Gross points/h | Avg score | Kills/h (all) | Deaths/h |
|---|---|---|---|---|---|
| **g7-A** full-size maps, no kill reward | **282k [251k, 313k]** | 301k | 140k | 16 | 0.10 |
| R2, temperature 0.5 | 237k [213k, 262k] | 281k | 117k | 23 | 0.56 |
| R2 | 223k [198k, 248k] | 282k | 109k | 26 | 0.67 |
| A | 200k [178k, 223k] | 220k | 95k | 37 | 1.15 |
| R1 | 189k [177k, 200k] | 194k | 91k | 29 | 0.56 |
| large | 178k [168k, 188k] | 178k | 88k | 24 | 0.06 |
| HGX | 173k [161k, 185k] | 175k | 88k | 16 | 0.06 |
| g7-C kill reward, small holding reward | 170k [160k, 181k] | 174k | 81k | 24 | 0.04 |
| g4-E | 156k [151k, 162k] | 156k | 84k | 18 | 0.02 |
| g7-B kill reward | 145k [134k, 157k] | 149k | 86k | 18 | 0.06 |
| HGXK3-cap | 144k [137k, 151k] | 145k | 77k | 18 | 0.04 |
| g5-C | 144k [137k, 151k] | 144k | 82k | 16 | 0.02 |

- **Training on full-size maps doubled score speed in 200M steps** (g7-A against g5-C, its start).
- **A kill reward works against it again** (g7-B, g7-C), as in December. Kills give only 3 to 6% of anybody's points; the rest is shapes.
- g5-C's points come ever more slowly (35k in minutes 5 to 15, 18k in minutes 45 to 55), while g7-A keeps its pace better (46k, then 37k). The reward is on the
  logarithm of the score, so points are worth less the more the agent has. That is the opposite of the goal.
- Round 7's kill/death evaluations were dropped, so its kill/death numbers are unknown.

### Score round 8: plan (written before running)

First g7-A and R2 on a fresh seed (930001). Then three arms of 200M steps from g7-A, phase `F-fullmap`, no kill reward (`experiments/round8.sh`):

- **g8-A** control: the same again.
- **g8-B** reward on points themselves: 0.001 per point, nothing for holding, a fixed 5 for a death (5,000 points). Pays the same for a point at any score.
- **g8-C** free-for-all matches three times longer (30 minutes on the biggest map). Training has only ever seen the first 10 minutes; the test is 60.

Evaluation: `eval_score.py`, seed 5150, 48 arenas. Predicts B gains most, late in the match; C a smaller gain, also late; A a small gain.
B's critic starts out fitted to another reward, so an early dip is expected.

Correction to "the agent hides" (full-size map, 2026-12-26): that was inferred from the kill count, not seen. In one match watched for 11 minutes, g5-C moved about
as much as g7-A (160 and 168 units/s), was never at a wall and farmed shapes, a quarter of the time in the central nest. It avoids fighting other agents and it scores slowly,
but it does not sit still. The corner camping was only measured in the small arena. One match each is too little to say how g7-A scores faster.

### 2026-12-27: the score test is confirmed and frozen

The user chose 450,000 net points per hour at 01:08 UTC: 48 one-hour full-size matches from level 1 with 47 players, on seed 20261 and a fresh seed.

### Score round 8: results (full-size map, 48 arenas × 60 min, seed 5150)

| Agent | Net points/h | Gross points/h | Avg score | Kills/h (all) | Deaths/h |
|---|---|---|---|---|---|
| g7-A (start) | 282k [251k, 313k] | 301k | 140k | 16 | 0.10 |
| g8-A control | 285k [251k, 320k] | 292k | 144k | 16 | 0.06 |
| **g8-B paid per point** | **411k [374k, 447k]** | 451k | 194k | 19 | 0.27 |
| g8-C matches 3× longer | 267k [244k, 290k] | 267k | 131k | 17 | 0.00 |

Fresh seed 930001: g7-A 264k [234k, 295k], R2 216k [188k, 243k], so g7-A's lead holds, though the intervals touch.

- **Paying for points directly is the largest gain yet** (+46% on g7-A), as predicted. It dies more often (0.27/h), which costs it 40k points an hour.
- More of the same (A) and longer matches (C) gave nothing. Neither small gain that was predicted for them appeared.

### Score round 9: plan (written before running)

g8-B on fresh seed 930002, then three arms of 200M steps from g8-B with its reward (`experiments/round9.sh`):

- **g9-A** control: the same again.
- **g9-B** longer view: γ 0.9995 instead of 0.999 (half the weight at about 220 s of game time instead of 110 s). Should value staying alive and high-value spots more.
- **g9-C** only free-for-alls at the real density (phase `G-score`: 80% on the full-size map, no duels, no small arenas). Without duels the
  kickstarting to `large` has nothing to act on.

Evaluation: seed 5150. Predicts C gains most (nearly twice the relevant data), B fewer deaths, A a small gain.

### Score round 9: results (full-size map, 48 arenas × 60 min, seed 5150)

| Agent | Net points/h | Gross points/h | Avg score | Kills/h (all) | Deaths/h |
|---|---|---|---|---|---|
| g8-B (start) | 411k [374k, 447k] | 451k | 194k | 19 | 0.27 |
| g9-A control | 459k [411k, 506k] | 508k | 215k | 12 | 0.19 |
| g9-B γ 0.9995 | 423k [384k, 460k] | 430k | 194k | 21 | 0.04 |
| **g9-C only full-density free-for-alls** | **491k [459k, 523k]** | 541k | 216k | 12 | 0.33 |

g8-B on fresh seed 930002: 402k [364k, 439k], so round 8's gain holds.

- As predicted, C gains most, and B dies least (0.04/h) but farms more slowly. Unlike in round 8, the control also gained.
- Fewer kills than any earlier agent: it leaves other tanks alone.

**The score test on g9-C**, fixed now before running: temperature 1, seeds 20261 and 930003, 48 × 60 min.

### Score round 10: plan (written before running)

From g9-C, phase `G-score`, 200M steps each (`experiments/round10.sh`): **g10-A** control; **g10-B** γ 0.9995, to combine B's survival with C's speed; **g10-C** death cost 30 instead
of 5 (30,000 points), since dying costs g9-C about 50k points an hour. Also g9-C at temperatures 0.5 and 0, seed 5150. Predicts B and C die less; net gains of up to 10%.

Where g9-C's points come from (two 9-minute matches): squares and triangles 66% and 42%, pentagons 33% and 38%, alpha pentagons 0% and 19%. Ordinary farming on the move,
with no sign of a simulator exploit. Short early matches only, so the shares later in an hour may differ.

### 2026-12-27: g9-C passes the score test

Fixed before the runs: g9-C, temperature 1, 48 one-hour matches per seed. Pass mark 450,000 net points/h on both.

| Seed | Net points/h | Gross points/h | Avg score | Deaths/h | Matches at or above 450k | Result |
|---|---|---|---|---|---|---|
| 20261 | 470k [428k, 509k] | 555k | 215k | 0.40 | 33 of 48 | passes |
| 930003 (new) | 483k [438k, 523k] | 557k | 224k | 0.27 | 32 of 48 | passes |

First attempt at this test by any agent. The margin is small: the lower ends of both 90% intervals are below the mark, so a repeat on other seeds could
fall short. In the same matches the frozen opponents made 140k (HGXK3-cap) to 248k (R2). Dying costs g9-C 74k to 85k points an hour, the clearest room for improvement.

Temperature, seed 5150: 0.5 gives 455k [408k, 498k], 0 gives 515k [471k, 554k], against 491k at 1. No clear effect.

### Score round 10: results (full-size map, 48 arenas × 60 min, seed 5150)

| Agent | Net points/h | Gross points/h | Avg score | Kills/h (all) | Deaths/h |
|---|---|---|---|---|---|
| g9-C (start) | 491k [459k, 523k] | 541k | 216k | 12 | 0.33 |
| g10-A control | 440k [403k, 474k] | 497k | 221k | 18 | 0.29 |
| g10-B γ 0.9995 | 463k [423k, 499k] | 520k | 214k | 13 | 0.35 |
| g10-C death cost 30 | 508k [472k, 542k] | 559k | 241k | 11 | 0.23 |

The recipe has levelled off near 500k: no arm differs from g9-C beyond the noise. C died least, as predicted; B did not. g10-C is slightly ahead at most.

### Score round 11: plan (written before running)

g10-C and g9-C on fresh seed 930004, paired. Then three arms from g10-C with its reward, phase `G-score` unless noted (`experiments/round11.sh`):

- **g11-A** 400M steps with 8 minibatches: is it noise and length that hold it back?
- **g11-B** 200M steps with an entropy bonus of 0.003: the policy has become narrow (entropy 0.6 to 0.8, against about 1.6 when round 8 started).
- **g11-C** 200M steps with a random scripted build every life (phase `G-builds`). Every agent in this line ends as a Sprayer with no movement points, a build picked when
  the goal was different. This is a diagnostic, not a candidate: afterwards the same policy can be measured on each tank, to see which farm faster.

Evaluation: seed 5150 for A and B; C by tank. Predicts A up to 10%, B no change, C finds at least one tank clearly faster than the Sprayer.

### Score round 11: results (full-size map, 48 arenas × 60 min, seed 5150)

| Agent | Net points/h | Gross points/h | Avg score | Kills/h (all) | Deaths/h |
|---|---|---|---|---|---|
| g10-C (start) | 508k [472k, 542k] | 559k | 241k | 11 | 0.23 |
| g11-A 400M steps, 8 minibatches | 532k [505k, 558k] | 566k | 233k | 8 | 0.23 |
| **g11-B entropy bonus 0.003** | **543k [504k, 579k]** | 601k | 250k | 10 | 0.29 |
| g11-C trained on random builds, here choosing its own | 490k [442k, 533k] | 596k | 237k | 5 | 0.48 |

Fresh seed 930004: g9-C 487k [448k, 524k], g10-C 471k [430k, 510k]. So g10-C was not an improvement.

Next, before planning round 12: g11-A and g11-B on fresh seed 930005, and g11-C on every tank (`python/eval_builds.py`: all seats play it with random
scripted builds, points per hour at level 45 by tank).

### Farming speed by tank: the Sprayer was the wrong build

`eval_builds.py`: g11-C (trained on random scripted builds) in all 45 seats, 48 arenas × 40 min, seed 5150. Points per hour at level 45. Tanks with at least 15 hours of play:

| Tank | Points/h | Deaths/h | | Tank | Points/h | Deaths/h |
|---|---|---|---|---|---|---|
| **Octo Tank** | **549k [523k, 573k]** | 0.05 | | Skimmer | 244k | 0.14 |
| Triple Twin | 393k [373k, 412k] | 0.07 | | Streamliner | 214k | 0.39 |
| Spread Shot | 390k [372k, 408k] | 0.31 | | Gunner Trapper | 209k | 0.10 |
| Penta Shot | 369k [355k, 382k] | 0.08 | | Predator | 198k | 0.88 |
| Auto 5 | 367k [350k, 384k] | 0.29 | | Ranger | 172k | 0.72 |
| Auto Gunner | 292k [282k, 300k] | 0.17 | | Stalker | 162k | 0.91 |
| Fighter | 275k | 1.11 | | Battleship | 157k | 3.41 |
| Auto 3 | 274k | 0.41 | | Auto Trapper, Rocketeer, Hybrid, Annihilator | 138k to 154k | 0.0 to 0.8 |
| Triplet | 259k | 0.03 | | Tri-Trapper, Mega Trapper | 80k to 85k | 0.2 to 0.5 |
| **Sprayer** | **246k [236k, 255k]** | 0.07 | | | | |

- **The Octo Tank farms 2.2 times as fast as the Sprayer,** which every agent of this line has chosen since December. Tanks that fire all around or in a wide
  fan lead the list: farming rewards hitting many shapes at once.
- Limits: this ranks tanks as g11-C drives them, for farming, against copies of itself. Drone tanks (Overlord, Necromancer, Manager) had almost no time at level 45 and died
  a lot, so they show that it can't drive them, not that they are bad. It says nothing about fights between players.

Fresh seed 930005: g11-B 551k [512k, 586k], g11-A 489k [453k, 524k]. g11-B, with the entropy bonus, is the best agent so far: 547k over two seeds.

### Score round 12: plan (written before running)

A new switch, `--open-upgrades 1`, resets only the stat and tank-upgrade choices to even odds; everything else is kept. Phase `G-score`, 200M steps, 16 minibatches, death cost 30
(`experiments/round12.sh`):

- **g12-A** from g11-C (drives every tank), choices reset, entropy bonus 0.003.
- **g12-B** from g11-B (best agent, but only knows the Sprayer), choices reset, entropy bonus 0.003.
- **g12-C** as A with an entropy bonus of 0.01, in case A settles too early.

Evaluation: seed 5150. Predicts A and C settle on the Octo Tank and go well past 550k; B lags behind because it must learn to drive it.

### 2026-12-27 08:43 UTC: direction after the goal was reached

The user: "keep improving and making it better. it should get more score even quicker, and win against strong versions and adversarial versions. it should try not to die at
all and reach infinite kd. most importantly, optimize for highest score over the long run and fastest score acquisition". So after round 12: (1) keep raising score speed and
long-run score; (2) train adversaries that only hunt the best agent, measure its deaths against them, and train against them. The frozen tests do not change.

Lineage of g11-B, from the run configs: A (2.94B steps, small network), copied into the large network (60M), R2 (1B), HGXK3 and annealing (400M), g1-O (150M), g4-E, g5-C, g7-A, g8-B,
g9-C, g10-C, g11-B (200M each). About 5.95B decisions of 0.16 s, or 30 years of play.

### Score round 13: plan (written before running, and before round 12's evaluation)

The user, 09:00 UTC: "keep improving the score until it is as high as possible. aim for 700,000". Read as net points per hour on `eval_score.py`; the frozen test's pass mark stays 450,000.

Near the end of round 12's training g12-A mostly takes Flank Guard, Quad Tank and Octo Tank, and its score per minute peaks at 9,600, against 4,600 for g11-B. So round 13 is queued from g12-A straight
away, to keep the GPU busy; it gets stopped if g12-A does not beat g11-B's 543k on seed 5150. Phase `G-score`, 200M steps, entropy bonus 0.003, death cost 30 (`experiments/round13.sh`):

- **g13-A** control. **g13-B** 8 minibatches (less noise). **g13-C** γ 0.9995 (longer view, for long-run score and fewer deaths).

First g12-A on fresh seed 930006. Predicts all three improve on g12-A, because the new build is young, and C dies least.

### Score round 12: results

Seed 5150, 48 one-hour matches:

| Agent | Net points/h | Avg score | Deaths/h | Tank |
|---|---|---|---|---|
| **g12-A** (from g11-C, choices reset, entropy 0.003) | **1,173k [1,093k, 1,248k]** | 541k | 0.17 | Octo Tank |
| g12-C (as A, entropy 0.01) | 730k [680k, 775k] | 299k | 0.38 | not checked |
| g12-B (from g11-B, choices reset) | 564k [518k, 605k] | 263k | 0.38 | Sprayer |
| g11-B (previous best) | 543k | | | Sprayer |

- **g12-A more than doubles the best score.** Most matches end between 1.2M and 1.4M; the weakest are matches where it died late. B lagged as predicted, staying with the Sprayer.
- **Exploit check,** because the jump is larger than predicted. In two 9-minute local matches against the frozen field its points came about a third each from small shapes, nest pentagons and other big
  shapes, 7 to 8% from alpha pentagons. The largest single gains were about 3,000, an alpha pentagon's normal value. It sat in the pentagon nest in the middle and almost never at the map edge.
  Stats: 7 each in bullet speed, penetration, damage and reload, 5 in health regeneration, none in movement. No sign of a scoring bug in that.
- **Limits of the check:** the simulator refills a destroyed shape on the next tick, so an agent that shoots all around is never short of targets; score speed depends on that rule.
  The recorded parity scenarios do not include the Octo Tank itself (its barrels are ordinary ones that other scenarios cover).

Fresh seed 930006 is running; round 13 follows by itself.

### Side measurement: how much of g12-A's speed comes from instant shape replacement? (plan, written before running)

The simulator keeps 1,000 shapes on the map: a destroyed one is replaced on the next tick, at a random place on the whole map, and the place decides what it is (the middle 1% of the
area gives pentagons, the ring around it, 3%, gives crashers). This was copied from diepcustom, which is itself a reconstruction of the game. Community wiki pages say the number of
shapes follows the player count but give no replacement time, so **the real game's rate is not established**.

A 5-minute local match shows why it matters: about 95 shapes a second are destroyed across the map by all 47 players, and 3.4 a second reappear in the centre, where g12-A sits. Its supply
there depends on how fast everyone else farms.

`experiments/shape_refill.sh` builds private copies of the simulator where a destroyed shape waits 0, 2, 10 or 30 seconds (0 gave the same match as the original). `src/` and the frozen
test stay unchanged and these are not test results. g12-A, 24 one-hour matches each, seed 5150; g11-B at 0 and 10 seconds for comparison. Predicts a large drop at 10 seconds and more,
with g12-A still ahead of g11-B.

Fresh seed 930006 (the frozen simulator, 48 matches): **g12-A 1,286k [1,250k, 1,318k]** net points/h, average score 589k, 0.12 deaths/h. The step up is confirmed; both seeds are far above
700,000. The frozen test on seed 20261 and 930007 follows round 13, for whichever agent is chosen.

### Side measurement: results

g12-A, seed 5150, 24 one-hour matches per row (private simulator copies, not test results):

| A destroyed shape comes back after | Net points/h | Deaths/h | Earlier agents, net points/h |
|---|---|---|---|
| next tick (the simulator's rule) | 1,144k [1,025k, 1,255k] | 0.21 | 140k to 238k |
| 2 s | 1,006k [918k, 1,079k] | 0.17 | 111k to 196k |
| 10 s | 563k [543k, 584k] | 0.21 | 65k to 98k |
| 30 s | 198k [174k, 222k] | 0.17 | 34k to 45k |

- **The absolute score depends heavily on the refill rule:** half is gone at 10 seconds and 83% at 30. Above 700,000 needs replacement within a few seconds. The real rate is not known,
  so 1.2M is a number for this simulator, not a forecast for the real game.
- **The ranking does not:** g12-A stays 4 to 8 times as fast as the earlier agents in the same matches, and dies no more often.
- g11-B at 0 and 10 seconds is still running, to check that the Octo Tank also wins when shapes are scarce.
- Next: one arm of round 14 trains with varied refill delays, so the agent does not lean on one unproven rule. The frozen test keeps the original rule.

g11-B in the same slower-refill matches: 549k at the simulator's rule, 246k [219k, 273k] at 10 s. So g12-A is about twice as fast as g11-B under either rule: the Octo Tank does not
only win when shapes come back at once.

### Score round 13: results

Seed 5150, 48 one-hour matches:

| Agent | Net points/h | Avg score | Deaths/h |
|---|---|---|---|
| **g13-C** (γ 0.9995) | **1,326k [1,306k, 1,344k]** | 609k | 0.15 |
| g13-A (control) | 1,293k [1,252k, 1,324k] | 602k | 0.08 |
| g13-B (8 minibatches) | 1,244k [1,170k, 1,309k] | 580k | 0.19 |
| g12-A (start) | 1,173k [1,093k, 1,248k] | 541k | 0.17 |

A small step up; the three arms are within noise of each other, and the predicted lower death rate for C did not show. g13-C is the chosen candidate; the frozen test runs on it (20261 and 930007).
The gains are levelling off near 1.3M: g13-C earns points at almost the same rate in every match.

### Round 14: plan (written before running)

All 200M steps, 16 minibatches, entropy bonus 0.003 (`experiments/round14.sh`):

- **g14-A** from g13-C, unchanged recipe (control).
- **g14-B** the same, but every match draws its own shape replacement delay from 0, 2, 5, 10 and 20 seconds (private simulator copy, as above).
- **h14, the first hunter:** starts from g11-C (drives every tank) with the build choices reset, and is paid 30 for each kill of g13-C, almost nothing for points (0.0002 each) and −1 for dying.
  New phase `H-hunt`: 16 hunters, mostly starting at level 30 to 45, against 6 level-45 copies of g13-C on an 11,000-wide map. New trainer option `--kill-agents-only 2` pays only for killing the prey.

Evaluation: A and B on seed 5150 and at a 10-second delay, against g13-C. `python/eval_hunted.py` is new: the score test's match with 8 of the 44 frozen-agent seats given to h14; it reports
g13-C's and g14-A's deaths and score. All are side measures. Predicts A within noise of g13-C; B a little lower at the normal rule and clearly better at 10 seconds; g13-C dies several times
an hour with 8 hunters around, since it has never met one.

**g13-C on the frozen score test: passes with a wide margin.** Seed 20261: 1,342k [1,321k, 1,359k], 0.02 deaths/h (one death in 48 hours of play). Fresh seed 930007: 1,255k [1,196k, 1,306k],
0.19 deaths/h. The pass mark is 450k and the current target 700k. The limit found above still applies: these numbers hold with shapes replaced on the next tick.

### Round 14: results

| Agent | Net points/h, 48 matches, normal rule | Deaths/h | At a 10 s shape delay, 24 matches | With 8 hunters, 24 matches |
|---|---|---|---|---|
| g13-C (start) | 1,326k [1,306k, 1,344k] | 0.15 | 552k [505k, 591k] | 1,245k [1,127k, 1,340k], 0.21 deaths/h |
| g14-A (unchanged recipe) | 1,258k [1,193k, 1,312k] | 0.06 | 568k [521k, 599k] | 1,267k [1,135k, 1,376k], 0.21 deaths/h |
| g14-B (varied delays) | 1,136k [1,060k, 1,202k] | 0.23 | 525k [505k, 544k] | |

- **No improvement.** g14-A is within noise of g13-C. g14-B is worse at the normal rule and not better at the 10-second one, so varied delays bought nothing. g13-C stays the best agent.
- **Why it levels off: the agent already takes most of what reaches the centre.** About 95 shapes a second are destroyed map-wide; 1% come back in the nest, worth 274 points on average
  (95% pentagons at 130, 5% alphas at 3,000), and 3% in the ring as crashers, worth 17. That is about 1.1M points an hour, and g13-C gets 1.3M with the shapes it finds on the way. At a
  10-second delay 42 shapes a second are destroyed (44%), and its score falls to about the same share (42%). This is an estimate from one 5-minute match, but it fits both. More score from here means
  farming outside the nest as well, at 17 points a shape, so expect tens of percent at most, not another doubling.
- **The hunter works up close and hardly matters in a real match.** In training (16 hunters, 6 prey, small map) the prey's life fell from 138 to 47 seconds. On the full map 8 hunters
  changed nothing measurable: they start at level 1 like everybody, and g13-C is at level 45 before they are dangerous. The prediction of several deaths an hour was wrong.

### Round 15: plan (written before running)

`experiments/round15.sh`. First, 24-match side measures of g13-C: with 24 hunters (h14), with 8 copies of g12-A as rivals for the nest, and four-hour matches without hunters. Then 200M steps each:

- **g15-A** from g13-C, with h14 driving the frozen opponents in 3 of 8 arenas. **g15-B** the same with a death cost of 100 instead of 30.
- **h15** from h14, against g13-C on a larger map with half the hunters starting at level 1 (new phase `H-wide`), so that it learns the whole hunt.

Evaluation: seed 5150, and 24 hunters of each kind. Predicts 24 hunters do cost g13-C lives; A and B die less against h14 and keep their score; h15 is more dangerous than h14.

### Round 15: results

Score test match, seed 5150, 48 matches; the hunted columns are 24 matches with 24 of the 44 frozen-agent seats given to hunters:

| Agent | Net points/h | Deaths/h | With 24 h14 hunters | Deaths/h | With 24 h15 hunters | Deaths/h |
|---|---|---|---|---|---|---|
| g13-C (start) | 1,326k [1,306k, 1,344k] | 0.15 | 847k [718k, 970k] | 0.83 | 1,314k [1,152k, 1,456k] | 0.46 |
| **g15-A** (trained against h14) | 1,314k [1,280k, 1,342k] | 0.06 | **1,083k [996k, 1,163k]** | **0.21** | **1,530k [1,443k, 1,599k]** | 0.21 |
| g15-B (same, death cost 100) | 1,335k [1,304k, 1,359k] | 0.06 | 966k [876k, 1,053k] | 0.25 | 1,374k [1,220k, 1,505k] | 0.42 |

- **Training against the hunter worked.** With 24 h14 hunters in the match g15-A dies a quarter as often as g13-C (5 deaths against 20 in 24 hours of play) and scores 28% more, at no cost in
  normal matches. The higher death cost added nothing. **g15-A is the new best agent.**
- h15, trained for a more realistic hunt, is less dangerous than h14. Prediction wrong.
- **Four-hour matches** (g13-C, 24 matches, no hunters): 1,412k points an hour, 5.6M points at the end, 0.06 deaths/h. The speed holds over long runs.
- **Against strong rivals** (8 copies of g12-A in the match): g13-C 645k points an hour, the g12-A copies 618k each. Only slightly ahead of its predecessor, and half its usual speed.

**Correction to round 14's explanation.** I wrote that the agent already takes most of what reaches the centre, so that only tens of percent are left. The rival matches contradict it: nine Octo Tanks
together make about 5.6M points an hour. In one 10-minute local match (second half) the copies spent most of their time outside the centre and still earned 180 to 280 points a second each,
against 212 for g13-C in the same setting without copies. So the supply in the centre is not a hard ceiling, and how much room is left is unknown.

### Round 16: plan (written before running)

`experiments/round16.sh`, 200M steps each, h14 in the opponent pool as in round 15:

- **g16-A** from g15-A with the tank and stat choices reset to even odds again. That reset gave the largest gain so far; the agent farms much better now and may value tanks differently.
- **g16-B** from g15-A with three times the learning rate (3e-4) and an entropy bonus of 0.005, to leave the plateau.
- **h16** a hunter from h14, now against g15-A (phase `H-hunt`).

Evaluation: seed 5150, and 24 h16 hunters in 48 matches for g15-A and both arms. Predicts A returns to the Octo Tank with a similar score, B gains a little, and h16 costs g15-A more lives than h14 does.

### Round 16: results, and the frozen test on g15-A

- **g15-A passes the frozen score test:** 1,243k [1,167k, 1,309k] on seed 20261 with 0.02 deaths/h, and 1,315k [1,271k, 1,351k] on fresh seed 930008 with 0.15 deaths/h. Level with g13-C.

| Agent | Net points/h (seed 5150) | Deaths/h | With 24 h16 hunters (48 matches) | Deaths/h |
|---|---|---|---|---|
| **g15-A** (start) | 1,314k [1,280k, 1,342k] | 0.06 | **1,254k [1,183k, 1,320k]** | **0.12** |
| g16-A (choices reset) | 1,311k [1,268k, 1,347k] | 0.12 | 1,152k [1,070k, 1,230k] | 0.44 |
| g16-B (3x learning rate, more entropy) | 1,280k [1,242k, 1,309k] | 0.19 | 1,126k [1,037k, 1,216k] | 0.46 |

- **The plateau is real for this recipe:** rounds 13 to 16 all end between 1.14M and 1.34M whatever was changed. g15-A stays the best agent.
- **h16, trained against g15-A, does it little harm:** 0.12 deaths/h with 24 of them in the match. Prediction wrong; the hunters start every match at level 1 and rarely catch it.
- g16-A and g16-B die about four times as often as g15-A against h16. h16 hunts in its own way, so resistance to hunters is easily lost.

### Round 17: plan (written before running)

The reset choices keep leading to the Octo Tank, but the ranking behind that came from one policy (g11-C) that drives every tank a little, and drone tanks barely got a fair try. So one specialist per
tank: from g11-C, 150M steps, every life heads for the same tank (new option `--build-target`; stats still random per life), same reward as before (`experiments/round17.sh`):

- **s17-octo** (control), **s17-ttwin** (Triple Twin), **s17-overlord** (Overlord), **s17-necro** (Necromancer).

Evaluation: `eval_builds.py` with the specialist in all 45 seats, points per hour at level 45, 24 matches of 40 minutes. These numbers compare the four with each other only, not with `eval_score.py`.
Predicts the Octo Tank stays ahead of the Triple Twin; no firm prediction for the drone tanks. If one beats the Octo control clearly, the next round trains it in the score setting.

### Round 17: results

`eval_builds.py`, each specialist in all 45 seats, 24 matches of 40 minutes, level 45:

| Specialist | Points/h | Deaths/h |
|---|---|---|
| **Octo Tank** (control) | **617k [606k, 627k]** | 1.27 |
| Triple Twin | 444k [438k, 451k] | 0.57 |
| Overlord | 103k [98k, 108k] | 2.18 |
| Necromancer | 70k [66k, 75k] | 2.17 |

- **The Octo Tank stays the best farming tank,** now also against a Triple Twin specialist with the same training. As predicted.
- The drone tanks are far behind after 150M steps. They started from a policy that could hardly drive them, so this shows they are hard to learn here, not that they are bad tanks.
- No new tank to move to, so the plateau is not about the tank.

### Reach and supply: why the score may level off (hypothesis, being measured)

Octo bullets fly up to about 3,900 units, well past the screen, so one tank covers a circle of several percent of the map. From the numbers of round 14 (95 shapes destroyed and replaced a second),
what appears within about 3,000 units of the middle is worth roughly 380 points a second, 1.4M an hour, which is where the score stands. That would also fit the rival matches: nine Octo Tanks destroy
more shapes, so more come back everywhere. `python/eval_supply.py` is new and measures it directly: the value of the shapes appearing within reach against the points gained.

### Round 18: plan (written before running)

The user also asked for an agent that wins against strong versions, and g13-C only just beat its predecessor in shared matches. 200M steps from g15-A, 7 fixed opponents: `large`, R1, h14, h16, g15-A twice
and g13-C (`experiments/round18.sh`):

- **g18-A** score reward as before. **g18-B** also 5 (worth 5,000 points) for killing an agent, since a dead rival frees its share of the shapes.

Evaluation: seed 5150; 48 matches with 8 copies of g15-A (with g15-A itself as the baseline); 48 matches with 24 h16 hunters. Predicts B does better than A against the copies and scores a little less in normal matches.

### Reach and supply: measured

g15-A, 8 matches of 35 minutes, last 20 minutes: it gains **387 points a second**, and shapes worth **404 points a second** appear within 4,000 units of it, the range of its bullets (99th percentile
4,054). Ratio 0.96 (within 3,000 units 308 a second, ratio 1.25: it also gets shapes that drift in, crashers above all). So it collects about as much as appears within its reach, although other tanks take some
of that and it takes some from outside, so this is not a proof. In this simulator, with this field, about 1.4M points an hour looks close to the limit for an Octo Tank in the centre. The withdrawn
explanation of round 14 was right in kind, and wrong in calling the nest and its ring the whole supply. More score needs more shapes coming back (a faster-farming field) or fewer rivals nearby.

### Round 18: results

48 matches each. "Rivals" are 8 copies of g15-A in the match, "hunters" are 24 copies of h16:

| Agent | Net points/h (seed 5150) | Deaths/h | With rivals | With hunters | Deaths/h with hunters |
|---|---|---|---|---|---|
| g15-A (start) | 1,314k [1,280k, 1,342k] | 0.06 | 620k [600k, 639k] | 1,254k [1,183k, 1,320k] | 0.12 |
| g18-A (score reward only) | 1,303k [1,252k, 1,338k] | 0.06 | 685k [672k, 698k] | 1,198k [1,109k, 1,278k] | 0.35 |
| **g18-B** (also paid for killing agents) | **1,344k [1,319k, 1,363k]** | 0.06 | **718k [708k, 727k]** | **1,292k [1,242k, 1,341k]** | 0.12 |

- **g18-B is the new best agent.** Against 8 copies of its predecessor it scores 16% more than g15-A does in the same seat; the copies themselves make 591k to 619k. Normal score is level with g15-A, and it
  handles hunters as well.
- Unlike in December and round 7, a kill reward helped, at a size (5,000 points per agent killed) that is small next to farming. The prediction that it would cost score was wrong.

### Round 19: plan (written before running)

`experiments/round19.sh`: the frozen score test on g18-B (20261 and fresh 930009), then 200M steps each from g18-B, with g18-B twice, g15-A, h14, h16, `large` and R1 as fixed opponents:

- **g19-A** the same recipe again (kill worth 5). **g19-B** a kill worth 15. **h19** a hunter from h16, against g18-B.

Evaluation: seed 5150; 8 copies of g18-B; 24 h19 hunters, 48 matches each. Also the older kill/death test's setting for g18-B on seed 5150, both maps, as a side measure. Predicts a further, smaller gain against rivals
for A, a normal score near 1.3M for both, and B no better than A.

### Round 19: results

**g18-B passes the frozen score test:** 1,343k [1,329k, 1,357k] on seed 20261 and 1,342k [1,331k, 1,353k] on fresh seed 930009, 0.08 deaths/h on both. The best pair so far.

48 matches each; rivals are 8 copies of g18-B, hunters 24 copies of h19:

| Agent | Net points/h (seed 5150) | Deaths/h | With rivals | With hunters | Deaths/h with hunters |
|---|---|---|---|---|---|
| g18-B (start) | 1,344k [1,319k, 1,363k] | 0.06 | 665k [635k, 691k] | 1,152k [1,129k, 1,172k] | 0.10 |
| **g19-A** (kill worth 5) | **1,367k [1,353k, 1,381k]** | 0.08 | 677k [646k, 704k] | 1,125k [1,077k, 1,165k] | 0.27 |
| g19-B (kill worth 15) | 1,279k [1,247k, 1,307k] | 0.08 | 697k [687k, 708k] | 958k [900k, 1,013k] | 0.21 |

- A small gain in normal matches for g19-A, within noise. No clear gain against rivals for anyone, so repeating the recipe has run out. g19-B's bigger kill reward costs normal score.
- **Side measure, the older kill/death test's settings, g18-B, seed 5150, 3-hour matches.** Full map: 0.02 deaths/h, 94% of matches without a death, average score 2.09M, but it kills almost no frozen agent (0.03/h),
  so its ratio is 1.33. **Small arena: 19.4 deaths/h, ratio 1.33.** g5-C passed that arena; every agent since has been trained only on open maps, and the skill of fighting in a crowd is gone.
- **The start costs little:** by the curve on seed 20261 the first 5 minutes bring 47k, the next 106k, and later ones about 122k. A perfect start would add at most about 100k to an hour (7%).

### Round 20: plan (written before running)

`experiments/round20.sh`, 200M steps each from g19-A, kill worth 5, opponents h14, h19, g15-A, g18-B, g19-A, HGXK and `large`:

- **g20-A** new phase `G-crowd`: a quarter of the learners in small crowded arenas.
- **g20-B** new phase `G-start`: half of the learners in matches that start at level 1 and end after six minutes.

Evaluation: seed 5150 (score and the 5-minute mark); 8 copies of g18-B; 24 h19 hunters; the small arena for 1 hour, with g19-A as the baseline. Predicts A dies far less in the small arena at a small cost in normal
score, and does better against rivals; B gains 20k to 40k an hour from its start.

### Round 20: results

| Agent | Net points/h (seed 5150) | Deaths/h | First 5 min | With 8 g18-B rivals | With 24 h19 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|---|---|
| g19-A (start) | 1,367k [1,353k, 1,381k] | 0.08 | 45k | 677k [646k, 704k] | 1,125k [1,077k, 1,165k] | 23.7 | 1.4 |
| g20-A (crowded arenas) | 1,319k [1,303k, 1,334k] | 0.02 | 45k | 674k [648k, 698k] | 1,062k [1,022k, 1,100k] | **8.0** | **6.0** |
| **g20-B** (match starts) | 1,350k [1,334k, 1,365k] | **0.00** | **51k** | **709k [699k, 719k]** | 1,158k [1,135k, 1,178k] | 40.3 | 0.7 |

- **g20-B did not die once in 48 hours of normal play** and does best against rivals. Its start gained only 6k points, less than predicted, and its hourly score is level with g19-A.
- **g20-A dies a third as often in the crowded arena,** at a cost of about 3.5% in normal score. It did not help against rivals. The arena is still far from g5-C's level there.
- The two skills pull apart: g20-B is the worst of the three in the crowd.

### Round 21: plan (written before running)

`experiments/round21.sh`: first the frozen score test on g20-B (20261 and fresh 930010). Then both lessons in one agent: new phase `G-all` (40% full matches, 20% match starts, 35% crowded arenas, 5% farming), 300M steps,
**g21-A** from g20-A and **g21-B** from g20-B. Same evaluation. Predicts both reach fewer than 6 deaths an hour in the crowd and stay above 1.3M in normal matches, A ahead in the crowd.

### Round 21: results

**g20-B passes the frozen score test:** 1,333k [1,288k, 1,363k] on seed 20261 (0.06 deaths/h) and 1,340k [1,321k, 1,358k] on fresh seed 930010 (0.02 deaths/h).

| Agent | Net points/h (seed 5150) | Deaths/h | First 5 min | With 8 g18-B rivals | Deaths/h | With 24 h19 hunters | Deaths/h | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|---|---|---|---|
| g20-B | 1,350k [1,334k, 1,365k] | 0.00 | 51k | 709k [699k, 719k] | 0.04 | 1,158k [1,135k, 1,178k] | 0.08 | 40.3 | 0.7 |
| **g21-A** (from g20-A) | 1,312k [1,299k, 1,325k] | **0.00** | 37k | 709k [696k, 721k] | **0.00** | 1,151k [1,131k, 1,170k] | 0.06 | **6.1** | **8.8** |
| g21-B (from g20-B) | 1,290k [1,237k, 1,331k] | 0.06 | 43k | 705k [689k, 722k] | 0.02 | 1,122k [1,094k, 1,149k] | 0.15 | 7.7 | 6.3 |

- **g21-A is the best all-round agent.** It did not die in 48 hours of normal play or in 48 hours with 8 strong rivals, matches g20-B against rivals and hunters, and handles the crowded arena far better.
  It pays about 3% of normal score, mostly from a slower start. For pure score in normal matches g20-B stays slightly ahead.
- The prediction of fewer than 6 deaths an hour in the crowd was just missed (6.1). g5-C still does much better there (it passed the older test's small map, at most 0.5).

### Round 22: plan (written before running)

`experiments/round22.sh`: the frozen score test on g21-A (20261 and fresh 930011), then 400M steps from g21-A in `G-all`: **g22-A** death cost 30, **g22-B** death cost 100. Same evaluation.
Predicts both win back some of the start, and B dies less in the crowd but scores a little lower.

### Round 22: results

**g21-A passes the frozen score test:** 1,317k [1,298k, 1,334k] on seed 20261 and 1,295k [1,271k, 1,316k] on fresh seed 930011, 0.02 deaths/h on both.

| Agent | Net points/h (seed 5150) | Deaths/h | First 5 min | With 8 g18-B rivals | With 24 h19 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|---|---|
| g21-A (start) | 1,312k [1,299k, 1,325k] | 0.00 | 37k | 709k [696k, 721k] | 1,151k [1,131k, 1,170k] | 6.1 | 8.8 |
| g22-A (death cost 30) | 1,268k [1,226k, 1,305k] | 0.02 | 39k | 662k [647k, 677k] | 1,104k [1,070k, 1,138k] | **2.7** | **24.2** |
| g22-B (death cost 100) | 1,276k [1,259k, 1,291k] | 0.02 | 33k | 690k [677k, 702k] | 900k [845k, 956k] | 3.3 | 12.4 |

- **Crowded fights keep improving** (24 deaths an hour for g19-A, 8 for g20-A, 6 for g21-A, 2.7 for g22-A), **but normal score keeps falling.** The higher death cost did not help anywhere. Predictions wrong.
- The skills compete inside one network. g21-A stays the best all-round agent, g20-B the best for pure score.

### Round 23: plan (written before running)

Is it the training mix or the size of the network? `python/distill.py` now takes a second teacher for the small arenas (`--teacher-small`), can start from an existing agent (`--init`) and lowers its learning rate
over the run; there is a new network size `xl` (4.2M parameters, 3.2 times ours), and opponents of different sizes can now play together. `experiments/round23.sh`:

1. Copy g20-B (full-size matches) and g22-A (crowded arenas) into one network: **d23-L** into g21-A's (100M steps), **d23-X** into a new xl network (150M steps).
2. Train each further with the usual reward in `G-all`, 200M steps: **g23-L** and **g23-X**.

Predicts both copies come within a few percent of each teacher at its own task, and that g23-X keeps normal score while the crowd improves, where g23-L trades one for the other.

### Round 23: results

| Agent | Network | Net points/h (seed 5150) | Deaths/h | With 8 g18-B rivals | With 24 h19 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|---|---|
| g21-A (for comparison) | large | 1,312k [1,299k, 1,325k] | 0.00 | 709k [696k, 721k] | 1,151k [1,131k, 1,170k] | 6.1 | 8.8 |
| **d23-L** (copy of g20-B and g22-A) | large | **1,323k [1,299k, 1,345k]** | 0.02 | round 24 | round 24 | **3.9** | 13.4 |
| d23-X (the same copy) | xl | 1,236k [1,172k, 1,289k] | 0.25 | | | 4.4 | 13.3 |
| g23-L (d23-L + 200M steps) | large | 1,274k [1,247k, 1,299k] | 0.00 | 618k [602k, 632k] | 1,062k [1,038k, 1,086k] | 2.4 | 23.4 |
| g23-X (d23-X + 200M steps) | xl | 1,141k [1,063k, 1,212k] | 0.00 | 541k [523k, 556k] | 1,001k [949k, 1,051k] | 3.0 | 16.2 |

- **One network of the usual size holds both skills.** The copy d23-L keeps g20-B's normal score within noise (1,323k against 1,350k) and most of g22-A's skill in the crowd (3.9 deaths an hour against 2.7).
- **It is the mixed training that costs normal score, not the size of the network.** Both copies lost score as soon as they trained on the mix, and the larger network did worse throughout. Prediction wrong;
  the xl size is dropped. (Its copy was less exact, so it had a harder start.)
- So: train specialists separately and join them by copying.

### Round 24: plan (written before running)

`experiments/round24.sh`: the frozen score test on d23-L (20261 and fresh 930012) and its matches with rivals and hunters. Then two specialists, 200M steps each: **n24** from g20-B on full matches and match starts
(`G-start`), with g20-B twice among its opponents; **c24** from g23-L only in small crowded arenas (new phase `G-small`). Then **d24**: both copied into d23-L (200M steps; g20-B stays the full-size teacher if n24 is not
better on seed 5150 plus the rival matches). Predicts c24 below 2 deaths an hour in the crowd, n24 level with g20-B, and d24 at about 1.32M with fewer than 3 deaths an hour in the crowd.

### Round 24: results

**d23-L passes the frozen score test with the best pair so far:** 1,347k [1,332k, 1,362k] on seed 20261 with no death in 48 hours, and 1,353k [1,340k, 1,366k] on fresh seed 930012 with 0.06 deaths/h. With 8 g18-B rivals
711k [702k, 721k], with 24 h19 hunters 1,113k [1,065k, 1,153k]. **It is the new best agent:** at least level with g20-B and g18-B everywhere, and far better in the crowd.

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|
| n24 (full-size specialist) | 1,249k [1,204k, 1,291k] | **730k [721k, 739k]**, no deaths | | |
| **c24** (crowd specialist) | | | **0.80** | **66** |
| d24 (g20-B and c24 copied into d23-L) | 1,304k [1,249k, 1,347k] | 717k [694k, 733k] | 3.4 | 16 |

- **c24 shows how far the crowd can be mastered:** 0.8 deaths an hour and 66 kills per death, close to the 0.5 an hour that the older kill/death test asks for. As predicted.
- **The copy loses most of it:** d24 dies 3.4 times an hour. Small copying errors cost lives in close fights.
- d24 is level with d23-L elsewhere (24 h19 hunters: 1,146k [1,122k, 1,169k]), so it replaces nothing.
- n24 was not better than g20-B overall, so g20-B stayed the full-size teacher.

### Round 25: plan (written before running)

`experiments/round25.sh`: **c25**, c24 + 200M steps in small arenas. **n25**, a gentle polish of d23-L (200M steps of `G-score`, learning rate 3e-5, 8 minibatches; opponents now include n24 and d23-L twice).
Then **d25**, a more faithful copy: d23-L is both the start and the full-size teacher, c25 teaches the crowd, 60% of learners are in crowded arenas (new phase `G-merge`), and by the halfway point the student makes all of its own
moves. 200M steps. Predicts c25 below 0.5 deaths an hour, d25 near 2 with its normal score unchanged, and n25 within noise of d23-L.

### Round 25: results

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | With 24 h19 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|
| d23-L (for comparison) | 1,323k [1,299k, 1,345k] | 711k [702k, 721k] | 1,113k [1,065k, 1,153k] | 3.9 | 13.4 |
| n25 (gentle polish of d23-L) | 1,288k [1,262k, 1,310k] | 713k [697k, 729k] | | | |
| c25 (crowd specialist) | | | | 0.75 | 70 |
| **d25** (faithful copy of d23-L and c25) | 1,295k [1,252k, 1,331k] | **664k [642k, 681k]** | 1,157k [1,132k, 1,180k] | **1.05** | **49** |

- **The more faithful copy works:** d25 keeps nearly all of c25's skill in the crowd (1.05 deaths an hour against d23-L's 3.9, 49 kills per death), better than the predicted 2, with its normal score unchanged within noise.
  The final copying error was 0.08 against 0.21 for d23-L.
- **It costs score among strong rivals** (664k against 711k). While copying, its only frozen opponent was d23-L, and only 40% of learners were in full-size matches.
- c25 and n25 did not improve on what they started from. 200M more steps of the same training no longer help; c25 missed the predicted 0.5 deaths an hour.
- d23-L stays the best agent for the main score; d25 is the best all-round.

### Round 26: plan (written before running)

`experiments/round26.sh`: (1) **less random action choice.** The agents pick actions at random by their probabilities. Earlier agents gained nothing on score from a lower temperature, but the present ones were trained with an
entropy bonus; test d25 at 0.5 and 0 and d23-L at 0.5. The frozen opponents keep temperature 1. (2) **c26**, c25 + 200M steps in the crowd with a death cost of 100 instead of 30. (3) **d26**, d25 copied for 200M more steps among the
training opponents (new `distill.py --pool-fixed`), with 60% of learners in full-size matches. Predicts a few percent more score at 0.5, c26 near 0.5 deaths an hour, and d26 back at 710k among rivals with about 1 death an hour in the crowd.

### Round 26: results

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | With 24 h19 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|
| d23-L, temperature 0.5 | **1,357k [1,345k, 1,370k]** (1: 1,323k) | | | | |
| d25, temperature 0.5 | 1,314k [1,285k, 1,340k] (1: 1,295k) | | | **0.73** (1: 1.05) | **77** (1: 49) |
| d25, temperature 0 | 1,263k [1,193k, 1,323k] | | | | |
| **d26** (d25 copied on among varied opponents) | 1,322k [1,292k, 1,345k] | 681k [659k, 700k] | 1,124k [1,086k, 1,157k] | 1.19 | 43 |
| c26 (crowd specialist, death cost 100) | | | | 0.95 | 55 |

- **Less random choice helps a little:** at temperature 0.5 both agents score 1 to 3% more, and d25 dies less in the crowd. Each difference alone is within noise. Always taking the most likely action (0) is worse.
- **d26 wins back part of the loss among rivals** (681k against d25's 664k; d23-L 711k) at the same level elsewhere. Predicted 710k, so only half right.
- **A higher death cost does not help** in the crowd either (0.95 against c25's 0.75, within noise). Dropped.

### Round 27: plan (written before running)

`experiments/round27.sh`: d26 at temperature 0.5 (score and crowd). **d27**, d26 copied for 200M more steps from d23-L and c25 *at half temperature* (new `distill.py --teacher-temp`), so that the less random play is part of
the weights. **h27**, a fresh hunter: h19 trained for 200M steps against d26, because the hunters used so far learned against an older agent. Then 24 h27 hunters against d23-L, d26 and d27. Predicts d27 at about 1.33M with 0.8 deaths an
hour in the crowd, and h27 costing d26 more than h19 does (1,124k), but not below 1M.

### Round 27: results

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | With 24 h27 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|
| d23-L | 1,323k [1,299k, 1,345k] | 711k [702k, 721k] | 974k [945k, 1,004k] | 3.9 | 13 |
| d26 | 1,322k [1,292k, 1,345k] | 681k [659k, 700k] | 1,030k [1,008k, 1,050k] | 1.19 | 43 |
| **d26, temperature 0.5** | 1,319k [1,286k, 1,347k] | round 28 | round 28 | **0.61** | **89** |
| d27 (copied from half-temperature teachers) | 1,318k [1,288k, 1,346k] | 687k [664k, 707k] | 943k [891k, 989k] | 1.20 | 41 |

- **d26 at half temperature is the best all-round agent.** It dies half as often in the crowd as at temperature 1 (the same was seen with d25), with the same score. Copying half-temperature teachers (d27) did not carry that
  over; dividing the weights of the action heads by 0.5 does it exactly, so `tools/cool.py` writes `models/d26c.pt` that way.
- **The fresh hunter is stronger:** 24 of them cost d26 22% of its score (h19: 15%), as predicted still above 1M. Deaths stay rare (0.19 an hour); the loss is mostly time spent avoiding them.

### Round 28: plan (written before running)

`experiments/round28.sh`: the frozen score test on d26c (20261 and fresh 930013), its 3-hour small-arena matches of the older kill/death test on selection seed 5150, and its matches with rivals and h27 hunters.
Then **r28**, a full-size specialist under attack: d23-L + 200M steps of `G-score` with h27 three times among its seven fixed opponents, plus d26c, n24, h19 and `large`. If it holds more score against h27 without losing normal
score, round 29 copies it together with c25. Predicts both frozen seeds near 1.32M, and r28 at 1.05M against h27 with its normal score 2 to 5% lower.

### Round 28: results

**d26c passes the frozen score test:** 1,314k [1,271k, 1,351k] on seed 20261 (0.06 deaths/h) and 1,311k [1,270k, 1,341k] on fresh seed 930013 (0.04 deaths/h). A little below d23-L (1,347k, 1,353k), which stays the best for pure score.

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | With 24 h27 hunters |
|---|---|---|---|
| d23-L | 1,323k [1,299k, 1,345k] | 711k [702k, 721k] | 974k [945k, 1,004k] |
| d26c | 1,319k [1,286k, 1,347k] | 689k [673k, 705k] | 992k [951k, 1,027k] |
| r28 (d23-L + 200M steps against h27) | **801k [717k, 887k]** | 713k [696k, 728k] | **467k [428k, 505k]** |

- **d26c on the older kill/death test's small arena** (3 hours, selection seed 5150): 0.27 deaths an hour and 201 kills of frozen agents per death; the test asks for at most 0.5 and at least 20. Confirmation on 20261 and
  fresh 930014 is running.
- **Training against three copies of h27 failed badly.** r28 lost 40% of its normal score and did *worse* against h27. It fights far more (31 kills an hour against 3). Prediction wrong; dropped.
- **A likely reason that also touches earlier rounds: the entropy bonus.** During r28 the randomness of its choices grew steadily (entropy 3.5 to 6.2) while the learning rate fell. Since a lower temperature helps every agent
  tested, the bonus of 0.003 now seems to pull against score.

### Round 29: plan (written before running)

`experiments/round29.sh`, no entropy bonus, learning rate 5e-5, 200M steps each, ordinary opponents (one h27): **e29-A** from d23-L at temperature 0.5 on full-size matches (`G-score`); **e29-B** from d26c on the mix (`G-all`).
Earlier the same training with the bonus lost score each time (n25, g23-L). Predicts that A holds or slightly beats d23-L at 0.5 (1,357k) and that B keeps its normal score. If both still lose score, the bonus was not the reason,
and further PPO from these agents has nothing left to give.

### Round 29: results

**The entropy bonus was the reason that further training lost score.** Without it, the same training holds or improves everything measured on full-size maps:

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | With 24 h27 hunters | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|---|
| d23-L | 1,323k [1,299k, 1,345k] (temperature 0.5: 1,357k) | 711k [702k, 721k] | 974k [945k, 1,004k] | 3.9 | 13 |
| d26c | 1,319k [1,286k, 1,347k] | 689k [673k, 705k] | 992k [951k, 1,027k] | **0.61** | **89** |
| **e29-A** (from d23-L, full-size matches) | **1,349k [1,334k, 1,362k]**, no deaths | **740k [721k, 757k]** | 1,008k [967k, 1,044k] | | |
| **e29-B** (from d26c, the mix) | 1,345k [1,328k, 1,363k] | 697k [678k, 714k] | **1,057k [1,035k, 1,078k]** | 1.12 | 62 |

- With the bonus the same steps cost 35k (n25) and 49k (g23-L). e29-A is level with d23-L at half temperature in normal matches and the best among rivals so far; e29-B is the best against hunters.
- e29-B lost some of d26c's safety in the crowd (1.12 against 0.61 deaths an hour).
- Most conclusions of rounds 11 to 28 of the form "more training does not help" were made with the bonus on, so they may not hold without it.

**d26c on the older kill/death test:** the small arena **passes on both seeds**, 0.36 deaths an hour and 142 kills per death [109, 191] on 20261, 0.26 and 191 [145, 263] on fresh 930014. The full-size map does not pass
(selection seed 5150): 0.01 deaths an hour, but only 0.03 kills of frozen agents an hour against the 5 asked for, because farming pays far more than chasing. That test is a side measure now.

### Round 30: plan (written before running)

`experiments/round30.sh`, no entropy bonus: **e30**, e29-A + 200M steps on full-size matches; **c30**, c25 at half temperature + 200M steps in the crowd. Then **d30**: the better of e29-A and e30, and c30, copied into e29-B
(200M steps). Also e29-B and c25 at half temperature in the crowd. Predicts e30 at 1.36M and 750k among rivals, c30 below 0.4 deaths an hour in the crowd, and d30 at 1.34M with about 0.6 deaths an hour there.

### Round 30: results so far

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | Small arena, 1 h: deaths/h | Kill ratio there |
|---|---|---|---|---|
| e30 (e29-A + 200M steps) | 1,281k [1,228k, 1,321k] | 718k [707k, 729k] | | |
| e29-B at temperature 0.5 | | | 1.22 | 60 |
| c25 at temperature 0.5 | | | 0.47 | 123 |
| **c30** (that + 200M steps) | | | **0.42** | 114 |

- **Correction to round 29:** the same training from e29-A lost score this time (1,281k against 1,349k, partly overlapping). So leaving out the entropy bonus does not reliably protect the score, and "the entropy bonus was the reason"
  was too strong. Runs of the same recipe differ by some 40k to 70k, and picking the best of many on seed 5150 flatters the winner.
- Half temperature helped agents trained with the bonus (c25: 0.75 to 0.47) and not e29-B, which was already trained without it.
- c30 is the best crowd specialist, below the 0.5 deaths an hour asked for, but barely better than where it started.

### Round 31: plan (written before running)

No training; `experiments/round31.sh` looks for gains and sorts out noise. (1) The frozen score test on **e29-A** (20261 and fresh 930015). (2) **Averaged weights** (new `tools/average.py`): the agents share an ancestor, and
averaging often cancels the noise of single runs. s31-A = d23-L (at 0.5), e29-A, e30; s31-B = e29-A, e29-B; s31-C = e29-A, e29-B, d30. Seed 5150, rivals, crowd. (3) The finalists d23-L (at 0.5), e29-A, e29-B, d26c, s31-A and s31-B
together on one fresh seed (930016), to compare them without the choice having been made on it. Predicts that the averages work (no collapse), with a gain of at most 2%, and that all finalists lie within 40k of each other.

### Rounds 30 and 31: results

**The frozen score test on e29-A passes:** 1,357k [1,343k, 1,371k] on 20261, 1,302k [1,241k, 1,351k] on fresh 930015.

The finalists on one fresh seed (930016), not used to pick any of them, next to the selection seed:

| Agent | Net/h, seed 930016 | Net/h, seed 5150 | With 8 g18-B rivals | With 24 h27 hunters | Small arena, 1 h: deaths/h |
|---|---|---|---|---|---|
| d23-L at temperature 0.5 | 1,343k [1,330k, 1,356k] | 1,357k | 711k (temperature 1) | 974k (temperature 1) | 3.9 (temperature 1) |
| d26c | 1,327k [1,307k, 1,345k] | 1,319k | 689k | 992k | **0.61** |
| e29-A | 1,327k [1,289k, 1,356k] | 1,349k | 740k | 1,008k | |
| **e29-B** | 1,351k [1,337k, 1,366k] | 1,345k | 697k | **1,057k** | 1.12 |
| **s31-A** (average of d23-L at 0.5, e29-A, e30) | **1,360k [1,326k, 1,386k]** | 1,344k | **745k [732k, 758k]** | | |
| s31-B (average of e29-A and e29-B) | 1,342k [1,310k, 1,366k] | 1,352k | 723k | | 2.00 |
| s31-C (average of e29-A, e29-B, d30) | | 1,335k | | | 1.80 |
| d30 (copy of e29-A and c30) | | 1,310k | 744k | 1,013k | 1.36 |

- **Score in normal matches has levelled off.** All six finalists lie within 33k (2.5%) of each other on the fresh seed, inside each other's intervals. Since round 13 nothing has moved it out of 1.25M to 1.37M: not network size, rewards,
  opponents, starts, copying, temperature, the entropy bonus or averaging. This fits the supply measurement of round 18 (about 1.45M points an hour appear within the agent's reach).
- **Averaging works** without collapse: s31-A is as good as its best member in normal matches and level with the best among rivals.
- **What still separates agents is how they cope with strong opponents:** 0.6 to 3.9 deaths an hour in the crowd, 690k to 745k among rivals, 920k to 1,057k against hunters.
- d30 lost much of c30's crowd skill (1.36 against 0.42), as d24 did.

**Frozen score test on the last two finalists** (20261, then fresh 930017): e29-B 1,332k [1,297k, 1,363k] and 1,344k [1,320k, 1,366k]; s31-A 1,328k [1,284k, 1,359k] and 1,344k [1,324k, 1,363k]. All pass, with 0.02 to 0.04 deaths an hour.
**e29-B is the agent to use** when one is needed for everything: level with the best in normal matches, the best against hunters, and about 1.1 deaths an hour in the crowd. The training instance is stopped.

**The play bridge** (`bridge/`) now supports the aim-at-target actions that every agent since the network change uses, so the current agents can be played against on a self-hosted diepcustom server. The choice of target is tested
against the simulator (`test_rawobs_aim_targets_match_c`). It has not yet been run inside diepcustom itself.

### Round 32: plan (written before running)

Normal score is flat, so this round goes for the two places where the agents still differ: survival in the crowd and hunters. `experiments/round32.sh`: **d32**, e29-B with the crowd specialist c30 copied in, using the settings that kept most
of the specialist's skill in d25 (`G-merge`, 60% of learners in crowded arenas; d24 and d30 used `G-all` and lost it), 200M steps. **h32**, a fresh hunter: h27 + 200M steps against e29-B, no entropy bonus. Then d32 on seed 5150, with
rivals, in the crowd and against h27; and 24 h32 hunters against d32, e29-B, d26c and s31-A. Predicts d32 at about 0.6 deaths an hour in the crowd (e29-B: 1.1, c30: 0.4) with its other scores unchanged, and h32 costing e29-B 25 to 30%.

### Round 32: results

| Agent | Net points/h (seed 5150) | With 8 g18-B rivals | With 24 h27 hunters | With 24 h32 hunters | Small arena, 1 h: deaths/h |
|---|---|---|---|---|---|
| e29-B | 1,345k [1,328k, 1,363k] | 697k [678k, 714k] | 1,057k [1,035k, 1,078k] | 971k [915k, 1,022k] | 1.12 |
| d26c | 1,319k [1,286k, 1,347k] | 689k [673k, 705k] | 992k [951k, 1,027k] | 1,012k [973k, 1,049k] | 0.61 |
| s31-A | 1,344k [1,313k, 1,371k] | **745k [732k, 758k]** | | **1,083k [1,059k, 1,105k]** | |
| **d32** (e29-B with c30 copied in) | 1,310k [1,270k, 1,346k] | 648k [639k, 657k] | 1,044k [1,016k, 1,071k] | 980k [922k, 1,033k] | **0.58** |

- **d32 does what was predicted in the crowd** (0.58 deaths an hour, 87 kills per death) and did not die once in its 48 hours of normal play, of matches with rivals or of matches with h27. **It pays for it with 7% less score among
  rivals**, the same trade as d25. d26c already offers the same safety with more score there, so d32 replaces nothing.
- **h32 is hardest on the agent it learned against:** it costs e29-B 28% of its score (predicted 25 to 30%), d26c 23% and s31-A 19%. No agent falls below 970k or dies more than 0.27 times an hour.
- s31-A, never measured against hunters before, is the best against h32. Its small-arena result is still missing.
- The picture is a trade between crowd safety and score among rivals, not a missing skill. The GPU is off; no further round is planned until there is a new idea or a playtest shows a weakness.
