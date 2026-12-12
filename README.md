# diepsim

A headless, deterministic C simulator of classic diep.io FFA for reinforcement learning, with a raylib viewer, Python bindings, a parity suite that checks it tick by tick against the diepcustom server, and a small PPO trainer.

## Build and run

Requirements: a C compiler, Python 3 with numpy (and torch for training), raylib for the viewer (`brew install raylib`), and Node plus a diepcustom checkout for the parity suite.

```bash
make                     # libdiep, bench, viewer, trace_c, test_core
make test                # C tests (UBSan + Guard Malloc) and Python binding tests
make parity              # 12 scenarios vs diepcustom (DIEPCUSTOM=../refs/diepcustom)
make bench
./build/viewer play      # you are player 0: WASD, mouse aim/fire, 1-8 stats, U/Y/I/O upgrade
./build/viewer watch     # scripted bots; TAB follow next, M overview, F view box, +/- speed
PYTHONPATH=python python python/train_ppo.py --preset farm --total-steps 30000000
PYTHONPATH=python python python/record.py --policy runs/farm/policy.pt --out build/farm.rpl
./build/viewer replay build/farm.rpl
```

`src/tankdefs.h` is generated from diepcustom's `TankDefinitions.json` by `tools/gen_tankdefs.py`; it is checked in, so diepcustom is only needed to regenerate it or run parity.

## Layout

| Path | What it is |
|---|---|
| `src/diep.h` | The whole game: entity pool, spatial grid, physics, collisions, tanks, barrels, bullets, traps, drones, shapes, crashers, levels, stats, upgrades, spawning, scripted bots, and the agent interface (observations, actions, masks, rewards) |
| `src/tankdefs.h` | Generated tank and barrel table (53 tanks, 39 playable here) |
| `src/vecenv.c` | C API for batches of arenas (`libdiep`), optional pthreads, replay recording |
| `src/viewer.c` | raylib viewer: play, watch, replay, headless screenshots |
| `src/bench.c` | Single-core throughput benchmark |
| `python/diepsim/` | ctypes bindings (`VecEnv`) and an optional PettingZoo `ParallelEnv` wrapper |
| `python/train_ppo.py` | Single-file PPO with an entity-pooling policy and action masks |
| `python/record.py` | Plays a policy in one arena and writes a replay for the viewer |
| `parity/` | Scenarios, the diepcustom tracer (`trace_ref.ts`), the C tracer, and the comparer |
| `tests/` | Determinism, replay, all-tanks and fuzz tests; Python binding tests |

## What is simulated

Classic FFA rules as the reference server implements them: 25 ticks per second, 10% friction per tick, collision knockback from absorption and push factors, the damage exchange with min/max multipliers and kill clamping, spawn protection, regeneration and the 30-second regen boost, death animations, the level-score table to level 45, stat points and limits, field of view by level and tank, tank upgrades with level requirements, recoil, reload cycles with barrel delays, bullets, traps (with their delayed own-team collision), drones (player-controlled and AI, rest orbit, targeting, per-barrel caps), invisibility, Predator zoom, shape spawning by zone (pentagon nest, crasher zone, field), alpha pentagons, shape orbits and edge turning, and crashers chasing tanks.

The 39 playable tanks are every tank built from bullets, traps and drones. Not yet implemented: Necromancer, Auto Gunner, Auto 5, Auto 3, Auto Trapper, Battleship, Auto Smasher, Factory, Skimmer and Rocketeer (auto turrets, swarms, minions, rockets, skimmers and square claiming). They are never offered as upgrades. Bosses, the arena closer, team modes and the 2026 live-game features are also out of scope.

## Parity with diepcustom

`parity/run_parity.py` drives the same scripted inputs through diepcustom's own server code (imported from a local checkout with `Math.random` pinned to 0.5) and through the C core, then compares every tank, shape and projectile on every tick.

| Scenario | Covers | Max position error |
|---|---|---|
| move_basic, move_level30_speedstat | movement, friction, speed stat, level scaling | 3.5e-4 |
| shoot_basic, machine_gun | reload cycle, bullet spawn, speed, lifetime, recoil | 1.0e-3 |
| bullet_vs_shapes | damage, penetration, knockback, shape kills, score and levels | 1.5e-3 |
| ram_pentagon | body damage both ways, pentagon push | 5.1e-4 |
| trapper | traps, own-team collision switch | 3.0e-4 |
| overseer_drones | controlled, idle and repelled drones, AI targeting | 6.2e-2 |
| sniper_vs_tank | tank vs tank damage and kill credit | 2.9e-3 |
| crasher_chase | crasher AI, small and large | 7.3e-4 |
| stats_and_upgrades | stat changes and Twin → Triple Shot → Penta Shot mid-fight | 1.0e-3 |
| arena_edge | arena clamp and padding | 6.1e-3 |

All 12 pass. Errors are in world units (a level-1 tank is 50 units in radius). The drone case is the largest because diepsim runs in float32 and drone orbits amplify rounding; the error grows smoothly over 200 ticks rather than jumping, and health values match. One known difference that the scenarios do not exercise: when one entity touches several others in the same tick, the order pairs are resolved in follows a different grid, so kill clamping in large pile-ups can differ slightly.

## Speed

Measured on an Apple M1 Pro (8 cores), frameskip 4:

| Setup | Throughput |
|---|---|
| 6000-unit arena, 80 shapes, 8 agents, one core | about 257k agent-steps/s (128k game ticks/s) |
| same, 64 arenas over 8 threads (Python) | about 790k agent-steps/s |
| 6000-unit arena, 4 agents + 4 scripted bots, one core | about 94k agent-steps/s |
| full 22,300-unit FFA, 1000 shapes, 48 players, one core | about 8k game ticks/s |

Scripted bots are the most expensive part per player. The full-size arena is for evaluation; training uses smaller arenas with the same shape density.

## Tests

- **Determinism:** two arenas with the same seed stay bit-identical for 1,500 decisions and across resets; threaded stepping matches single-threaded.
- **Replay:** seed + actions written to disk and replayed reproduce the final state hash.
- **All tanks:** each of the 39 playable tanks at level 45 fires and keeps every invariant.
- **Fuzz:** random arena sizes, shape counts, player counts, bot types, frameskips and spawn levels with random mask-respecting actions; invariants checked every step (finite state, health bounds, arena bounds, stat-point conservation, drone caps, valid masks, agents alive at decision boundaries). A 3-million-step run over 1,715 configs passed under UBSan.

AddressSanitizer does not run on this Mac's toolchain (it fails on an empty program), so memory checks use Apple's Guard Malloc on macOS; the Makefile uses ASan on Linux.

## Agent interface

- **Observation (720 floats):** a self block (health, level, score, position, velocity, stats and limits, reload readiness, rank, drones, tank one-hot), then the nearest 8 tanks, 24 enemy projectiles and 16 shapes inside the player's own view rectangle, in egocentric coordinates with a presence flag. Invisible tanks are hidden as in the game.
- **Actions (7 heads):** move (9), aim angle (32 bins, world-relative), aim distance (4), fire, right-click (repel or zoom), stat upgrade (none + 8, masked), tank upgrade (none + up to 8 options, masked).
- **Rewards:** score gained × `w_score`, + `w_kill` per tank kill, − `w_death` on death, optional health-change shaping. One life is one episode; agents respawn at the game's respawn level, so the arena never stops.
- **Fairness hooks:** decisions every `frameskip` ticks. Reaction delay and aim-speed limits are not implemented yet.

## Licensing note

The simulator code is written independently. The tank and barrel numbers in `src/tankdefs.h` are generated from diepcustom's `TankDefinitions.json` (diepcustom is AGPL-3.0; the same reverse-engineered values appear in diepindepth, Apache-2.0). The parity tracer imports diepcustom's code from a separate checkout at test time and does not copy it. Pick a licence for this repository before publishing it.
