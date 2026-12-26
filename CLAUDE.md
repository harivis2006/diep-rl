# diep-rl: project instructions

Reinforcement learning for classic diep.io free-for-all, trained in our own simulator. Read this file, then `docs/training-log.md` (what has been tried and what worked) and `README.md` (how everything runs) before starting work.

## The goal

Train an agent that reaches a **kill/death ratio above 20** and **stays alive for hours**, in FFA.

- **Opponents it is measured against:** a fixed panel of earlier agents (`models/branch-A.pt`, `models/large.pt`, `models/R2.pt`, `models/HGX-anneal.pt`) plus scripted bots (hunter and farmer). Not against copies of itself: against itself any agent averages about 1:1.
- **The panel and the bots are frozen.** Adding a new champion to the panel, changing bot settings, or changing how kills, deaths or life length are counted needs the user's approval. Never weaken the test to make the goal easier.
- **Proposed gate (confirm the exact numbers with the user before relying on it):** over at least 64 arenas of 3-hour matches, on the seed used for selection and again on a fresh seed, the candidate's pooled KDR (kills / deaths) is at least 20, and it dies at most 0.5 times per game-hour (an average life of 2 hours or more).
- **First task:** there is no goal test yet. Build `python/eval_goal.py` on top of `python/eval_ffa.py`'s `play()` (it already returns per-tank kills and deaths), measure the current best (`HGX-anneal`) on it as the baseline, then keep the script fixed.
- **History:** until 2026-12-25 the goal was FFA leaderboard score and survival, not fights. The current best was chosen for that: 69k average score over 30 minutes, 3.5 deaths per 30 minutes, but it avoids fights and loses duels about 1:12. The training log found that a kill reward pulls the agent toward fighting and costs score, and that duelling skill had to be taught back (kickstarting), not rediscovered. The new goal needs both kills and survival. Keep reporting average score too.

## Standing decisions from the user

- **No reaction delay and no aim-speed limit** on agents. Do not add them or propose them as fairness limits.
- **Agents see only a player's 16:9 screen.** Realism of what the agent sees matters; handicapping its reflexes does not.
- **Classic diep.io rules only,** as implemented by diepcustom (the parity reference). Not the 2026 live-game features.
- **Never connect to the live diep.io game or public servers,** and never work on getting around its anti-cheat, bot detection, proof-of-work or Turnstile. Human testing happens only on a self-hosted diepcustom server with players who know they face an agent.

## Compute and budget

- **AWS:** the user's personal account only (account ending 1100), never any `dromos-*` profile (work). The `diep-rl` IAM user is limited to us-east-1, g4dn/g5/g6/g6e instances, and stopping or terminating instances tagged `Project=diep-rl`.
- **Training instance:** `diep-rl-train` (g5.4xlarge, about $1.62/hour on demand), repo at `~/diep-rl`, Python at `/opt/pytorch/bin/python`. `tools/cloud.sh status | up | down | ssh | app | update | pull` drives it from a machine with the `diep-rl` SSH alias.
- **Cloud threads cannot SSH** (not supported in Claude Code cloud sessions). They drive the instance through AWS Systems Manager instead: `tools/cloud.sh up`, `tools/cloud.sh run '<command>'` (runs as ubuntu in `~/diep-rl` and prints the output), `tools/cloud.sh update`, `tools/cloud.sh down`. Credentials come from the `diep-rl` keys in the cloud environment's `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`. Start long jobs with `nohup ... &` and poll the run's `status.json` and `stdout.log`; never leave the instance running after a job ends. (`tools/aws_cloud_access.sh` is the one-time admin setup that makes `run` work.)
- **Hard cap: $1,000 per month** of AWS spend across all instances and storage. Stop the training instance whenever no run or evaluation is active. Ask the user before launching any different instance type.
- **Weights:** only the key policies in `models/` are in git. `tools/restore_models.sh` copies them into the `runs/` paths the scripts expect. Commit any new champion to `models/` with a line in `models/README.md`.

## Reporting

- **One comment per day** on a pinned GitHub issue titled "Autopilot status" (create it if missing): what ran, results on the goal test, spend so far this month, and what is next. Nothing more frequent unless the goal is reached, the budget is about to run out, or something needs the user.
- **Every experiment** gets a plan in `docs/training-log.md` before it runs and its results after, including negative results, in the existing style.

## How to do research here

- **Plan first:** write the hypothesis, the arms and the prediction in the training log before launching.
- **Branch from the current best,** change one thing per arm, and compare arms on the same seeds with paired differences (as `eval_ffa.py` does). Confirm any winner on a fresh seed before calling it the new best.
- **Things that worked before:** annealing the learning rate to 0 at the end of a run; the holding reward (`w_hold` 0.01); γ 0.999; always keeping aggressive opponents in the past-self pool; kickstarting (KL to a teacher) to restore a lost skill.
- **Watch replays** of candidates; RL exploits simulator quirks, and a strange win is often a bug.
- **Simulator changes** only to fix a confirmed mismatch with diepcustom, and they must pass `make test` and `make parity` (needs a diepcustom checkout: `git clone https://github.com/ABCxFF/diepcustom ../refs/diepcustom`, then `npm install` there).
- **Commit and push often.** Cloud threads can restart from a fresh clone and lose uncommitted work. Never force-push `main`.

## Map

- `src/diep.h`: the whole simulator (C). `src/vecenv.c`: batch API. `python/diepsim/`: bindings, curriculum, policy, run logging.
- `python/train_ppo.py`: trainer (phases A–D, past-self pool, reward flags). `python/eval_ffa.py`, `compare.py`, `evaluate.py`: evaluation. `python/distill.py`: distillation.
- `app/`: web monitor and viewer (`make serve`). `bridge/`: drive the classic diep.io client from the simulator. `parity/`: tick-by-tick checks against diepcustom.
- `docs/training-log.md`: every experiment so far. `docs/reports/`: the original research plan and the training-method report.
