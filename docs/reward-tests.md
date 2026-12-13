# Reward tests, 2026-12-13

Phase A (farm practice), 4,096 learning tanks, 40M steps each (about 153 rollouts,
3,700 weight updates, 4 minutes on a g5.4xlarge). Run with the fix that stops
random-start-level tanks paying out their free score as a kill bounty (df1fd7b).
Run folders on the instance: `runs/rw2-*`.

Numbers are from the farm arena, averaged over the first 10 and last 10 log points.
"Shapes" is score from shapes only (kills left out); the scripted farming bot got
about 2,500–2,850 shapes per minute in every run.

| Variant | Reward settings | Shapes/min (start → end) | Total score/min | Life (s) | Kills per life |
|---|---|---|---|---|---|
| current | log, w_death 1, w_death_base 0.5 | 404 → 252 | 672 → 327 | 44 → 59 | 0.3 → 0.1 |
| linear | log_reward 0, w_score 0.01, w_death 1, w_kill 0 | 596 → **827** | 1,172 → 2,147 | 34 → **26** | 0.4 → 0.6 |
| linear-death10 | as linear, w_death 10 | 464 → 550 | 836 → 1,052 | 40 → 42 | 0.3 → 0.4 |
| mild-death | log, w_death 0.25, w_death_base 0.25 | 517 → **759** | 976 → 1,372 | 40 → 40 | 0.3 → 0.4 |
| wide-log | log, score_scale 1000, w_score 3, w_death 0.5 | 469 → 476 | 827 → 757 | 42 → 49 | 0.3 → 0.2 |

## What it shows

- The current reward gets *worse* at farming: the death cost dominates, so it learns
  to hide (longer life, less score). That's why phase A was stuck.
- linear farms best but life length is falling and kills rising: it is drifting
  toward trading deaths for score.
- mild-death is nearly as good at farming, still improving, and keeps life length
  steady. **Chosen as the new default `REWARD`** in `python/diepsim/curriculum.py`.
- Every variant is still far below the scripted bot (about 27% of its shapes per
  minute at best). 40M steps is short, so this picks a direction, not a final result.

## Worth checking before the real phase A run

- The policy barely moves per update: KL per update is about 0.0001–0.002 and
  entropy stays near 8.2–8.4 (close to uniform). Learning rate (3e-4), entropy bonus
  or advantage scaling may be holding it back. Worth a quick sweep.
- Rerun mild-death vs linear for longer (200M+ steps) to confirm the ordering holds.
