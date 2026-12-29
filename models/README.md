# Key policies

Trained weights worth keeping. Everything else under `runs/` (checkpoints, metrics) is local and not in git; results are written up in `docs/training-log.md`.

| File | Run it came from | What it is |
|---|---|---|
| `branch-A.pt` | `runs/branch-A` (2.94B steps) | The small network after phases A–D; the original teacher |
| `large.pt` | `runs/large` | Large network (1.3M parameters) distilled from branch A, then self-play: the strongest duellist, a weaker FFA scorer |
| `R2.pt` | `runs/reward-R2` (1B steps) | Large network trained without a kill reward: the FFA-score baseline |
| `HGX-anneal.pt` | `runs/r4-HGXanneal` | Current best for score and survival: R2 + holding reward, γ 0.999, aggressive opponents in the pool, learning rate annealed to 0 |
| `HGX-cap.pt` | `HGX-anneal.pt` with `kill_cap` 2.0 | Same weights; the kills-this-life input is cut off at 20 kills, so it keeps playing well in lives of hours |
| `HGXK3-cap.pt` | `runs/r4-HGXK3anneal` with `kill_cap` 2.0 | Best on the goal test so far: HGX + kickstarting to `large` in duels (λ 0.3), annealed |
| `g1-O.pt` | `runs/g1-O` | HGXK3-cap + 150M steps against past selves that always start at level 30–45. On the hard goal field: KDR 10.6, 0.40 deaths/h (seed 20261) |
| `g4-E.pt` | `runs/g4-E` | g1-O + 200M steps in phase E-goal, aim-at-target actions, no entropy bonus. Hard goal field, 256 arenas, selection seed 5150: KDR 29.2, 0.36 deaths/h; fresh seeds: 22.7, 0.45 (256 arenas), 13.8, 0.72 and 28.7, 0.29 (64 each). Does not pass the proposed test |
| `g4-F.pt` | `runs/g4-F` | g3-WA + the same training as g4-E. Same matches: KDR 26.8, 0.27 deaths/h; fresh seed: 22.3, 0.33 |
| `g5-C.pt` | `runs/g5-C` | g4-E + 200M steps with half the minibatches (16). Hard goal field, 256 arenas, selection seed 5150: KDR 39.2, 0.23 deaths/h; confirmed on 20261 (28.3, 0.30), 910334 (49.1, 0.18) and 910335 (37.7, 0.23, 256 arenas). Best so far |
| `g7-A.pt` | `runs/g7-A` | g5-C + 200M steps mostly on full-size maps (phase F-fullmap), no kill reward. 282k net points/h on `eval_score.py`, seed 5150 (R2: 223k); fresh seed 930001: 264k (R2: 216k) |
| `g8-B.pt` | `runs/g8-B` | g7-A + 200M steps paid per point (`log_reward=0,w_score=0.001,w_death=5`). 411k net points/h, seed 5150; fresh seed 930002: 402k |
| `g9-C.pt` | `runs/g9-C` | g8-B + 200M steps of only full-density free-for-alls (phase G-score). 491k net points/h, seed 5150. **Passes the score test:** 470k (seed 20261) and 483k (seed 930003) |
| `g11-B.pt` | `runs/g11-B` | g9-C + 200M steps with death cost 30 (g10-C) + 200M with an entropy bonus of 0.003. 543k net points/h (seed 5150), 551k (fresh seed 930005). Drives a Sprayer |
| `g12-A.pt` | `runs/g12-A` | g11-C + 200M steps with the build choices reset to even odds (`--open-upgrades 1`). 1,173k net points/h (seed 5150), 1,286k (fresh seed 930006); depends on fast shape replacement, see the training log. Drives an Octo Tank |
| `g13-C.pt` | `runs/g13-C` | g12-A + 200M steps with γ 0.9995. **Passes the score test:** 1,342k net points/h (seed 20261), 1,255k (fresh seed 930007); 1,326k on 5150. Same limit as g12-A. Drives an Octo Tank |
| `g15-A.pt` | `runs/g15-A` | g13-C + 200M steps with the hunter h14 among its opponents. **passes the score test** with 1,243k net points/h (seed 20261) and 1,315k (fresh seed 930008), and with 24 hunters in the match it dies a quarter as often as g13-C |
| `g18-B.pt` | `runs/g18-B` | g15-A + 200M steps against copies of itself and hunters, with a small reward for killing agents. **passes the score test** with 1,343k net points/h (seed 20261) and 1,342k (fresh seed 930009); weak in small crowded arenas; 718k in matches with 8 copies of g15-A (g15-A itself: 620k) |
| `g19-A.pt` | `runs/g19-A` | g18-B + 200M steps of the same recipe. 1,367k net points/h (seed 5150), within noise of g18-B; not yet run on the frozen test |
| `g20-A.pt` | `runs/g20-A` | g19-A + 200M steps with a quarter small crowded arenas. 1,319k net points/h (seed 5150); dies a third as often as g19-A in the small arena |
| `g20-B.pt` | `runs/g20-B` | g19-A + 200M steps with half of the matches cut to their start. **Passes the score test:** 1,333k net points/h (seed 20261), 1,340k (fresh seed 930010), 709k with 8 copies of g18-B; very weak in the small arena |
| `g21-A.pt` | `runs/g21-A` | g20-A + 300M steps of full matches, match starts and crowded arenas. **passes the score test** with 1,317k net points/h (seed 20261) and 1,295k (fresh seed 930011), and 709k with 8 copies of g18-B, no death in 48 hours of either; 6 deaths an hour in the small crowded arena |
| `g22-A.pt` | `runs/g22-A` | g21-A + 400M steps of the same mix. Best in the small crowded arena (2.7 deaths an hour, kill ratio 24), slower in normal matches (1,268k, seed 5150) |
| `d23-L.pt` | `runs/d23-L` | g20-B (full-size matches) and g22-A (crowded arenas) copied into g21-A's network with `distill.py`, 100M steps. **Highest frozen score test result:** with 1,347k net points/h (seed 20261) and 1,353k (fresh seed 930012); 3.9 deaths an hour in the small crowded arena |
| `c24.pt` | `runs/c24` | Crowd specialist, trained only in small arenas: 0.8 deaths an hour and 66 kills per death there. Not meant for full-size maps |
| `n24.pt` | `runs/n24` | g20-B + 200M steps. Best among strong rivals (730k with 8 copies of g18-B), slower in normal matches (1,249k, seed 5150) |
| `d25.pt` | `runs/d25` | d23-L and crowd specialist c25 copied faithfully into one network. 1,295k net points/h (seed 5150), 1.05 deaths an hour and 49 kills per death in the small crowded arena; 664k among 8 copies of g18-B (d23-L: 711k) |
| `d26.pt` | `runs/d26` | d25 copied for 200M more steps among varied opponents. 1,322k net points/h (seed 5150), 1.2 deaths an hour and 43 kills per death in the small crowded arena, 681k among 8 copies of g18-B |
| `d26c.pt` | `runs/d26c` | **Safest agent:** d26 acting at temperature 0.5 (`tools/cool.py`). Passes the score test with 1,314k net points/h (seed 20261) and 1,311k (fresh seed 930013); 0.6 deaths an hour and 89 kills per death in the small crowded arena. Also passes the small-arena part of the older kill/death test (0.36 and 0.26 deaths/h, 142 and 191 kills per death) |
| `h27.pt` | `runs/h27` | Hunter: h19 + 200M steps against d26. 24 of them in a match cut d26 to 1,030k |
| `e29-A.pt` | `runs/e29-A` | d23-L at temperature 0.5 + 200M steps without an entropy bonus. 1,349k net points/h (seed 5150) and the best among rivals (740k with 8 copies of g18-B) |
| `e29-B.pt` | `runs/e29-B` | d26c + 200M steps of the mix without an entropy bonus. **Best agent for everything.** Passes the score test with 1,332k (seed 20261) and 1,344k (fresh seed 930017), best against 24 h27 hunters (1,057k), 1.1 deaths an hour in the small crowded arena |
| `s31-A.pt` | `runs/s31-A` | Average of the weights of d23-L (at temperature 0.5), e29-A and e30 (`tools/average.py`). Passes the score test with 1,328k (seed 20261) and 1,344k (fresh seed 930017); 745k among 8 copies of g18-B |
| `c30.pt` | `runs/c30` | Best crowd specialist: 0.42 deaths an hour in the small arena. Not meant for full-size maps |
| `d32.pt` | `runs/d32` | e29-B with crowd specialist c30 copied in: 0.58 deaths an hour in the small arena, but 648k among 8 copies of g18-B. d26c is the better choice for the same safety |
| `h32.pt` | `runs/h32` | Strongest hunter: h27 + 200M steps against e29-B. 24 of them cut e29-B to 971k |
| `h14.pt` | `runs/h14` | The first hunter: g11-C with the build choices reset + 200M steps paid only for killing g13-C. An adversary for training and testing, not a scorer |
| `h16.pt` | `runs/h16` | h14 + 200M steps hunting g15-A. An adversary, not a scorer |
| `h19.pt` | `runs/h19` | h16 + 200M steps hunting g18-B. An adversary, not a scorer |

`tools/restore_models.sh` copies them into the `runs/` paths the scripts use (for example the panel in `python/eval_ffa.py`), without overwriting files already there.
