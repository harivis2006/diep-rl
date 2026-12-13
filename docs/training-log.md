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
