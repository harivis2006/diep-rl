# Watching agents in the classic game client

The web viewer draws the simulator in its own style. To see trained agents inside the classic game client, run them on a local [diepcustom](https://github.com/ABCxFF/diepcustom) server. diepcustom is an open-source server that speaks the classic protocol and serves a matching client page.

The bridge is a small plugin for that server. It spawns agent tanks, sends the game state to the diep-rl app a few times a second, and applies the actions that come back through the same inputs a human client uses (movement, mouse position, clicks, upgrades).

## Setup

```bash
git clone https://github.com/ABCxFF/diepcustom ../diepcustom
python bridge/install.py ../diepcustom
cd ../diepcustom && npm install
```

## Run

Start the diep-rl app in one terminal, from this repository:

```bash
make serve
```

Start diepcustom with agents in another:

```bash
DIEPRL_AGENTS=4 DIEPRL_RUN=e29-B npm run server
```

`tools/restore_models.sh` puts the agents worth playing against into `runs/`: `e29-B` (fast farming, best against hunters), `s31-A` (best among strong rivals) and `d26c` (dies least in a crowd).

Open `http://127.0.0.1:8080`, choose **FFA**, and spawn. The agents appear on the scoreboard as `agent 1`, `agent 2` and so on. The Watch page of the app shows whether the bridge is connected.

| Variable | Meaning | Default |
|---|---|---|
| `DIEPRL_AGENTS` | number of agent tanks; 0 turns the bridge off | 4 |
| `DIEPRL_RUN` | run whose policy to use | most recent run with a checkpoint |
| `DIEPRL_CKPT` | checkpoint file inside that run | `policy.pt` |
| `DIEPRL_URL` | policy endpoint | `http://127.0.0.1:8000/api/bridge/act` |
| `DIEPRL_FRAMESKIP` | game ticks per decision | 4 |

## Things to know

- diepcustom only advances a game while at least one client is connected, so the agents play only while you have the page open.
- The agents live in the FFA game. If the client remembers Sandbox from an earlier visit, pick FFA on the start screen.
- Actions arrive one or two ticks after the state was sent, which acts as a small reaction delay.
- The observations are built from diepcustom's state by `python/diepsim/rawobs.py`. That builder is tested against the simulator's own observations; the mapping from diepcustom's entities to the same tables (in `AgentBridge.ts`) has been checked by running it, not by an automated comparison.
- The client page diepcustom serves downloads the original game client from the game's own servers. Use it on your own machine with people who know they are playing against agents. Do not point agents at public servers: the game's rules ban bots.
- Agents aim either in one of 32 directions or at one of the nearest tanks and shapes. The policy server names the target (`rawobs.aim_target`, tested against the simulator) and the plugin keeps the mouse on it, leading it by the bullet speed.
  The plugin's part was checked in a small stand-in game with moving shapes, not yet inside diepcustom.
- `python bridge/install.py ../diepcustom --remove` takes the bridge out again.
