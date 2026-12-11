# How Python talks to Unity, and what the dogs see and do

Unity runs the game: physics, rules and rewards. Python runs the neural network. Ten times per
simulated second, Unity sends Python a list of 38 numbers describing what a dog senses, and Python
answers with 4 numbers saying how that dog should move and whether it bites. Training adjusts the
neural network so those 4 numbers earn more reward.

"Network" can mean two things here, so this covers both:

1. [The connection](#1-the-connection) between the Python and Unity processes
2. [The neural network](#5-the-neural-network) that picks the actions

In between are the [observations](#2-observations-unity-to-python),
[actions](#3-actions-python-to-unity) and [layouts](#4-layouts-the-new-objects) that travel over the
connection.

To train dogs with self-play and watch them in Unity (PPO, SAC, or PPO against SAC), go straight
to [section 7](#7-train-with-self-play-and-watch-the-dogs).

## 1. The connection

### The layers

| Layer | Where | Job |
|---|---|---|
| PPO (Stable-Baselines3) | `python/dogtag/train.py` | Holds the neural network and trains it |
| `DogTagEnv` | `python/dogtag/env.py` | Makes the game look like a normal Gymnasium env: `reset()` and `step(action)` |
| `UnityEnvironment` | `mlagents_envs` (Python package) | Starts the Unity player, sends and receives messages |
| **gRPC over a local port** | between the two processes | Carries the messages, encoded with Protocol Buffers |
| `Academy` | `com.unity.ml-agents` (Unity package) | Runs the simulation in step with Python |
| `DogAgent` | `Assets/DogTag/Scripts/DogAgent.cs` | Turns the world into observations, and actions into movement |

### Starting up

1. Python picks a free port and opens a gRPC **server** on it.
2. Python launches `Builds/DogTag.app` with flags such as `--mlagents-port 54321`,
   `--dogtag-control steering`, `--dogtag-terrain-observations off`, `--dogtag-dog0 remote` and
   `--dogtag-dog1 scripted`.
3. Unity starts, reads the port, and connects to `localhost` as the **client**. Both sides check that
   they use the same protocol version (1.5.0).
4. On the first reset, Unity describes each dog Python controls: its name, how many observations it
   has and how many actions it takes. `DogTagEnv` checks those sizes against what it expects. If they
   differ, the error says which setting to change, or that the player needs rebuilding.

A dog marked `remote` is driven by Python. A `scripted`, `idle` or `keyboard` dog is driven inside
Unity, and Python never sees it. The dogs appear in Python as `DogTag?team=0` (Biscuit) and
`DogTag?team=1` (Pepper).

With `launch=False`, Python skips step 2 and waits on port 5004 for you to press Play in the Editor.
The Editor then uses the settings on the DogTag Environment object, so `terrain_observations` has to
match its **Include Terrain Observations** box (ticked in `DogTagV2.unity`).

### One step

Python is the server, so it is Unity that makes each call: the **request** carries observations and
the **reply** carries actions. Unity pauses until the reply arrives, so the game never runs ahead of
the neural network, however slow it is.

```mermaid
sequenceDiagram
    participant N as Neural network
    participant E as DogTagEnv (Python)
    participant U as Unity
    U->>E: observation (38 numbers), reward
    Note over U: paused, waiting for a reply
    E->>N: obs
    N->>E: action (4 numbers)
    E->>U: action, clipped to -1..1
    Note over U: 5 physics steps of 0.02 s,<br/>same action each time
    U->>E: next observation, reward, done?
```

So one `env.step()` is 0.1 s of game time in steering mode (5 physics steps), or 0.06 s in joints
mode (3 physics steps). An episode in `DogTag.unity` lasts 60 s, which is 600 steps in steering mode
(`DogTagV2.unity`: 30 s; the `episode_seconds` parameter changes it).

Headless training sets Unity's time scale to 100, so the game runs much faster than real time: about
900 steps per second for one player. Training runs several players at once, each with its own
process and port.

### Side channels

Extra data rides along with the same messages:

| Channel | Direction | Carries |
|---|---|---|
| Engine configuration | Python to Unity | Time scale and frame rate |
| Environment parameters | Python to Unity | Game rules (`arena_size`, `num_obstacles`, ...), the layout (`test_environment`), who starts as "it" (`test_chaser`) and the random seed |
| `DogTagEventChannel` | Unity to Python | Tags, falls, time-outs, leaving the arena; these become `info["events"]` |

### Ending an episode

Unity marks the last observation as done. A tag (or a fall, in joints mode) is `terminated=True`.
Running out of time, or a dog leaving the arena, is `truncated=True`: the game was cut off rather
than decided, and PPO treats the two differently. `env.reset()` then sends a new seed and resets
Unity, which places the dogs and obstacles again. Who is "it" is random: Unity picks in the Custom
layout, Python picks in the presets (section 4).

## 2. Observations (Unity to Python)

Each dog gets its own list, written from its own point of view. "x" means to the dog's right and "z"
means straight ahead, so "opponent ahead on my left" looks the same wherever the dog stands. Values
are scaled to roughly -1 to 1, which neural networks learn from more easily.

The dogs don't see pixels. These numbers are read straight from the simulation.

### Both modes: 38 numbers

| Index | Name | Meaning | Scaled by |
|---|---|---|---|
| 0 | `is_it` | 1 if this dog is the chaser, 0 if the runner | |
| 1 | `own_freeze` | Freeze time left after being tagged (only when tags swap roles) | `tag_cooldown` |
| 2 | `opponent_freeze` | The same for the opponent | `tag_cooldown` |
| 3-4 | `velocity_x`, `velocity_z` | Own speed sideways and forwards | 8 m/s |
| 5 | `yaw_rate` | How fast it is turning | one full turn per second |
| 6-7 | `position_x`, `position_z` | Where it is in the arena (0, 0 is the centre) | half the arena size |
| 8-9 | `facing_x`, `facing_z` | Which way it faces in the arena | |
| 10-11 | `opponent_x`, `opponent_z` | Where the opponent is, relative to this dog | arena size |
| 12 | `opponent_distance` | Distance to the opponent | arena diagonal |
| 13-14 | `opponent_velocity_x`, `_z` | Opponent's velocity | 8 m/s |
| 15-16 | `opponent_facing_x`, `_z` | Which way the opponent faces | |
| 17 | `stamina` | Own sprint energy (1 is full) | |
| 18 | `opponent_stamina` | Opponent's sprint energy | |
| 19 | `time_left` | 1 at the start of the episode, 0 at the end | episode length |
| 20 | `line_of_sight` | 1 if nothing blocks the view of the opponent | |
| 21-36 | `ray_000` to `ray_337` | Distance to the nearest wall or obstacle in 16 directions, clockwise from straight ahead | 1.5 x arena size |
| 37 | `biting_crate` | 1 while the dog holds a minecart in its mouth | |

Positions 6 to 9 use the arena's own axes rather than the dog's. The dog always knows where its
opponent is, even behind a crate; `line_of_sight` only says whether something is in the way.

The rays hit the fences, crates, bushes and trees, the bridge, the gate (where it currently stands) and the
minecarts (where they currently are). They can't tell these apart: a ray only says how far away the
nearest one is.

### Steering with terrain observations: 10 more (48 in total)

Turned on with `terrain_observations=True` (`--terrain-observations` in training). They describe
the mud patches, the raised bridges and the nearest minecart handle.

| Index | Name | Meaning | Scaled by |
|---|---|---|---|
| 38 | `on_mud` | 1 while standing on mud (which slows the dog to 55%) | |
| 39 | `elevation` | Height above the arena floor, e.g. on the bridge | arena size |
| 40 | `opponent_relative_elevation` | Opponent's height minus own | arena size |
| 41 | `vertical_velocity` | Rising (positive) or falling (negative) | 8 m/s |
| 42-44 | `mud_left_front`, `mud_front`, `mud_right_front` | Distance to mud at 45° left, ahead and 45° right | 5 m (1 is none in range) |
| 45-46 | `cart_handle_x`, `cart_handle_z` | Direction to the nearest minecart handle, sideways and forwards (0, 0 without minecarts) | a unit vector |
| 47 | `cart_handle_distance` | Distance to that handle (1 without minecarts) | 10 m, at most 1 |

### Joints mode: 35 more (73 in total)

| Index | Meaning | Scaled by |
|---|---|---|
| 38-40 | Direction of gravity as felt by the body (which way is down) | |
| 41-43 | How fast the body is rotating, on 3 axes | 10 rad/s |
| 44 | Height of the body | standing height |
| 45-56 | Hip pitch, hip roll and knee angle for each leg | 90° |
| 57-64 | Strength of each upper and lower leg joint | |
| 65-72 | Whether each upper and lower leg segment touches the ground | |

Legs are always in the order front left, front right, rear left, rear right. Terrain observations
don't exist in joints mode.

### A real example

From the built player (`reset(seed=9)`): a runner that has just spent 1 second sprinting while
turning slightly right, with the action `[1.0, 0.25, 1.0, 0.0]`.

| Observation | Value | What it means |
|---|---|---|
| `is_it` | 0.0 | It is the runner |
| `velocity_z` | 0.875 | 0.875 x 8 = 7 m/s forwards, full sprint speed |
| `opponent_x` | -0.400 | -0.400 x 20 = 8 m to its left |
| `opponent_z` | -0.327 | 6.5 m behind it |
| `opponent_distance` | 0.365 | 0.365 x 28.3 = 10.3 m away |
| `stamina` | 0.6 | 1 s of its 2.5 s sprint is used up |
| `time_left` | 0.983 | About 59 s to go |
| `ray_090` | 0.150 | 0.150 x 30 = 4.5 m to whatever is on its right |
| `biting_crate` | 0.0 | Not holding a minecart |

In code, look values up by name: `obs[dogtag.OBS["stamina"]]`.

## 3. Actions (Python to Unity)

Every action is a decimal number from -1 to 1. Anything outside that range is clipped.

### Steering mode: 4 numbers

| Index | Name | -1 | 0 | +1 |
|---|---|---|---|---|
| 0 | `move` | Backwards at 0.75 of full speed | Stop | Forwards at full speed |
| 1 | `turn` | Left at 220°/s | Straight | Right at 220°/s |
| 2 | `sprint` | Off | Off | On (anything above 0) |
| 3 | `bite` | Off | Off | On (anything above 0.5) |

Running speed is 4.5 m/s and sprinting is 7 m/s; the chaser is 10% faster at both, and mud slows
everyone to 55%. Backwards is 0.75 of the forward speed and acceleration, and sprinting works in either direction while there is stamina
left. A full tank lasts
2.5 s and takes 5 s to refill. The leg movement is just animation in this mode.

**Biting** grabs a minecart handle if one is within about 0.4 m of the mouth and the cart is in
front of the dog. While bite stays on, the cart follows the dog's mouth along its track, so backing
up pulls it; letting go, or the handle ending up more than about 0.7 m from the mouth, releases it.
That is the only way to move a cart: bumping into one doesn't move it, and a released cart stops.
`biting_crate` says when the grip worked. Outside the rail yards, bite does nothing.

### Joints mode: 22 numbers

| Index | Controls | Range |
|---|---|---|
| 0-11 | Target angles for each leg: hip pitch, hip roll, knee | Hip pitch ±50°, hip roll ±20°, front knees -10° to 80°, rear knees -80° to 10° |
| 12-19 | Strength of each leg's upper and lower joint | -1 is limp, +1 is full strength |
| 20 | A twisting push that helps the body turn | ±10 rad/s² |
| 21 | `bite`, as in steering mode | On above 0.5 |

Here the legs really do carry the dog, so it has to learn to stand and walk before it can play tag.
Sending 0 for an angle holds the normal standing pose.

### Rewards

Unity works out the reward and sends it along with each observation.

| Event | Chaser | Runner |
|---|---|---|
| Tag | +1 | -1 |
| Each step without a tag (adds up to 2 over a full episode) | -2/600 | +2/600 |
| Each metre the gap closes (reversed when it grows) | +0.01 | -0.01 |
| Falling over (joints mode only) | -0.5 for the dog that fell | -0.5 for the dog that fell |

The 2/600 is for a 60 s episode in steering mode (`survival_reward` 2 spread over 600 steps). Apart from falls, one dog's gain is always the
other's loss. Nothing rewards biting or moving a minecart directly: a dog only uses them if they
help it tag or escape.

## 4. Layouts: the new objects

Unity has eight layout presets, called test environments. Python picks one with
`test_environment=` (or `--test-environment` in training and evaluation):

| Name | Number | What is in the arena |
|---|---|---|
| `custom` | 0 | The Rules on the DogTag Environment object. In `DogTag.unity`: 4 crates or bushes, a side bridge and a pushable gate in a fence across the middle |
| `empty` | 1 | Nothing |
| `obstacles` | 2 | Crates and bushes |
| `mud` | 3 | Plus two mud patches |
| `platform` | 4 | Plus a raised deck with two ramps |
| `gate` | 5 | Side bridge, four mud patches, and the fence across the middle with its pushable gate |
| `rail_yards` | 6 | Two fenced corners with minecarts on tracks, a centre bridge, crates and trees |
| `closed_yards` | 7 | A fenced room in each corner. The top and bottom tracks pass through a doorway in each room's inner wall, joining the two top rooms and the two bottom rooms; their minecarts start between the doorways, and a doorway is only 10 cm wider than the cart, so a cart standing in it closes it. A bridge level with the wall tops, with low curbs along its sides, joins the two left rooms; another joins the two right rooms. No vertical tracks or centre bridge. Scene: `DogTagClosedYards.unity` |

`bite` only does something in `rail_yards` and `closed_yards`, the layouts with minecarts. The
presets need steering mode. Each one rebuilds its layout from the reset seed, so the same seed
gives the same start. Left alone, a preset would make the same dog "it" every episode, so
`DogTagEnv` sends a random `test_chaser` with every reset (set `test_chaser` yourself to fix it).

Whichever layout is chosen, the observation and action counts stay the same. A network trained on
one layout runs on all of them.

## 5. The neural network

It lives entirely in Python; Unity only ever receives its output. It is really two small networks
that read the same observation (sizes below are for steering mode):

```text
                  ┌─> 128 tanh ─> 128 tanh ─> 4 action averages     ACTOR   "what should I do?"
38 observations ──┤
                  └─> 128 tanh ─> 128 tanh ─> 1 value               CRITIC  "how well is this going?"
```

- **The actor** picks the action. It outputs an average for each of the 4 actions, and a learned
  spread adds randomness around them. That randomness is how the dog tries new things in training;
  `dogtag.evaluate` turns it off and uses the averages.
- **The critic** predicts how much reward is still to come. It is only used in training, to judge
  whether an action turned out better or worse than expected.

Together they have 43,657 adjustable numbers: 22,020 in the actor, 21,633 in the critic and 4 for the
spread. With terrain observations it is 46,217. That is tiny, so training runs on the CPU.

One network plays both roles. `is_it` tells it whether to chase or run.

Training (`dogtag.train`) and evaluation (`dogtag.evaluate`) use steering mode only. Joints mode is
still there in the environment (`DogTagEnv(control="joints")`) but isn't trained.

At the start of training the bite average is 0 and its spread is 1, so the dog bites in about 31%
of its steps (whenever the random value lands above 0.5). Training then raises or lowers that
depending on whether biting helped. TensorBoard shows it as `bite/bite_rate`, and how often the
dog actually holds a cart as `bite/grip_rate`.

### How it learns (PPO)

1. **Play.** 8 Unity players each run 1,024 steps, giving 8,192 examples of observation, action and
   reward.
2. **Judge.** Compare what happened with what the critic expected.
3. **Adjust.** Make better-than-expected actions more likely and worse ones less likely, with a limit
   on how far each update can move. This takes 10 passes over the data in batches of 2,048.
4. Throw the data away and repeat.

In self-play, the other dog is driven by a frozen earlier copy of the same actor.

### The other algorithm: SAC

`--algo sac` trains with Soft Actor-Critic instead. The actor has the same shape (38 → 128 → 128
→ 4, with ReLU), but the networks around it differ:

```text
                  ┌─> 128 relu ─> 128 relu ─┬─> 4 action averages ─┐
38 observations ──┤                         └─> 4 spreads ─────────┴─> tanh ─> 4 actions   ACTOR
                  │
                  └─> (with 4 actions) ─> 128 relu ─> 128 relu ─> 1 value              CRITIC 1
                                                                                         CRITIC 2: the same shape
```

- **The actor** also outputs the spread of its randomness, so the dog can be sure in some
  situations and explore in others. A tanh keeps every action between -1 and 1.
- **Two critics** each score an observation *and* an action ("how good is biting right here?").
  Training trusts the lower of the two, which stops it from chasing scores that are too
  optimistic. Each also has a slowly following copy (the target) to learn against.
- **A replay buffer** keeps the last million steps. After every step of the 8 players, SAC trains
  on random batches of 256 old steps (one update per step collected). PPO only learns from the
  last 8,192 steps and then throws them away.
- **Entropy:** SAC is rewarded for keeping its actions random, with a weight it tunes itself.
  That is how it explores. PPO explores through its learned, fixed spread.

The first 10,000 steps are random actions, to fill the buffer.

### PPO against SAC

Train both the same way (same steps, opponents and layouts), then play them against each other
with `dogtag.versus`. Each starting position is played twice, PPO chasing SAC and SAC chasing PPO,
from the same layout, spawns and starting chaser. Only the network in each seat changes, so the
two games can be compared directly. Both actors are saved in the same `policy.npz` format, which
records the algorithm, so either can also be a self-play opponent or an `evaluate` opponent.

### When the layout changes

The first layer has one column of weights per observation, and the last layer one row per action.
So when Unity gains an observation or action, an old network no longer fits. This is what happened
when `biting_crate` and `bite` arrived: the network went from 37 → 3 to 38 → 4.

Instead of starting over, `--init old/model.zip` (and `dogtag.evaluate`) widens the old network,
matching inputs and actions by name:

- each new input gets a column of zeros, so the network ignores it at first and learns to use it;
- each new action gets a row of zeros: its average starts at 0, with a spread of 1;
- every other weight is copied, so on the old inputs the dog plays exactly as before.

The same goes for turning on terrain observations for a policy trained without them (38 → 48), or
for the cart-handle observations added later (45 → 48).
`policy.npz` stores the names of its inputs and outputs, so this keeps working as the layout
grows. Files without names are recognised by their size.

## 6. Try it

From `python/`, this prints what goes back and forth:

```python
import gymnasium as gym
import dogtag

env = gym.make("DogTag-v0")              # launches Unity and connects
obs, info = env.reset(seed=9)            # 38 numbers
print(dict(zip(dogtag.observation_names("steering"), obs.round(2))))

action = [1.0, 0.25, 1.0, 0.0]           # full speed, slight right, sprint, no bite
obs, reward, terminated, truncated, info = env.step(action)
print(reward, info)                      # info["biting"]: holding a minecart
env.close()

env = gym.make("DogTag-v0", test_environment="rail_yards", terrain_observations=True)   # 48 numbers
```

## 7. Train with self-play and watch the dogs

Every command below runs from the `python/` folder. The plan:

1. [Set up](#set-up-once) once.
2. [Train PPO](#train-ppo-with-self-play), then [train SAC](#train-sac-the-same-way), both with
   self-play.
3. [Follow the training](#follow-the-training) in TensorBoard.
4. [Watch the dogs in Unity](#watch-the-dogs-in-unity): PPO alone, SAC alone, or PPO against SAC.
5. [Score PPO against SAC](#score-ppo-against-sac) over many games.

### Set up (once)

```sh
cd python
uv venv --python 3.10 .venv
uv pip install -e ".[train]"
```

Training and watching both use the built player, `Builds/DogTag.app`. Build it in Unity with
**DogTag > Build macOS Player**, and build it again whenever anything changes on the Unity side
(after pulling a teammate's changes, for example). Python refuses to start against an outdated
player and says why.

### Train PPO with self-play

Self-play works best in two stages. A dog that has never moved learns very little from an opponent
that has never moved either, so it first learns the basics against the scripted dog:

```sh
# Stage 1: chase and flee against the scripted dog (3 million steps, about 20 minutes)
.venv/bin/python -m dogtag.train --algo ppo --opponent scripted --steps 3e6 --name ppo-scripted

# Stage 2: self-play, starting from stage 1 (10 million steps, about 70 minutes)
.venv/bin/python -m dogtag.train --algo ppo --opponent selfplay --init runs/ppo-scripted/model.zip --steps 10e6 --name ppo
```

What self-play does in stage 2:

- 8 Unity players run at once (`--envs`). In 6 of them, the other dog is driven by an **earlier
  copy of the dog being trained**. A new copy is saved every 200,000 steps, and each episode faces
  the newest copy half the time and one of up to 19 older copies otherwise. Older copies stop the dog
  from forgetting how to beat play styles it has already moved past.
- The other 2 players keep the scripted dog as the opponent (`--scripted-envs 2`). That stops the
  two copies drifting into tricks that only work on each other, and gives a fixed yardstick:
  `scripted/...` in TensorBoard.
- Who is "it" is random every episode, so the one network learns to chase and to flee.

Options worth knowing:

- **Layouts.** `--test-environment closed_yards` trains on one layout only;
  `--test-environment custom,rail_yards` makes the players take turns at several. Only `rail_yards`
  and `closed_yards` have minecarts to bite. Use the same setting in both stages.
- **Pure self-play.** `--opponent selfplay --scripted-envs 0` drops the scripted dog entirely,
  even from scratch. It works, but learns slower at first.
- **Stopping early.** Ctrl+C stops training and still saves the model. `--init` that model to carry
  on later.
- **Output.** Everything is saved in `runs/<name>/`. `policy.npz` is the trained network, used by
  every command below. `checkpoints/model_<steps>.zip` holds earlier versions, saved every million
  steps.

### Train SAC the same way

The same two stages, with `--algo sac` and new names:

```sh
.venv/bin/python -m dogtag.train --algo sac --opponent scripted --steps 3e6 --name sac-scripted
.venv/bin/python -m dogtag.train --algo sac --opponent selfplay --init runs/sac-scripted/model.zip --steps 10e6 --name sac
```

SAC learns from more updates per step, so it runs about 4 times slower: roughly 1.5 hours for
stage 1 and 4.5 hours for stage 2. For a fair comparison, keep every other option the same as
for PPO.

### Follow the training

```sh
.venv/bin/tensorboard --logdir runs        # then open http://localhost:6006
```

| Graph | What it shows | What you want |
|---|---|---|
| `scripted/chaser_win_rate` | How often the dog tags the scripted dog when it is "it" | Going up |
| `scripted/runner_win_rate` | How often it escapes the scripted dog until the time-out | Going up |
| `latest/chaser_win_rate`, `latest/runner_win_rate` | The same against its newest copy | They add up to about 1, since it is playing itself; the split shows whether chasing or fleeing is easier |
| `past/...` | Against older copies | Better than against `latest` |
| `bite/bite_rate`, `bite/grip_rate` | How often it bites, and holds a minecart (rail yards only) | Whatever helps it win |
| `rollout/ep_rew_mean` | Average reward per episode | Noisy in self-play; the win rates say more |

To see how a run is doing while it trains, watch one of its checkpoints (next section). That
starts a separate Unity player, so training carries on:

```sh
.venv/bin/python -m dogtag.evaluate runs/ppo/checkpoints/model_4000000.zip --opponent self --render --episodes 3
```

### Watch the dogs in Unity

Add `--render` and a Unity window opens, running at real speed. In the window:

- The panel at the top left shows the time left, the layout, who is **IT** (the dog with the red
  ring and orb), the score of tags, who drives each dog, and both stamina bars.
- **C** switches between three camera views. Click the window first so it gets the keys.
- The terminal prints the result of each game.

**PPO alone**

```sh
.venv/bin/python -m dogtag.evaluate runs/ppo/policy.npz --opponent self --render --episodes 5      # PPO against itself
.venv/bin/python -m dogtag.evaluate runs/ppo/policy.npz --render --episodes 5                      # PPO against the scripted dog
.venv/bin/python -m dogtag.evaluate runs/ppo/policy.npz --opponent keyboard --render --episodes 5  # you against PPO
```

The trained dog is Biscuit, the golden one. Its opponent is Pepper, the grey one. Against the
keyboard, you are Pepper: arrow keys to move, right Shift to sprint, hold right Ctrl to bite.

**SAC alone**: the same commands with `runs/sac/policy.npz`.

**PPO against SAC**

```sh
.venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --render --episodes 3
```

Each starting position is played twice: first PPO chases SAC, then SAC chases PPO, from the same
spot. Which dog each one drives changes from game to game, so before each game the terminal says
who is who:

```text
  start 0: PPO chases as Pepper (grey), with the red ring; SAC runs as Biscuit (golden)
    tagged after 6.3 s
  start 0: SAC chases as Pepper (grey), with the red ring; PPO runs as Biscuit (golden)
    escaped after 60.0 s
```

**Useful extras** for any of these commands:

- `--test-environment rail_yards` watches them in the minecart layout. Any layout from
  [section 4](#4-layouts-the-new-objects) works.
- `--param episode_seconds=20` gives shorter games. They last 60 s by default, in real time.
- `--stochastic` shows the dogs acting with the randomness they had in training. By default they
  play their single best guess.
- A checkpoint (`runs/ppo/checkpoints/model_<steps>.zip`) works anywhere a `policy.npz` does.

**In the Unity Editor instead of a window**

Use the Editor to fly around in the Scene view or look at the objects while the dogs play:

1. Open `Assets/DogTag/Scenes/DogTag.unity` and select **DogTag Environment** in the Hierarchy.
2. In the Inspector, set **Control Mode** to Steering. Leave **Include Terrain Observations**
   off, unless you trained with `--terrain-observations`.
3. Under **Dogs**, set who Python may drive:
   - For a dog against itself, against another network, or PPO against SAC, untick **Heuristic
     Only** on both dogs (the scene's default).
   - Against the scripted dog, tick **Heuristic Only** on Pepper and set its **Heuristic** to
     Scripted. Set it to Keyboard to play against the network yourself.
4. Run the command with `--editor` instead of `--render`, for example:

   ```sh
   .venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --editor --episodes 3
   .venv/bin/python -m dogtag.evaluate runs/sac/policy.npz --opponent self --editor --episodes 3
   ```

5. When the terminal says "Waiting for the Unity Editor", press **Play**. Stop Play once the
   command has finished, before starting the next one.

### Score PPO against SAC

Watching shows *how* they play. To find out *which plays better*, run many games without a window
(fast) and save them:

```sh
.venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --episodes 200 --output ppo_vs_sac.json
```

The report, line by line:

| Line | Meaning |
|---|---|
| `PPO chaser vs SAC runner: chaser tagged in 61/200 ...` | PPO as the chaser against SAC as the runner: how often and how fast PPO tagged |
| `SAC chaser vs PPO runner: ...` | The reverse matchup |
| `Games won (as chaser or runner)` | Each algorithm's total wins over all 400 games |
| `Same start, better chase ...` | On how many starting positions each chased better (tagged when the other didn't, or faster), with a sign test. **p below 0.05** means the difference is very unlikely to be luck |
| `Bite on ... holding a minecart ...` | How each one uses the bite action |

Add `--test-environment custom,rail_yards` for a report per layout and one overall. For a
fair result:

- train both with the same `--steps`, stages, `--test-environment` and `--param` settings;
- compare equal training time in steps, e.g. both `checkpoints/model_10000000.zip`;
- if you can, train each algorithm with two or three `--seed` values. If PPO wins with every seed,
  that says much more than one run.

### When something goes wrong

| Message | Fix |
|---|---|
| `No Unity player at .../Builds/DogTag.app` | Build it: **DogTag > Build macOS Player** |
| `Expected (observations, actions) = (38, 4) ..., Unity reports ...` | The player is older or newer than the Python code: rebuild it. In the Editor, check **Include Terrain Observations** |
| `Unity lets Python drive dogs [...], but this environment expects [...]` | In the Editor, fix the **Heuristic Only** boxes (step 3 above) |
| `--init: ... is a PPO model, but this run trains SAC` | `--init` needs a model of the same algorithm as `--algo` |
| `runs/<name> already has a model; pick another --name` | Every run needs its own name, so nothing gets overwritten |
| The window doesn't react to keys | Click inside it first |

## Where to look in the code

| To change or understand | File |
|---|---|
| Observations | `CollectObservations` in `Assets/DogTag/Scripts/DogAgent.cs` |
| What actions do | `OnActionReceived` in `DogAgent.cs`, then `Steer` and `ActuateJoints` in `DogBody.cs` |
| Biting and minecarts | `SetBite` and `Step` in `Assets/DogTag/Scripts/RailYard.cs` |
| Rewards and rules | `FixedUpdate` in `TagArena.cs`; defaults in `TagRules` in `DogTagSettings.cs` |
| Layout presets | `Assets/DogTag/TestEnvironments.md`, `ForTestEnvironment` in `DogTagSettings.cs` |
| Launching and stepping Unity | `DogTagUnity` in `python/dogtag/env.py` |
| Names of observations and actions | `python/dogtag/layout.py` |
| Network size, PPO and SAC settings | `python/dogtag/train.py` |
| PPO against SAC matches | `python/dogtag/versus.py` |
| Trained actors in numpy, widening a network for a new layout | `NumpyPolicy`, `transfer_sb3` in `python/dogtag/policy.py` |

If you add or remove an observation or action, update `DogAgent.cs` **and** `layout.py`, then rebuild
the player (**DogTag > Build macOS Player**). Add new observations and actions at the end, and give
them new names: older models can then be widened onto the new layout with `--init`.
