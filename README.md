# RL-Tag: two dogs playing tag

Unity simulates the game with ML-Agents; Python drives the dogs through a
[Gymnasium](https://gymnasium.farama.org) (one dog) or [PettingZoo](https://pettingzoo.farama.org)
(both dogs) environment, so any RL library can train them.

- **Unity 6000.6.8f1**, `com.unity.ml-agents` 4.2.0, URP.
- **Python 3.10** (required by `mlagents-envs`), `mlagents-envs` from the 4.2.0 release branch.

## The game

Two procedurally modelled dogs, Biscuit (golden, floppy ears) and Pepper (grey, pointy ears), in a
fenced 20 × 20 m lawn with two wooden crates, two trees, and a gray ramp bridge in the middle.
One dog is "it" (red ring and orb).

The upper-left and lower-right corners each have an L-shaped white fence with open gaps and three
blocky minecarts on wood-and-steel tracks. Both inner tracks join the top and bottom rails of the outer loop.
The rails pass through the fence gaps. Each minecart slides on its own straight segment. A dog can push a minecart by
contact, or hold its `bite` action above 0.5 near a handle and move backward to pull it. Crates travel
only along their marked tracks. The `biting_crate` observation indicates a successful grip.
Rebuild the Unity player and start a new training run for this action and observation layout.
This layout is enabled in `DogTag.unity`. `DogTagV2.unity` keeps its terrain scenario configuration.
The chaser tags by getting within 1.1 m (centre to centre). By default a tag ends the episode; with
`tag_ends_episode=0` roles swap instead and the new chaser is frozen for 2 s. Episodes last 30 s.

Rewards are zero-sum: ±1 for a tag, the runner earns 1 spread over the episode for surviving (the
chaser loses it), plus a small shaping term for distance closed (`distance_reward`, 0.02/m).

### Two control modes (fixed when Unity starts)

| | `steering` | `joints` |
|---|---|---|
| Actions | 4: move, turn, sprint, bite | 22: joint controls, yaw assist, bite |
| Observations | 38 | 73 (38 + torso orientation, joint angles, strengths, foot contacts) |
| Body | planar rigidbody, legs animated | articulated ragdoll (ConfigurableJoints), Puppo/Huggy style |
| Decision every | 5 physics steps (0.1 s) | 3 physics steps (0.06 s) |

Steering mode is about tag strategy (sprint uses stamina; the chaser is 10% faster). In joints mode
each dog has to learn to walk first. It falls over easily, like any ragdoll. `upright_assist`
(e.g. 100, annealed to 0) adds a "training wheels" torque, and falls cost `fall_penalty` (0.5) and
end the episode. The full observation layout is at the top of `Assets/DogTag/Scripts/DogAgent.cs`
and in `python/dogtag/layout.py` (`dogtag.OBS["is_it"]` etc.).

## Setup

```sh
cd python
uv venv --python 3.10 .venv
uv pip install -e ".[train]"     # or -e . for just the environments (no torch / Stable-Baselines3)
```

Build the player Python launches: in Unity, **DogTag > Build macOS Player** (writes
`Builds/DogTag.app`). Rebuild after changing anything in Unity. From a terminal, with the project
closed in Unity:

```sh
/Applications/Unity/Hub/Editor/6000.6.8f1/Unity.app/Contents/MacOS/Unity -batchmode -nographics \
  -projectPath . -executeMethod DogTag.EditorTools.DogTagMenu.BuildMacOS -logFile build.log
```

## Use

```python
import gymnasium as gym
import dogtag

env = gym.make("DogTag-v0")                               # steering, vs. the scripted dog
env = gym.make("DogTagJoints-v0")                         # joints mode
env = gym.make("DogTag-v0", render_mode="human")          # watch in a window at real time
env = gym.make("DogTag-v0", opponent=my_policy)           # opponent(obs) -> action, e.g. self-play
env = gym.make("DogTag-v0", params={"arena_size": 12, "num_obstacles": 0})
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
# info: {"is_it": bool, "distance": metres, "events": ["tagged" | "got_tagged" | "timeout" | "fell" | ...]}

both = dogtag.DogTagParallelEnv(control="steering")      # PettingZoo: agents "dog_0", "dog_1"
```

- `opponent`: `"scripted"` (chase/flee heuristic), `"idle"` or `"keyboard"` run inside Unity;
  `"random"` or a callable run in Python. `env.unwrapped.set_opponent(...)` swaps a callable.
- `player=1` controls Pepper instead of Biscuit.
- `launch=False` connects to the Unity Editor (open `Assets/DogTag/Scenes/DogTag.unity`, press
  Play). Unity then uses the inspector settings: tick **Heuristic Only** on the dog Python should
  not drive.
- Each environment launches its own headless player on a free port, so vectorised envs
  (e.g. SB3 `SubprocVecEnv`) work. Headless runs at about 1,000 steps/s per env (`time_scale=100`).
- Environment parameters (via `params=`, `reset(options=...)` or `env.unwrapped.set_params(...)`)
  stick until changed and apply from the next episode: `arena_size`, `num_obstacles`,
  `episode_seconds`, `tag_ends_episode`, `tag_range`, `tag_cooldown`, `it_speed_multiplier`,
  `tag_reward`, `survival_reward`, `distance_reward`, `fall_penalty`, `end_on_fall`,
  `upright_assist`, `randomize_it`.
- `reset(seed=...)` reproduces spawns and obstacles. Joints-mode physics is not bit-exact across
  resets (tiny float differences after the first physics step).

Examples (from `python/`):

```sh
.venv/bin/python examples/random_agent.py               # connection check
.venv/bin/python examples/random_agent.py --control joints --render
.venv/bin/python examples/two_dogs.py --render          # both dogs from Python (PettingZoo)
.venv/bin/python examples/check_env.py                  # Gymnasium + PettingZoo API checkers
```

## Training

PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io), in two stages (from `python/`):

```sh
# 1. Learn to chase and flee against the scripted dog
.venv/bin/python -m dogtag.train --opponent scripted --steps 3e6 --name scripted
# 2. Self-play, starting from stage 1
.venv/bin/python -m dogtag.train --opponent selfplay --init runs/scripted/model.zip --steps 10e6 --name selfplay

.venv/bin/tensorboard --logdir runs                     # progress
.venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --episodes 50                 # vs scripted
.venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent self --render      # watch it
.venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent keyboard --render  # play it
```

- **One policy plays both roles.** "It" alternates between episodes and the `is_it` observation
  says which role the dog has. The learner also alternates between Biscuit and Pepper across
  environments.
- **Self-play** drives the opponent dog with snapshots of the learner, one every 200k steps. Each
  episode faces the newest snapshot half the time and one of the 20 before it otherwise
  (`--snapshot-every`, `--window`, `--latest-ratio`). Two of the environments keep playing the
  scripted dog (`--scripted-envs`), which stops the pair drifting into habits that only work
  against each other and gives a fixed yardstick.
- For self-play across every training environment, start with
  `python -m dogtag.train --opponent selfplay --scripted-envs 0 --name selfplay_yards`.
  In this configuration both dogs are driven by policies through Python, including while they
  learn to navigate the fence gaps and move the crates.
- **What to watch:** `scripted/chaser_win_rate` and `scripted/runner_win_rate` (tags made as
  chaser, escapes as runner, over the last 200 episodes per pairing), and `scripted/chaser_seconds`
  / `scripted/runner_seconds` (time to tag, time survived). In self-play, `latest/...` and
  `past/...` are the same against its own snapshots.
- **Output** in `runs/<name>/`: `model.zip` (SB3), `policy.npz` (the actor alone, for
  `dogtag.evaluate` or as an opponent), `checkpoints/`, `opponents/`, `config.json`, the TensorBoard
  log and each Unity player's log. Ctrl+C stops early and still saves.
- **Speed:** each environment is its own headless player. On a 15-core M-series Mac: about 2,000
  steps/s with the default 8 (`--envs`), 2,500 with 12.
- **Rules** can be changed per run with `--param`, e.g. `--param num_obstacles=0` for an easier
  start, or `--param tag_ends_episode=0` (but then the logged win rates, which assume one role per
  episode, no longer mean much).
- **Joints mode** (`--control joints`) uses the same scripts but is untuned: the dogs first have to
  learn to walk, so expect a far longer run. Try `--param upright_assist=100` and lower it over
  several runs (`--init` the previous one).

## Playing in the Editor

Open `Assets/DogTag/Scenes/DogTag.unity`. The arena and dogs are built from code when Play starts;
in edit mode the scene shows a static preview of them (a child of **DogTag Environment**, tagged
EditorOnly and removed on Play). After changing settings, refresh it with **DogTag > Rebuild Preview**.

Press Play. Without Python, Biscuit follows the
keyboard (WASD, Left Shift to sprint, hold **E** to bite) and Pepper the scripted policy.
If Pepper is set to Keyboard, use the arrow keys, Right Shift to sprint, and hold **Right Ctrl**
to bite. Face a crate handle and back up while holding bite to pull it. **C** cycles the camera,
**N** moves to the next arena. Everything is configured on the **DogTag Environment** object:
control mode, number of arenas, rules, dog colours and controllers. The obstacle rays detect
the sliding crates as they move.

## How it works

`Assets/DogTag/Scripts`:

- `DogTagEnvironment`: entry point. It builds the arenas and dogs from code on Awake and reads the
  `--dogtag-*` command-line flags Python passes to the player.
- `TagArena`: one arena. Runs the rules every physics step (rewards, tags, role swaps, falls,
  time limit) and the spawns.
- `DogAgent`: the ML-Agents `Agent`: observations, actions, stamina, and the keyboard/scripted
  heuristics. Both dogs use behavior `DogTag`, on teams 0 and 1, so Python sees
  `DogTag?team=0` and `DogTag?team=1`.
- `DogBody`: the procedural dog model and its two rigs (steering body or jointed ragdoll).
- `DogTagEventChannel`: an ML-Agents side channel that reports tags, falls and time-outs to Python.
- `Editor/DogTagMenu`: the **DogTag** menu (recreate the scene, build players).

`python/dogtag`:

- `env.py` wraps `mlagents_envs.UnityEnvironment` into the two environment classes.
- `train.py` / `evaluate.py`: PPO training and evaluation (see Training).
- `wrappers.py`: `EpisodeOutcome` (who won each episode, by role) and `SelfPlay` (drives the
  opponent with a pool of past snapshots).
- `policy.py`: `NumpyPolicy`, a trained PPO actor in numpy, used for self-play opponents and saved
  as `policy.npz`.
