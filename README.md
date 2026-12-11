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
The rails pass through the fence gaps. Each minecart slides on its own straight segment. A dog can't push a minecart: it
moves only while a dog holds its `bite` action above 0.5 on a handle, following the dog's mouth (back up to pull it). Crates travel
only along their marked tracks. The `biting_crate` observation indicates a successful grip.
The rail yards are the **Rail Yards** test environment (`test_environment="rail_yards"` from
Python, or Test Environment on the DogTag Environment object); everywhere else `bite` does nothing.
`DogTag.unity` otherwise runs the Custom layout (gate, side bridge, 4 obstacles); `DogTagV2.unity`
keeps its terrain scenario configuration. **Closed Yards** (`test_environment="closed_yards"`, and
the scene `DogTagClosedYards.unity`) has a fenced room in each corner. The top and bottom tracks
run through a doorway (just wider than the minecart) in each room's inner wall, linking the two top rooms and the two bottom
rooms; each track's minecart starts between the doorways. A bridge over the walls links the two
left rooms, another the two right rooms. There are no vertical tracks and no centre bridge. See `Assets/DogTag/TestEnvironments.md` for all presets.
The chaser tags by getting within 1.1 m (centre to centre). By default a tag ends the episode; with
`tag_ends_episode=0` roles swap instead and the new chaser is frozen for 2 s. Episodes last 60 s in
`DogTag.unity` and 30 s in `DogTagV2.unity` (`episode_seconds`).

Rewards are zero-sum: ±1 for a tag, the runner earns 2 spread over the episode for surviving (the
chaser loses it; `survival_reward`), plus a small shaping term for distance closed
(`distance_reward`, 0.01/m).

### Two control modes (fixed when Unity starts)

| | `steering` | `joints` |
|---|---|---|
| Actions | 4: move, turn, sprint, bite | 22: joint controls, yaw assist, bite |
| Observations | 38, or 48 with terrain observations (mud, elevation, nearest minecart handle) | 73 (38 + torso orientation, joint angles, strengths, foot contacts) |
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
env = gym.make("DogTag-v0", test_environment="rail_yards")   # a preset; only this one has minecarts
env = gym.make("DogTag-v0", terrain_observations=True)      # 48 observations instead of 38
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
# info: {"is_it": bool, "distance": metres, "biting": holding a minecart,
#        "events": ["tagged" | "got_tagged" | "timeout" | "fell" | ...]}

both = dogtag.DogTagParallelEnv(control="steering")      # PettingZoo: agents "dog_0", "dog_1"
```

- `opponent`: `"scripted"` (chase/flee heuristic), `"idle"` or `"keyboard"` run inside Unity;
  `"random"` or a callable run in Python. `env.unwrapped.set_opponent(...)` swaps a callable.
- `player=1` controls Pepper instead of Biscuit.
- `launch=False` connects to the Unity Editor (open `Assets/DogTag/Scenes/DogTag.unity`, press
  Play). Unity then uses the inspector settings: tick **Heuristic Only** on the dog Python should
  not drive, and match `terrain_observations` to **Include Terrain Observations** (on in
  `DogTagV2.unity`). A mismatch stops at the first reset with a message saying which to change.
- `test_environment`: `"custom"`, `"empty"`, `"obstacles"`, `"mud"`, `"platform"`, `"gate"`,
  `"rail_yards"` or `"closed_yards"` (`dogtag.TEST_ENVIRONMENTS`). The presets need steering mode and use Unity's Test
  Obstacle Count rather than `num_obstacles`. Their layout follows the reset seed, and Python picks
  who is "it" at random each episode (Unity would always pick the same dog); pin it with
  `test_chaser` (0 or 1). By default Unity's own setting applies (Custom in both scenes).
- Each environment launches its own headless player on a free port, so vectorised envs
  (e.g. SB3 `SubprocVecEnv`) work. Headless runs at about 1,000 steps/s per env (`time_scale=100`).
- Environment parameters (via `params=`, `reset(options=...)` or `env.unwrapped.set_params(...)`)
  stick until changed and apply from the next episode: `arena_size`, `num_obstacles`,
  `episode_seconds`, `tag_ends_episode`, `tag_range`, `tag_cooldown`, `it_speed_multiplier`,
  `tag_reward`, `survival_reward`, `distance_reward`, `fall_penalty`, `end_on_fall`,
  `upright_assist`, `randomize_it`, the Custom terrain (`gate_layout`, `mud_enabled`,
  `mud_speed_multiplier`, `platform_enabled`, `platform_side_drops`, `max_drop_height`) and
  `test_environment`, `test_seed`, `test_chaser`.
- `reset(seed=...)` reproduces spawns and obstacles. Joints-mode physics is not bit-exact across
  resets (tiny float differences after the first physics step).

Examples (from `python/`):

```sh
.venv/bin/python examples/random_agent.py               # connection check
.venv/bin/python examples/random_agent.py --control joints --render
.venv/bin/python examples/random_agent.py --test-environment rail_yards --render
.venv/bin/python examples/two_dogs.py --render          # both dogs from Python (PettingZoo)
.venv/bin/python examples/check_env.py                  # Gymnasium + PettingZoo API checkers
```

## Training

PPO or SAC from [Stable-Baselines3](https://stable-baselines3.readthedocs.io) (`--algo ppo|sac`,
default PPO), in two stages (from `python/`). Training and evaluation use **steering mode only**;
joints mode stays available in the environment. For a step-by-step guide to training with
self-play and watching the dogs in Unity (PPO, SAC, or PPO against SAC), see
[section 7 of the docs](docs/how-python-talks-to-unity.md#7-train-with-self-play-and-watch-the-dogs).

```sh
# 1. Learn to chase and flee against the scripted dog
.venv/bin/python -m dogtag.train --algo ppo --opponent scripted --steps 3e6 --name scripted
# 2. Self-play, starting from stage 1
.venv/bin/python -m dogtag.train --algo ppo --opponent selfplay --init runs/scripted/model.zip --steps 10e6 --name selfplay
# Or train across layouts, including the minecarts (environments take turns at the presets)
.venv/bin/python -m dogtag.train --test-environment custom,rail_yards --steps 3e6 --name yards

.venv/bin/tensorboard --logdir runs                     # progress
.venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --episodes 50                 # vs scripted
.venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent self --render      # watch it
.venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent keyboard --render  # play it
.venv/bin/python -m dogtag.evaluate runs/yards/policy.npz --test-environment rail_yards     # one layout
```

- **One policy plays both roles.** Who is "it" is random each episode and the `is_it` observation
  says which role the dog has. The learner also alternates between Biscuit and Pepper across
  environments.
- **The networks:** an actor (observations → 4 actions) and a critic, each an MLP with two hidden
  layers of 128 (`--net`), 38 inputs or 48 with `--terrain-observations`. PPO has one critic that
  values the observation, with tanh activations; SAC has two critics that value an observation and
  an action together, with ReLU (`--activation` overrides either). `policy.npz` stores the actor
  with its algorithm and the observation and action names it was trained with.
- **Layout changes:** `--init` (and `dogtag.evaluate`) accept a model trained on another layout,
  such as one from before the bite action (37 → 3) or without terrain observations. The network
  is widened by name: new inputs start with zero weight and new actions at mean 0, so the dog
  plays as before and then learns to use them.
- **Test environments:** `--test-environment` takes one preset or a comma-separated list that the
  environments take turns at. With several, win rates are also logged per preset
  (`scripted/rail_yards/chaser_win_rate`, ...).
- **Self-play** drives the opponent dog with snapshots of the learner, one every 200k steps. Each
  episode faces the newest snapshot half the time and one of up to 19 older ones otherwise
  (`--snapshot-every`, `--window`, `--latest-ratio`). Two of the environments keep playing the
  scripted dog (`--scripted-envs`), which stops the pair drifting into habits that only work
  against each other and gives a fixed yardstick.
- For self-play in every training environment, start with
  `python -m dogtag.train --opponent selfplay --scripted-envs 0 --test-environment rail_yards --name selfplay_yards`.
  In this configuration both dogs are driven by policies through Python, including while they
  learn to navigate the fence gaps and move the crates.
- **What to watch:** `scripted/chaser_win_rate` and `scripted/runner_win_rate` (tags made as
  chaser, escapes as runner, over the last 200 episodes per pairing), and `scripted/chaser_seconds`
  / `scripted/runner_seconds` (time to tag, time survived). In self-play, `latest/...` and
  `past/...` are the same against its own snapshots. `bite/bite_rate` is how often the dog bites
  and `bite/grip_rate` how often it holds a minecart (rail-yard environments only).
- **Output** in `runs/<name>/`: `model.zip` (SB3), `policy.npz` (the actor alone, for
  `dogtag.evaluate` or as an opponent), `checkpoints/`, `opponents/`, `config.json`, the TensorBoard
  log and each Unity player's log. Ctrl+C stops early and still saves.
- **Speed:** each environment is its own headless player. On a 15-core M-series Mac with the
  default 8 (`--envs`): PPO about 2,400 steps/s; SAC about 600 with one update per step collected
  (the default), 1,600 with `--gradient-steps 1`.
- **Rules** can be changed per run with `--param`, e.g. `--param num_obstacles=0` for an easier
  start, or `--param tag_ends_episode=0` (but then the logged win rates, which assume one role per
  episode, no longer mean much).

### PPO against SAC

Train one PPO dog and one SAC dog the same way, then let them play each other in both roles:

```sh
.venv/bin/python -m dogtag.train --algo ppo --opponent scripted --steps 3e6 --name ppo-scripted
.venv/bin/python -m dogtag.train --algo ppo --opponent selfplay --init runs/ppo-scripted/model.zip --steps 10e6 --name ppo
.venv/bin/python -m dogtag.train --algo sac --opponent scripted --steps 3e6 --name sac-scripted
.venv/bin/python -m dogtag.train --algo sac --opponent selfplay --init runs/sac-scripted/model.zip --steps 10e6 --name sac

.venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --episodes 200 --output ppo_vs_sac.json
```

`dogtag.versus` plays every starting position twice: PPO chasing SAC, then SAC chasing PPO, with
the same layout, spawns and starting chaser, so only the algorithm in each seat changes. It
reports both matchups (how often the chaser tagged, and how fast), the games each won, and on how
many starting positions each chased better, with a sign test to say whether the difference is
more than chance. `--test-environment custom,rail_yards` repeats it on each layout.

To keep the comparison fair, give both the same `--steps`, opponents, `--test-environment`,
`--terrain-observations` and `--param` settings, and compare checkpoints at equal step counts
(`checkpoints/model_<steps>.zip` also works with `dogtag.versus`). Training with a few `--seed`
values per algorithm shows how much of the difference is luck. SAC makes one update per
transition collected (`--gradient-steps -1`), so it learns more per step but runs slower than PPO
in wall-clock time; `--gradient-steps 1` trades that the other way.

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
- `layout.py`: the names of every observation and action, mirroring `DogAgent.cs`.
- `train.py` / `evaluate.py` / `versus.py`: PPO and SAC training, evaluation, and policy-vs-policy
  matches (see Training).
- `wrappers.py`: `EpisodeOutcome` (who won each episode, by role) and `SelfPlay` (drives the
  opponent with a pool of past snapshots).
- `policy.py`: `NumpyPolicy`, a trained PPO or SAC actor in numpy, used for self-play opponents and
  matches and saved as `policy.npz`; and the network widening for layout changes.

[`docs/how-python-talks-to-unity.md`](docs/how-python-talks-to-unity.md) explains the connection,
every observation and action, and the network.

- 5 seconds: 1 mil scripted then 10 mil selfplay
- 10 seconds: 10 mil selfplay