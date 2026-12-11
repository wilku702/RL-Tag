"""Trains a dog with PPO (Stable-Baselines3), against the scripted dog or by self-play.

Steering mode only (move, turn, sprint, bite); joints mode exists in the environment but is not
trained here. One policy plays both roles: who is "it" is random each episode and the observation
says which role the dog has. Each environment runs its own headless Unity player.

    .venv/bin/python -m dogtag.train --opponent scripted --steps 3e6 --name scripted
    .venv/bin/python -m dogtag.train --opponent selfplay --init runs/scripted/model.zip --steps 20e6 --name selfplay
    .venv/bin/python -m dogtag.train --test-environment custom,rail_yards --name yards   # mix layouts
    .venv/bin/tensorboard --logdir runs

--test-environment picks Unity's layout presets (custom, empty, obstacles, mud, platform, gate,
rail_yards); with several, the environments take turns. Only rail_yards has the minecarts that the
bite action grabs. --terrain-observations adds the 7 terrain observations (45 inputs instead of 38).

--init continues from a saved model.zip. If it was trained on another observation or action
layout (before the bite action, or without terrain observations), its network is widened: the
new inputs start with zero weight and the new actions with mean 0, so it plays as before and
learns to use them.

Self-play: the opponent dog is driven by snapshots of the learner, taken every --snapshot-every
steps; each episode picks the newest one half the time and an older one (of the last --window)
otherwise. --scripted-envs environments keep playing the scripted dog, which keeps the policy
honest and gives a fixed yardstick.

Writes runs/<name>/: model.zip (SB3 model), policy.npz (its actor, for dogtag.evaluate or as an
opponent), checkpoints/, opponents/ (self-play snapshots), config.json, TensorBoard logs and the
Unity player logs. Logged per opponent and role over each pairing's last 200 episodes:
"<opponent>/<role>_win_rate" (the chaser wins by tagging, the runner by lasting until the time-out)
and "<opponent>/<role>_seconds" (episode length: time to tag, or time survived); with several test
environments also "<opponent>/<test environment>/<role>_win_rate". "bite/bite_rate" is how often the
dog bites, "bite/grip_rate" how often it holds a minecart (rail_yards only). Ctrl+C stops training
and still saves the model.
"""

from __future__ import annotations

import argparse
import json
import signal
import time
from collections import defaultdict, deque
from functools import partial
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from threadpoolctl import threadpool_limits

from .env import PROJECT_ROOT, DogTagEnv
from .layout import DECISION_SECONDS, TEST_ENVIRONMENTS, action_names, guess_names, observation_names
from .policy import NumpyPolicy, layout_changes, transfer_sb3
from .wrappers import EpisodeOutcome, SelfPlay

CONTROL = "steering"  # the only control mode trained (joints mode exists in the environment only)


def make_env(rank: int, terrain: bool, test_environment: str | None, player: int, selfplay: bool,
             params: dict[str, float], window: int, latest_ratio: float, seed: int, log_dir: Path) -> Monitor:
    # Runs in the environment's own process. Multithreaded BLAS makes the opponent network's tiny
    # matrix products wait on thread wake-ups while the Unity players hold the cores (7x slower).
    threadpool_limits(1)
    # Ctrl+C is for the main process, which saves the model and then closes the environments.
    # Interrupted workers would leave their Unity connection open and hang the shutdown.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    env = DogTagEnv(control=CONTROL, opponent="random" if selfplay else "scripted", player=player,
                    params=params, timeout=120, log_dir=log_dir / f"env{rank}",
                    terrain_observations=terrain, test_environment=test_environment)
    if selfplay:
        env = SelfPlay(env, window=window, latest_ratio=latest_ratio, seed=seed + rank)
    return Monitor(EpisodeOutcome(env, opponent="scripted"))


class DogTagCallback(BaseCallback):
    """Logs win rates and episode lengths per opponent and role (and per test environment when
    there are several), how much the dog bites, saves checkpoints and feeds self-play snapshots
    to the environments in ``selfplay_envs``."""

    def __init__(self, run_dir: Path, save_every: int, selfplay_envs: list[int], snapshot_every: int,
                 step_seconds: float, test_environments: list[str | None],
                 layout: tuple[list[str], list[str]]) -> None:
        super().__init__()
        self.run_dir = run_dir
        self.save_every = save_every
        self.selfplay_envs = selfplay_envs
        self.snapshot_every = snapshot_every
        self.step_seconds = step_seconds
        self.layout = layout
        self.by_environment = len(set(test_environments)) > 1
        self.yards = np.array([e == "rail_yards" for e in test_environments])
        self._games: dict[str, deque] = defaultdict(lambda: deque(maxlen=200))
        self._bites: list[float] = []
        self._grips: list[float] = []
        self._next_save = save_every
        self._next_snapshot = 0

    def _on_training_start(self) -> None:
        if self.selfplay_envs:
            self._snapshot()

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        for info in infos:
            outcome = info.get("outcome")
            if outcome:
                result = (outcome["won"], outcome["steps"] * self.step_seconds)
                self._games[f"{outcome['opponent']}/{outcome['role']}"].append(result)
                if self.by_environment:
                    key = f"{outcome['opponent']}/{outcome['test_environment']}/{outcome['role']}"
                    self._games[key].append(result)
        # Bite is the last action; Unity bites above 0.5.
        self._bites.append(float(np.mean(self.locals["clipped_actions"][:, -1] > 0.5)))
        if self.yards.any():
            self._grips.append(float(np.mean([infos[i]["biting"] for i in np.flatnonzero(self.yards)])))
        if self.selfplay_envs and self.num_timesteps >= self._next_snapshot:
            self._snapshot()
        if self.num_timesteps >= self._next_save:
            self.model.save(self.run_dir / "checkpoints" / f"model_{self.num_timesteps}.zip")
            self._next_save += self.save_every
        return True

    def _on_rollout_end(self) -> None:
        for key, games in sorted(self._games.items()):
            wins, seconds = zip(*games)
            self.logger.record(f"{key}_win_rate", float(np.mean(wins)))
            self.logger.record(f"{key}_seconds", float(np.mean(seconds)))
        if self._bites:
            self.logger.record("bite/bite_rate", float(np.mean(self._bites)))
        if self._grips:
            self.logger.record("bite/grip_rate", float(np.mean(self._grips)))
        self._bites, self._grips = [], []

    def _snapshot(self) -> None:
        policy = NumpyPolicy.from_sb3(self.model, f"step_{self.num_timesteps}", *self.layout)
        folder = self.run_dir / "opponents"
        folder.mkdir(parents=True, exist_ok=True)
        policy.save(folder / f"{policy.name}.npz")
        self.training_env.env_method("add_opponent", policy, indices=self.selfplay_envs)
        self._next_snapshot = self.num_timesteps + self.snapshot_every


def parse_params(pairs: list[str]) -> dict[str, float | str]:
    params: dict[str, float | str] = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        try:
            params[key] = float(value)
        except ValueError:
            params[key] = value  # a name, e.g. test_environment=rail_yards
    return params


def parse_test_environments(text: str | None) -> list[str | None]:
    """'custom,rail_yards' -> ['custom', 'rail_yards']; None leaves Unity's own setting."""
    if not text:
        return [None]
    names = [name.strip() for name in text.split(",") if name.strip()]
    for name in names:
        if name not in TEST_ENVIRONMENTS:
            raise SystemExit(f"--test-environment: {name!r} is not one of {', '.join(TEST_ENVIRONMENTS)}")
    return names


def read_initial_model(path: Path) -> tuple[PPO, tuple[list[str], list[str]]]:
    """The model to continue from and its observation and action names, checked before any Unity
    player starts."""
    if not path.is_file():
        raise SystemExit(f"--init: no model at {path}")
    source = PPO.load(path, device="cpu")
    try:
        source_layout = guess_names(source.observation_space.shape[0], source.action_space.shape[0])
    except ValueError as error:
        raise SystemExit(f"--init: {path} is not a Dog Tag model ({error})") from None
    if "gravity_x" in source_layout[0]:
        raise SystemExit(f"--init: {path} is a joints-mode model; training here is steering only")
    return source, source_layout


def initial_model(path: Path, source: PPO, source_layout: tuple[list[str], list[str]], env,
                  layout: tuple[list[str], list[str]], seed: int, hyperparameters: dict) -> PPO:
    """``source`` (loaded from ``path``) set up to continue training on ``env``, widened to
    ``layout`` (the environment's observation and action names) if it was trained on another one."""
    if source_layout == layout:
        return PPO.load(path, env=env, device="cpu", **hyperparameters)
    print(f"{path} was trained on another layout ({layout_changes(*source_layout, *layout)}); "
          "widening its network.", flush=True)
    model = PPO("MlpPolicy", env, policy_kwargs=source.policy_kwargs, seed=seed, device="cpu", **hyperparameters)
    transfer_sb3(source, model, source_layout, layout)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--opponent", choices=["scripted", "selfplay"], default="scripted")
    parser.add_argument("--test-environment", metavar="NAME[,NAME...]",
                        help=f"Unity layout preset(s), shared out across the environments: {', '.join(TEST_ENVIRONMENTS)} "
                             "(default: Unity's own setting, custom in the shipped scene)")
    parser.add_argument("--terrain-observations", action="store_true",
                        help="add the 7 terrain observations (45 inputs instead of 38)")
    parser.add_argument("--steps", type=float, default=3e6, help="environment steps to train for")
    parser.add_argument("--envs", type=int, default=8, help="parallel Unity players")
    parser.add_argument("--name", help="run name (default: <opponent>-<date>-<time>)")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "python" / "runs")
    parser.add_argument("--init", type=Path, help="continue from a saved model.zip (widened if its layout differs)")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                        help="environment parameter, e.g. num_obstacles=0 (repeatable; see README)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=float, default=1e6, help="steps between checkpoints")
    selfplay = parser.add_argument_group("self-play")
    selfplay.add_argument("--scripted-envs", type=int, default=2, help="environments that keep playing the scripted dog")
    selfplay.add_argument("--snapshot-every", type=float, default=2e5, help="steps between opponent snapshots")
    selfplay.add_argument("--window", type=int, default=20, help="snapshots kept as opponents")
    selfplay.add_argument("--latest-ratio", type=float, default=0.5, help="chance of facing the newest snapshot")
    ppo = parser.add_argument_group("PPO")
    ppo.add_argument("--lr", type=float, default=3e-4)
    ppo.add_argument("--n-steps", type=int, default=1024, help="steps per environment per update")
    ppo.add_argument("--batch-size", type=int, default=2048)
    ppo.add_argument("--epochs", type=int, default=10)
    ppo.add_argument("--gamma", type=float, default=0.995)
    ppo.add_argument("--ent-coef", type=float, default=0.0)
    ppo.add_argument("--net", type=int, nargs="+", default=[128, 128], help="hidden layer sizes (new models only)")
    args = parser.parse_args()

    params = parse_params(args.param)
    if "test_environment" in params:
        raise SystemExit("Use --test-environment rather than --param test_environment=...")
    initial = read_initial_model(args.init) if args.init else None
    maps = parse_test_environments(args.test_environment)
    layout = (observation_names(CONTROL, args.terrain_observations), action_names(CONTROL))
    use_selfplay = args.opponent == "selfplay"
    scripted_envs = args.scripted_envs if use_selfplay else args.envs
    if use_selfplay and not 0 <= scripted_envs < args.envs:
        raise SystemExit("--scripted-envs must leave at least one self-play environment")
    name = args.name or f"{args.opponent}-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = args.runs_dir / name
    if (run_dir / "model.zip").exists():
        raise SystemExit(f"{run_dir} already has a model; pick another --name")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {**vars(args), "control": CONTROL, "params": params, "observations": layout[0], "actions": layout[1]},
        indent=2, default=str))

    # Environment i plays test environment i mod n, as Biscuit or Pepper in turn (so neither
    # colour, nor any one layout, belongs to one dog).
    env_maps = [maps[rank % len(maps)] for rank in range(args.envs)]
    players = [(rank // len(maps)) % 2 for rank in range(args.envs)]
    print(f"Starting {args.envs} Unity players ({CONTROL}, {len(layout[0])} observations, "
          f"{len(layout[1])} actions; {args.envs - scripted_envs} self-play, {scripted_envs} vs scripted"
          f"{'; ' + ', '.join(m for m in maps if m) if maps != [None] else ''}). Run folder: {run_dir}", flush=True)
    env = SubprocVecEnv([
        partial(make_env, rank, args.terrain_observations, env_maps[rank], players[rank],
                rank >= scripted_envs, params, args.window, args.latest_ratio, args.seed, run_dir / "unity")
        for rank in range(args.envs)
    ])
    hyperparameters = dict(
        learning_rate=args.lr, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs,
        gamma=args.gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=args.ent_coef,
        tensorboard_log=str(run_dir), verbose=1,
    )
    try:
        if initial:
            model = initial_model(args.init, *initial, env, layout, args.seed, hyperparameters)
        else:
            model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=args.net, vf=args.net)),
                        seed=args.seed, device="cpu", **hyperparameters)
    except BaseException:
        env.close()  # otherwise the Unity players keep the process from exiting
        raise

    callback = DogTagCallback(run_dir, int(args.save_every), list(range(scripted_envs, args.envs)),
                              int(args.snapshot_every), DECISION_SECONDS[CONTROL], env_maps, layout)
    print(f"TensorBoard: .venv/bin/tensorboard --logdir {run_dir}", flush=True)
    try:
        model.learn(total_timesteps=int(args.steps), callback=callback, tb_log_name="ppo")
    except KeyboardInterrupt:
        print("Stopping early.", flush=True)
    finally:
        model.save(run_dir / "model.zip")
        NumpyPolicy.from_sb3(model, name, *layout).save(run_dir / "policy.npz")
        print(f"Saved {run_dir / 'model.zip'} and {run_dir / 'policy.npz'}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
