"""Gymnasium and PettingZoo environments for Dog Tag, simulated by the Unity player through ML-Agents."""

from __future__ import annotations

import math
import os
import socket
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from pettingzoo import ParallelEnv

from .channels import DogTagEventChannel, GameEvent
from .layout import CONTROLS, OBS, TEST_ENVIRONMENTS, action_names, observation_format, observation_names

BEHAVIOR = "DogTag"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARENA_SIZE = 20.0
# Opponents simulated inside Unity; Python then only sees the learner's dog.
UNITY_OPPONENTS = ("scripted", "idle", "keyboard")

Policy = Callable[[np.ndarray], np.ndarray]
Opponent = Union[str, Policy]
# Values are numbers, except that test_environment also takes a name from TEST_ENVIRONMENTS.
Params = Mapping[str, Union[float, str]]


def default_player_path() -> Path:
    """The player built by the DogTag menu in Unity, or $DOGTAG_UNITY_PLAYER."""
    override = os.environ.get("DOGTAG_UNITY_PLAYER")
    if override:
        return Path(override)
    builds = PROJECT_ROOT / "Builds"
    if sys.platform == "darwin":
        return builds / "DogTag.app"
    if sys.platform == "win32":
        return builds / "Windows" / "DogTag.exe"
    return builds / "Linux" / "DogTag.x86_64"


def normalize_params(params: Params, control: str) -> dict[str, float]:
    """Checks environment parameters and turns a test_environment name into its number."""
    result = {}
    for key, value in params.items():
        if key == "test_environment":
            if isinstance(value, str) and not value.lstrip("-").isdigit():
                if value not in TEST_ENVIRONMENTS:
                    raise ValueError(f"test_environment must be one of {TEST_ENVIRONMENTS}, got {value!r}")
                value = TEST_ENVIRONMENTS.index(value)
            elif not 0 <= int(round(float(value))) < len(TEST_ENVIRONMENTS):
                raise ValueError(f"test_environment must be 0 to {len(TEST_ENVIRONMENTS) - 1}, got {value!r}")
            value = int(round(float(value)))
            if value and control != "steering":
                # Unity refuses a preset in joints mode, and the player then stops responding.
                raise ValueError(f"The {TEST_ENVIRONMENTS[value]!r} test environment needs steering control; "
                                 "joints mode only runs the custom one")
        result[key] = float(value)
    return result


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class DogTagUnity:
    """One Unity simulation of a single arena, stepped one decision at a time.

    ``controllers`` says who drives each dog: "remote" (Python) or a heuristic inside Unity
    ("scripted", "idle", "keyboard"). ``terrain`` selects the steering format with terrain
    observations (48 values instead of 38). Both environment classes are thin views over this.
    """

    def __init__(
        self,
        control: str,
        controllers: list[str],
        *,
        terrain: bool,
        render: bool,
        launch: bool,
        unity_path: str | os.PathLike | None,
        port: int | None,
        time_scale: float | None,
        timeout: int,
        log_dir: str | os.PathLike | None,
    ) -> None:
        if control not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")
        if terrain and control != "steering":
            raise ValueError("terrain observations exist in steering mode only")
        self.control = control
        self.terrain = terrain
        # The Unity test environment ("rail_yards", ...) when set from Python; None leaves the
        # one chosen on the DogTag Environment object (Custom in the shipped scenes).
        self.test_environment: str | None = None
        self._chaser_pinned = False
        self.remote = [dog for dog, who in enumerate(controllers) if who == "remote"]
        if not self.remote:
            raise ValueError("Python has to control at least one dog")
        self.arena_size = DEFAULT_ARENA_SIZE
        self.events = DogTagEventChannel()
        self._params = EnvironmentParametersChannel()
        self._engine = EngineConfigurationChannel()
        self._names = {dog: f"{BEHAVIOR}?team={dog}" for dog in range(2)}
        self._checked = False
        self._closed = False
        channels = [self._engine, self._params, self.events]

        if launch:
            path = Path(unity_path) if unity_path else default_player_path()
            if not path.exists():
                raise FileNotFoundError(
                    f"No Unity player at {path}. Build one in Unity with DogTag > Build macOS Player, "
                    "or pass unity_path / set DOGTAG_UNITY_PLAYER."
                )
            args = ["--dogtag-control", control, "--dogtag-arenas", "1",
                    "--dogtag-terrain-observations", "on" if terrain else "off"]
            for dog, who in enumerate(controllers):
                args += [f"--dogtag-dog{dog}", who]
            self.env = UnityEnvironment(
                file_name=str(path),
                worker_id=0,
                base_port=port or _free_port(),
                no_graphics=not render,
                additional_args=args,
                side_channels=channels,
                timeout_wait=timeout,
                log_folder=str(log_dir) if log_dir else tempfile.mkdtemp(prefix="dogtag-"),
            )
        else:
            print(f"Waiting for the Unity Editor: open Assets/DogTag/Scenes/DogTag.unity and press Play "
                  f"(control mode {control!r}, terrain observations {'on' if terrain else 'off'}).", flush=True)
            self.env = UnityEnvironment(
                file_name=None,
                base_port=port or UnityEnvironment.DEFAULT_EDITOR_PORT,
                side_channels=channels,
                timeout_wait=timeout,
            )
        if time_scale is None:
            time_scale = 1.0 if render or not launch else 100.0
        self._engine.set_configuration_parameters(time_scale=time_scale, target_frame_rate=60 if render else -1)

    def set_params(self, params: Params) -> None:
        """Environment parameters (see TagRules in Unity). They stick until changed and apply from
        the next episode start."""
        for key, value in normalize_params(params, self.control).items():
            self._params.set_float_parameter(key, value)
            if key == "test_environment":
                self.test_environment = TEST_ENVIRONMENTS[int(value)]
            elif key == "test_chaser":
                self._chaser_pinned = True
            elif key == "arena_size":
                self.arena_size = min(max(value, 8.0), 50.0)

    def reset(self, seed: int, chaser: int) -> dict[int, np.ndarray]:
        """Starts an episode. ``seed`` places the dogs and obstacles; ``chaser`` (0 or 1) picks who
        is "it" in the test environments, where Unity would otherwise always pick the same dog.
        In custom ones Unity picks at random (see randomize_it)."""
        self._params.set_float_parameter("seed", float(seed % 2**24))
        if not self._chaser_pinned:
            self._params.set_float_parameter("test_chaser", float(chaser))
        self.env.reset()
        self.events.pop()
        if not self._checked:
            self._check_specs()
        observations = {}
        for dog in self.remote:
            decisions, _ = self.env.get_steps(self._names[dog])
            observations[dog] = decisions.obs[0][0]
        return observations

    def step(self, actions: Mapping[int, np.ndarray]) -> tuple[dict[int, tuple], list[GameEvent]]:
        """Applies one action per remote dog and advances to the next decision (or episode end).
        Returns {dog: (obs, reward, terminated, truncated)} and the game events in between."""
        for dog in self.remote:
            action = np.clip(np.asarray(actions[dog], dtype=np.float32).reshape(1, -1), -1.0, 1.0)
            self.env.set_actions(self._names[dog], ActionTuple(continuous=action))
        results: dict[int, tuple] = {}
        while not results:
            self.env.step()
            for dog in self.remote:
                decisions, terminals = self.env.get_steps(self._names[dog])
                if len(terminals):
                    interrupted = bool(terminals.interrupted[0])
                    results[dog] = (terminals.obs[0][0], float(terminals.reward[0]), not interrupted, interrupted)
                elif len(decisions):
                    results[dog] = (decisions.obs[0][0], float(decisions.reward[0]), False, False)
        if len(results) != len(self.remote):
            raise RuntimeError(f"Dogs fell out of step: got results for {sorted(results)}, expected {self.remote}")
        return results, self.events.pop()

    def _check_specs(self) -> None:
        specs = self.env.behavior_specs
        present = sorted(int(name.split("=")[1]) for name in specs if name.startswith(BEHAVIOR + "?team="))
        if present != self.remote:
            raise RuntimeError(
                f"Unity lets Python drive dogs {present}, but this environment expects {self.remote}. "
                "When connecting to the Editor, tick 'Heuristic Only' on the DogTagEnvironment's dogs "
                "that Python should not control (and untick it on the others)."
            )
        expected = (len(observation_names(self.control, self.terrain)), len(action_names(self.control)))
        for dog in self.remote:
            spec = specs[self._names[dog]]
            actual = (spec.observation_specs[0].shape[0], spec.action_spec.continuous_size)
            if actual != expected:
                raise RuntimeError(f"Expected (observations, actions) = {expected} for {self._format()}, "
                                   f"Unity reports {actual}. {self._mismatch_hint(*actual)}")
        self._checked = True

    def _format(self) -> str:
        return f"{self.control!r}" + (" with terrain observations" if self.terrain else "")

    @staticmethod
    def _mismatch_hint(observations: int, actions: int) -> str:
        try:
            control, terrain = observation_format(observations)
        except ValueError:
            control = None
        if control and actions == len(action_names(control)):
            return (f"Unity is sending the {control!r} format with terrain observations {'on' if terrain else 'off'}: "
                    f"use control={control!r}, terrain_observations={terrain}, or change the DogTag Environment "
                    "object in the Editor (DogTagV2.unity has terrain observations on).")
        return ("The Unity player is probably older or newer than this Python package: rebuild it with "
                "DogTag > Build macOS Player.")

    def info(self, dog: int, obs: np.ndarray, events: list[GameEvent]) -> dict[str, Any]:
        names = []
        for event in events:
            if event.kind == "tag":
                names.append("tagged" if event.dog == dog else "got_tagged")
            elif event.kind == "fall":
                names.append("fell" if event.dog == dog else "opponent_fell")
            else:
                names.append(event.kind)
        return {
            "is_it": bool(obs[OBS["is_it"]] > 0.5),
            "distance": float(obs[OBS["opponent_distance"]] * self.arena_size * math.sqrt(2.0)),
            "biting": bool(obs[OBS["biting_crate"]] > 0.5),
            "events": names,
        }

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.env.close()


def _spaces(control: str, terrain: bool) -> tuple[spaces.Box, spaces.Box]:
    observation_space = spaces.Box(-np.inf, np.inf, (len(observation_names(control, terrain)),), np.float32)
    action_space = spaces.Box(-1.0, 1.0, (len(action_names(control)),), np.float32)
    return observation_space, action_space


class DogTagEnv(gym.Env):
    """Dog tag from one dog's point of view.

    Args:
        control: "steering" (move, turn, sprint, bite) or "joints" (21 body actions plus bite).
        opponent: who drives the other dog. "scripted" (a chase/flee heuristic), "idle" or
            "keyboard" run inside Unity; "random", or any callable ``policy(obs) -> action``,
            runs in Python (use a frozen copy of your own policy for self-play).
        player: which dog you control, 0 (Biscuit) or 1 (Pepper).
        render_mode: None for a headless player, "human" to watch in a window at real time.
        launch: start the built player (True) or connect to the Unity Editor (False).
        unity_path: player to launch; defaults to Builds/DogTag.app (or $DOGTAG_UNITY_PLAYER).
        port: port to connect on. Launched players pick a free one, so environments can run in parallel.
        time_scale: simulation speed-up; default 100 headless, 1 when rendering or in the Editor.
        params: environment parameters such as {"arena_size": 15, "num_obstacles": 0}; see README.
        timeout: seconds to wait for Unity to start.
        log_dir: where the player writes its log (default: a temporary directory).
        terrain_observations: steering only. Adds 10 observations (mud, elevation, vertical speed,
            the nearest minecart handle), 48 in all. Launched players are started in the matching format; in the Editor, set it
            on the DogTag Environment object.
        test_environment: one of dogtag.TEST_ENVIRONMENTS: "custom" (the configurable rules),
            "empty", "obstacles", "mud", "platform", "gate", "rail_yards" (the minecarts the
            bite action grabs) or "closed_yards" (four rooms joined by the tracks and two bridges). The presets need steering. Default: whatever Unity is set to,
            which is "custom" in the shipped scenes. The same as params={"test_environment": ...}.

    Observations and actions are described in dogtag.layout. ``info`` has ``is_it``, ``distance``
    (metres), ``biting`` (holding a minecart) and ``events`` (e.g. ["tagged"], ["got_tagged"],
    ["timeout"]). A time-out truncates; tags (and falls in joints mode) terminate.
    """

    metadata = {"render_modes": ["human"], "render_fps": 50}

    def __init__(
        self,
        control: str = "steering",
        opponent: Opponent = "scripted",
        player: int = 0,
        render_mode: str | None = None,
        launch: bool = True,
        unity_path: str | os.PathLike | None = None,
        port: int | None = None,
        time_scale: float | None = None,
        params: Params | None = None,
        timeout: int = 60,
        log_dir: str | os.PathLike | None = None,
        terrain_observations: bool = False,
        test_environment: str | int | None = None,
    ) -> None:
        if render_mode not in (None, "human"):
            raise ValueError(f"render_mode must be None or 'human', got {render_mode!r}")
        if player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {player!r}")
        if isinstance(opponent, str) and opponent not in UNITY_OPPONENTS + ("random",):
            raise ValueError(f"opponent must be a callable or one of {UNITY_OPPONENTS + ('random',)}")
        self.render_mode = render_mode
        self.control = control
        self.terrain_observations = terrain_observations
        self.player = player
        self.observation_space, self.action_space = _spaces(control, terrain_observations)
        self._opponent_dog = 1 - player
        self._opponent = opponent
        self._opponent_obs: np.ndarray | None = None
        self._done = True

        if test_environment is not None:
            params = {**(params or {}), "test_environment": test_environment}
        params = normalize_params(params or {}, control)  # fail before starting Unity
        controllers = ["remote", "remote"]
        if isinstance(opponent, str) and opponent in UNITY_OPPONENTS:
            controllers[self._opponent_dog] = opponent
        self._sim = DogTagUnity(
            control, controllers, terrain=terrain_observations, render=render_mode == "human", launch=launch,
            unity_path=unity_path, port=port, time_scale=time_scale, timeout=timeout, log_dir=log_dir,
        )
        self._sim.set_params(params)

    @property
    def test_environment(self) -> str | None:
        """The test environment set from Python, or None when Unity's own setting applies."""
        return self._sim.test_environment

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """``options`` may hold environment parameters; like ``params`` they stick."""
        super().reset(seed=seed)
        if options:
            self._sim.set_params(options)
        observations = self._sim.reset(int(self.np_random.integers(2**24)), int(self.np_random.integers(2)))
        self._opponent_obs = observations.get(self._opponent_dog)
        self._done = False
        obs = observations[self.player]
        return obs, self._sim.info(self.player, obs, [])

    def step(self, action):
        if self._done:
            raise RuntimeError("The episode is over; call reset() first.")
        actions = {self.player: action}
        if self._opponent_dog in self._sim.remote:
            if self._opponent == "random":
                actions[self._opponent_dog] = self.np_random.uniform(-1.0, 1.0, self.action_space.shape)
            else:
                actions[self._opponent_dog] = self._opponent(self._opponent_obs)
        results, events = self._sim.step(actions)
        obs, reward, terminated, truncated = results[self.player]
        if self._opponent_dog in results:
            self._opponent_obs = results[self._opponent_dog][0]
        self._done = terminated or truncated
        return obs, reward, terminated, truncated, self._sim.info(self.player, obs, events)

    def set_opponent(self, opponent: Opponent) -> None:
        """Swaps the Python-side opponent, e.g. for a newer snapshot during self-play. Opponents
        that run inside Unity are fixed when the environment is created."""
        if self._opponent_dog not in self._sim.remote or (isinstance(opponent, str) and opponent != "random"):
            raise ValueError("Only Python-side opponents ('random' or a callable) can be swapped")
        self._opponent = opponent

    def set_params(self, **params: float | str) -> None:
        """Changes environment parameters from the next reset on (useful for curricula), e.g.
        ``set_params(test_environment="rail_yards")``."""
        self._sim.set_params(params)

    def render(self) -> None:
        # With render_mode="human" the Unity player draws its own window.
        return None

    def close(self) -> None:
        self._sim.close()


class DogTagParallelEnv(ParallelEnv):
    """Both dogs at once, as a PettingZoo parallel environment: agents "dog_0" (Biscuit) and
    "dog_1" (Pepper). Takes the same arguments as DogTagEnv apart from ``opponent`` and ``player``.
    Rewards are zero-sum apart from fall penalties in joints mode."""

    metadata = {"name": "dog_tag_v0", "render_modes": ["human"], "render_fps": 50, "is_parallelizable": True}

    def __init__(
        self,
        control: str = "steering",
        render_mode: str | None = None,
        launch: bool = True,
        unity_path: str | os.PathLike | None = None,
        port: int | None = None,
        time_scale: float | None = None,
        params: Params | None = None,
        timeout: int = 60,
        log_dir: str | os.PathLike | None = None,
        terrain_observations: bool = False,
        test_environment: str | int | None = None,
    ) -> None:
        if render_mode not in (None, "human"):
            raise ValueError(f"render_mode must be None or 'human', got {render_mode!r}")
        self.render_mode = render_mode
        self.control = control
        self.terrain_observations = terrain_observations
        self.possible_agents = ["dog_0", "dog_1"]
        self.agents: list[str] = []
        self._observation_space, self._action_space = _spaces(control, terrain_observations)
        self._rng = np.random.default_rng()
        if test_environment is not None:
            params = {**(params or {}), "test_environment": test_environment}
        params = normalize_params(params or {}, control)  # fail before starting Unity
        self._sim = DogTagUnity(
            control, ["remote", "remote"], terrain=terrain_observations, render=render_mode == "human",
            launch=launch, unity_path=unity_path, port=port, time_scale=time_scale, timeout=timeout, log_dir=log_dir,
        )
        self._sim.set_params(params)

    def observation_space(self, agent: str) -> spaces.Box:
        return self._observation_space

    def action_space(self, agent: str) -> spaces.Box:
        return self._action_space

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if options:
            self._sim.set_params(options)
        observations = self._sim.reset(int(self._rng.integers(2**24)), int(self._rng.integers(2)))
        self.agents = list(self.possible_agents)
        obs = {f"dog_{dog}": o for dog, o in observations.items()}
        infos = {f"dog_{dog}": self._sim.info(dog, o, []) for dog, o in observations.items()}
        return obs, infos

    def step(self, actions: Mapping[str, np.ndarray]):
        if not self.agents:
            raise RuntimeError("The episode is over; call reset() first.")
        results, events = self._sim.step({int(agent[-1]): actions[agent] for agent in self.agents})
        obs, rewards, terminations, truncations, infos = {}, {}, {}, {}, {}
        for dog, (o, reward, terminated, truncated) in results.items():
            agent = f"dog_{dog}"
            obs[agent] = o
            rewards[agent] = reward
            terminations[agent] = terminated
            truncations[agent] = truncated
            infos[agent] = self._sim.info(dog, o, events)
        if any(terminations.values()) or any(truncations.values()):
            self.agents = []
        return obs, rewards, terminations, truncations, infos

    def set_params(self, **params: float | str) -> None:
        self._sim.set_params(params)

    def render(self) -> None:
        return None

    def close(self) -> None:
        self._sim.close()
