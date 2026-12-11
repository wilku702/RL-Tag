"""Gymnasium wrappers for training on DogTagEnv: episode outcomes and self-play opponents."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .policy import NumpyPolicy


class EpisodeOutcome(gym.Wrapper):
    """Adds ``info["outcome"]`` on the last step of each episode::

        {"role": "chaser" | "runner", "won": bool, "steps": int, "opponent": str,
         "test_environment": str}

    The chaser wins by tagging, the runner by lasting until the time-out. ``role`` is the role at
    the start of the episode, so this assumes tags end the episode (the default rules).
    ``opponent`` is ``info["opponent"]`` when an inner wrapper sets it, else ``opponent``.
    ``test_environment`` is the one set from Python ("rail_yards", ...) or "default".
    """

    def __init__(self, env: gym.Env, opponent: str = "") -> None:
        super().__init__(env)
        self.opponent = opponent
        self._role = "runner"
        self._steps = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._role = "chaser" if info["is_it"] else "runner"
        self._steps = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        if terminated or truncated:
            goal = "tagged" if self._role == "chaser" else "timeout"
            info["outcome"] = {
                "role": self._role,
                "won": goal in info["events"],
                "steps": self._steps,
                "opponent": info.get("opponent", self.opponent),
                "test_environment": self.env.unwrapped.test_environment or "default",
            }
        return obs, reward, terminated, truncated, info


class SelfPlay(gym.Wrapper):
    """Drives the opponent dog with snapshots of the learner, chosen at each reset from a pool of
    the ``window`` most recent ones: the newest with probability ``latest_ratio``, otherwise a
    uniformly chosen older one. Add snapshots with ``add_opponent`` (through ``VecEnv.env_method``
    during training). Until the first one arrives the opponent acts randomly.

    Wrap a DogTagEnv created with a Python-side opponent (``opponent="random"``). Sets
    ``info["opponent"]`` to "latest" or "past".
    """

    def __init__(self, env: gym.Env, window: int = 20, latest_ratio: float = 0.5, seed: int | None = None) -> None:
        super().__init__(env)
        self.window = window
        self.latest_ratio = latest_ratio
        self.pool: list[NumpyPolicy] = []
        self._rng = np.random.default_rng(seed)
        self._current: NumpyPolicy | None = None
        self._label = "random"

    def add_opponent(self, policy: NumpyPolicy) -> None:
        self.pool.append(policy)
        del self.pool[:-self.window]

    def reset(self, **kwargs):
        if self.pool:
            if len(self.pool) == 1 or self._rng.random() < self.latest_ratio:
                self._current, self._label = self.pool[-1], "latest"
            else:
                self._current, self._label = self.pool[self._rng.integers(len(self.pool) - 1)], "past"
            self.env.unwrapped.set_opponent(self._act)
        obs, info = self.env.reset(**kwargs)
        info["opponent"] = self._label
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["opponent"] = self._label
        return obs, reward, terminated, truncated, info

    def _act(self, obs: np.ndarray) -> np.ndarray:
        return self._current.act(obs, self._rng)
