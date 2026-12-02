"""Trained policies as plain numpy, so they can drive the opponent dog inside every environment
process (self-play) without torch, and be saved as small .npz files."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class NumpyPolicy:
    """The actor of a Stable-Baselines3 PPO ``MlpPolicy`` (tanh MLP + diagonal Gaussian).

    Calling it, ``policy(obs)``, returns the action mean (deterministic). ``policy.act(obs, rng)``
    samples like PPO does during training. Actions are not clipped; the environment clips to [-1, 1].
    """

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], log_std: np.ndarray, name: str = "") -> None:
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]
        self.std = np.exp(np.asarray(log_std, np.float32))
        self.name = name

    @classmethod
    def from_sb3(cls, model, name: str = "") -> NumpyPolicy:
        """Copies the actor of a PPO model with the default MlpPolicy layout."""
        import torch as th

        policy = model.policy
        modules = list(policy.mlp_extractor.policy_net)
        linears = [m for m in modules if isinstance(m, th.nn.Linear)]
        if any(not isinstance(m, (th.nn.Linear, th.nn.Tanh)) for m in modules) or not policy.share_features_extractor:
            raise ValueError("Only tanh MLP policies (the PPO MlpPolicy default) can be exported")
        layers = [(m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy())
                  for m in linears + [policy.action_net]]
        return cls(layers, policy.log_std.detach().cpu().numpy(), name)

    @classmethod
    def load(cls, path: str | os.PathLike) -> NumpyPolicy:
        """Loads an exported actor (.npz) or the actor of a saved PPO model (.zip)."""
        path = Path(path)
        name = f"{path.parent.name}/{path.stem}"
        if path.suffix == ".zip":
            from stable_baselines3 import PPO

            return cls.from_sb3(PPO.load(path, device="cpu"), name=name)
        data = np.load(path)
        count = sum(1 for key in data.files if key.startswith("w"))
        layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(count)]
        return cls(layers, np.log(data["std"]), name=name)

    def save(self, path: str | os.PathLike) -> None:
        arrays = {"std": self.std}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)

    def mean(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32)
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        w, b = self.layers[-1]
        return x @ w + b

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Samples an action, or returns the mean when ``rng`` is None."""
        mean = self.mean(obs)
        if rng is None:
            return mean
        return mean + self.std * rng.standard_normal(mean.shape).astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.mean(obs)
