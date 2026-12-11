"""Trained policies as plain numpy, so they can drive the opponent dog inside every environment
process (self-play) without torch, and be saved as small .npz files. Also moves a trained network
onto a different observation and action layout (``adapt``, ``transfer_sb3``), so a model survives
Unity gaining an observation or action, such as the bite action or the terrain observations."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .layout import guess_names


class NumpyPolicy:
    """The actor of a Stable-Baselines3 PPO ``MlpPolicy`` (tanh MLP + diagonal Gaussian).

    Calling it, ``policy(obs)``, returns the action mean (deterministic). ``policy.act(obs, rng)``
    samples like PPO does during training. Actions are not clipped; the environment clips to [-1, 1].
    ``observation_names`` and ``action_names`` say which inputs and outputs it was trained with.
    """

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], log_std: np.ndarray, name: str = "",
                 observation_names: list[str] | None = None, action_names: list[str] | None = None) -> None:
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]
        self.std = np.exp(np.asarray(log_std, np.float32))
        self.name = name
        sizes = (self.layers[0][0].shape[0], self.layers[-1][0].shape[1])
        guessed = (observation_names is None or action_names is None) and guess_names(*sizes)
        self.observation_names = list(observation_names or guessed[0])
        self.action_names = list(action_names or guessed[1])
        if (len(self.observation_names), len(self.action_names)) != sizes:
            raise ValueError(f"The network has {sizes[0]} inputs and {sizes[1]} outputs, but "
                             f"{len(self.observation_names)} observation and {len(self.action_names)} action names")

    @classmethod
    def from_sb3(cls, model, name: str = "", observation_names: list[str] | None = None,
                 action_names: list[str] | None = None) -> NumpyPolicy:
        """Copies the actor of a PPO model with the default MlpPolicy layout. Without names, they
        are inferred from the network's input and output sizes (see dogtag.layout.guess_names)."""
        import torch as th

        policy = model.policy
        modules = list(policy.mlp_extractor.policy_net)
        linears = [m for m in modules if isinstance(m, th.nn.Linear)]
        if any(not isinstance(m, (th.nn.Linear, th.nn.Tanh)) for m in modules) or not policy.share_features_extractor:
            raise ValueError("Only tanh MLP policies (the PPO MlpPolicy default) can be exported")
        layers = [(m.weight.detach().cpu().numpy().T, m.bias.detach().cpu().numpy())
                  for m in linears + [policy.action_net]]
        return cls(layers, policy.log_std.detach().cpu().numpy(), name, observation_names, action_names)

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
        # Files saved before the names were stored get them from guess_names.
        obs = data["observation_names"].tolist() if "observation_names" in data.files else None
        act = data["action_names"].tolist() if "action_names" in data.files else None
        return cls(layers, np.log(data["std"]), name=name, observation_names=obs, action_names=act)

    def save(self, path: str | os.PathLike) -> None:
        arrays = {"std": self.std, "observation_names": np.array(self.observation_names),
                  "action_names": np.array(self.action_names)}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)

    def adapt(self, observation_names: list[str], action_names: list[str]) -> NumpyPolicy:
        """This policy rewired to another layout, matching inputs and outputs by name. New inputs
        get zero weights (ignored until trained), dropped ones are cut off; new actions output 0
        with a standard deviation of 1. Returns ``self`` when the layout already matches."""
        if observation_names == self.observation_names and action_names == self.action_names:
            return self
        layers = list(self.layers)
        w, b = layers[0]
        layers[0] = (_take(w, self.observation_names, observation_names, axis=0), b)
        w, b = layers[-1]
        layers[-1] = (_take(w, self.action_names, action_names, axis=1),
                      _take(b, self.action_names, action_names, axis=0))
        log_std = _take(np.log(self.std), self.action_names, action_names, axis=0)
        return NumpyPolicy(layers, log_std, self.name, observation_names, action_names)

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


def _take(array: np.ndarray, old: list[str], new: list[str], axis: int) -> np.ndarray:
    """Rearranges ``array`` along ``axis`` from the ``old`` names to the ``new`` ones; names only
    in ``new`` get zeros."""
    shape = list(array.shape)
    shape[axis] = len(new)
    result = np.zeros(shape, array.dtype)
    index = {name: i for i, name in enumerate(old)}
    for i, name in enumerate(new):
        if name in index:
            source = np.take(array, index[name], axis=axis)
            if axis == 0:
                result[i] = source
            else:
                result[:, i] = source
    return result


def layout_changes(old_obs: list[str], old_act: list[str], new_obs: list[str], new_act: list[str]) -> str:
    """A one-line description of what differs between two layouts, for log messages."""
    parts = []
    for label, old, new in (("inputs", old_obs, new_obs), ("actions", old_act, new_act)):
        added = [n for n in new if n not in old]
        removed = [n for n in old if n not in new]
        if added:
            parts.append(f"new {label} {', '.join(added)}")
        if removed:
            parts.append(f"dropped {label} {', '.join(removed)}")
    return "; ".join(parts) or "same names, different order"


def transfer_sb3(source, target, source_names: tuple[list[str], list[str]],
                 target_names: tuple[list[str], list[str]]) -> None:
    """Copies the weights of PPO model ``source`` into ``target``, a model with the same hidden
    layers built for another observation and action layout. Like ``NumpyPolicy.adapt``, for the
    actor and the critic: inputs and actions are matched by name, new inputs start with zero
    weights, and new actions with mean 0 and standard deviation 1. Every other weight is copied,
    so on the inputs it already had the model behaves exactly as before."""
    import torch as th

    (old_obs, old_act), (new_obs, new_act) = source_names, target_names
    src = {k: v.detach().cpu().numpy() for k, v in source.policy.state_dict().items()}
    dst = target.policy.state_dict()
    loaded = {}
    for key, value in dst.items():
        if key not in src:
            raise ValueError(f"The models differ in structure: {key} is missing from the source")
        array = src[key]
        if key.startswith("mlp_extractor.") and key.endswith(".0.weight"):  # first layer: (hidden, inputs)
            array = _take(array, old_obs, new_obs, axis=1)
        elif key in ("action_net.weight", "action_net.bias", "log_std"):
            array = _take(array, old_act, new_act, axis=0)
        if array.shape != tuple(value.shape):
            raise ValueError(f"{key}: the source has shape {array.shape}, the target {tuple(value.shape)}; "
                             "the hidden layers have to match")
        loaded[key] = th.as_tensor(array, dtype=value.dtype)
    target.policy.load_state_dict(loaded)
