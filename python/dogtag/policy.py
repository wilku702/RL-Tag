"""Trained policies as plain numpy, so they can drive the opponent dog inside every environment
process (self-play) without torch, be saved as small .npz files, and play each other (PPO against
SAC in dogtag.versus). Also moves a trained network onto a different observation and action
layout (``adapt``, ``transfer_sb3``), so a model survives Unity gaining an observation or action,
such as the bite action or the terrain observations."""

from __future__ import annotations

import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np

from .layout import guess_names

ALGORITHMS = ("ppo", "sac")
_ACTIVATIONS = {"tanh": np.tanh, "relu": lambda x: np.maximum(x, 0.0)}
# SAC clamps its log standard deviation to this range (stable_baselines3.sac.policies).
_SAC_LOG_STD = (-20.0, 2.0)


class NumpyPolicy:
    """The actor of a Stable-Baselines3 PPO or SAC ``MlpPolicy``: an MLP (tanh or ReLU) and a
    diagonal Gaussian over the actions.

    - PPO: the action is ``mean + std * noise`` with a fixed, learned ``std``; the environment
      clips it to [-1, 1].
    - SAC: the action is ``tanh(mean + std * noise)``, where ``std`` comes from a second output
      head (``log_std_layer``), so it depends on the observation.

    Calling it, ``policy(obs)``, returns the deterministic action (the mean, squashed for SAC).
    ``policy.act(obs, rng)`` samples like training does. ``observation_names`` and
    ``action_names`` say which inputs and outputs it was trained with.
    """

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], log_std: np.ndarray | None = None,
                 name: str = "", observation_names: list[str] | None = None,
                 action_names: list[str] | None = None, *, activation: str = "tanh",
                 log_std_layer: tuple[np.ndarray, np.ndarray] | None = None, algorithm: str = "ppo") -> None:
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {tuple(_ACTIVATIONS)}, got {activation!r}")
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}, got {algorithm!r}")
        if (log_std is None) == (log_std_layer is None):
            raise ValueError("Pass log_std (PPO) or log_std_layer (SAC), not both")
        self.layers = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in layers]
        self.std = None if log_std is None else np.exp(np.asarray(log_std, np.float32))
        self.log_std_layer = None if log_std_layer is None else tuple(np.asarray(a, np.float32) for a in log_std_layer)
        self.activation = activation
        self.algorithm = algorithm
        self.name = name
        sizes = (self.layers[0][0].shape[0], self.layers[-1][0].shape[1])
        guessed = (observation_names is None or action_names is None) and guess_names(*sizes)
        self.observation_names = list(observation_names or guessed[0])
        self.action_names = list(action_names or guessed[1])
        if (len(self.observation_names), len(self.action_names)) != sizes:
            raise ValueError(f"The network has {sizes[0]} inputs and {sizes[1]} outputs, but "
                             f"{len(self.observation_names)} observation and {len(self.action_names)} action names")

    @property
    def squashed(self) -> bool:
        """True for SAC, whose actions go through tanh."""
        return self.log_std_layer is not None

    @classmethod
    def from_sb3(cls, model, name: str = "", observation_names: list[str] | None = None,
                 action_names: list[str] | None = None) -> NumpyPolicy:
        """Copies the actor of a PPO or SAC model with the default MlpPolicy layout. Without names,
        they are inferred from the network's input and output sizes (see dogtag.layout.guess_names)."""
        import torch as th
        from stable_baselines3 import SAC

        def hidden(modules) -> tuple[list, str]:
            modules = list(modules)
            activations = {type(m) for m in modules if not isinstance(m, th.nn.Linear)}
            kinds = {th.nn.Tanh: "tanh", th.nn.ReLU: "relu"}
            if len(activations) > 1 or not activations <= set(kinds):
                raise ValueError("Only MLPs with tanh or ReLU activations can be exported")
            linears = [m for m in modules if isinstance(m, th.nn.Linear)]
            return linears, kinds[activations.pop()] if activations else "tanh"

        def numpy(linear) -> tuple[np.ndarray, np.ndarray]:
            return linear.weight.detach().cpu().numpy().T, linear.bias.detach().cpu().numpy()

        if isinstance(model, SAC):
            actor = model.actor
            if actor.use_sde or not isinstance(actor.mu, th.nn.Linear):
                raise ValueError("SAC models with gSDE (use_sde=True) can't be exported")
            linears, activation = hidden(actor.latent_pi)
            return cls([numpy(m) for m in linears + [actor.mu]], None, name, observation_names, action_names,
                       activation=activation, log_std_layer=numpy(actor.log_std), algorithm="sac")
        policy = model.policy
        if not policy.share_features_extractor:
            raise ValueError("Only PPO policies with the default (shared) features extractor can be exported")
        linears, activation = hidden(policy.mlp_extractor.policy_net)
        return cls([numpy(m) for m in linears + [policy.action_net]], policy.log_std.detach().cpu().numpy(), name,
                   observation_names, action_names, activation=activation, algorithm="ppo")

    @classmethod
    def load(cls, path: str | os.PathLike) -> NumpyPolicy:
        """Loads an exported actor (.npz) or the actor of a saved PPO or SAC model (.zip)."""
        path = Path(path)
        name = f"{path.parent.name}/{path.stem}"
        if path.suffix == ".zip":
            return cls.from_sb3(load_sb3(path), name=name)
        data = np.load(path)
        count = sum(1 for key in data.files if re.fullmatch(r"w\d+", key))
        layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(count)]
        # Files from before these were stored are PPO, tanh, and get their names from guess_names.
        obs = data["observation_names"].tolist() if "observation_names" in data.files else None
        act = data["action_names"].tolist() if "action_names" in data.files else None
        activation = str(data["activation"]) if "activation" in data.files else "tanh"
        algorithm = str(data["algorithm"]) if "algorithm" in data.files else "ppo"
        if "log_std_w" in data.files:
            return cls(layers, None, name, obs, act, activation=activation,
                       log_std_layer=(data["log_std_w"], data["log_std_b"]), algorithm=algorithm)
        return cls(layers, np.log(data["std"]), name, obs, act, activation=activation, algorithm=algorithm)

    def save(self, path: str | os.PathLike) -> None:
        arrays = {"observation_names": np.array(self.observation_names), "action_names": np.array(self.action_names),
                  "activation": np.array(self.activation), "algorithm": np.array(self.algorithm)}
        if self.squashed:
            arrays["log_std_w"], arrays["log_std_b"] = self.log_std_layer
        else:
            arrays["std"] = self.std
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, **arrays)

    def adapt(self, observation_names: list[str], action_names: list[str]) -> NumpyPolicy:
        """This policy rewired to another layout, matching inputs and outputs by name. New inputs
        get zero weights (ignored until trained), dropped ones are cut off; new actions output 0
        with a standard deviation of 1. Returns ``self`` when the layout already matches."""
        if observation_names == self.observation_names and action_names == self.action_names:
            return self
        old_obs, old_act = self.observation_names, self.action_names
        layers = list(self.layers)
        w, b = layers[0]
        layers[0] = (_take(w, old_obs, observation_names, axis=0), b)
        w, b = layers[-1]
        layers[-1] = (_take(w, old_act, action_names, axis=1), _take(b, old_act, action_names, axis=0))
        common = dict(activation=self.activation, algorithm=self.algorithm)
        if self.squashed:
            w, b = self.log_std_layer
            log_std_layer = (_take(w, old_act, action_names, axis=1), _take(b, old_act, action_names, axis=0))
            return NumpyPolicy(layers, None, self.name, observation_names, action_names,
                               log_std_layer=log_std_layer, **common)
        log_std = _take(np.log(self.std), old_act, action_names, axis=0)
        return NumpyPolicy(layers, log_std, self.name, observation_names, action_names, **common)

    def _hidden(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, np.float32)
        activation = _ACTIVATIONS[self.activation]
        for w, b in self.layers[:-1]:
            x = activation(x @ w + b)
        return x

    def mean(self, obs: np.ndarray) -> np.ndarray:
        """The deterministic action: the Gaussian's mean, through tanh for SAC."""
        w, b = self.layers[-1]
        mean = self._hidden(obs) @ w + b
        return np.tanh(mean) if self.squashed else mean

    def act(self, obs: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        """Samples an action like training does, or returns the deterministic one when ``rng`` is None."""
        if rng is None:
            return self.mean(obs)
        x = self._hidden(obs)
        w, b = self.layers[-1]
        mean = x @ w + b
        if self.squashed:
            w, b = self.log_std_layer
            std = np.exp(np.clip(x @ w + b, *_SAC_LOG_STD))
            return np.tanh(mean + std * rng.standard_normal(mean.shape).astype(np.float32))
        return mean + self.std * rng.standard_normal(mean.shape).astype(np.float32)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.mean(obs)


def sb3_algorithm(path: str | os.PathLike) -> str:
    """"ppo" or "sac": which algorithm saved this Stable-Baselines3 .zip."""
    with zipfile.ZipFile(path) as archive:
        policy_class = json.loads(archive.read("data"))["policy_class"]
    module = policy_class.get("__module__", "") if isinstance(policy_class, dict) else str(policy_class)
    return "sac" if ".sac." in module else "ppo"


def load_sb3(path: str | os.PathLike, **kwargs):
    """Loads a saved PPO or SAC model (on the CPU), whichever it is."""
    from stable_baselines3 import PPO, SAC

    return (SAC if sb3_algorithm(path) == "sac" else PPO).load(path, device="cpu", **kwargs)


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


# Parameters whose size depends on the layout, in the PPO and SAC MlpPolicy state dicts.
_OBSERVATION_INPUTS = re.compile(r"(mlp_extractor\.(policy|value)_net|actor\.latent_pi)\.0\.weight")  # (hidden, obs)
_CRITIC_INPUTS = re.compile(r"critic(_target)?\.qf\d+\.0\.weight")  # SAC Q networks: (hidden, obs + actions)
_ACTION_OUTPUTS = re.compile(r"action_net\.(weight|bias)|log_std|actor\.(mu|log_std)\.(weight|bias)")  # (actions, ...)


def transfer_sb3(source, target, source_names: tuple[list[str], list[str]],
                 target_names: tuple[list[str], list[str]]) -> None:
    """Copies the weights of a PPO or SAC model ``source`` into ``target``, a model of the same
    algorithm and hidden layers built for another observation and action layout. Like
    ``NumpyPolicy.adapt``, for the actor and the critic(s): inputs and actions are matched by name,
    new inputs start with zero weights, and new actions with mean 0 and standard deviation 1.
    Every other weight is copied, so on the inputs it already had the model behaves exactly as
    before."""
    import torch as th

    if type(source) is not type(target):
        raise ValueError(f"Can't move {type(source).__name__} weights into a {type(target).__name__} model")
    (old_obs, old_act), (new_obs, new_act) = source_names, target_names
    # The SAC critics read the observation and the action side by side.
    old_inputs = old_obs + [f"action:{a}" for a in old_act]
    new_inputs = new_obs + [f"action:{a}" for a in new_act]
    src = {k: v.detach().cpu().numpy() for k, v in source.policy.state_dict().items()}
    dst = target.policy.state_dict()
    loaded = {}
    for key, value in dst.items():
        if key not in src:
            raise ValueError(f"The models differ in structure: {key} is missing from the source")
        array = src[key]
        if _OBSERVATION_INPUTS.fullmatch(key):
            array = _take(array, old_obs, new_obs, axis=1)
        elif _CRITIC_INPUTS.fullmatch(key):
            array = _take(array, old_inputs, new_inputs, axis=1)
        elif _ACTION_OUTPUTS.fullmatch(key):
            array = _take(array, old_act, new_act, axis=0)
        if array.shape != tuple(value.shape):
            raise ValueError(f"{key}: the source has shape {array.shape}, the target {tuple(value.shape)}; "
                             "the hidden layers have to match")
        loaded[key] = th.as_tensor(array, dtype=value.dtype)
    target.policy.load_state_dict(loaded)
    # SAC's entropy temperature lives outside the policy; keep the trained one.
    if getattr(source, "log_ent_coef", None) is not None and getattr(target, "log_ent_coef", None) is not None:
        with th.no_grad():
            target.log_ent_coef.copy_(source.log_ent_coef)
