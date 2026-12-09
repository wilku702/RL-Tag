"""Observation and action layouts. They mirror DogAgent.cs (Unity) and must stay in sync with it."""

from __future__ import annotations

CONTROLS = ("steering", "joints")
# Seconds between decisions: DogTagEnvironment's decision periods (5 and 3) x the 0.02 s physics step.
DECISION_SECONDS = {"steering": 0.1, "joints": 0.06}
RAY_COUNT = 16
LEGS = ("front_left", "front_right", "rear_left", "rear_right")

_SHARED_OBS = [
    "is_it",
    "own_freeze",
    "opponent_freeze",
    "velocity_x",
    "velocity_z",
    "yaw_rate",
    "position_x",
    "position_z",
    "facing_x",
    "facing_z",
    "opponent_x",
    "opponent_z",
    "opponent_distance",
    "opponent_velocity_x",
    "opponent_velocity_z",
    "opponent_facing_x",
    "opponent_facing_z",
    "stamina",
    "opponent_stamina",
    "time_left",
    "line_of_sight",
] + [f"ray_{i * 360 // RAY_COUNT:03d}" for i in range(RAY_COUNT)] + ["biting_crate"]

_JOINT_OBS = (
    ["gravity_x", "gravity_y", "gravity_z", "spin_x", "spin_y", "spin_z", "height"]
    + [f"{leg}_{axis}" for leg in LEGS for axis in ("hip_pitch", "hip_roll", "knee")]
    + [f"{leg}_{part}_strength" for leg in LEGS for part in ("upper", "lower")]
    + [f"{leg}_{part}_contact" for leg in LEGS for part in ("upper", "lower")]
)

_STEERING_ACTIONS = ["move", "turn", "sprint", "bite"]
_JOINT_ACTIONS = (
    [f"{leg}_{axis}" for leg in LEGS for axis in ("hip_pitch", "hip_roll", "knee")]
    + [f"{leg}_{part}_strength" for leg in LEGS for part in ("upper", "lower")]
    + ["yaw_assist", "bite"]
)

# Index of each named observation, e.g. OBS["is_it"] == 0. Shared by both control modes.
OBS = {name: i for i, name in enumerate(_SHARED_OBS + _JOINT_OBS)}


def _check(control: str) -> None:
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")


def observation_names(control: str) -> list[str]:
    _check(control)
    return list(_SHARED_OBS) + (list(_JOINT_OBS) if control == "joints" else [])


def action_names(control: str) -> list[str]:
    _check(control)
    return list(_STEERING_ACTIONS if control == "steering" else _JOINT_ACTIONS)
