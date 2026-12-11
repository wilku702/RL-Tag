"""Observation and action layouts. They mirror DogAgent.cs (Unity) and must stay in sync with it."""

from __future__ import annotations

CONTROLS = ("steering", "joints")
# Seconds between decisions: DogTagEnvironment's decision periods (5 and 3) x the 0.02 s physics step.
DECISION_SECONDS = {"steering": 0.1, "joints": 0.06}
RAY_COUNT = 16
LEGS = ("front_left", "front_right", "rear_left", "rear_right")
# Unity's TestEnvironment presets, in the order of their `test_environment` values (0 to 7).
# "custom" uses the Rules on the DogTag Environment object; the others are fixed layouts
# (Assets/DogTag/TestEnvironments.md). Steering only. "closed_yards" has a fenced room in each
# corner: the top and bottom tracks pass through each room's doorway, and bridges over the fences
# join the two left rooms and the two right rooms.
TEST_ENVIRONMENTS = ("custom", "empty", "obstacles", "mud", "platform", "gate", "rail_yards", "closed_yards")
# The test environments with minecarts, where the bite action does something.
CART_ENVIRONMENTS = ("rail_yards", "closed_yards")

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

# Steering only, with terrain observations on (Assets/DogTag/TerrainObservations.md).
_TERRAIN_OBS = [
    "on_mud",
    "elevation",
    "opponent_relative_elevation",
    "vertical_velocity",
    "mud_left_front",
    "mud_front",
    "mud_right_front",
    "cart_handle_x",  # direction to the nearest minecart handle, a unit vector (0, 0 without minecarts)
    "cart_handle_z",
    "cart_handle_distance",  # distance to it / 10 m, at most 1 (1 without minecarts)
]

_STEERING_ACTIONS = ["move", "turn", "sprint", "bite"]
_JOINT_ACTIONS = (
    [f"{leg}_{axis}" for leg in LEGS for axis in ("hip_pitch", "hip_roll", "knee")]
    + [f"{leg}_{part}_strength" for leg in LEGS for part in ("upper", "lower")]
    + ["yaw_assist", "bite"]
)

# Index of each named observation, e.g. OBS["is_it"] == 0. The joint and terrain observations
# both start at 38, so a name only applies in the format that has it.
OBS = {
    **{name: i for i, name in enumerate(_SHARED_OBS + _JOINT_OBS)},
    **{name: len(_SHARED_OBS) + i for i, name in enumerate(_TERRAIN_OBS)},
}


def _check(control: str, terrain: bool = False) -> None:
    if control not in CONTROLS:
        raise ValueError(f"control must be one of {CONTROLS}, got {control!r}")
    if terrain and control != "steering":
        raise ValueError("terrain observations exist in steering mode only")


def observation_names(control: str, terrain: bool = False) -> list[str]:
    """Names of the observation vector, in order. ``terrain`` adds the 10 terrain observations
    (steering only), which Unity sends when started with terrain observations on."""
    _check(control, terrain)
    extra = _JOINT_OBS if control == "joints" else _TERRAIN_OBS if terrain else []
    return list(_SHARED_OBS) + list(extra)


def action_names(control: str) -> list[str]:
    _check(control)
    return list(_STEERING_ACTIONS if control == "steering" else _JOINT_ACTIONS)


def observation_format(size: int) -> tuple[str, bool]:
    """(control, terrain) of an observation vector of this length: 38, 48 or 73."""
    for control in CONTROLS:
        for terrain in ((False, True) if control == "steering" else (False,)):
            if len(observation_names(control, terrain)) == size:
                return control, terrain
    raise ValueError(f"No Dog Tag observation format has {size} values")


def _known_layouts():
    """Every (observation names, action names) layout Unity has sent, current ones first."""
    for control in CONTROLS:
        act = action_names(control)
        for terrain in ((False, True) if control == "steering" else (False,)):
            obs = observation_names(control, terrain)
            yield obs, act
            if terrain:  # terrain observations before the cart handle: 45 in steering mode
                yield [n for n in obs if not n.startswith("cart_handle")], act
            else:  # before the bite action: 37 observations and 3 actions (72 and 21 in joints mode)
                yield [n for n in obs if n != "biting_crate"], [n for n in act if n != "bite"]


def guess_names(observations: int, actions: int) -> tuple[list[str], list[str]]:
    """Observation and action names for a network with these input and output sizes, for models
    saved without them: the current formats or an earlier one (see _known_layouts)."""
    for obs, act in _known_layouts():
        if (observations, actions) == (len(obs), len(act)):
            return obs, act
    raise ValueError(f"No Dog Tag format has {observations} observations and {actions} actions")
