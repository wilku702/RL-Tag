"""Dog Tag: two dogs play tag in a Unity ML-Agents simulation, exposed as Gymnasium and PettingZoo
environments.

    import gymnasium as gym
    import dogtag

    env = gym.make("DogTag-v0")          # steering control, scripted opponent
    env = gym.make("DogTagJoints-v0")    # leg joint control
    env = gym.make("DogTag-v0", opponent=dogtag.NumpyPolicy.load("runs/selfplay/policy.npz"))
    env = gym.make("DogTag-v0", test_environment="rail_yards")   # minecarts to bite
    env = gym.make("DogTag-v0", terrain_observations=True)      # 48 observations instead of 38
"""

from gymnasium.envs.registration import register

from .channels import GameEvent
from .env import DogTagEnv, DogTagParallelEnv, default_player_path
from .layout import OBS, TEST_ENVIRONMENTS, action_names, observation_names
from .policy import NumpyPolicy

__all__ = [
    "DogTagEnv",
    "DogTagParallelEnv",
    "GameEvent",
    "NumpyPolicy",
    "OBS",
    "TEST_ENVIRONMENTS",
    "action_names",
    "default_player_path",
    "observation_names",
]

register(id="DogTag-v0", entry_point="dogtag.env:DogTagEnv", kwargs={"control": "steering"})
register(id="DogTagJoints-v0", entry_point="dogtag.env:DogTagEnv", kwargs={"control": "joints"})
