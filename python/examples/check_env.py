"""Runs Gymnasium's and PettingZoo's API checkers against the environments, in each observation
format: steering (38), steering with terrain observations in the rail yards (45) and joints (73).

    .venv/bin/python examples/check_env.py
"""

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

import dogtag

for options in (
    dict(control="steering"),
    dict(control="steering", terrain_observations=True, test_environment="rail_yards"),
    dict(control="joints"),
):
    env = gym.make("DogTag-v0", **options)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()
    print(f"gymnasium check passed ({options}, observations {env.observation_space.shape[0]})")

    parallel = dogtag.DogTagParallelEnv(**options)
    parallel_api_test(parallel, num_cycles=200)
    parallel.close()
    print(f"pettingzoo check passed ({options})")
