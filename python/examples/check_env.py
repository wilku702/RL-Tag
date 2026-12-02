"""Runs Gymnasium's and PettingZoo's API checkers against the environments.

    .venv/bin/python examples/check_env.py
"""

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

import dogtag

for control in ("steering", "joints"):
    env = gym.make("DogTag-v0", control=control)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()
    print(f"gymnasium check passed ({control})")

    parallel = dogtag.DogTagParallelEnv(control=control)
    parallel_api_test(parallel, num_cycles=200)
    parallel.close()
    print(f"pettingzoo check passed ({control})")
