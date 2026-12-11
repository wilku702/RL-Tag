"""Plays a few episodes with random actions against the scripted dog: a quick check that Unity,
ML-Agents and Python talk to each other.

    .venv/bin/python examples/random_agent.py
    .venv/bin/python examples/random_agent.py --control joints --render
    .venv/bin/python examples/random_agent.py --test-environment rail_yards --terrain-observations --render
    .venv/bin/python examples/random_agent.py --editor        # then press Play in Unity
"""

import argparse
import time

import gymnasium as gym

import dogtag  # registers the environments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--control", choices=["steering", "joints"], default="steering")
    parser.add_argument("--opponent", choices=["scripted", "idle", "random"], default="scripted")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true", help="watch in a window at real time")
    parser.add_argument("--editor", action="store_true", help="connect to the Unity Editor instead of the build")
    parser.add_argument("--test-environment", choices=dogtag.TEST_ENVIRONMENTS, help="Unity layout preset")
    parser.add_argument("--terrain-observations", action="store_true", help="steering only: 45 observations")
    args = parser.parse_args()

    env = gym.make(
        "DogTag-v0",
        control=args.control,
        opponent=args.opponent,
        render_mode="human" if args.render else None,
        launch=not args.editor,
        test_environment=args.test_environment,
        terrain_observations=args.terrain_observations,
    )
    try:
        print("observation space:", env.observation_space.shape, " action space:", env.action_space.shape)
        started = time.time()
        steps = 0
        for episode in range(args.episodes):
            obs, info = env.reset(seed=episode)
            role = "chaser" if info["is_it"] else "runner"
            total, events, gripped, done = 0.0, [], 0, False
            while not done:
                obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                total += reward
                events += info["events"]
                gripped += info["biting"]
                steps += 1
                done = terminated or truncated
            print(f"episode {episode}: started as {role:6s} return {total:+.2f}  held a minecart for "
                  f"{gripped} steps  events {events}")
        print(f"{steps} steps, {steps / (time.time() - started):.0f} steps/s")
    finally:
        env.close()


if __name__ == "__main__":
    main()
