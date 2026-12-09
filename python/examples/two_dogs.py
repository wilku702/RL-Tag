"""Drives both dogs from Python with the PettingZoo parallel API, the starting point for self-play.
Here dog_0 uses a tiny hand-written policy that reads the observation vector, and dog_1 acts randomly.

    .venv/bin/python examples/two_dogs.py --render
"""

import argparse

import numpy as np

from dogtag import OBS, DogTagParallelEnv


def chase_or_flee(obs: np.ndarray) -> np.ndarray:
    """Steering mode: turn towards the opponent when chasing, away from it when running."""
    dx, dz = obs[OBS["opponent_x"]], obs[OBS["opponent_z"]]
    if obs[OBS["is_it"]] < 0.5:
        dx, dz = -dx, -dz
    angle = np.arctan2(dx, dz)  # 0 = straight ahead, positive = to the right
    turn = np.clip(angle / (np.pi / 4), -1.0, 1.0)
    return np.array([1.0, turn, 1.0 if abs(angle) < 0.5 else -1.0, 0.0], dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    env = DogTagParallelEnv(control="steering", render_mode="human" if args.render else None)
    for episode in range(args.episodes):
        observations, infos = env.reset(seed=episode)
        returns = dict.fromkeys(env.agents, 0.0)
        while env.agents:
            actions = {
                "dog_0": chase_or_flee(observations["dog_0"]),
                "dog_1": env.action_space("dog_1").sample(),
            }
            observations, rewards, terminations, truncations, infos = env.step(actions)
            for agent, reward in rewards.items():
                returns[agent] += reward
        print(f"episode {episode}: returns {({a: round(r, 2) for a, r in returns.items()})}  "
              f"events {infos['dog_0']['events']}")
    env.close()


if __name__ == "__main__":
    main()
