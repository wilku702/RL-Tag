"""Plays a trained policy and reports how often it wins as chaser and as runner. Also the way to
watch a policy (--render) or play against it yourself.

    .venv/bin/python -m dogtag.evaluate runs/scripted/model.zip                          # vs the scripted dog
    .venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent self --render  # watch it play itself
    .venv/bin/python -m dogtag.evaluate runs/a/policy.npz --opponent runs/b/policy.npz     # head to head
    .venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --test-environment rail_yards
    .venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent keyboard --render

The policy is a model.zip from dogtag.train or an exported policy.npz, PPO or SAC, in steering
mode; whether it uses terrain observations is read from it. To pit two trained policies against
each other in both roles (PPO against SAC), dogtag.versus is the better tool. A policy from before the bite action is rewired to
the current layout (it never bites). With --opponent keyboard you are Pepper: arrow keys, right
Shift to sprint, right Ctrl to bite (click the Unity window first).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .env import UNITY_OPPONENTS, DogTagEnv
from .layout import CART_ENVIRONMENTS, DECISION_SECONDS, TEST_ENVIRONMENTS, action_names, observation_names
from .policy import NumpyPolicy, layout_changes
from .train import CONTROL, parse_params
from .wrappers import EpisodeOutcome


def load(path: Path, layout: tuple[list[str], list[str]] | None = None) -> NumpyPolicy:
    """Loads a steering policy and rewires it to ``layout`` (default: the current steering layout,
    with terrain observations if it has them), saying so when that changes anything."""
    policy = NumpyPolicy.load(path)
    if "gravity_x" in policy.observation_names:
        raise SystemExit(f"{path} is a joints-mode policy; evaluation here is steering only")
    if layout is None:
        layout = observation_names(CONTROL, "on_mud" in policy.observation_names), action_names(CONTROL)
    if (policy.observation_names, policy.action_names) != layout:
        print(f"{path}: {layout_changes(policy.observation_names, policy.action_names, *layout)} "
              "(new inputs are ignored, new actions stay at 0)")
        policy = policy.adapt(*layout)
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="model.zip or policy.npz")
    parser.add_argument("--opponent", default="scripted",
                        help="scripted, idle, random, keyboard, self, or another model.zip / policy.npz")
    parser.add_argument("--test-environment", choices=TEST_ENVIRONMENTS,
                        help="Unity layout preset (default: Unity's own setting, custom in the shipped scene)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--render", action="store_true", help="watch in a window at real time")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions like during training (default: the mean action)")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="environment parameter")
    parser.add_argument("--editor", action="store_true", help="connect to the Unity Editor instead of the build")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first episode (spawns and obstacles)")
    args = parser.parse_args()
    threadpool_limits(1)  # see make_env in dogtag.train

    policy = load(args.policy)
    terrain = "on_mud" in policy.observation_names
    layout = (policy.observation_names, policy.action_names)
    rng = np.random.default_rng(args.seed)

    def player(p: NumpyPolicy):
        return (lambda obs: p.act(obs, rng)) if args.stochastic else p

    if args.opponent in UNITY_OPPONENTS + ("random",):
        opponent, label = args.opponent, args.opponent
    elif args.opponent == "self":
        opponent, label = player(policy), "itself"
    else:
        other = load(Path(args.opponent), layout)
        opponent, label = player(other), other.name
    if args.opponent == "keyboard":
        print("You are Pepper: arrow keys to move, right Shift to sprint, hold right Ctrl to bite. Click the Unity window first.")

    env = EpisodeOutcome(DogTagEnv(control=CONTROL, opponent=opponent, render_mode="human" if args.render else None,
                                   launch=not args.editor, params=parse_params(args.param),
                                   terrain_observations=terrain, test_environment=args.test_environment))
    act = player(policy)
    seconds = DECISION_SECONDS[CONTROL]
    results: dict[str, list[tuple[bool, float]]] = {"chaser": [], "runner": []}
    bites = grips = steps = 0
    where = f" in {args.test_environment}" if args.test_environment else ""
    print(f"{policy.name} ({policy.algorithm.upper()}, steering{', terrain observations' if terrain else ''}) "
          f"vs {label}{where}, "
          f"{args.episodes} episodes")
    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            action = act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            bites += bool(np.clip(action[-1], -1, 1) > 0.5)
            grips += info["biting"]
            steps += 1
            done = terminated or truncated
        outcome = info["outcome"]
        duration = outcome["steps"] * seconds
        results[outcome["role"]].append((outcome["won"], duration))
        print(f"  episode {episode:3d}: {outcome['role']:6s} {'won ' if outcome['won'] else 'lost'} "
              f"after {duration:4.1f} s  {info['events']}")
    env.close()

    for role, goal in (("chaser", "tagged the runner"), ("runner", "escaped until the time-out")):
        games = results[role]
        if games:
            wins = [d for won, d in games if won]
            timing = f", in {np.mean(wins):.1f} s on average" if role == "chaser" and wins else ""
            print(f"As {role}: {goal} in {len(wins)}/{len(games)} episodes ({len(wins) / len(games):.0%}){timing}")
    print(f"Bit in {bites / steps:.0%} of its decisions and held a minecart in {grips / steps:.0%}"
          f"{'' if args.test_environment in CART_ENVIRONMENTS else ' (minecarts are only in rail_yards and closed_yards)'}.")


if __name__ == "__main__":
    main()
