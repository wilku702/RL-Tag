"""Plays a trained policy and reports how often it wins as chaser and as runner. Also the way to
watch a policy (--render) or play against it yourself.

    .venv/bin/python -m dogtag.evaluate runs/scripted/model.zip                          # vs the scripted dog
    .venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent self --render  # watch it play itself
    .venv/bin/python -m dogtag.evaluate runs/a/policy.npz --opponent runs/b/policy.npz     # head to head
    .venv/bin/python -m dogtag.evaluate runs/selfplay/policy.npz --opponent keyboard --render

The policy is a model.zip from dogtag.train or an exported policy.npz; the control mode is read
from it. With --opponent keyboard you are Pepper: arrow keys, right Shift to sprint (click the
Unity window first).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .env import UNITY_OPPONENTS, DogTagEnv
from .layout import CONTROLS, DECISION_SECONDS, observation_names
from .policy import NumpyPolicy
from .train import parse_params
from .wrappers import EpisodeOutcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", type=Path, help="model.zip or policy.npz")
    parser.add_argument("--opponent", default="scripted",
                        help="scripted, idle, random, keyboard, self, or another model.zip / policy.npz")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--render", action="store_true", help="watch in a window at real time")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions like during training (default: the mean action)")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="environment parameter")
    parser.add_argument("--editor", action="store_true", help="connect to the Unity Editor instead of the build")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first episode (spawns and obstacles)")
    args = parser.parse_args()
    threadpool_limits(1)  # see make_env in dogtag.train

    policy = NumpyPolicy.load(args.policy)
    sizes = {len(observation_names(control)): control for control in CONTROLS}
    control = sizes.get(policy.layers[0][0].shape[0])
    if control is None:
        raise SystemExit(f"{args.policy} does not take Dog Tag observations")
    rng = np.random.default_rng(args.seed)

    def player(p: NumpyPolicy):
        return (lambda obs: p.act(obs, rng)) if args.stochastic else p

    if args.opponent in UNITY_OPPONENTS + ("random",):
        opponent, label = args.opponent, args.opponent
    elif args.opponent == "self":
        opponent, label = player(policy), "itself"
    else:
        other = NumpyPolicy.load(args.opponent)
        opponent, label = player(other), other.name
    if args.opponent == "keyboard":
        print("You are Pepper: arrow keys to move, right Shift to sprint, hold right Ctrl to bite. Click the Unity window first.")

    env = EpisodeOutcome(DogTagEnv(control=control, opponent=opponent, render_mode="human" if args.render else None,
                                   launch=not args.editor, params=parse_params(args.param)))
    act = player(policy)
    seconds = DECISION_SECONDS[control]
    results: dict[str, list[tuple[bool, float]]] = {"chaser": [], "runner": []}
    print(f"{policy.name} ({control}) vs {label}, {args.episodes} episodes")
    for episode in range(args.episodes):
        obs, info = env.reset(seed=args.seed + episode)
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(act(obs))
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


if __name__ == "__main__":
    main()
