"""Plays two trained policies against each other in both roles, e.g. PPO against SAC:

    .venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --episodes 200
    .venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --test-environment custom,rail_yards
    .venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --episodes 3 --render
    .venv/bin/python -m dogtag.versus runs/ppo/policy.npz runs/sac/policy.npz --episodes 3 --editor  # then press Play

Each starting position (the seed: layout, spawns and which dog is "it") is played twice: once with
A as the chaser and B as the runner, then with the roles swapped. Only the driver of each dog
changes, so each pair of games is a like-for-like comparison. Reported per matchup: how often the
chaser tagged the runner and how fast. The chaser wins by tagging, the runner by lasting until the
time-out. Then a summary of who did better on the same starting positions, with a sign test.

Policies are model.zip files from dogtag.train or exported policy.npz files, PPO or SAC. If only
one of them uses terrain observations, Unity sends them and the other policy ignores them.
--output writes every game to a JSON file.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .env import DogTagParallelEnv
from .layout import DECISION_SECONDS, TEST_ENVIRONMENTS, action_names, observation_names
from .policy import NumpyPolicy
from .train import CONTROL, parse_params, parse_test_environments

AGENTS = ("dog_0", "dog_1")
DOG_NAMES = {"dog_0": "Biscuit (golden)", "dog_1": "Pepper (grey)"}


@dataclass
class Game:
    test_environment: str
    seed: int
    chaser: str  # "A" or "B"
    result: str  # "tag", "timeout", or another ending (e.g. "out_of_bounds"), which counts for no one
    seconds: float
    chaser_bites: float  # fraction of the chaser's decisions with bite on
    runner_bites: float
    chaser_grips: float  # fraction of decisions holding a minecart
    runner_grips: float


def label(policy: NumpyPolicy) -> str:
    return f"{policy.algorithm.upper()} ({policy.name})"


def load(path: Path) -> NumpyPolicy:
    policy = NumpyPolicy.load(path)
    if "gravity_x" in policy.observation_names:
        raise SystemExit(f"{path} is a joints-mode policy; matches here are steering only")
    return policy


def play(env: DogTagParallelEnv, seed: int, chaser: NumpyPolicy, runner: NumpyPolicy,
         rng: np.random.Generator | None, announce: bool = False) -> tuple[str, float, list[float]]:
    """One game from the starting position ``seed``. Returns (result, seconds, [chaser bites,
    runner bites, chaser grips, runner grips]). ``announce`` prints who drives which dog."""
    observations, infos = env.reset(seed=seed)
    it = next(agent for agent in AGENTS if infos[agent]["is_it"])
    drivers = {agent: chaser if agent == it else runner for agent in AGENTS}
    other = next(agent for agent in AGENTS if agent != it)
    if announce:
        print(f"  start {seed}: {chaser.algorithm.upper()} chases as {DOG_NAMES[it]}, with the red ring; "
              f"{runner.algorithm.upper()} runs as {DOG_NAMES[other]}", flush=True)
    steps, counts, events = 0, np.zeros(4), []
    while env.agents:
        actions = {agent: drivers[agent].act(observations[agent], rng) for agent in AGENTS}
        observations, _, _, _, infos = env.step(actions)
        steps += 1
        counts += [np.clip(actions[it][-1], -1, 1) > 0.5, np.clip(actions[other][-1], -1, 1) > 0.5,
                   infos[it]["biting"], infos[other]["biting"]]
        events = infos[it]["events"]
    result = "tag" if "tagged" in events else "timeout" if "timeout" in events else (events or ["none"])[0]
    seconds = steps * DECISION_SECONDS[CONTROL]
    if announce:
        print(f"    {'tagged' if result == 'tag' else 'escaped' if result == 'timeout' else result} "
              f"after {seconds:.1f} s", flush=True)
    return result, seconds, list(counts / max(steps, 1))


def sign_test(wins: int, losses: int) -> float:
    """Two-sided p-value that A and B are equally good, from the starting positions where one of
    them did better (ties left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def report(games: list[Game], a: NumpyPolicy, b: NumpyPolicy, title: str) -> None:
    print(f"\n{title}")
    names = {"A": a.algorithm.upper(), "B": b.algorithm.upper()}
    if names["A"] == names["B"]:
        names = {"A": f"A ({a.name})", "B": f"B ({b.name})"}
    for chaser, runner in (("A", "B"), ("B", "A")):
        mine = [g for g in games if g.chaser == chaser]
        tags = [g.seconds for g in mine if g.result == "tag"]
        escapes = sum(g.result == "timeout" for g in mine)
        timing = f", {np.mean(tags):.1f} s to tag on average" if tags else ""
        other = len(mine) - len(tags) - escapes
        print(f"  {names[chaser]} chaser vs {names[runner]} runner: chaser tagged in {len(tags)}/{len(mine)} "
              f"({len(tags) / max(len(mine), 1):.0%}){timing}; runner escaped in {escapes}"
              + (f"; {other} ended otherwise" if other else ""))
    wins = {"A": 0, "B": 0}
    for g in games:
        if g.result == "tag":
            wins[g.chaser] += 1
        elif g.result == "timeout":
            wins["B" if g.chaser == "A" else "A"] += 1
    total = len(games)
    print(f"  Games won (as chaser or runner): {names['A']} {wins['A']}/{total}, {names['B']} {wins['B']}/{total}")
    # Paired: on each starting position, did A's chase go better than B's?
    pairs: dict[tuple[str, int], dict[str, Game]] = {}
    for g in games:
        pairs.setdefault((g.test_environment, g.seed), {})[g.chaser] = g
    a_better = b_better = ties = 0
    for pair in pairs.values():
        if len(pair) < 2:
            continue
        score = {k: (g.result == "tag", -g.seconds if g.result == "tag" else 0.0) for k, g in pair.items()}
        a_better += score["A"] > score["B"]
        b_better += score["B"] > score["A"]
        ties += score["A"] == score["B"]
    print(f"  Same start, better chase (tagged when the other didn't, or faster): {names['A']} {a_better}, "
          f"{names['B']} {b_better}, tie {ties}; sign test p = {sign_test(a_better, b_better):.3g}"
          f"{'' if sign_test(a_better, b_better) < 0.05 else ' (not a significant difference)'}")
    bites = {k: np.mean([g.chaser_bites if g.chaser == k else g.runner_bites for g in games]) for k in "AB"}
    grips = {k: np.mean([g.chaser_grips if g.chaser == k else g.runner_grips for g in games]) for k in "AB"}
    print(f"  Bite on: {names['A']} {bites['A']:.0%}, {names['B']} {bites['B']:.0%} of decisions; holding a "
          f"minecart: {names['A']} {grips['A']:.1%}, {names['B']} {grips['B']:.1%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path, help="first policy (model.zip or policy.npz), e.g. PPO")
    parser.add_argument("b", type=Path, help="second policy, e.g. SAC")
    parser.add_argument("--episodes", type=int, default=100,
                        help="starting positions per test environment; each is played twice (default 100)")
    parser.add_argument("--test-environment", metavar="NAME[,NAME...]",
                        help=f"Unity layout preset(s): {', '.join(TEST_ENVIRONMENTS)} (default: Unity's own setting)")
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions like during training (default: deterministic actions)")
    parser.add_argument("--render", action="store_true", help="watch in a window at real time")
    parser.add_argument("--editor", action="store_true",
                        help="connect to the Unity Editor instead of the build (press Play when asked)")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="environment parameter")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first starting position")
    parser.add_argument("--output", type=Path, help="write every game to this JSON file")
    args = parser.parse_args()
    threadpool_limits(1)

    a, b = load(args.a), load(args.b)
    terrain = "on_mud" in a.observation_names or "on_mud" in b.observation_names
    layout = (observation_names(CONTROL, terrain), action_names(CONTROL))
    a, b = a.adapt(*layout), b.adapt(*layout)
    params = parse_params(args.param)
    if "test_environment" in params:
        raise SystemExit("Use --test-environment rather than --param test_environment=...")
    rng = np.random.default_rng(args.seed) if args.stochastic else None
    print(f"A: {label(a)}\nB: {label(b)}\n{args.episodes} starting positions x 2 games per test environment"
          f"{', terrain observations on' if terrain else ''}{', stochastic actions' if args.stochastic else ''}")

    games: list[Game] = []
    # One Unity connection for every layout (so --editor needs a single press of Play).
    env = DogTagParallelEnv(control=CONTROL, render_mode="human" if args.render else None, params=params,
                            terrain_observations=terrain, launch=not args.editor)
    try:
        for name in parse_test_environments(args.test_environment):
            if name:
                env.set_params(test_environment=name)
            where = name or "default"
            for i in range(args.episodes):
                seed = args.seed + i
                for chaser, runner, key in ((a, b, "A"), (b, a, "B")):
                    result, seconds, stats = play(env, seed, chaser, runner, rng, announce=args.render or args.editor)
                    games.append(Game(where, seed, key, result, seconds, *stats))
                if (i + 1) % 10 == 0 or i + 1 == args.episodes:
                    print(f"  {where}: {i + 1}/{args.episodes} starting positions played", flush=True)
            report([g for g in games if g.test_environment == where], a, b, f"Test environment: {where}")
    finally:
        env.close()
    if len({g.test_environment for g in games}) > 1:
        report(games, a, b, "All test environments")
    if args.output:
        args.output.write_text(json.dumps({"a": label(a), "b": label(b), "stochastic": args.stochastic,
                                           "games": [asdict(g) for g in games]}, indent=1))
        print(f"\nWrote {len(games)} games to {args.output}")


if __name__ == "__main__":
    main()
