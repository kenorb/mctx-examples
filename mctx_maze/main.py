"""CLI entry point for the maze-learning example.

Usage:
    python -m mctx_maze.main --size 5 --episodes 100
    python -m mctx_maze.main --size 6 --episodes 200 --simulations 32
"""

from __future__ import annotations

import argparse

from mctx_maze.env import generate_maze
from mctx_maze.train import TrainConfig, evaluate, train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AlphaZero-style maze learning with mctx: the search "
        "trains a policy/value net, which then guides the search."
    )
    parser.add_argument(
        "--size", type=int, default=5,
        help="maze is SIZE x SIZE cells (default: 5)",
    )
    parser.add_argument(
        "--episodes", type=int, default=100,
        help="training episodes (default: 100)",
    )
    parser.add_argument(
        "--simulations", type=int, default=24,
        help="mctx simulations per move (default: 24)",
    )
    parser.add_argument(
        "--discount", type=float, default=0.99,
        help="discount factor (default: 0.99)",
    )
    parser.add_argument(
        "--lr", type=float, default=3e-3,
        help="Adam learning rate (default: 3e-3)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="episode step budget (default: 4 * number of cells); "
        "raise this for hard serpentine mazes",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    args = parser.parse_args()

    env = generate_maze(size=args.size, seed=args.seed)
    optimal = env.shortest_path_length()
    print(f"Generated {args.size}x{args.size} maze (seed={args.seed}), "
          f"shortest path: {optimal} steps\n")
    print(env.render())

    config = TrainConfig(
        episodes=args.episodes,
        num_simulations=args.simulations,
        discount=args.discount,
        learning_rate=args.lr,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    print(
        f"\nTraining for {config.episodes} episodes "
        f"({config.num_simulations} simulations per move)..."
    )
    params, logs = train(env, config)

    first10 = logs[: min(10, len(logs))]
    last10 = logs[-min(10, len(logs)):]
    avg = lambda key, chunk: sum(l[key] for l in chunk) / len(chunk)
    print(
        f"\nProgress: avg steps {avg('steps', first10):.1f} -> "
        f"{avg('steps', last10):.1f} | avg return "
        f"{avg('return', first10):.3f} -> {avg('return', last10):.3f}"
    )

    print("\nEvaluation (greedy rollouts with the trained network):")
    net_path, net_solved = evaluate(env, params, use_search=False)
    print(
        f"  network only:   {'solved' if net_solved else 'failed'} "
        f"in {len(net_path) - 1} steps (optimal: {optimal})"
    )
    search_path, search_solved = evaluate(
        env, params, use_search=True,
        num_simulations=args.simulations, discount=args.discount,
    )
    print(
        f"  network+search: {'solved' if search_solved else 'failed'} "
        f"in {len(search_path) - 1} steps (optimal: {optimal})"
    )

    best_path = net_path if net_solved else search_path
    if net_solved or search_solved:
        print("\nLearned path:")
        print(env.render(path=best_path))


if __name__ == "__main__":
    main()
