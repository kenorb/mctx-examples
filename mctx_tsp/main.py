"""CLI entry point for the TSP example.

Usage:
    python -m mctx_tsp.main --cities 8 --simulations 256
    python -m mctx_tsp.main --cities 12 --render tour_tree.dot
"""

from __future__ import annotations

import argparse

from mctx_tsp.search import solve_tsp
from mctx_tsp.tsp import (
    distance_matrix,
    make_cities,
    nearest_neighbor_tour,
    optimal_tour,
    tour_length,
)


def _fmt_tour(tour: list) -> str:
    return " -> ".join(str(c) for c in tour) + f" -> {tour[0]}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TSP route planning with mctx (Gumbel MuZero search)."
    )
    parser.add_argument(
        "--cities", type=int, default=8,
        help="number of random cities in the unit square (default: 8, max 31)",
    )
    parser.add_argument(
        "--simulations", type=int, default=256,
        help="mctx simulation budget per tour leg (default: 256)",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument(
        "--render", default=None, metavar="PATH",
        help="write the first decision's search tree to PATH "
        "(.dot always works; .png/.svg need graphviz)",
    )
    args = parser.parse_args()

    cities = make_cities(args.cities, seed=args.seed)
    dist = distance_matrix(cities)

    print(f"{args.cities} random cities (seed={args.seed}):")
    for i, (x, y) in enumerate(cities):
        print(f"  city {i}: ({x:.3f}, {y:.3f})")

    print(
        f"\nPlanning tour with mctx "
        f"({args.simulations} simulations per leg)..."
    )
    result = solve_tsp(dist, num_simulations=args.simulations, seed=args.seed)

    nn_tour = nearest_neighbor_tour(dist)
    nn_len = tour_length(nn_tour, dist)

    print(f"\nmctx tour:             {_fmt_tour(result.tour)}")
    print(f"  length: {result.length:.4f}")
    print(f"nearest-neighbor tour: {_fmt_tour(nn_tour)}")
    print(f"  length: {nn_len:.4f}")

    best = optimal_tour(dist)
    if best is not None:
        best_len = tour_length(best, dist)
        print(f"optimal tour:          {_fmt_tour(best)}")
        print(f"  length: {best_len:.4f}")
        gap = (result.length / best_len - 1.0) * 100.0
        print(f"\nmctx is {gap:.2f}% above the optimum", end="")
    else:
        print(f"\n(too many cities for brute-force optimum)", end="")

    vs_nn = (1.0 - result.length / nn_len) * 100.0
    if vs_nn >= 0:
        print(f" and {vs_nn:.2f}% shorter than nearest-neighbor.")
    else:
        print(f" and {-vs_nn:.2f}% longer than nearest-neighbor.")

    if args.render:
        from mctx_seq.viz import save_tree

        labels = [f"city {i}" for i in range(args.cities)]
        written = save_tree(
            result.first_step_tree,
            labels,
            args.render,
            title="mctx-tsp: first decision",
        )
        print(f"First-decision search tree written to {written}")


if __name__ == "__main__":
    main()
