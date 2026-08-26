"""CLI entry point.

Measures `seq START END | rg 0 | wc -l` over a set of ranges, then runs an
mctx (Gumbel MuZero) search to decide which range should be prioritized when
trading zero-line yield against execution time.

Usage:
    python -m mctx_seq.main --total 10000000 --interval 1000000
    python -m mctx_seq.main --total 100000 --interval 10000 --simulations 512
"""

from __future__ import annotations

import argparse

from mctx_seq.measure import make_ranges, measure_ranges
from mctx_seq.search import run_search


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MCTS (mctx) prioritization of seq range-counting jobs."
    )
    parser.add_argument(
        "--total",
        type=int,
        default=10_000_000,
        help="upper bound of the full sequence (default: 10,000,000)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=1_000_000,
        help="size of each range chunk (default: 1,000,000)",
    )
    parser.add_argument(
        "--time-cost",
        type=float,
        default=1000.0,
        help="cost of one second of runtime, in zero-line equivalents "
        "(default: 1000)",
    )
    parser.add_argument(
        "--simulations",
        type=int,
        default=256,
        help="mctx simulation budget (default: 256)",
    )
    parser.add_argument(
        "--discount",
        type=float,
        default=0.7,
        help="per-step discount factor; < 1 makes earlier rewards more "
        "valuable so ordering matters (default: 0.7)",
    )
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    args = parser.parse_args()

    ranges = make_ranges(total=args.total, interval=args.interval)
    print(f"Measuring {len(ranges)} ranges (interval={args.interval:,}):")
    stats = measure_ranges(ranges)

    print(
        f"\nRunning mctx Gumbel-MuZero search "
        f"({args.simulations} simulations, time cost = {args.time_cost} "
        f"zero-lines/second)..."
    )
    result = run_search(
        stats,
        time_cost_scale=args.time_cost,
        num_simulations=args.simulations,
        discount_factor=args.discount,
        seed=args.seed,
    )

    print("\nPriority ranking (best first):")
    header = f"{'#':>3}  {'range':<24} {'zeros':>12} {'time':>8} {'net reward':>12} {'weight':>8} {'visits':>7}"
    print(header)
    print("-" * len(header))
    for rank, action in enumerate(result.ranking, start=1):
        s = stats[action]
        net = s.reward(args.time_cost)
        print(
            f"{rank:>3}  {s.label:<24} {s.zero_lines:>12,} "
            f"{s.seconds:>7.3f}s {net:>12,.1f} "
            f"{result.action_weights[action]:>8.3f} "
            f"{int(result.visit_counts[action]):>7}"
        )

    best = stats[result.best_action]
    print(
        f"\nmctx recommends executing `{best.label}` first "
        f"({best.zero_lines:,} zero-lines in {best.seconds:.3f}s)."
    )


if __name__ == "__main__":
    main()
