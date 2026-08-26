"""CLI entry point.

Subcommands:

  plan    Measure every range once, then run one mctx search and print the
          priority ranking. Measurements are stored in SQLite.
  run     Follow-up mode: sequentially execute ranges in the mctx-recommended
          order, re-measuring and re-planning after each step. Estimates for
          not-yet-measured ranges come from the SQLite history (or are
          extrapolated from observed rates).
  report  Show what has been accumulated in the SQLite database.

Usage:
    python -m mctx_seq.main plan --total 100000 --interval 10000
    python -m mctx_seq.main run  --total 100000 --interval 10000 --steps 5
    python -m mctx_seq.main report
"""

from __future__ import annotations

import argparse

from mctx_seq.measure import make_ranges, measure_ranges
from mctx_seq.search import run_search
from mctx_seq.sequential import print_summary, run_sequential
from mctx_seq.store import Store


def _add_common_args(parser: argparse.ArgumentParser) -> None:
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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MCTS (mctx) prioritization of seq range-counting jobs."
    )
    parser.add_argument(
        "--db",
        default="db/results.sqlite",
        help="path to the SQLite results database (default: db/results.sqlite)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser(
        "plan", help="measure all ranges once and print the mctx ranking"
    )
    _add_common_args(plan)
    plan.add_argument(
        "--render",
        default=None,
        metavar="PATH",
        help="write the search tree to PATH (.dot always works; "
        ".png/.svg/.pdf need the graphviz `dot` binary)",
    )

    run = sub.add_parser(
        "run",
        help="sequentially execute ranges in recommended order, "
        "re-planning after each step",
    )
    _add_common_args(run)
    run.add_argument(
        "--steps",
        type=int,
        default=None,
        help="number of ranges to execute (default: all)",
    )

    sub.add_parser("report", help="show accumulated results from the database")
    return parser


def _validate_ranges(ranges: list[tuple[int, int]], parser: argparse.ArgumentParser) -> None:
    if not ranges:
        parser.error("No ranges to process. Check --total and --interval.")
    if len(ranges) > 31:
        parser.error(
            f"Cannot schedule {len(ranges)} ranges at once with mctx (maximum 31 "
            f"due to int32 state bitmask). Please increase --interval or decrease --total."
        )


def cmd_plan(args: argparse.Namespace, store: Store, parser: argparse.ArgumentParser) -> None:
    ranges = make_ranges(total=args.total, interval=args.interval)
    _validate_ranges(ranges, parser)
    print(f"Measuring {len(ranges)} ranges (interval={args.interval:,}):")
    stats = measure_ranges(ranges)

    run_id = store.start_run("plan", args.total, args.interval, args.time_cost)
    for s in stats:
        store.record(run_id, None, s)
    print(f"Stored {len(stats)} measurements in {store.path} (run #{run_id}).")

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
    header = (
        f"{'#':>3}  {'range':<24} {'zeros':>12} {'time':>8} "
        f"{'net reward':>12} {'weight':>8} {'visits':>7}"
    )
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

    if args.render:
        from mctx_seq.viz import save_tree

        written = save_tree(
            result.tree,
            [s.label for s in stats],
            args.render,
            title="mctx-seq search tree",
        )
        print(f"Search tree written to {written}")


def cmd_run(args: argparse.Namespace, store: Store, parser: argparse.ArgumentParser) -> None:
    ranges = make_ranges(total=args.total, interval=args.interval)
    _validate_ranges(ranges, parser)
    if args.steps is not None and args.steps < 1:
        parser.error(f"--steps must be at least 1, got {args.steps}")
    print(
        f"Sequential mode: {len(ranges)} ranges (interval={args.interval:,}), "
        f"re-planning after each execution."
    )
    records = run_sequential(
        ranges,
        store,
        total=args.total,
        interval=args.interval,
        time_cost_scale=args.time_cost,
        num_simulations=args.simulations,
        discount_factor=args.discount,
        seed=args.seed,
        max_steps=args.steps,
    )
    print_summary(records, args.time_cost, args.discount)


def cmd_report(args: argparse.Namespace, store: Store) -> None:
    rows = store.report_rows()
    if not rows:
        print(f"No measurements stored in {store.path} yet.")
        return

    print(f"Per-range averages in {store.path}:")
    header = (
        f"{'range':<24} {'samples':>8} {'avg zeros':>12} {'avg time':>10}"
    )
    print(header)
    print("-" * len(header))
    for start, end, samples, zeros, seconds in rows:
        label = f"seq {start} {end}"
        print(
            f"{label:<24} {samples:>8} {zeros:>12,.0f} {seconds:>9.3f}s"
        )

    print("\nRecent runs:")
    for run_id, mode, total, interval, time_cost, created, n in store.recent_runs():
        print(
            f"  #{run_id:<4} {mode:<5} total={total:,} interval={interval:,} "
            f"time_cost={time_cost} at {created} ({n} measurements)"
        )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    with Store(args.db) as store:
        if args.command == "plan":
            cmd_plan(args, store, parser)
        elif args.command == "run":
            cmd_run(args, store, parser)
        elif args.command == "report":
            cmd_report(args, store)


if __name__ == "__main__":
    main()
