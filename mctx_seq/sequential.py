"""Sequential follow-up mode: execute ranges one at a time in the order
recommended by mctx, re-measuring and re-planning after every step.

Reward estimates for the planner come from three sources, in order:

1. Fresh measurements taken during this session (most trusted).
2. Averages stored in the SQLite database from previous runs.
3. For never-measured ranges, a prediction extrapolated from the observed
   zeros-per-line and seconds-per-line rates of everything measured so far
   (falling back to crude defaults when the database is empty).

Because estimates are refreshed after each execution, the plan can change
mid-session as real data replaces predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from mctx_seq.measure import RangeStats, measure_range
from mctx_seq.search import run_search
from mctx_seq.store import Store

# Fallback rates when there is no history at all. Roughly: half of all lines
# contain a zero, and seq+rg+wc streams ~40M lines/second.
DEFAULT_ZEROS_PER_LINE = 0.5
DEFAULT_SECONDS_PER_LINE = 2.5e-8


@dataclass
class StepRecord:
    """One executed step of a sequential session."""

    step: int
    estimated: RangeStats
    actual: RangeStats
    was_predicted: bool  # True if the estimate was extrapolated, not measured


def _rates(history: Dict[Tuple[int, int], RangeStats]) -> Tuple[float, float]:
    """Observed zeros-per-line and seconds-per-line across all known stats."""
    total_lines = sum(s.end - s.start + 1 for s in history.values())
    if total_lines <= 0:
        return DEFAULT_ZEROS_PER_LINE, DEFAULT_SECONDS_PER_LINE
    total_zeros = sum(s.zero_lines for s in history.values())
    total_seconds = sum(s.seconds for s in history.values())
    return total_zeros / total_lines, total_seconds / total_lines


def _estimate(
    ranges: Sequence[Tuple[int, int]],
    history: Dict[Tuple[int, int], RangeStats],
) -> Tuple[List[RangeStats], List[bool]]:
    """Estimated stats per range, plus whether each one was extrapolated."""
    zeros_per_line, seconds_per_line = _rates(history)
    estimates: List[RangeStats] = []
    predicted: List[bool] = []
    for start, end in ranges:
        known = history.get((start, end))
        if known is not None:
            estimates.append(known)
            predicted.append(False)
        else:
            n = end - start + 1
            estimates.append(
                RangeStats(
                    start=start,
                    end=end,
                    zero_lines=int(zeros_per_line * n),
                    seconds=seconds_per_line * n,
                )
            )
            predicted.append(True)
    return estimates, predicted


def run_sequential(
    ranges: Sequence[Tuple[int, int]],
    store: Store,
    total: int,
    interval: int,
    time_cost_scale: float = 1000.0,
    num_simulations: int = 256,
    discount_factor: float = 0.7,
    seed: int = 42,
    max_steps: Optional[int] = None,
) -> List[StepRecord]:
    """Execute ranges sequentially in mctx-recommended order.

    After each execution the measurement is written to the store and the
    search re-plans over the remaining ranges with updated estimates.
    """
    run_id = store.start_run("run", total, interval, time_cost_scale)
    history = store.averages()
    known = sum(1 for r in ranges if tuple(r) in history)
    print(
        f"Loaded history from {store.path}: {store.measurement_count()} "
        f"measurement(s), {known}/{len(ranges)} of this session's ranges known."
    )

    steps = len(ranges) if max_steps is None else min(max_steps, len(ranges))
    executed_mask = 0
    records: List[StepRecord] = []

    for step in range(1, steps + 1):
        estimates, predicted = _estimate(ranges, history)
        result = run_search(
            estimates,
            time_cost_scale=time_cost_scale,
            num_simulations=num_simulations,
            discount_factor=discount_factor,
            seed=seed + step,
            executed_mask=executed_mask,
        )
        action = result.best_action
        est = estimates[action]
        tag = "predicted" if predicted[action] else "from history"
        print(
            f"\nStep {step}/{steps}: mctx picks `{est.label}` "
            f"(est. {est.zero_lines:,} zeros, {est.seconds:.3f}s, "
            f"net {est.reward(time_cost_scale):,.1f}; {tag})"
        )

        actual = measure_range(est.start, est.end)
        store.record(run_id, step, actual)
        history[(actual.start, actual.end)] = actual
        executed_mask |= 1 << action
        records.append(
            StepRecord(
                step=step,
                estimated=est,
                actual=actual,
                was_predicted=predicted[action],
            )
        )
        print(
            f"  measured: {actual.zero_lines:,} zeros in {actual.seconds:.3f}s "
            f"(net {actual.reward(time_cost_scale):,.1f})"
        )

    return records


def print_summary(
    records: Sequence[StepRecord], time_cost_scale: float, discount_factor: float
) -> None:
    print("\nExecution order (as scheduled by mctx):")
    header = (
        f"{'step':>4}  {'range':<24} {'est. net':>12} {'actual net':>12} "
        f"{'zeros':>12} {'time':>8}  source"
    )
    print(header)
    print("-" * len(header))
    total_zeros = 0
    total_seconds = 0.0
    discounted = 0.0
    for rec in records:
        est_net = rec.estimated.reward(time_cost_scale)
        act_net = rec.actual.reward(time_cost_scale)
        total_zeros += rec.actual.zero_lines
        total_seconds += rec.actual.seconds
        discounted += (discount_factor ** (rec.step - 1)) * act_net
        source = "predicted" if rec.was_predicted else "history"
        print(
            f"{rec.step:>4}  {rec.actual.label:<24} {est_net:>12,.1f} "
            f"{act_net:>12,.1f} {rec.actual.zero_lines:>12,} "
            f"{rec.actual.seconds:>7.3f}s  {source}"
        )
    print(
        f"\nTotals: {total_zeros:,} zero-lines in {total_seconds:.3f}s "
        f"| discounted return: {discounted:,.1f}"
    )
