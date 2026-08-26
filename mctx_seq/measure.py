"""Run `seq START END | rg 0 | wc -l` for numeric ranges and time it.

Each range is a candidate "job". Its raw reward is the number of lines that
contain at least one `0` digit; its cost is the wall-clock execution time.
These measurements feed the mctx search as rewards.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple


@dataclass(frozen=True)
class RangeStats:
    """Measured statistics for one `seq START END` job."""

    start: int
    end: int
    zero_lines: int
    seconds: float

    @property
    def label(self) -> str:
        return f"seq {self.start} {self.end}"

    def reward(self, time_cost_scale: float) -> float:
        """Net reward: zero-line count minus a time penalty.

        `time_cost_scale` converts seconds into "zero-line equivalents",
        i.e. how many zero lines one second of execution is worth.
        """
        return float(self.zero_lines) - time_cost_scale * self.seconds


def _grep_command() -> List[str]:
    """Prefer ripgrep, fall back to grep if rg is not installed."""
    if shutil.which("rg"):
        return ["rg", "0"]
    return ["grep", "0"]


def measure_range(start: int, end: int) -> RangeStats:
    """Execute `seq start end | rg 0 | wc -l` and time it."""
    if start > end:
        raise ValueError(f"start ({start}) must be <= end ({end})")

    t0 = time.perf_counter()

    seq = subprocess.Popen(
        ["seq", str(start), str(end)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    grep = subprocess.Popen(
        _grep_command(),
        stdin=seq.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if seq.stdout:
        seq.stdout.close()  # allow SIGPIPE to propagate to seq

    wc = subprocess.run(
        ["wc", "-l"],
        stdin=grep.stdout,
        capture_output=True,
        text=True,
        check=True,
    )
    if grep.stdout:
        grep.stdout.close()

    seq.wait()
    grep.wait()

    seconds = time.perf_counter() - t0
    raw_output = wc.stdout.strip()
    zero_lines = int(raw_output) if raw_output else 0
    return RangeStats(start=start, end=end, zero_lines=zero_lines, seconds=seconds)


def make_ranges(
    total: int = 10_000_000, interval: int = 1_000_000
) -> List[Tuple[int, int]]:
    """Split [1, total] into consecutive (start, end) ranges of `interval`."""
    if total < 1:
        raise ValueError(f"total must be at least 1, got {total}")
    if interval < 1:
        raise ValueError(f"interval must be at least 1, got {interval}")

    ranges: List[Tuple[int, int]] = []
    start = 1
    while start <= total:
        end = min(start + interval - 1, total)
        ranges.append((start, end))
        start = end + 1
    return ranges


def measure_ranges(ranges: Sequence[Tuple[int, int]], verbose: bool = True) -> List[RangeStats]:
    """Measure every range once. These stats become the MCTS reward table."""
    stats: List[RangeStats] = []
    for start, end in ranges:
        s = measure_range(start, end)
        stats.append(s)
        if verbose:
            print(
                f"  {s.label:<24} zeros={s.zero_lines:>10,}  time={s.seconds:.3f}s"
            )
    return stats
