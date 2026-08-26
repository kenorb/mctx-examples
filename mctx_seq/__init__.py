"""mctx-seq-example: MCTS over `seq` range-counting jobs using DeepMind's mctx.

The "environment" is a set of numeric ranges. Executing a range means running:

    seq START END | rg 0 | wc -l

The reward for a range is the number of lines containing a zero, penalized
by the wall-clock time it took to produce them. mctx searches over which
ranges to schedule so that high-yield / low-cost ranges are prioritized.
"""

from mctx_seq.measure import RangeStats, measure_range, make_ranges
from mctx_seq.search import run_search, SearchResult
from mctx_seq.sequential import run_sequential, StepRecord
from mctx_seq.store import Store

__all__ = [
    "RangeStats",
    "measure_range",
    "make_ranges",
    "run_search",
    "SearchResult",
    "run_sequential",
    "StepRecord",
    "Store",
]
