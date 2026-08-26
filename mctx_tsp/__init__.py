"""mctx-tsp: Traveling Salesman route planning with DeepMind's mctx.

The formal sibling of the `mctx_seq` example: the state is a bitmask of
visited cities plus the current city, actions choose the next city, and the
reward is the negative travel distance. mctx plans each leg of the tour with
Gumbel-MuZero search; results are compared against a nearest-neighbor
heuristic and (for small instances) the exact optimum.
"""

from mctx_tsp.tsp import (
    make_cities,
    distance_matrix,
    tour_length,
    nearest_neighbor_tour,
    optimal_tour,
)
from mctx_tsp.search import solve_tsp, TspResult

__all__ = [
    "make_cities",
    "distance_matrix",
    "tour_length",
    "nearest_neighbor_tour",
    "optimal_tour",
    "solve_tsp",
    "TspResult",
]
