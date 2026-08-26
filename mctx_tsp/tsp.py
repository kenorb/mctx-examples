"""TSP problem setup and classic baselines (no mctx here)."""

from __future__ import annotations

import itertools
from typing import List, Optional, Tuple

import numpy as np


def make_cities(num_cities: int, seed: int = 42) -> np.ndarray:
    """Random city coordinates in the unit square, [num_cities, 2]."""
    if num_cities < 3:
        raise ValueError(f"need at least 3 cities, got {num_cities}")
    rng = np.random.RandomState(seed)
    return rng.uniform(0.0, 1.0, size=(num_cities, 2))


def distance_matrix(cities: np.ndarray) -> np.ndarray:
    """Symmetric Euclidean distance matrix, [n, n]."""
    diff = cities[:, None, :] - cities[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def tour_length(tour: List[int], dist: np.ndarray) -> float:
    """Total length of the closed tour (returns to the first city)."""
    total = 0.0
    for a, b in zip(tour, tour[1:]):
        total += float(dist[a, b])
    total += float(dist[tour[-1], tour[0]])
    return total


def nearest_neighbor_tour(dist: np.ndarray, start: int = 0) -> List[int]:
    """Greedy baseline: always go to the closest unvisited city."""
    n = dist.shape[0]
    tour = [start]
    unvisited = set(range(n)) - {start}
    while unvisited:
        current = tour[-1]
        nxt = min(unvisited, key=lambda c: dist[current, c])
        tour.append(nxt)
        unvisited.remove(nxt)
    return tour


def optimal_tour(dist: np.ndarray, max_cities: int = 10) -> Optional[List[int]]:
    """Exact optimum by brute force. Returns None for instances that are too
    large (> max_cities), since (n-1)! permutations explode quickly."""
    n = dist.shape[0]
    if n > max_cities:
        return None
    best_tour: Optional[Tuple[int, ...]] = None
    best_len = float("inf")
    for perm in itertools.permutations(range(1, n)):
        tour = (0,) + perm
        length = tour_length(list(tour), dist)
        if length < best_len:
            best_len = length
            best_tour = tour
    return list(best_tour) if best_tour is not None else None
