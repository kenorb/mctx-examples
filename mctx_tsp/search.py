"""Gumbel-MuZero planning for TSP tours.

Mapping onto mctx (compare with `mctx_seq/search.py`):

* State (embedding): a pytree `(current_city, visited_bitmask)`.
* Action: index of the city to travel to next.
* Reward: negative travel distance; when the last city is reached, the
  closing edge back to the start city is added so the search optimizes the
  full cycle length.
* Terminal: when every city has been visited.
* No discount (1.0 until terminal): unlike the `seq` scheduling example the
  *sum* of rewards genuinely depends on the order, so no discount is needed
  to make ordering matter.

The tour is built step by step: one `gumbel_muzero_policy` call per leg,
each planning over the remaining cities only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Tuple

import jax
import jax.numpy as jnp
import mctx
import numpy as np


@dataclass
class TspResult:
    """Outcome of the mctx tour construction."""

    tour: List[int]
    length: float
    first_step_tree: Any  # mctx.Tree of the first decision, for visualization
    first_step_weights: np.ndarray


def solve_tsp(
    dist: np.ndarray,
    num_simulations: int = 256,
    seed: int = 42,
    start: int = 0,
) -> TspResult:
    """Build a closed tour with one mctx search per leg."""
    n = dist.shape[0]
    if n > 31:
        raise ValueError(
            f"at most 31 cities are supported (int32 bitmask state), got {n}"
        )

    dist_j = jnp.asarray(dist, dtype=jnp.float32)
    # Mean off-diagonal edge length, used for value estimates and prior scaling.
    off_diag = dist[~np.eye(n, dtype=bool)]
    avg_edge = float(off_diag.mean())
    invalid_penalty = float(dist.max()) * n
    all_done_mask = (1 << n) - 1
    bits = jnp.left_shift(jnp.int32(1), jnp.arange(n, dtype=jnp.int32))

    def recurrent_fn(params, rng_key, action, embedding):
        del params, rng_key
        current, mask = embedding

        action_bit = jnp.left_shift(jnp.int32(1), action)
        already_visited = (mask & action_bit) != 0

        step_cost = dist_j[current, action]
        new_mask = mask | action_bit
        terminal = new_mask == all_done_mask
        closing_cost = dist_j[action, start]

        reward = -step_cost + jnp.where(terminal, -closing_cost, 0.0)
        reward = jnp.where(already_visited, -invalid_penalty, reward)
        discount = jnp.where(terminal | already_visited, 0.0, 1.0)

        visited_next = (new_mask[:, None] & bits[None, :]) != 0
        # Greedy prior: prefer nearby cities from the *next* position.
        prior_logits = jnp.where(
            visited_next, -1e9, -dist_j[action] / avg_edge
        ).astype(jnp.float32)

        # Crude value: remaining legs (plus the closing edge) at average cost.
        n_remaining = jnp.sum(~visited_next, axis=-1).astype(jnp.float32)
        value = -(n_remaining + 1.0) * avg_edge
        value = jnp.where(terminal, 0.0, value)

        return (
            mctx.RecurrentFnOutput(
                reward=reward,
                discount=discount,
                prior_logits=prior_logits,
                value=value,
            ),
            (action, new_mask),
        )

    @jax.jit
    def plan(rng_key, current, mask):
        visited = (mask[:, None] & bits[None, :]) != 0
        prior_logits = jnp.where(
            visited, -1e9, -dist_j[current] / avg_edge
        ).astype(jnp.float32)
        n_remaining = jnp.sum(~visited, axis=-1).astype(jnp.float32)
        value = -(n_remaining + 1.0) * avg_edge
        root = mctx.RootFnOutput(
            prior_logits=prior_logits, value=value, embedding=(current, mask)
        )
        return mctx.gumbel_muzero_policy(
            params=(),
            rng_key=rng_key,
            root=root,
            recurrent_fn=recurrent_fn,
            num_simulations=num_simulations,
            invalid_actions=visited,
            max_num_considered_actions=n,
        )

    rng_key = jax.random.PRNGKey(seed)
    tour = [start]
    mask = 1 << start
    current = start
    first_tree = None
    first_weights = None

    for _ in range(n - 1):
        rng_key, sub = jax.random.split(rng_key)
        output = plan(
            sub,
            jnp.array([current], dtype=jnp.int32),
            jnp.array([mask], dtype=jnp.int32),
        )
        if first_tree is None:
            first_tree = output.search_tree
            first_weights = np.asarray(output.action_weights[0])
        action = int(output.action[0])
        tour.append(action)
        mask |= 1 << action
        current = action

    total = 0.0
    for a, b in zip(tour, tour[1:]):
        total += float(dist[a, b])
    total += float(dist[tour[-1], tour[0]])

    return TspResult(
        tour=tour,
        length=total,
        first_step_tree=first_tree,
        first_step_weights=first_weights,
    )
