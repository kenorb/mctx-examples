"""mctx (Gumbel MuZero) search over which `seq` ranges to schedule.

Model of the problem
--------------------
* State (embedding): a bitmask of ranges that were already executed.
* Action: index of the range to execute next.
* Reward: measured `zero_lines - time_cost_scale * seconds` for that range;
  re-running an already-executed range is invalid (large penalty, masked).
* Terminal: when every range has been executed.
* Discount < 1: rewards collected earlier are worth more, which is what
  makes *ordering* matter — otherwise every schedule collects the same
  total and the search cannot prefer any first action.

Because rewards are a deterministic table, the "dynamics model" required by
mctx (`recurrent_fn`) is table-driven, exactly like the graph-pathfinding
example this project is adapted from. The search still produces visit counts
and an improved policy, showing which range should be prioritized first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Sequence

import jax
import jax.numpy as jnp
import mctx
import numpy as np

from mctx_seq.measure import RangeStats


@dataclass
class SearchResult:
    """Outcome of the mctx search."""

    best_action: int
    action_weights: np.ndarray
    visit_counts: np.ndarray
    ranking: List[int]  # action indices, best first (by action weight)
    tree: Any = None  # the mctx.Tree, e.g. for visualization


def _build_reward_table(
    stats: Sequence[RangeStats], time_cost_scale: float
) -> jnp.ndarray:
    return jnp.array(
        [s.reward(time_cost_scale) for s in stats], dtype=jnp.float32
    )


def run_search(
    stats: Sequence[RangeStats],
    time_cost_scale: float = 1000.0,
    num_simulations: int = 256,
    discount_factor: float = 0.7,
    seed: int = 42,
    executed_mask: int = 0,
) -> SearchResult:
    """Run Gumbel-MuZero search over the measured ranges.

    Args:
      stats: measured (or estimated) stats for every candidate range.
      time_cost_scale: how many zero-lines one second of runtime costs.
      num_simulations: mctx simulation budget.
      discount_factor: per-step discount; < 1 makes earlier rewards more
        valuable, so higher-reward ranges are scheduled first.
      seed: PRNG seed.
      executed_mask: bitmask of ranges already executed; those actions are
        masked out at the root so the search plans only over the remainder.
    """
    num_actions = len(stats)
    if num_actions > 31:
        raise ValueError(
            f"at most 31 ranges are supported (int32 bitmask state), "
            f"got {num_actions}; use a larger --interval"
        )
    rewards = _build_reward_table(stats, time_cost_scale)

    # Normalize rewards so mctx value scales stay well-behaved regardless of
    # the absolute zero counts (which can be in the millions).
    scale = jnp.maximum(jnp.max(jnp.abs(rewards)), 1.0)
    norm_rewards = rewards / scale

    all_done_mask = (1 << num_actions) - 1
    if executed_mask == all_done_mask:
        raise ValueError("all ranges already executed; nothing to plan")

    def recurrent_fn(params, rng_key, action, embedding):
        """embedding: [B] int32 bitmask of executed ranges."""
        del params, rng_key

        action_bit = jnp.left_shift(jnp.int32(1), action)
        already_done = (embedding & action_bit) != 0

        reward = jnp.where(already_done, -1.0, norm_rewards[action])
        next_embedding = embedding | action_bit

        terminal = next_embedding == all_done_mask
        discount = jnp.where(terminal | already_done, 0.0, discount_factor)

        # Mask actions that are already executed in the *next* state.
        batch = embedding.shape[0]
        bits = jnp.left_shift(
            jnp.int32(1), jnp.arange(num_actions, dtype=jnp.int32)
        )
        done_next = (next_embedding[:, None] & bits[None, :]) != 0
        prior_logits = jnp.where(
            done_next, -1e9, norm_rewards[None, :]
        ).astype(jnp.float32)

        # Crude value estimate: mean normalized reward of remaining ranges.
        remaining = jnp.where(done_next, 0.0, norm_rewards[None, :])
        n_remaining = jnp.maximum(
            jnp.sum(~done_next, axis=-1).astype(jnp.float32), 1.0
        )
        value = jnp.sum(remaining, axis=-1) / n_remaining
        value = jnp.where(terminal, 0.0, value)

        assert prior_logits.shape == (batch, num_actions)
        return (
            mctx.RecurrentFnOutput(
                reward=reward,
                discount=discount,
                prior_logits=prior_logits,
                value=value,
            ),
            next_embedding,
        )

    bits = jnp.left_shift(
        jnp.int32(1), jnp.arange(num_actions, dtype=jnp.int32)
    )
    root_invalid = (jnp.array([executed_mask])[:, None] & bits[None, :]) != 0

    def make_root(batch_size: int = 1) -> mctx.RootFnOutput:
        embedding = jnp.full((batch_size,), executed_mask, dtype=jnp.int32)
        done = (embedding[:, None] & bits[None, :]) != 0
        prior_logits = jnp.where(
            done, -1e9, norm_rewards[None, :]
        ).astype(jnp.float32)
        remaining = jnp.where(done, 0.0, norm_rewards[None, :])
        n_remaining = jnp.maximum(
            jnp.sum(~done, axis=-1).astype(jnp.float32), 1.0
        )
        value = jnp.sum(remaining, axis=-1) / n_remaining
        return mctx.RootFnOutput(
            prior_logits=prior_logits, value=value, embedding=embedding
        )

    rng_key = jax.random.PRNGKey(seed)
    policy_output = mctx.gumbel_muzero_policy(
        params=(),
        rng_key=rng_key,
        root=make_root(),
        recurrent_fn=recurrent_fn,
        num_simulations=num_simulations,
        invalid_actions=root_invalid,
        max_num_considered_actions=num_actions,
    )

    action_weights = np.asarray(policy_output.action_weights[0])
    tree = policy_output.search_tree

    # Visit counts of the root's children.
    root_children_visits = np.asarray(
        tree.children_visits[0, mctx.Tree.ROOT_INDEX]
    )

    ranking = [
        int(a)
        for a in np.argsort(-action_weights)
        if not (executed_mask >> int(a)) & 1
    ]
    best_action = ranking[0] if ranking else int(policy_output.action[0])
    return SearchResult(
        best_action=best_action,
        action_weights=action_weights,
        visit_counts=root_children_visits,
        ranking=ranking,
        tree=tree,
    )
