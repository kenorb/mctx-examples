"""A minimal pure-JAX policy/value network and Adam optimizer.

Deliberately dependency-free (no haiku/flax/optax): a single hidden layer MLP
with two heads. Input is a one-hot encoding of the agent's cell; outputs are
policy logits over the 4 move actions and a scalar value estimate.
"""

from __future__ import annotations

from typing import Dict, Tuple

import jax
import jax.numpy as jnp

Params = Dict[str, jnp.ndarray]


def init_params(
    key: jax.Array, num_cells: int, hidden: int = 64, num_actions: int = 4
) -> Params:
    k1, k2, k3 = jax.random.split(key, 3)
    scale_in = 1.0 / jnp.sqrt(num_cells)
    scale_h = 1.0 / jnp.sqrt(hidden)
    return {
        "w1": jax.random.normal(k1, (num_cells, hidden)) * scale_in,
        "b1": jnp.zeros((hidden,)),
        "w_pi": jax.random.normal(k2, (hidden, num_actions)) * scale_h,
        "b_pi": jnp.zeros((num_actions,)),
        "w_v": jax.random.normal(k3, (hidden, 1)) * scale_h,
        "b_v": jnp.zeros((1,)),
    }


def apply_net(
    params: Params, cell_onehot: jnp.ndarray
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """cell_onehot: [B, num_cells] -> (policy_logits [B, 4], value [B])."""
    h = jnp.tanh(cell_onehot @ params["w1"] + params["b1"])
    logits = h @ params["w_pi"] + params["b_pi"]
    value = (h @ params["w_v"] + params["b_v"]).squeeze(-1)
    return logits, value


# --- Adam ------------------------------------------------------------------


def adam_init(params: Params) -> Dict[str, Params]:
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros}


def adam_update(
    params: Params,
    grads: Params,
    opt_state: Dict[str, Params],
    step: int,
    lr: float = 3e-3,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> Tuple[Params, Dict[str, Params]]:
    m = jax.tree_util.tree_map(
        lambda m_, g: b1 * m_ + (1 - b1) * g, opt_state["m"], grads
    )
    v = jax.tree_util.tree_map(
        lambda v_, g: b2 * v_ + (1 - b2) * g * g, opt_state["v"], grads
    )
    t = step + 1
    m_hat = jax.tree_util.tree_map(lambda m_: m_ / (1 - b1**t), m)
    v_hat = jax.tree_util.tree_map(lambda v_: v_ / (1 - b2**t), v)
    new_params = jax.tree_util.tree_map(
        lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps),
        params,
        m_hat,
        v_hat,
    )
    return new_params, {"m": m, "v": v}
