"""AlphaZero-style training loop: mctx search results train the network.

Each episode:
1. At every step, run `gumbel_muzero_policy` with the current network
   providing priors and values (dynamics are the exact maze table).
2. Act with the search-chosen action; store the improved policy
   (`action_weights`) as the policy target.
3. At episode end, compute discounted Monte-Carlo returns as value targets.
4. Take a few Adam steps on cross-entropy(policy) + MSE(value).

Over episodes the network's priors steer the search toward the goal, which in
turn produces sharper targets — the AlphaZero feedback loop, in miniature.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import mctx
import numpy as np

from mctx_maze.env import MazeEnv, NUM_ACTIONS
from mctx_maze.net import (
    Params,
    adam_init,
    adam_update,
    apply_net,
    init_params,
)

STEP_PENALTY = 0.05
BLOCKED_PENALTY = 0.10
GOAL_REWARD = 1.0


@dataclass
class TrainConfig:
    episodes: int = 100
    num_simulations: int = 24
    discount: float = 0.99
    learning_rate: float = 3e-3
    train_steps_per_episode: int = 4
    max_steps: Optional[int] = None  # default: 4 * num_cells
    seed: int = 42
    log_every: int = 10


def _make_plan_fn(env: MazeEnv, num_simulations: int, discount: float):
    transitions = jnp.asarray(env.transitions)
    goal = env.goal
    num_cells = env.num_cells

    def recurrent_fn(params, rng_key, action, embedding):
        del rng_key
        cell = embedding
        next_cell = transitions[cell, action]
        blocked = next_cell == cell
        reached = next_cell == goal

        reward = (
            jnp.where(reached, GOAL_REWARD, 0.0)
            - STEP_PENALTY
            - jnp.where(blocked, BLOCKED_PENALTY, 0.0)
        )
        discount_t = jnp.where(reached, 0.0, discount)

        onehot = jax.nn.one_hot(next_cell, num_cells)
        prior_logits, value = apply_net(params, onehot)
        value = jnp.where(reached, 0.0, value)

        return (
            mctx.RecurrentFnOutput(
                reward=reward,
                discount=discount_t,
                prior_logits=prior_logits,
                value=value,
            ),
            next_cell,
        )

    @jax.jit
    def plan(params: Params, rng_key: jax.Array, cell: jnp.ndarray):
        onehot = jax.nn.one_hot(cell, num_cells)
        prior_logits, value = apply_net(params, onehot)
        root = mctx.RootFnOutput(
            prior_logits=prior_logits, value=value, embedding=cell
        )
        return mctx.gumbel_muzero_policy(
            params=params,
            rng_key=rng_key,
            root=root,
            recurrent_fn=recurrent_fn,
            num_simulations=num_simulations,
            max_num_considered_actions=NUM_ACTIONS,
        )

    return plan


def _loss_fn(params, onehots, target_pi, target_v):
    logits, value = apply_net(params, onehots)
    log_probs = jax.nn.log_softmax(logits)
    ce = -jnp.mean(jnp.sum(target_pi * log_probs, axis=-1))
    mse = jnp.mean((value - target_v) ** 2)
    return ce + 0.5 * mse


_loss_and_grad = jax.jit(jax.value_and_grad(_loss_fn))


def run_episode(
    env: MazeEnv,
    params: Params,
    plan,
    rng_key: jax.Array,
    max_steps: int,
    discount: float,
) -> Tuple[List[int], List[np.ndarray], List[float], bool]:
    """Roll out one episode; returns (cells, policy_targets, rewards, solved)."""
    cell = env.start
    cells: List[int] = []
    targets: List[np.ndarray] = []
    rewards: List[float] = []
    solved = False

    for _ in range(max_steps):
        rng_key, sub = jax.random.split(rng_key)
        output = plan(params, sub, jnp.array([cell], dtype=jnp.int32))
        action = int(output.action[0])
        weights = np.asarray(output.action_weights[0])

        next_cell = int(env.transitions[cell, action])
        blocked = next_cell == cell
        reached = next_cell == env.goal
        reward = (
            (GOAL_REWARD if reached else 0.0)
            - STEP_PENALTY
            - (BLOCKED_PENALTY if blocked else 0.0)
        )

        cells.append(cell)
        targets.append(weights)
        rewards.append(reward)
        cell = next_cell
        if reached:
            solved = True
            break

    return cells, targets, rewards, solved


def _returns(rewards: List[float], discount: float) -> List[float]:
    out: List[float] = []
    g = 0.0
    for r in reversed(rewards):
        g = r + discount * g
        out.append(g)
    return list(reversed(out))


def train(
    env: MazeEnv, config: TrainConfig, verbose: bool = True
) -> Tuple[Params, List[Dict[str, Any]]]:
    """Run the AlphaZero loop; returns trained params and per-episode logs."""
    max_steps = config.max_steps or 4 * env.num_cells
    rng_key = jax.random.PRNGKey(config.seed)
    rng_key, init_key = jax.random.split(rng_key)

    params = init_params(init_key, env.num_cells)
    opt_state = adam_init(params)
    plan = _make_plan_fn(env, config.num_simulations, config.discount)

    logs: List[Dict[str, Any]] = []
    train_step = 0

    for episode in range(1, config.episodes + 1):
        rng_key, ep_key = jax.random.split(rng_key)
        cells, targets, rewards, solved = run_episode(
            env, params, plan, ep_key, max_steps, config.discount
        )
        value_targets = _returns(rewards, config.discount)

        onehots = jax.nn.one_hot(jnp.array(cells), env.num_cells)
        target_pi = jnp.array(np.stack(targets))
        target_v = jnp.array(value_targets, dtype=jnp.float32)

        loss = float("nan")
        for _ in range(config.train_steps_per_episode):
            loss, grads = _loss_and_grad(params, onehots, target_pi, target_v)
            params, opt_state = adam_update(
                params, grads, opt_state, train_step, lr=config.learning_rate
            )
            train_step += 1

        logs.append(
            {
                "episode": episode,
                "steps": len(cells),
                "return": sum(rewards),
                "solved": solved,
                "loss": float(loss),
            }
        )
        if verbose and episode % config.log_every == 0:
            recent = logs[-config.log_every:]
            avg_steps = np.mean([l["steps"] for l in recent])
            avg_return = np.mean([l["return"] for l in recent])
            solve_rate = np.mean([l["solved"] for l in recent])
            print(
                f"  episode {episode:>4}: avg steps {avg_steps:6.1f} | "
                f"avg return {avg_return:7.3f} | "
                f"solve rate {solve_rate:5.0%} | loss {float(loss):.4f}"
            )

    return params, logs


def evaluate(
    env: MazeEnv,
    params: Params,
    use_search: bool = False,
    num_simulations: int = 24,
    discount: float = 0.99,
    max_steps: Optional[int] = None,
    seed: int = 0,
) -> Tuple[List[int], bool]:
    """Greedy rollout with the trained network.

    With `use_search=False` the raw network policy is followed (argmax of the
    policy head) — this shows what the net alone has learned. With
    `use_search=True` mctx plans on top of the network, like during training.
    """
    max_steps = max_steps or 4 * env.num_cells
    plan = _make_plan_fn(env, num_simulations, discount)
    rng_key = jax.random.PRNGKey(seed)

    cell = env.start
    path = [cell]
    for _ in range(max_steps):
        if use_search:
            rng_key, sub = jax.random.split(rng_key)
            output = plan(params, sub, jnp.array([cell], dtype=jnp.int32))
            action = int(np.argmax(np.asarray(output.action_weights[0])))
        else:
            onehot = jax.nn.one_hot(jnp.array([cell]), env.num_cells)
            logits, _ = apply_net(params, onehot)
            action = int(jnp.argmax(logits[0]))
        next_cell = int(env.transitions[cell, action])
        if next_cell == cell:
            # Stuck against a wall with a greedy policy: bail out.
            break
        cell = next_cell
        path.append(cell)
        if cell == env.goal:
            return path, True
    return path, False
