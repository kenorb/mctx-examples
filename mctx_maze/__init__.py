"""mctx-maze: AlphaZero-style learning on procedural mazes with mctx.

The "bridge" example: like `mctx_seq` it uses exact, table-driven dynamics in
the `recurrent_fn`, but instead of a hand-written heuristic the priors and
values come from a small policy/value network (pure JAX, no haiku) that is
trained from the search results themselves — the AlphaZero loop:

    search (mctx) -> improved policy targets -> train net -> better search

Inspired by kenjyoung/mctx_learning_demo (ProcMaze).
"""

from mctx_maze.env import MazeEnv, generate_maze
from mctx_maze.net import init_params, apply_net
from mctx_maze.train import train, evaluate, TrainConfig

__all__ = [
    "MazeEnv",
    "generate_maze",
    "init_params",
    "apply_net",
    "train",
    "evaluate",
    "TrainConfig",
]
