"""Export an mctx search tree to GraphViz DOT (and optionally render it).

Ported in spirit from mctx's `examples/visualization_demo.py`, but without a
hard dependency on pygraphviz: we generate DOT text directly from the
`mctx.Tree` arrays. If the `dot` binary (graphviz) is installed, we can
render PNG/SVG; otherwise we fall back to writing the `.dot` file, which can
be rendered elsewhere (e.g. https://dreampuf.github.io/GraphvizOnline/).

This module is generic: it is also used by the `mctx_tsp` example.
"""

from __future__ import annotations

import shutil
import subprocess
from collections import deque
from typing import List, Optional, Sequence

import numpy as np


def tree_to_dot(
    tree,
    action_labels: Sequence[str],
    batch_index: int = 0,
    max_nodes: int = 64,
    title: Optional[str] = None,
) -> str:
    """Convert an `mctx.Tree` (one batch element) to GraphViz DOT text.

    Nodes show visit counts and value estimates; edges show the action taken,
    the transition reward, and the child's visit count. Traversal is
    breadth-first from the root, truncated at `max_nodes` so large trees stay
    readable.
    """
    node_visits = np.asarray(tree.node_visits[batch_index])
    node_values = np.asarray(tree.node_values[batch_index])
    children_index = np.asarray(tree.children_index[batch_index])
    children_visits = np.asarray(tree.children_visits[batch_index])
    children_rewards = np.asarray(tree.children_rewards[batch_index])

    root = int(tree.ROOT_INDEX)
    lines: List[str] = ["digraph search_tree {"]
    if title:
        lines.append(f'  label="{title}"; labelloc="t";')
    lines.append("  node [shape=box, fontsize=10];")
    lines.append("  edge [fontsize=9];")

    seen = {root}
    queue = deque([root])
    order: List[int] = []
    while queue and len(order) < max_nodes:
        i = queue.popleft()
        order.append(i)
        for a in range(children_index.shape[1]):
            child = int(children_index[i, a])
            if child >= 0 and child not in seen:
                seen.add(child)
                queue.append(child)

    included = set(order)
    for i in order:
        name = "root" if i == root else f"node {i}"
        lines.append(
            f'  n{i} [label="{name}\\n'
            f"visits: {int(node_visits[i])}\\n"
            f'value: {float(node_values[i]):.3f}"'
            f"{', style=filled, fillcolor=lightgrey' if i == root else ''}];"
        )
    for i in order:
        for a in range(children_index.shape[1]):
            child = int(children_index[i, a])
            if child < 0 or child not in included:
                continue
            label = action_labels[a] if a < len(action_labels) else f"a{a}"
            lines.append(
                f'  n{i} -> n{child} [label="{label}\\n'
                f"R: {float(children_rewards[i, a]):.3f}, "
                f'N: {int(children_visits[i, a])}"];'
            )
    lines.append("}")
    return "\n".join(lines)


def save_tree(
    tree,
    action_labels: Sequence[str],
    path: str,
    batch_index: int = 0,
    max_nodes: int = 64,
    title: Optional[str] = None,
) -> str:
    """Write the search tree to `path`.

    - `.dot` extension: writes DOT text directly.
    - `.png`/`.svg`/`.pdf`: renders via the graphviz `dot` binary when
      available; otherwise falls back to writing a `.dot` file next to the
      requested path.

    Returns the path that was actually written.
    """
    dot_text = tree_to_dot(
        tree, action_labels, batch_index=batch_index,
        max_nodes=max_nodes, title=title,
    )

    if path.endswith(".dot"):
        with open(path, "w") as f:
            f.write(dot_text)
        return path

    fmt = path.rsplit(".", 1)[-1].lower()
    if fmt in ("png", "svg", "pdf") and shutil.which("dot"):
        subprocess.run(
            ["dot", f"-T{fmt}", "-o", path],
            input=dot_text,
            text=True,
            check=True,
        )
        return path

    fallback = path.rsplit(".", 1)[0] + ".dot"
    with open(fallback, "w") as f:
        f.write(dot_text)
    print(
        f"note: graphviz `dot` binary not found (or unsupported format); "
        f"wrote DOT text to {fallback} instead"
    )
    return fallback
