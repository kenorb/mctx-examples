# mctx-example

Example projects showing how to use [DeepMind's `mctx`](https://github.com/google-deepmind/mctx)
(JAX-native Monte Carlo Tree Search, MuZero/Gumbel-MuZero style):

| Example | CLI | What it demonstrates |
|---|---|---|
| **mctx-seq** | `mctx-seq` | Prioritizing shell jobs by measured reward vs. cost, with SQLite history and sequential re-planning |
| **mctx-tsp** | `mctx-tsp` | Traveling Salesman route planning — the combinatorial-optimization sibling of mctx-seq (same bitmask-state trick) |
| **mctx-maze** | `mctx-maze` | AlphaZero-style learning: a policy/value network trained *from search results* on procedural mazes |

All examples share a search-tree visualizer (`mctx_seq/viz.py`) that exports
GraphViz DOT (and renders PNG/SVG when graphviz is installed).

**Contents:**
[Setup](#setup) · [Quick start](#quick-start) · [Tests](#running-the-tests) ·
[mctx-seq](#mctx-seq) · [mctx-tsp](#mctx-tsp) · [mctx-maze](#mctx-maze) ·
[Visualization](#search-tree-visualization) ·
[Official examples](#comparison-with-the-official-mctx-examples) ·
[Layout](#project-layout)

## Requirements

- Python ≥ 3.10
- `seq` / `wc` (coreutils — preinstalled on Linux/macOS); `rg` (ripgrep) is
  used if available, otherwise plain `grep`
- Optional: graphviz (`dot` binary) for rendering search trees as PNG/SVG

## Setup

### Option A — [`uv`](https://docs.astral.sh/uv/) (recommended)

```sh
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

> Note: `uv`-created venvs do **not** contain `pip` — that's normal. Use
> `uv pip install ...` for any further installs; a bare `pip install` would
> fall through to the system Python and fail with
> `error: externally-managed-environment`.

### Option B — standard `venv` + `pip`

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

> On Debian/Ubuntu, `python3 -m venv` requires the venv package first:
> `sudo apt install python3.12-venv` (match your Python version). If venv
> creation fails halfway, remove the broken directory (`rm -rf .venv`)
> before retrying.

### Running commands

Either activate the venv once (`. .venv/bin/activate`) and use the bare
command names (`mctx-seq`, `mctx-tsp`, `mctx-maze`, `pytest`), or prefix
everything with `.venv/bin/` — both forms are equivalent:

```sh
.venv/bin/mctx-seq plan        # without activation
mctx-seq plan                  # with activation
python -m mctx_seq.main plan   # module form also works
```

The usage examples below assume an activated venv.

## Quick start

```sh
# 1. Shell-job scheduler: measure ranges, rank, run sequentially, inspect
mctx-seq plan --total 100000 --interval 10000
mctx-seq run  --total 100000 --interval 10000 --steps 3
mctx-seq report

# 2. TSP: finds the optimal 8-city tour, beats nearest-neighbor by ~12%
mctx-tsp --cities 8

# 3. Maze: AlphaZero loop converges to the optimal path (~1 min on CPU)
mctx-maze --size 5 --episodes 100

# Bonus: export a search tree to GraphViz DOT
mctx-seq plan --total 50000 --interval 10000 --render tree.dot
```

## Running the tests

```sh
pytest        # all ~37 tests, ~20 s on CPU
pytest -v     # verbose, per-test names
```

The suite covers the measurement pipeline, SQLite store, search ranking and
action masking, the sequential re-planning loop, the CLIs (via subprocess),
TSP tour validity/optimality bounds, maze generation invariants, a training
smoke test, and the DOT exporter.

---

# mctx-seq

Prioritize shell jobs by **reward vs. cost**.

## The task

Each job counts lines containing a `0` digit within a numeric range:

```sh
$ seq 10000 | rg 0 | wc -l
2620
$ seq 10000 20000 | rg 0 | wc -l
3440
```

Both commands take roughly the same effort, but the second yields more zeros —
so it should be prioritized. This project:

1. Splits `[1, TOTAL]` into ranges of `INTERVAL` (e.g. every 1 million).
2. Executes `seq START END | rg 0 | wc -l` for each range, **measuring both
   the zero-line count (reward) and wall-clock time (cost)**.
3. Builds an mctx search tree where:
   - **state** = bitmask of already-executed ranges,
   - **action** = which range to execute next,
   - **reward** = `zero_lines − time_cost × seconds`,
   - repeated ranges are masked out; the episode ends when all ranges ran.
4. Runs `mctx.gumbel_muzero_policy` and reports the priority ranking, action
   weights, and root visit counts.

Besides one-shot planning (`plan`), there is a **sequential follow-up mode**
(`run`) that executes ranges one at a time in the recommended order,
re-measuring and re-planning after each step, with all results persisted to
SQLite so later sessions pick up where previous ones left off.

## Usage

There are three subcommands. All measurements are persisted to a SQLite
database (`db/results.sqlite` by default, override with `--db PATH`).

### `plan` — measure everything once, rank with one search

```sh
# Default: [1, 10,000,000] split into 1-million chunks
mctx-seq plan

# Smaller/faster demo: [1, 100,000] in 10,000 chunks, more simulations
mctx-seq plan --total 100000 --interval 10000 --simulations 512

# Make execution time more expensive (in zero-line equivalents per second)
mctx-seq plan --time-cost 50000

# Sharpen prioritization (lower discount = earlier rewards matter more)
mctx-seq plan --discount 0.5

# Export the search tree for inspection (.dot always works;
# .png/.svg additionally need the graphviz `dot` binary installed)
mctx-seq plan --render tree.dot
mctx-seq plan --render tree.png
```

### `run` — sequential follow-up mode (execute → re-measure → re-plan)

Instead of measuring everything up front, this mode interleaves planning and
execution. Each iteration:

1. **Estimate** the reward of every remaining range (see sources below).
2. **Plan**: run the mctx search over the remaining ranges only
   (already-executed ranges are masked out via `executed_mask`).
3. **Execute** the top-ranked range for real: `seq START END | rg 0 | wc -l`,
   timed.
4. **Record** the measurement in SQLite and fold it back into the estimates.
5. Repeat until all ranges ran (or `--steps N` is reached).

```mermaid
flowchart TD
    H[(SQLite history)] --> E[Estimate rewards of remaining ranges]
    E --> P[mctx search over remaining ranges]
    P --> X[Execute top pick: seq range, rg 0, wc -l]
    X --> R[Record zeros + time]
    R --> H
    R --> D{Ranges left and steps remaining?}
    D -- yes --> E
    D -- no --> S[Print execution order and totals]
```

```sh
# Execute all ranges, re-planning between each
mctx-seq run --total 100000 --interval 10000

# Only execute the 3 most promising ranges this session
mctx-seq run --total 100000 --interval 10000 --steps 3

# Use a dedicated database for this experiment
mctx-seq --db db/experiment.sqlite run --total 100000 --interval 10000
```

At each step the planner's reward estimates come from, in order of trust:

1. measurements taken earlier in this session,
2. per-range averages stored in the SQLite database from previous runs,
3. for never-measured ranges, a prediction extrapolated from the observed
   zeros-per-line and seconds-per-line rates so far.

Because estimates are refreshed after every execution, the plan can change
mid-session as real measurements replace predictions. The first session
explores (all estimates are predictions); follow-up sessions exploit the
accumulated history — e.g. once `seq 1 10000` has been measured and found to
yield fewer zeros, later sessions deprioritize it immediately. The per-step
report labels each pick with its estimate source (`predicted` vs `history`)
and shows estimated vs. actual net reward, so you can watch the model
calibrate itself.

### `report` — inspect the accumulated database

```sh
mctx-seq report
```

Prints per-range averages (sample counts, zeros, time) and recent runs.

Example `run` output:

```
Sequential mode: 10 ranges (interval=10,000), re-planning after each execution.
Loaded history from db/results.sqlite: 14 measurement(s), 10/10 of this session's ranges known.

Step 1/3: mctx picks `seq 60001 70000` (est. 3,439 zeros, 0.003s, net 3,435.9; from history)
  measured: 3,439 zeros in 0.003s (net 3,435.7)
...

Execution order (as scheduled by mctx):
step  range                        est. net   actual net        zeros     time  source
--------------------------------------------------------------------------------------
   1  seq 60001 70000               3,435.9      3,435.7        3,439   0.003s  history
   2  seq 20001 30000               3,436.3      3,436.4        3,439   0.003s  history
...
Totals: 10,317 zero-lines in 0.008s | discounted return: 7,525.1
```

## How it maps onto mctx

`mctx` expects a MuZero-style *dynamics model* rather than classic random
rollouts. Here the model is a deterministic table:

- `recurrent_fn(params, rng, action, embedding)` looks up the measured reward
  for the chosen range, flips its bit in the state bitmask, masks
  already-executed actions with `-1e9` prior logits, and returns a crude value
  estimate (mean reward of remaining ranges).
- Rewards are normalized by their max absolute value so the search behaves the
  same whether counts are in the thousands or millions.
- A per-step discount `< 1` makes rewards collected earlier worth more. This
  is what turns "run every range eventually" into an actual *prioritization*
  problem — with no discount every ordering has the same total return.
- In `run` mode the search is re-invoked after every execution with an
  `executed_mask` (already-run ranges are masked at the root), so each step
  plans only over the remainder using the freshest estimates.
- The state bitmask is an `int32`, so at most 31 ranges are supported; use a
  larger `--interval` for bigger totals.
- The improved policy (`action_weights`) and root visit counts show which
  ranges the search prioritizes.

In a real application, the reward table would be replaced by learned
value/prior networks, and the embedding by a latent state — exactly what the
`mctx-maze` example below demonstrates.

---

# mctx-tsp

Traveling Salesman route planning — the formal sibling of `mctx-seq`:

* **state** = `(current city, visited-cities bitmask)` pytree embedding,
* **action** = which city to travel to next,
* **reward** = negative travel distance (plus the closing edge back to the
  start on the final leg, so the full cycle length is optimized),
* **no discount** — unlike the `seq` scheduler, the total here genuinely
  depends on the order, so ordering matters without any discounting.

The tour is built with one Gumbel-MuZero search per leg, and compared
against a nearest-neighbor baseline and (for ≤ 10 cities) the brute-force
optimum:

```sh
mctx-tsp --cities 8 --simulations 256
mctx-tsp --cities 12 --seed 7
mctx-tsp --cities 8 --render tsp_tree.dot   # first decision's search tree
```

Example output (8 cities, seed 42):

```
mctx tour:             0 -> 4 -> 1 -> 6 -> 7 -> 2 -> 3 -> 5 -> 0
  length: 2.7723
nearest-neighbor tour: 0 -> 3 -> 5 -> 4 -> 1 -> 6 -> 7 -> 2 -> 0
  length: 3.1576
optimal tour:          0 -> 4 -> 1 -> 6 -> 7 -> 2 -> 3 -> 5 -> 0
  length: 2.7723

mctx is 0.00% above the optimum and 12.20% shorter than nearest-neighbor.
```

---

# mctx-maze

AlphaZero-style learning on procedural mazes (inspired by
[kenjyoung/mctx_learning_demo](https://github.com/kenjyoung/mctx_learning_demo)).
This is the "bridge" example: dynamics stay exact and table-driven (like
`mctx-seq`), but the priors and values now come from a small policy/value
network — pure JAX, no haiku/flax — trained from the search's own results:

```
search (mctx) → improved policy targets → train net → better search → ...
```

* Mazes are carved with randomized DFS (every cell reachable); dynamics are
  distilled into a `transitions[cell, action] → next_cell` table.
* Each move runs `gumbel_muzero_policy`; the returned `action_weights` are
  the policy targets, discounted Monte-Carlo returns are the value targets.
* A one-hidden-layer MLP (`mctx_maze/net.py`, with a hand-rolled Adam) maps
  one-hot cell → policy logits + value.

```sh
mctx-maze --size 5 --episodes 100
mctx-maze --size 6 --episodes 200 --simulations 32
```

Example run (5x5 maze, seed 42, optimal path 16 steps):

```
  episode   10: avg steps  100.0 | avg return  -7.990 | solve rate    0% | loss 3.2606
  episode   50: avg steps   39.3 | avg return  -1.195 | solve rate   80% | loss 0.8724
  episode  100: avg steps   16.0 | avg return   0.200 | solve rate  100% | loss 0.0389

Evaluation (greedy rollouts with the trained network):
  network only:   solved in 16 steps (optimal: 16)
  network+search: solved in 16 steps (optimal: 16)
```

By the end, the *network alone* (no search at all) walks the optimal path —
the knowledge produced by tree search has been distilled into the net.

Note: some seeds generate serpentine mazes where random exploration rarely
finds the goal within the default step budget; raise `--max-steps` and
`--episodes` for those.

---

# Search-tree visualization

`mctx_seq/viz.py` converts any `mctx.Tree` into GraphViz DOT text — nodes
show visit counts and values, edges show actions, rewards, and child visits
(ported in spirit from mctx's `examples/visualization_demo.py`, but with no
pygraphviz dependency).

* `--render out.dot` — always works, view online (e.g. GraphvizOnline) or
  with any dot viewer.
* `--render out.png` / `.svg` / `.pdf` — rendered via the `dot` binary when
  graphviz is installed; otherwise falls back to writing `.dot` (with a
  note, never an error).

Available on `mctx-seq plan --render` and `mctx-tsp --render`.

## Exporting a `.dot` file (no extra dependencies)

```sh
# Via the CLIs
mctx-tsp --cities 6 --render tree.dot
mctx-seq plan --total 50000 --interval 10000 --render tree.dot

# Or programmatically
python -c "
from mctx_seq.measure import RangeStats
from mctx_seq.search import run_search
from mctx_seq.viz import save_tree

stats = [RangeStats(1, 100, 10, 0.01), RangeStats(101, 200, 19, 0.01)]
result = run_search(stats, num_simulations=16, seed=0)
save_tree(result.tree, [s.label for s in stats], 'tree.dot')
"
```

## Rendering to `.png` / `.svg`

Install graphviz first:

```sh
sudo apt install graphviz     # Debian/Ubuntu
brew install graphviz         # macOS
```

Then either request the image format directly, or convert an existing
`.dot` file:

```sh
mctx-tsp --cities 6 --render tree.png    # rendered directly

dot -Tpng tree.dot -o tree.png           # convert an existing .dot
dot -Tsvg tree.dot -o tree.svg           # svg scales better for big trees
```

## Viewing without installing anything

Paste the `.dot` file contents into an online renderer such as
[GraphvizOnline](https://dreampuf.github.io/GraphvizOnline/) or
[edotor.net](https://edotor.net) — the exported text is standard DOT and
renders as-is.

## Reading the tree

Nodes show visit counts and value estimates (the root is shaded); edges show
the action label, the transition reward `R`, and the child's visit count
`N`. Well-masked invalid actions are easy to spot: re-picking an
already-executed range shows up as `R: -1.000` edges deeper in the tree.

Note: generated `.dot`/`.png`/`.svg` files are gitignored; use
`git add -f` (or a `!` negation rule in `.gitignore`) if you want to commit
a rendered tree.

---

# Comparison with the official mctx examples

The mctx repo ships two official demos —
[`visualization_demo.py`](https://github.com/google-deepmind/mctx/blob/main/examples/visualization_demo.py)
(a table-driven toy environment rendered with pygraphviz) and
[`policy_improvement_demo.py`](https://github.com/google-deepmind/mctx/blob/main/examples/policy_improvement_demo.py)
(demonstrating Gumbel MuZero's policy-improvement guarantee on a random
bandit). This project follows the same core patterns: table-driven
`recurrent_fn` dynamics (like the visualization demo's
`transition_matrix[s, a]` / `rewards[s, a]` tables) and
`gumbel_muzero_policy` as the search entry point. Our DOT exporter
(`mctx_seq/viz.py`) is deliberately dependency-free where the official demo
hard-requires pygraphviz.

## Recommended reuses (not yet implemented)

Ideas from the official examples that would improve this project, kept here
as a to-do list:

1. **`tree.summary()`** — mctx's built-in root-statistics extractor returns
   `visit_counts`, `visit_probs`, `value`, and `qvalues` in one call. It
   could replace the manual `tree.children_visits[0, Tree.ROOT_INDEX]`
   indexing in `mctx_seq/search.py`, and the Q-values (the principled
   per-action value estimate, unaffected by exploration noise at the root)
   could be added as a column in the `plan` ranking table.

2. **Richer tree annotations** — the official demo labels edges with
   Q-values (`tree.qvalues(node_index)`) and prior probabilities
   (`softmax(children_prior_logits)`), and nodes with reward and discount.
   Adding these to `mctx_seq/viz.py` would match its info density.

3. **Explicit `qtransform`** — the policy-improvement demo passes
   `qtransform_completed_by_mix_value(use_mixed_value=False)` when the root
   value is exactly known rather than estimated. Our table-driven rewards
   make root values exact, so mctx-seq and mctx-tsp qualify; the default
   (mixed value) is meant for noisy learned value functions like mctx-maze's.

4. **Policy-improvement test** — the demo verifies that the search-selected
   action beats the prior policy's action *under the same Gumbel noise*
   (via `tree.extra_data.root_gumbel`). Porting this as a test would give a
   stronger correctness guarantee than our fixed-ranking assertions: it
   checks the improvement property itself, not one seed's outcome.

5. **Optimistic initial values** — the visualization demo initializes values
   above any reachable return ("to encourage exploration"). Could be worth
   experimenting with in mctx-seq's `run` mode, where unmeasured ranges
   currently get neutral mean-based estimates.

Consciously *not* adopted: `absl` flags (argparse suffices), `pygraphviz`
(our text-based DOT export with optional `dot` rendering is more portable),
and `chex` shape assertions (fine for a library, an extra dependency for a
demo).

---

# Project layout

| File | Purpose |
|------|---------|
| `mctx_seq/measure.py`    | Runs the `seq \| rg 0 \| wc -l` pipelines and times them |
| `mctx_seq/search.py`     | Table-driven `recurrent_fn` + Gumbel-MuZero search over ranges |
| `mctx_seq/sequential.py` | Follow-up loop: execute → record → re-estimate → re-plan |
| `mctx_seq/store.py`      | SQLite persistence (`runs`, `measurements` tables) |
| `mctx_seq/main.py`       | mctx-seq CLI with `plan`, `run`, and `report` subcommands |
| `mctx_seq/viz.py`        | mctx.Tree → GraphViz DOT export (shared by all examples) |
| `mctx_tsp/tsp.py`        | TSP setup + nearest-neighbor and brute-force baselines |
| `mctx_tsp/search.py`     | Per-leg Gumbel-MuZero tour planning (pytree embedding) |
| `mctx_tsp/main.py`       | mctx-tsp CLI |
| `mctx_maze/env.py`       | Randomized-DFS maze generation + exact transition table |
| `mctx_maze/net.py`       | Pure-JAX policy/value MLP + hand-rolled Adam |
| `mctx_maze/train.py`     | AlphaZero loop: search targets → network training |
| `mctx_maze/main.py`      | mctx-maze CLI |
| `tests/`                 | pytest suite covering all of the above |
| `db/`                    | SQLite databases (gitignored) |
