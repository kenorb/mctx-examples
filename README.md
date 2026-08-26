# mctx-seq-example

An example project showing how to use [DeepMind's `mctx`](https://github.com/google-deepmind/mctx)
(JAX-native Monte Carlo Tree Search, MuZero/Gumbel-MuZero style) to prioritize
shell jobs by **reward vs. cost**.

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

## Setup

Requires Python ≥ 3.10 and `seq`/`wc` (coreutils). `rg` (ripgrep) is used if
available, otherwise plain `grep`.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

To run the test suite:

```sh
pytest
```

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

Or without installing: `python -m mctx_seq.main ...` (with deps installed).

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

## Project layout

| File | Purpose |
|------|---------|
| `mctx_seq/measure.py`    | Runs the `seq \| rg 0 \| wc -l` pipelines and times them |
| `mctx_seq/search.py`     | Table-driven `recurrent_fn` + Gumbel-MuZero search over ranges |
| `mctx_seq/sequential.py` | Follow-up loop: execute → record → re-estimate → re-plan |
| `mctx_seq/store.py`      | SQLite persistence (`runs`, `measurements` tables) |
| `mctx_seq/main.py`       | CLI with `plan`, `run`, and `report` subcommands |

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
value/prior networks, and the embedding by a latent state.
