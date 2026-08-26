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

## Setup

Requires Python ≥ 3.10 and `seq`/`wc` (coreutils). `rg` (ripgrep) is used if
available, otherwise plain `grep`.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

## Usage

```sh
# Default: [1, 10,000,000] split into 1-million chunks
mctx-seq

# Smaller/faster demo: [1, 100,000] in 10,000 chunks, more simulations
mctx-seq --total 100000 --interval 10000 --simulations 512

# Make execution time more expensive (in zero-line equivalents per second)
mctx-seq --time-cost 50000

# Sharpen prioritization (lower discount = earlier rewards matter more)
mctx-seq --discount 0.5
```

Or without installing: `python -m mctx_seq.main ...` (with deps installed).

Example output:

```
Measuring 10 ranges (interval=10,000):
  seq 1 10000              zeros=     2,620  time=0.012s
  seq 10001 20000          zeros=     3,439  time=0.011s
  ...

Priority ranking (best first):
  #  range                         zeros     time   net reward   weight  visits
---------------------------------------------------------------------------
  1  seq 10001 20000               3,439   0.011s      3,428.0    0.402      98
  2  seq 20001 30000               3,439   0.012s      3,427.1    0.331      81
  ...
```

## Project layout

| File | Purpose |
|------|---------|
| `mctx_seq/measure.py` | Runs the `seq \| rg 0 \| wc -l` pipelines and times them |
| `mctx_seq/search.py`  | Table-driven `recurrent_fn` + Gumbel-MuZero search over ranges |
| `mctx_seq/main.py`    | CLI gluing measurement and search together |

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
- The improved policy (`action_weights`) and root visit counts show which
  ranges the search prioritizes.

In a real application, the reward table would be replaced by learned
value/prior networks, and the embedding by a latent state.
