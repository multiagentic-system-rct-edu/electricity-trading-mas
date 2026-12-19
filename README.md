# electricity-trading-mas

A multi-agent simulation of a local energy market: 10–30 houses, some with solar
panels and batteries, trade surplus energy with each other in a double auction
instead of only with the grid. This package is the environment: houses, weather,
grid tariff, feeder lines with capacity limits, and the market. Strategies plug in.

The physical model, step order and assumptions are described in
[docs/physical-model.md](docs/physical-model.md), the market mechanisms (periodic and
continuous double auction, two-stage day-ahead + intraday) in [docs/market.md](docs/market.md),
the house strategies (truthful, greedy, adaptive, Q-learning, Roth–Erev) in
[docs/strategies.md](docs/strategies.md), metrics and experiments in
[docs/metrics.md](docs/metrics.md) (all in Russian).

## Requirements

Python 3.12, [uv](https://docs.astral.sh/uv/), about 1 GB of disk space.

## Install

```sh
uv sync
```

## Run

```sh
uv run lem-sim
uv run lem-sim --config configs/default.yaml --set houses.count=30 --set weather.scenario=overcast
```

Watch a run live, or replay a finished run folder:

```sh
uv run lem-sim --view
uv run lem-sim --replay results/<run_id>
```

The viewer (UI in Russian) shows the feeder with line loading, a card for the
clicked house, and charts of the run so far: microgrid energy, prices, and the
selected house.
Keys: space pause/play, right arrow one step, 1/2/3 play 1/2/10 steps per frame.
With `--view`, only the steps watched before closing the window are written.

Strategies and learning:

```sh
uv run lem-sim --set 'strategies=[{name: truthful, share: 0.5}, {name: q_learning, share: 0.5}]' --set run.train_days=14
```

With `run.train_days`, learners first train over the days before `run.start`; the training
log goes to `results/<run_id>/train/`.

`--set key.path=value` overrides any setting in the config (list items by index,
e.g. `houses.types.0.share=0.5`). Settings are documented in `configs/default.yaml`.

## Output

Each run writes to `results/<run_id>/`:

| File | One row per |
|---|---|
| `houses.csv` | house and step: load, PV, curtailment, battery, order, fill, day-ahead position, grid exchange, money |
| `market.csv` | step and market stage: clearing prices, volume, volume cut by line limits, order counts |
| `lines.csv` | line and step: flow, capacity, curtailment, trade use |
| `trades.csv` | trade: stage, parties, cleared and final quantity, prices |
| `network.csv` | node of the feeder, with layout coordinates |
| `config.yaml` | the full config used; rerun with `--config` |

## Experiments

A sweep runs every combination of its settings over seeds, plus a grid-only run on the same
seeds as the baseline for savings. `experiments/sweeps/mvp.yaml` compares the periodic and
continuous double auction, with and without the day-ahead stage, for every strategy and a
mixed population, on 10, 20 and 30 houses, 10 seeds each:

```sh
uv run python experiments/run.py experiments/sweeps/mvp.yaml   # --jobs N, default all cores
uv run python experiments/stats.py results/mvp                 # mean, std, 95 % CI, t-tests
uv run python experiments/plot.py results/mvp                  # results/mvp/plots/*.png
uv run python experiments/bench_clearing.py                    # clearing time by order count
```

`experiments/sweeps/scalability.yaml` measures step time on up to 100 houses. Output files
and metrics are described in [docs/metrics.md](docs/metrics.md).

## Tests and checks

```sh
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

## Licence

MIT, see `LICENSE`.
