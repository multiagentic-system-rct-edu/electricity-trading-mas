"""Aggregate a sweep's runs over seeds and compare configs.

``uv run python experiments/stats.py results/mvp`` writes ``summary.csv`` (mean, std,
95 % CI per config and metric), ``strategies.csv`` (per-house results by strategy)
and ``compare_<axis>.csv`` (each value of an axis against its first value).
"""

import argparse
import warnings
from pathlib import Path

import pandas as pd
import yaml

from electricity_trading_mas.analytics.stats import compare, summarize

METRICS = [
    "savings", "welfare", "local_volume_kwh", "day_ahead_volume_kwh",
    "self_sufficiency", "grid_import_kwh", "peak_import_kwh", "peak_export_kwh",
    "overload_steps", "curtailed_kwh", "trade_cut_kwh", "price_mean", "price_std",
    "step_seconds",
]  # fmt: skip

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("result_dir", type=Path)
out = p.parse_args().result_dir
# Equal samples (e.g. greedy = truthful when alone) give no p-value; fine.
warnings.filterwarnings("ignore", "Precision loss", RuntimeWarning)
axes = list(yaml.safe_load((out / "sweep.yaml").read_text()).get("grid", {}))
m = pd.read_csv(out / "metrics.csv", keep_default_na=False, na_values=[""])
summarize(m, axes, METRICS).to_csv(out / "summary.csv", index=False)

h = pd.read_csv(out / "houses.csv", keep_default_na=False, na_values=[""])
per_run = h.groupby([*axes, "seed", "strategy"], as_index=False)[
    ["savings", "local_gain", "net_cost"]
].mean()
summarize(per_run, [*axes, "strategy"], ["savings", "local_gain", "net_cost"]).to_csv(
    out / "strategies.csv", index=False
)
for axis in [a for a in axes if a != "houses.count"]:  # totals differ by size
    if m[axis].nunique() > 1:
        others = [a for a in axes if a != axis]
        compare(m, axis, others, METRICS).to_csv(
            out / f"compare_{axis}.csv", index=False
        )
print(out)
