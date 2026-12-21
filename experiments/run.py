"""Run a sweep: ``uv run python experiments/run.py experiments/sweeps/mvp.yaml``."""

import argparse
import os
from pathlib import Path

from electricity_trading_mas.analytics.experiments import run_sweep

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("sweep", type=Path)
p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
p.add_argument("--out", type=Path, default=Path("results"))
args = p.parse_args()
print(run_sweep(args.sweep, args.out, args.jobs))
