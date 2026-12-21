"""Command line entry point: ``lem-sim``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import ValidationError

from electricity_trading_mas.config import load_config
from electricity_trading_mas.physics.network import network_frame
from electricity_trading_mas.simulation.model import EnergyMarketModel
from electricity_trading_mas.simulation.training import pretrain


def main(argv: Sequence[str] | None = None) -> int:
    """Train learners if ``run.train_days`` > 0, run, write logs, network and config.

    With ``--view`` only the steps watched before closing the window are written.
    """
    p = argparse.ArgumentParser(prog="lem-sim", description=__doc__)
    p.add_argument("--config", type=Path, help="YAML config (default: built-in)")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a setting, e.g. houses.count=30 (repeatable)",
    )
    p.add_argument("--view", action="store_true", help="watch the run live")
    p.add_argument("--replay", type=Path, metavar="RUN_DIR", help="replay a run folder")
    args = p.parse_args(argv)
    if args.replay:
        from electricity_trading_mas.analytics.viewer import ReplaySource, Viewer

        Viewer(ReplaySource(args.replay)).show()
        return 0
    try:
        cfg = load_config(args.config, args.set)
    except (ValidationError, ValueError, KeyError, IndexError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    learned, train_log = pretrain(cfg)
    model = EnergyMarketModel(cfg, learned)
    if args.view:
        from electricity_trading_mas.analytics.viewer import LiveSource, Viewer

        Viewer(LiveSource(model)).show()
    log = model.log if args.view else model.run()
    if cfg.output.write_csv:
        out = cfg.output.dir / log.run_id
        log.write(out)
        if train_log is not None:
            train_log.write(out / "train")
        network_frame(model.network).to_csv(out / "network.csv", index=False)
        resolved = cfg.model_dump(mode="json")
        resolved["output"]["run_id"] = log.run_id
        (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
        print(out)
    return 0
