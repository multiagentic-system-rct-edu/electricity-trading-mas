"""Command line entry point: ``lem-sim``."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from pydantic import ValidationError

from electricity_trading_mas.config import load_config
from electricity_trading_mas.model import EnergyMarketModel
from electricity_trading_mas.network import network_frame


def main(argv: Sequence[str] | None = None) -> int:
    """Run one simulation and write its logs, network and config."""
    p = argparse.ArgumentParser(prog="lem-sim", description=__doc__)
    p.add_argument("--config", type=Path, help="YAML config (default: built-in)")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a setting, e.g. houses.count=30 (repeatable)",
    )
    args = p.parse_args(argv)
    try:
        cfg = load_config(args.config, args.set)
    except (ValidationError, ValueError, KeyError, IndexError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    model = EnergyMarketModel(cfg)
    log = model.run()
    if cfg.output.write_csv:
        out = cfg.output.dir / log.run_id
        log.write(out)
        network_frame(model.network).to_csv(out / "network.csv", index=False)
        resolved = cfg.model_dump(mode="json")
        resolved["output"]["run_id"] = log.run_id
        (out / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
        print(out)
    return 0
