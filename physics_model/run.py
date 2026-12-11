"""CLI: быстрый прогон в CSV или интерактивный просмотрщик.

  python run.py --config config/default.yaml            # прогон -> CSV
  python run.py --config config/default.yaml --view     # просмотрщик
  python run.py --replay output/sim_log.csv             # проиграть готовый CSV
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from energy_sim.config.config import Config, ConfigError
from energy_sim.logging.csv_logger import CSVLogger
from energy_sim.physics.simulation import PhysicalModel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Физическая модель микросети")
    p.add_argument("--config", help="путь к YAML (по умолчанию — Config() из кода)")
    p.add_argument("--seed", type=int)
    p.add_argument("--n-steps", type=int)
    p.add_argument("--out", help="путь к выходному CSV")
    p.add_argument("--view", action="store_true", help="интерактивный просмотрщик")
    p.add_argument("--replay", help="проиграть готовый CSV в просмотрщике")
    return p.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config.from_yaml(args.config) if args.config else Config()
    changes = {}
    if args.seed is not None:
        changes["seed"] = args.seed
    if args.n_steps is not None:
        changes["n_steps"] = args.n_steps
    if args.out:
        cfg = dataclasses.replace(cfg, logging=dataclasses.replace(cfg.logging, path=args.out))
    return dataclasses.replace(cfg, **changes) if changes else cfg  # replace перезапускает валидацию


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = build_config(args)
    except (ConfigError, FileNotFoundError) as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        return 2

    if args.replay:
        from energy_sim.viz.viewer import replay
        replay(args.replay, cfg.viz).show()
        return 0

    model = PhysicalModel(cfg)
    if args.view:
        from energy_sim.viz.viewer import ModelSource, Viewer
        logger = CSVLogger(cfg.logging.path) if cfg.logging.enabled else None
        model.attach_logger(logger)
        try:
            Viewer(ModelSource(model), cfg.viz).show()
        finally:
            if logger:
                logger.close()
        return 0

    model.run()
    if cfg.logging.enabled:
        print(f"Готово: {cfg.n_steps} шагов, {cfg.n_houses} домов -> {Path(cfg.logging.path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
