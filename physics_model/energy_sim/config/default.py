"""Конфигурация по умолчанию."""
from __future__ import annotations

from energy_sim.config.config import Config


def default_config() -> Config:
    """Config(...) по умолчанию: 10 домов, год, зима."""
    return Config()
