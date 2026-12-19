"""Профили генерации и потребления; всё детерминировано по seed."""
from __future__ import annotations

import zlib

import numpy as np

from energy_sim.config.config import HOUSE_TYPES, SEASONS, Config

SEASON_DAYS = 365 / 4


def derive_seed(seed: int, house_id: int, component: str) -> list[int]:
    """Детерминированный seed-вектор (в отличие от hash(str), не зависит от PYTHONHASHSEED)."""
    return [int(seed), int(house_id), zlib.crc32(component.encode("utf-8"))]


def rng_for(seed: int, house_id: int, component: str) -> np.random.Generator:
    return np.random.default_rng(derive_seed(seed, house_id, component))


def season_multiplier(cfg: Config, multipliers: dict[str, float]) -> np.ndarray:
    """Множитель сезона на каждый шаг: сезон сменяется каждые 91.25 дня от start_season."""
    days = np.arange(cfg.n_steps) * cfg.dt_hours / 24.0
    start = SEASONS.index(cfg.start_season)
    idx = (start + (days // SEASON_DAYS).astype(int)) % len(SEASONS)
    return np.array([multipliers[s] for s in SEASONS])[idx]


def build_consumption_profile(cfg: Config, house_id: int) -> np.ndarray:
    """Потребление, кВт, длины n_steps."""
    c = cfg.consumption
    n = cfg.n_steps
    rng = rng_for(cfg.seed, house_id, "cons")
    scale = rng.uniform(*c.scale_kw_range)
    shape = np.asarray(c.daily_shape, dtype=float)
    shape = shape / shape.mean()
    hours = (np.arange(n) * cfg.dt_hours) % 24.0
    base = shape[hours.astype(int) % 24]
    noise = np.maximum(0.0, 1.0 + rng.normal(0.0, c.noise_std, n))
    profile = scale * season_multiplier(cfg, c.season_multiplier) * base * noise

    starts = rng.random(n) < c.event_prob_per_step
    durations = rng.integers(c.event_duration_steps[0], c.event_duration_steps[1] + 1, size=n)
    amplitudes = c.event_extra_kw * rng.uniform(0.5, 1.5, size=n)
    for i in np.flatnonzero(starts):
        profile[i:i + durations[i]] += amplitudes[i]
    return profile


def build_generation_profile(cfg: Config, house_id: int, has_panel: bool) -> np.ndarray:
    """Генерация, кВт: колокол между рассветом и закатом, 0 ночью и без панели."""
    n = cfg.n_steps
    if not has_panel:
        return np.zeros(n)
    g = cfg.generation
    rng = rng_for(cfg.seed, house_id, "gen")
    peak = rng.uniform(*g.peak_kw_range)
    h_mid = ((np.arange(n) + 0.5) * cfg.dt_hours) % 24.0
    daylight = (h_mid >= g.sunrise_hour) & (h_mid < g.sunset_hour)
    bell = np.where(daylight, np.sin(np.pi * (h_mid - g.sunrise_hour) / (g.sunset_hour - g.sunrise_hour)), 0.0)
    cloud = np.clip(1.0 - np.abs(rng.normal(0.0, g.cloud_std, n)), 0.0, 1.0)
    return peak * season_multiplier(cfg, g.season_multiplier) * bell * cloud


def assign_house_types(cfg: Config) -> list[str]:
    """Типы домов по house_mix (метод наибольших остатков), порядок перемешан по seed."""
    n = cfg.n_houses
    quotas = [cfg.house_mix[t] * n for t in HOUSE_TYPES]
    counts = [int(q) for q in quotas]
    order = sorted(range(len(HOUSE_TYPES)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for i in order[: n - sum(counts)]:
        counts[i] += 1
    types = [t for t, k in zip(HOUSE_TYPES, counts) for _ in range(k)]
    rng_for(cfg.seed, 0, "mix").shuffle(types)
    return types
