"""Конфигурация симуляции: dataclass'ы, ручная валидация, загрузка из YAML."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Season = Literal["winter", "spring", "summer", "autumn"]
SEASONS: tuple[str, ...] = ("winter", "spring", "summer", "autumn")
HOUSE_TYPES: tuple[str, ...] = ("consumer", "prosumer_no_battery", "prosumer_with_battery")

# Суточный профиль потребления (24 значения, нормируется к среднему 1):
# ночной минимум, пик 7-9, дневное плато, вечерний пик 18-22.
DEFAULT_DAILY_SHAPE: tuple[float, ...] = (
    0.50, 0.45, 0.42, 0.42, 0.45, 0.60,   # 00-05
    0.90, 1.40, 1.55, 1.15, 0.95, 0.90,   # 06-11
    0.95, 0.90, 0.85, 0.85, 0.95, 1.20,   # 12-17
    1.60, 1.80, 1.85, 1.65, 1.25, 0.80,   # 18-23
)


class ConfigError(ValueError):
    """Ошибка конфигурации; в тексте всегда указано проблемное поле."""

    def __init__(self, field_name: str, message: str) -> None:
        super().__init__(f"{field_name}: {message}")
        self.field_name = field_name


def _season_mult(winter: float, spring: float, summer: float, autumn: float) -> dict[str, float]:
    return {"winter": winter, "spring": spring, "summer": summer, "autumn": autumn}


@dataclass
class ConsumptionConfig:
    scale_kw_range: tuple[float, float] = (0.5, 1.5)   # средняя нагрузка дома, кВт
    daily_shape: tuple[float, ...] = DEFAULT_DAILY_SHAPE
    season_multiplier: dict[str, float] = field(
        default_factory=lambda: _season_mult(1.25, 1.0, 0.85, 1.05))
    noise_std: float = 0.10                            # мультипликативный шум
    event_prob_per_step: float = 0.005                 # «забыл выключить свет»
    event_duration_steps: tuple[int, int] = (1, 4)
    event_extra_kw: float = 1.5


@dataclass
class GenerationConfig:
    peak_kw_range: tuple[float, float] = (2.0, 5.0)    # пик панелей дома, кВт
    season_multiplier: dict[str, float] = field(
        default_factory=lambda: _season_mult(0.35, 0.75, 1.0, 0.55))
    cloud_std: float = 0.25                            # шум облачности
    sunrise_hour: float = 6.0
    sunset_hour: float = 18.0


@dataclass
class BatteryConfig:
    capacity_kwh: float = 10.0
    power_limit_kw: float = 5.0
    round_trip_efficiency: float = 0.90                # η = sqrt(round_trip)
    self_discharge_per_hour: float = 0.0005            # soc *= (1 - sd*dt)
    soc_min_frac: float = 0.10
    soc_max_frac: float = 0.95
    initial_soc_frac: float = 0.50


@dataclass
class GridConfig:
    retail_price: float = 0.30                         # цена покупки у сети, за кВт·ч
    feed_in_price: float = 0.08                        # цена продажи в сеть, за кВт·ч


@dataclass
class LineLimitsConfig:
    house_import_kw: float = 15.0
    house_export_kw: float = 15.0
    transformer_kw: float | None = None                # None -> n_houses * house_import_kw / 2
    overload_rule: Literal["reject", "curtail"] = "curtail"


@dataclass
class BudgetConfig:
    initial_budget: float = 100.0


@dataclass
class LoggingConfig:
    enabled: bool = True
    path: str = "output/sim_log.csv"


@dataclass
class VizConfig:
    seconds_per_sim_hour: float = 0.4                  # ~10 с на симуляционный день
    layout: Literal["grid", "circle"] = "grid"
    show_labels: bool = True
    autoplay: bool = True


def _default_mix() -> dict[str, float]:
    return {"consumer": 0.4, "prosumer_no_battery": 0.3, "prosumer_with_battery": 0.3}


@dataclass
class Config:
    seed: int = 42
    n_houses: int = 10
    house_mix: dict[str, float] = field(default_factory=_default_mix)
    dt_hours: float = 1.0
    n_steps: int = 24 * 365
    start_season: Season = "winter"
    consumption: ConsumptionConfig = field(default_factory=ConsumptionConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    line_limits: LineLimitsConfig = field(default_factory=LineLimitsConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    viz: VizConfig = field(default_factory=VizConfig)

    def __post_init__(self) -> None:
        self.validate()

    @property
    def transformer_limit_kw(self) -> float:
        """Эффективный лимит трансформатора, кВт."""
        t = self.line_limits.transformer_kw
        return t if t is not None else self.n_houses * self.line_limits.house_import_kw / 2.0

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        def req(cond: bool, name: str, msg: str) -> None:
            if not cond:
                raise ConfigError(name, msg)

        def is_num(x: Any) -> bool:
            return isinstance(x, (int, float)) and not isinstance(x, bool)

        def rng_ok(name: str, r: Any, lo_bound: float = 0.0) -> None:
            req(isinstance(r, (tuple, list)) and len(r) == 2 and all(is_num(v) for v in r),
                name, f"ожидается пара чисел (min, max), получено {r!r}")
            req(r[0] >= lo_bound and r[0] <= r[1], name,
                f"требуется {lo_bound} <= min <= max, получено {tuple(r)}")

        req(isinstance(self.seed, int) and not isinstance(self.seed, bool) and self.seed >= 0,
            "seed", f"целое число >= 0, получено {self.seed!r}")
        req(isinstance(self.n_houses, int) and self.n_houses >= 1,
            "n_houses", f"целое число >= 1, получено {self.n_houses!r}")
        req(is_num(self.dt_hours) and self.dt_hours > 0, "dt_hours",
            f"должно быть > 0, получено {self.dt_hours!r}")
        req(isinstance(self.n_steps, int) and self.n_steps >= 1, "n_steps",
            f"целое число >= 1, получено {self.n_steps!r}")
        req(self.start_season in SEASONS, "start_season",
            f"одно из {SEASONS}, получено {self.start_season!r}")

        req(isinstance(self.house_mix, dict), "house_mix", "ожидается словарь")
        unknown = set(self.house_mix) - set(HOUSE_TYPES)
        req(not unknown, "house_mix", f"неизвестные типы домов: {sorted(unknown)}")
        missing = set(HOUSE_TYPES) - set(self.house_mix)
        req(not missing, "house_mix", f"не заданы типы: {sorted(missing)}")
        req(all(is_num(v) and v >= 0 for v in self.house_mix.values()),
            "house_mix", "доли должны быть числами >= 0")
        total = sum(self.house_mix.values())
        req(abs(total - 1.0) < 1e-6, "house_mix", f"сумма долей должна быть 1.0, получено {total}")

        c = self.consumption
        rng_ok("consumption.scale_kw_range", c.scale_kw_range)
        req(len(c.daily_shape) == 24 and all(v > 0 for v in c.daily_shape),
            "consumption.daily_shape", "ожидается 24 положительных значения")
        req(set(c.season_multiplier) == set(SEASONS) and all(v > 0 for v in c.season_multiplier.values()),
            "consumption.season_multiplier", f"нужны положительные значения для {SEASONS}")
        req(c.noise_std >= 0, "consumption.noise_std", "должно быть >= 0")
        req(0 <= c.event_prob_per_step <= 1, "consumption.event_prob_per_step", "должно быть в [0, 1]")
        rng_ok("consumption.event_duration_steps", c.event_duration_steps, 1)
        req(c.event_extra_kw >= 0, "consumption.event_extra_kw", "должно быть >= 0")

        g = self.generation
        rng_ok("generation.peak_kw_range", g.peak_kw_range)
        req(set(g.season_multiplier) == set(SEASONS) and all(v >= 0 for v in g.season_multiplier.values()),
            "generation.season_multiplier", f"нужны значения >= 0 для {SEASONS}")
        req(g.cloud_std >= 0, "generation.cloud_std", "должно быть >= 0")
        req(0 <= g.sunrise_hour < g.sunset_hour <= 24, "generation.sunrise_hour",
            "требуется 0 <= sunrise_hour < sunset_hour <= 24")

        b = self.battery
        req(b.capacity_kwh > 0, "battery.capacity_kwh", "должно быть > 0")
        req(b.power_limit_kw > 0, "battery.power_limit_kw", "должно быть > 0")
        req(0 < b.round_trip_efficiency <= 1, "battery.round_trip_efficiency", "должно быть в (0, 1]")
        req(0 <= b.self_discharge_per_hour < 1, "battery.self_discharge_per_hour", "должно быть в [0, 1)")
        req(0 <= b.soc_min_frac < b.soc_max_frac <= 1, "battery.soc_min_frac",
            "требуется 0 <= soc_min_frac < soc_max_frac <= 1")
        req(b.soc_min_frac <= b.initial_soc_frac <= b.soc_max_frac, "battery.initial_soc_frac",
            "должно лежать между soc_min_frac и soc_max_frac")

        req(self.grid.retail_price > 0, "grid.retail_price", "должно быть > 0")
        req(self.grid.feed_in_price >= 0, "grid.feed_in_price", "должно быть >= 0")
        req(self.grid.feed_in_price < self.grid.retail_price, "grid.feed_in_price",
            "должна быть строго меньше grid.retail_price")

        ll = self.line_limits
        req(ll.house_import_kw > 0, "line_limits.house_import_kw", "должно быть > 0")
        req(ll.house_export_kw > 0, "line_limits.house_export_kw", "должно быть > 0")
        req(ll.transformer_kw is None or ll.transformer_kw > 0, "line_limits.transformer_kw",
            "должно быть > 0 или None")
        req(ll.overload_rule in ("reject", "curtail"), "line_limits.overload_rule",
            f"'reject' или 'curtail', получено {ll.overload_rule!r}")

        req(bool(self.logging.path), "logging.path", "путь не должен быть пустым")
        req(self.viz.seconds_per_sim_hour > 0, "viz.seconds_per_sim_hour", "должно быть > 0")
        req(self.viz.layout in ("grid", "circle"), "viz.layout",
            f"'grid' или 'circle', получено {self.viz.layout!r}")

    # ------------------------------------------------------------------ YAML
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Config":
        """Собрать Config из вложенного словаря; неизвестные ключи -> ConfigError."""
        return _build(cls, data, "")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        """Загрузить конфиг из YAML (нужен pyyaml)."""
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError("для Config.from_yaml нужен пакет pyyaml") from exc
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ConfigError("<root>", "ожидается словарь верхнего уровня")
        return cls.from_dict(data)


_SUBCONFIGS: dict[str, type] = {
    "consumption": ConsumptionConfig, "generation": GenerationConfig, "battery": BatteryConfig,
    "grid": GridConfig, "line_limits": LineLimitsConfig, "budget": BudgetConfig,
    "logging": LoggingConfig, "viz": VizConfig,
}


def _build(cls: type, data: dict[str, Any], prefix: str) -> Any:
    names = {f.name for f in dataclasses.fields(cls)}
    for key in data:
        if key not in names:
            raise ConfigError(f"{prefix}{key}", "неизвестное поле")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        if cls is Config and key in _SUBCONFIGS:
            if not isinstance(value, dict):
                raise ConfigError(key, "ожидается словарь")
            value = _build(_SUBCONFIGS[key], value, f"{key}.")
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[key] = value
    return cls(**kwargs)
