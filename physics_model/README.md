# energy_sim — физическая модель микросети

Физика микросети из N домов (потребление, солнечная генерация, батареи, лимиты линий, бюджет) +
референсный просмотрщик «карта домов + карточка по клику». Рынок (двойной аукцион), агенты, обучение,
дашборды и аналитика — вне этого пакета; подключаются через `MarketProtocol` и `agents_hook`.

## Структура
```
energy_sim/            # пакет
  config/              # config.py (dataclass'ы, валидация, from_yaml), default.py
  physics/             # models, house, battery, profiles, grid, market, simulation
  viz/viewer.py        # просмотрщик (только matplotlib); физика о нём не знает
  logging/csv_logger.py
config/default.yaml    # пример YAML
tests/  run.py  pyproject.toml
```
Отличие от исходного дерева: подпакеты лежат внутри пакета `energy_sim/`, а не прямо в корне.
Иначе каталог `logging/` в `sys.path` затенил бы стандартный модуль `logging`.

## Установка и запуск
```bash
pip install -e ".[dev]"            # numpy, matplotlib, pyyaml, pytest
python run.py --config config/default.yaml                 # быстрый прогон -> CSV
python run.py --config config/default.yaml --view          # интерактивный просмотрщик
python run.py --config config/default.yaml --seed 7 --n-steps 48 --out out.csv
python run.py --replay output/sim_log.csv                  # проиграть готовый CSV
pytest
```
Без `--config` используется `Config()` из кода.

## Конфигурация
`Config` (dataclass) + вложенные `ConsumptionConfig`, `GenerationConfig`, `BatteryConfig`, `GridConfig`,
`LineLimitsConfig`, `BudgetConfig`, `LoggingConfig`, `VizConfig`. Валидация — в `Config.__post_init__`;
ошибка — `ConfigError` с именем поля (`grid.feed_in_price: ...`). `dataclasses.replace(cfg, ...)`
валидирует заново. YAML: `Config.from_yaml(path)` (pyyaml); неизвестные ключи — ошибка.
`line_limits.transformer_kw: null` → `n_houses * house_import_kw / 2`.

## Схема CSV (одна строка на шаг × дом)
`step, house_id, generation_kw, consumption_kw, battery_soc_kwh, battery_charge_kw, battery_discharge_kw,
grid_import_kw, grid_export_kw, local_bought_kw, local_sold_kw, retail_price, feed_in_price, budget,
revenue_step, cumulative_revenue, curtailed_kw, overload_flag`

`battery_soc_kwh` пусто у домов без батареи; числа — 6 знаков; `curtailed_kw` = сброшенная генерация
дома; `overload_flag` = 1, если у дома что-то упёрлось в лимит (дома или трансформатора).

## Баланс шага (на каждый дом)
`generation + import + discharge + local_bought = consumption + export + charge + local_sold + spilled`,
где `spilled` — сброшенная генерация (экспорт упёрся в лимит), `StepResult.spilled_kw`. Спрос покрывается
всегда и оплачивается по retail; импорт сверх лимита только ставит `overload_flags` / `transformer_overload`.

## Подключение своего рынка / агентов
```python
class MyMarket:
    def clear(self, orders: list[Order], step: int) -> list[Trade]: ...

# last — StepResult прошлого шага (None на первом шаге): свои сделки, цены, изменение бюджета
def hook(states: list[HouseState], last: StepResult | None) -> tuple[list[Order], list[BatteryDecision]]: ...

model = PhysicalModel(cfg, market=MyMarket())
model.run(agents_hook=hook)     # или model.step_once(hook) по шагам
```
`Trade.buyer_id=None` / `seller_id=None` — внешняя сеть: такая сделка идёт по retail (сеть продаёт) или feed_in (сеть покупает), цена в заявке игнорируется. Сделки проверяются по порядку.

## Просмотрщик
Круг = дом; цвет: красный — импорт, зелёный — экспорт, серый — нейтрален; синий контур — есть батарея;
размер — потребление. Клик по дому → карточка `HouseSnapshot` справа.
Клавиши: **пробел** — пауза/пуск, **→ / n** — шаг, **1 / 2 / 3** — скорость ×1 / ×2 / ×10.
Те же действия — кнопками внизу. Скорость: `viz.seconds_per_sim_hour` (0.4 ≈ 10 с на сутки).
При `--replay` тип дома выводится из данных (в CSV его нет), шаг считается равным 1 ч.

## Допущения
- Бюджет — часть физики: меняется при сделках и обмене с сетью; `cumulative_revenue` — накопленный баланс. Отрицательный бюджет не запрещён.
- Батареи включены; агент возвращает `BatteryDecision`. Одновременные заряд и разряд сворачиваются в нетто. Мощности — со стороны дома; η = √round_trip применяется при заряде и разряде. Саморазряд — в конце шага, SoC не ниже `soc_min`.
- Сезон начинается с `start_season` и сменяется каждые 91.25 дня (зима → весна → лето → осень). Шаг = 1 ч по умолчанию; «10 с/сутки» — только про визуализацию.
- Внешняя сеть: фиксированные цены, без лимита мощности; лимиты — только дом и трансформатор (отдельно на импорт и экспорт).
- Лимит дома считается по всему потоку через его линию: `grid_import + local_bought` и `grid_export + local_sold`. Локальные сделки не нагружают трансформатор.
- `overload_rule`: `reject` — сделка целиком отклоняется (`StepResult.rejected_trades`), `curtail` — объём урезается. Экспорт дома сверх лимита урезается (при нехватке трансформатора — пропорционально); импорт не урезается, только помечается.
- Сделка с продавцом, у которого нет излишка, не запрещается: недостающее покупается у сети по retail.
- Детерминизм: `np.random.default_rng([seed, house_id, crc32(component)])`; `hash()` не используется (он зависит от PYTHONHASHSEED).
- Просмотрщик референсный; аналитика и дашборды — отдельная задача.
