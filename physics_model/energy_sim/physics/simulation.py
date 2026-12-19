"""PhysicalModel: оркестрация шага и физика обмена энергией/деньгами."""
from __future__ import annotations

import dataclasses
from typing import Callable

from energy_sim.config.config import Config
from energy_sim.logging.csv_logger import CSVLogger
from energy_sim.physics.battery import Battery
from energy_sim.physics.grid import ExternalGrid, LineLimits
from energy_sim.physics.house import House
from energy_sim.physics.market import GridOnlyMarket, MarketProtocol
from energy_sim.physics.models import (BatteryDecision, GridPrices, HouseSnapshot, HouseState,
                                       Order, StepResult, Trade)
from energy_sim.physics.profiles import (assign_house_types, build_consumption_profile,
                                         build_generation_profile)

EPS = 1e-12

# Хук будущих агентов: (состояния домов, результат прошлого шага | None) -> (заявки, решения по батареям)
AgentsHook = Callable[[list[HouseState], StepResult | None],
                      tuple[list[Order], list[BatteryDecision]]]


class PhysicalModel:
    def __init__(self, config: Config, market: MarketProtocol | None = None) -> None:
        self.config = config
        self.market: MarketProtocol = market if market is not None else GridOnlyMarket()
        ll = config.line_limits
        self.limits = LineLimits(ll.house_import_kw, ll.house_export_kw,
                                 config.transformer_limit_kw, ll.overload_rule)
        self.grid = ExternalGrid(GridPrices(config.grid.retail_price, config.grid.feed_in_price))
        self._logger: CSVLogger | None = None
        self.houses: list[House] = []
        self.step = -1
        self.last_result: StepResult | None = None
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Пересоздать дома и профили из seed; шаг -> «до начала»."""
        cfg = self.config
        self.houses = []
        for i, htype in enumerate(assign_house_types(cfg)):
            has_panel = htype != "consumer"
            battery = Battery(cfg.battery) if htype == "prosumer_with_battery" else None
            self.houses.append(House(
                house_id=i, house_type=htype,
                generation_profile=build_generation_profile(cfg, i, has_panel),
                consumption_profile=build_consumption_profile(cfg, i),
                battery=battery, budget=cfg.budget.initial_budget,
                import_limit_kw=cfg.line_limits.house_import_kw,
                export_limit_kw=cfg.line_limits.house_export_kw,
                dt_hours=cfg.dt_hours))
        self.step = -1
        self.last_result = None

    def attach_logger(self, logger: CSVLogger | None) -> None:
        self._logger = logger

    def step_environment(self) -> None:
        if self.step + 1 >= self.config.n_steps:
            raise IndexError("симуляция завершена: step == n_steps")
        self.step += 1
        for h in self.houses:
            h.step_environment(self.step)

    # ------------------------------------------------------------------ queries
    def get_grid_prices(self) -> GridPrices:
        return self.grid.prices

    def get_house_states(self) -> list[HouseState]:
        prices = self.get_grid_prices()
        return [h.state(self.step, prices) for h in self.houses]

    # ------------------------------------------------------------------ physics
    def apply(self, trades: list[Trade], battery_decisions: list[BatteryDecision]) -> StepResult:
        dt = self.config.dt_hours
        prices = self.get_grid_prices()
        houses = self.houses
        by_id = {h.id: h for h in houses}
        t_limit = self.limits.transformer_kw
        z = lambda: {h.id: 0.0 for h in houses}  # noqa: E731

        # 1. батареи
        decisions = {d.house_id: d for d in battery_decisions}
        applied = {h.id: h.apply_battery(decisions.get(h.id, BatteryDecision(h.id, 0.0, 0.0)))
                   for h in houses}

        # 2. сделки (с проверкой лимитов дома и трансформатора)
        line_in, line_out = z(), z()                 # загрузка линии дома: вход / выход
        bought, sold = z(), z()                      # локальные сделки
        t_imp, t_exp = z(), z()                      # сделки с сетью
        grid_imp_total = grid_exp_total = 0.0
        overload = {h.id: False for h in houses}
        accepted: list[Trade] = []
        rejected: list[Trade] = []
        transformer_overload = False

        for t in trades:
            buyer = by_id.get(t.buyer_id) if t.buyer_id is not None else None
            seller = by_id.get(t.seller_id) if t.seller_id is not None else None
            invalid = (t.volume_kw <= EPS or t.price < 0
                       or (t.buyer_id is not None and buyer is None)
                       or (t.seller_id is not None and seller is None)
                       or (buyer is None and seller is None) or buyer is seller)
            if invalid:
                rejected.append(t)
                continue
            avail = float("inf")
            if buyer is not None:
                avail = min(avail, buyer.import_limit_kw - line_in[buyer.id])
            if seller is not None:
                avail = min(avail, seller.export_limit_kw - line_out[seller.id])
            if seller is None:      # сеть -> дом: импорт через трансформатор
                avail = min(avail, t_limit - grid_imp_total)
            if buyer is None:       # дом -> сеть: экспорт через трансформатор
                avail = min(avail, t_limit - grid_exp_total)
            granted, over = self.limits.fit(t.volume_kw, avail)
            if over:
                for h in (buyer, seller):
                    if h is not None:
                        overload[h.id] = True
                # трансформатор был узким местом, если его остаток меньше лимитов домов
                if seller is None and t_limit - grid_imp_total < t.volume_kw:
                    transformer_overload = True
                if buyer is None and t_limit - grid_exp_total < t.volume_kw:
                    transformer_overload = True
            if granted <= EPS:
                rejected.append(t)
                continue
            price = prices.retail if seller is None else prices.feed_in if buyer is None else t.price
            tr = dataclasses.replace(t, volume_kw=granted, price=price)
            accepted.append(tr)
            if buyer is not None:
                line_in[buyer.id] += granted
                buyer.apply_trade(tr, "buyer")
            if seller is not None:
                line_out[seller.id] += granted
                seller.apply_trade(tr, "seller")
            if buyer is not None and seller is not None:
                bought[buyer.id] += granted
                sold[seller.id] += granted
            elif seller is None:
                t_imp[buyer.id] += granted          # type: ignore[union-attr]
                grid_imp_total += granted
            else:
                t_exp[seller.id] += granted
                grid_exp_total += granted

        # 3. остаток каждого дома -> сеть по retail / feed_in; спрос покрывается всегда,
        # превышение лимита импорта только помечается
        res_imp, res_exp, spill = z(), z(), z()
        for h in houses:
            charge, discharge = applied[h.id]
            deficit = (h.consumption_kw + charge + sold[h.id] + t_exp[h.id]
                       - h.generation_kw - discharge - bought[h.id] - t_imp[h.id])
            if deficit >= 0:
                res_imp[h.id] = deficit
                if deficit > h.import_limit_kw - line_in[h.id] + EPS:
                    overload[h.id] = True
            else:
                avail = max(h.export_limit_kw - line_out[h.id], 0.0)
                res_exp[h.id] = min(-deficit, avail)
                spill[h.id] = -deficit - res_exp[h.id]
            if spill[h.id] > EPS:
                overload[h.id] = True

        # 4. трансформатор: импорт сверх лимита помечается, экспорт делится пропорционально
        if sum(res_imp.values()) > max(t_limit - grid_imp_total, 0.0) + EPS:
            for h in houses:
                if res_imp[h.id] > 0:
                    overload[h.id] = True
            transformer_overload = True
        cap = max(t_limit - grid_exp_total, 0.0)
        s = sum(res_exp.values())
        if s > cap + EPS:
            k = cap / s
            for h in houses:
                if res_exp[h.id] > 0:
                    new = res_exp[h.id] * k
                    spill[h.id] += res_exp[h.id] - new
                    res_exp[h.id] = new
                    overload[h.id] = True
            transformer_overload = True

        # 5. деньги за обмен с сетью по тарифу; саморазряд
        for h in houses:
            h.apply_grid_exchange(res_imp[h.id], res_exp[h.id], prices)
            h.end_of_step()

        return StepResult(
            step=self.step, actual_trades=accepted,
            curtailed_kw=sum(spill.values()),
            overload_flags=[int(overload[h.id]) for h in houses],
            grid_import_kw={h.id: t_imp[h.id] + res_imp[h.id] for h in houses},
            grid_export_kw={h.id: t_exp[h.id] + res_exp[h.id] for h in houses},
            local_bought_kw=bought, local_sold_kw=sold, battery_applied=applied,
            states_after=self.get_house_states(),
            spilled_kw=spill, rejected_trades=rejected,
            transformer_overload=transformer_overload)

    # ------------------------------------------------------------------ logging / snapshots
    def snapshot(self, step_result: StepResult) -> list[HouseSnapshot]:
        return [h.snapshot(step_result) for h in self.houses]

    def write_log(self, step_result: StepResult) -> None:
        if self._logger is None:
            return
        self._logger.write_step(step_result.step, self.snapshot(step_result),
                                self.get_grid_prices(), step_result.overload_flags)

    # ------------------------------------------------------------------ run
    def step_once(self, agents_hook: AgentsHook | None = None) -> StepResult:
        """Полный шаг: окружение -> (хук | пусто) -> рынок -> физика -> лог."""
        self.step_environment()
        orders: list[Order] = []
        decisions: list[BatteryDecision] = []
        if agents_hook is not None:
            orders, decisions = agents_hook(self.get_house_states(), self.last_result)
        trades = self.market.clear(orders, self.step)
        result = self.apply(trades, decisions)
        self.write_log(result)
        self.last_result = result
        return result

    def run(self, agents_hook: AgentsHook | None = None) -> None:
        """Быстрый прогон без задержек. Если логгер не прикреплён и logging.enabled — пишет CSV."""
        own_logger = self._logger is None and self.config.logging.enabled
        if own_logger:
            self._logger = CSVLogger(self.config.logging.path)
        try:
            while self.step + 1 < self.config.n_steps:
                self.step_once(agents_hook)
        finally:
            if own_logger and self._logger is not None:
                self._logger.close()
                self._logger = None
