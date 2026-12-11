"""Референсный просмотрщик: карта домов + карточка выбранного дома (только matplotlib).

Физика о визуализации ничего не знает: Viewer получает кадры (Frame) из источника —
ModelSource (живая PhysicalModel) или CsvSource (проигрывание готового CSV).
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

from energy_sim.config.config import VizConfig
from energy_sim.physics.models import GridPrices, HouseSnapshot

if TYPE_CHECKING:  # ядро нужно только для подсказок типов
    from energy_sim.physics.simulation import AgentsHook, PhysicalModel


@dataclass
class Frame:
    step: int
    snapshots: list[HouseSnapshot]
    prices: GridPrices | None = None


class FrameSource(Protocol):
    house_ids: list[int]
    n_steps: int
    dt_hours: float

    def next_frame(self) -> Frame | None: ...


class ModelSource:
    """Источник кадров: шагает живую модель."""

    def __init__(self, model: "PhysicalModel", agents_hook: "AgentsHook | None" = None) -> None:
        self.model = model
        self.agents_hook = agents_hook
        self.house_ids = [h.id for h in model.houses]
        self.n_steps = model.config.n_steps
        self.dt_hours = model.config.dt_hours

    def next_frame(self) -> Frame | None:
        if self.model.step + 1 >= self.n_steps:
            return None
        result = self.model.step_once(self.agents_hook)
        return Frame(result.step, self.model.snapshot(result), self.model.get_grid_prices())


class CsvSource:
    """Источник кадров: проигрывание CSV, записанного CSVLogger.

    Тип дома в CSV не хранится — выводится по данным (есть SoC -> с батареей;
    есть генерация -> просьюмер; иначе потребитель). Шаг считается равным 1 ч.
    """

    def __init__(self, path: str | Path) -> None:
        with open(path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            raise ValueError(f"пустой CSV: {path}")
        has_batt: dict[int, bool] = {}
        has_gen: dict[int, bool] = {}
        for r in rows:
            i = int(r["house_id"])
            has_batt[i] = has_batt.get(i, False) or r["battery_soc_kwh"] != ""
            has_gen[i] = has_gen.get(i, False) or float(r["generation_kw"]) > 0
        self._types = {i: ("prosumer_with_battery" if has_batt[i] else
                           "prosumer_no_battery" if has_gen[i] else "consumer") for i in has_batt}
        self._frames: dict[int, list[dict[str, str]]] = {}
        for r in rows:
            self._frames.setdefault(int(r["step"]), []).append(r)
        self._steps = sorted(self._frames)
        self._pos = 0
        self.house_ids = sorted(has_batt)
        self.n_steps = len(self._steps)
        self.dt_hours = 1.0

    def next_frame(self) -> Frame | None:
        if self._pos >= len(self._steps):
            return None
        step = self._steps[self._pos]
        self._pos += 1
        rows = self._frames[step]
        snaps = []
        for r in rows:
            i = int(r["house_id"])
            soc = r["battery_soc_kwh"]
            snaps.append(HouseSnapshot(
                house_id=i, house_type=self._types[i], step=step,
                generation_kw=float(r["generation_kw"]), consumption_kw=float(r["consumption_kw"]),
                battery_soc_kwh=float(soc) if soc != "" else None, battery_capacity_kwh=None,
                battery_charge_kw=float(r["battery_charge_kw"]),
                battery_discharge_kw=float(r["battery_discharge_kw"]),
                grid_import_kw=float(r["grid_import_kw"]), grid_export_kw=float(r["grid_export_kw"]),
                local_bought_kw=float(r["local_bought_kw"]), local_sold_kw=float(r["local_sold_kw"]),
                budget=float(r["budget"]), revenue_step=float(r["revenue_step"]),
                cumulative_revenue=float(r["cumulative_revenue"]), curtailed_kw=float(r["curtailed_kw"])))
        p = GridPrices(float(rows[0]["retail_price"]), float(rows[0]["feed_in_price"]))
        return Frame(step, snaps, p)


def replay(csv_path: str | Path, viz: VizConfig | None = None) -> "Viewer":
    """Viewer для проигрывания готового прогона (вызвать .show())."""
    return Viewer(CsvSource(csv_path), viz)


_TYPE_RU = {"consumer": "потребитель", "prosumer_no_battery": "просьюмер (без батареи)",
            "prosumer_with_battery": "просьюмер + батарея"}


class Viewer:
    """Клик по дому -> карточка HouseSnapshot справа.

    Управление: пробел — пауза/пуск, → или n — шаг вперёд, 1/2/3 — скорость ×1/×2/×10,
    те же действия доступны кнопками внизу окна.
    """

    SPEEDS = {"1": 1.0, "2": 2.0, "3": 10.0}

    def __init__(self, source: FrameSource, viz: VizConfig | None = None) -> None:
        self.source = source
        self.viz = viz or VizConfig()
        self.positions = self._layout(source.house_ids, self.viz.layout)
        self.paused = not self.viz.autoplay
        self.speed = 1.0
        self.finished = False
        self.frame: Frame | None = None
        self.selected: int | None = None
        self.fig: Any = None
        self._anim: FuncAnimation | None = None
        self._buttons: list[Button] = []

    # ------------------------------------------------------------------ layout
    @staticmethod
    def _layout(ids: list[int], layout: str) -> dict[int, tuple[float, float]]:
        n = len(ids)
        if layout == "circle":
            r = max(1.0, 0.5 / math.sin(math.pi / n)) if n > 1 else 0.0
            return {i: (r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n))
                    for k, i in enumerate(ids)}
        cols = math.ceil(math.sqrt(n))
        return {i: (float(k % cols), -float(k // cols)) for k, i in enumerate(ids)}

    # ------------------------------------------------------------------ build / draw
    def build(self) -> Any:
        self.fig = plt.figure(figsize=(12, 6.5))
        self.ax_map = self.fig.add_axes((0.03, 0.14, 0.60, 0.80))
        self.ax_card = self.fig.add_axes((0.65, 0.14, 0.33, 0.80))
        self.ax_card.axis("off")
        xs = [p[0] for p in self.positions.values()]
        ys = [p[1] for p in self.positions.values()]
        pad = 0.8
        self.ax_map.set_xlim(min(xs) - pad, max(xs) + pad)
        self.ax_map.set_ylim(min(ys) - pad, max(ys) + pad)
        self.ax_map.set_aspect("equal")
        self.ax_map.set_xticks([])
        self.ax_map.set_yticks([])
        ids = self.source.house_ids
        self._scatter = self.ax_map.scatter([self.positions[i][0] for i in ids],
                                            [self.positions[i][1] for i in ids],
                                            s=700, c="#bbbbbb", edgecolors="#444444", linewidths=1.5)
        self._labels = {i: self.ax_map.text(self.positions[i][0], self.positions[i][1] - 0.38, "",
                                            ha="center", va="top", fontsize=7)
                        for i in ids} if self.viz.show_labels else {}
        self._ids_text = {i: self.ax_map.text(*self.positions[i], str(i), ha="center", va="center",
                                              fontsize=9, fontweight="bold") for i in ids}
        self._card = self.ax_card.text(0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=9)
        self._title = self.fig.suptitle("", fontsize=11)
        self._make_buttons()
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.advance(1)
        self.draw()
        return self.fig

    def _make_buttons(self) -> None:
        specs = [("Пауза/Пуск", self.toggle_pause), ("Шаг", lambda: self.advance(1)),
                 ("×1", lambda: self.set_speed(1.0)), ("×2", lambda: self.set_speed(2.0)),
                 ("×10", lambda: self.set_speed(10.0))]
        for k, (label, fn) in enumerate(specs):
            ax = self.fig.add_axes((0.04 + k * 0.11, 0.03, 0.10, 0.06))
            btn = Button(ax, label)
            btn.on_clicked(lambda _e, f=fn: (f(), self.draw(), self.fig.canvas.draw_idle()))
            self._buttons.append(btn)

    def _snapshot_of(self, house_id: int) -> HouseSnapshot | None:
        if self.frame is None:
            return None
        return next((s for s in self.frame.snapshots if s.house_id == house_id), None)

    def draw(self) -> None:
        """Перерисовать текущий кадр (без plt.show)."""
        colors, sizes, edges, widths = [], [], [], []
        for i in self.source.house_ids:
            s = self._snapshot_of(i)
            if s is None:
                colors.append("#bbbbbb"); sizes.append(700)
                edges.append("#444444"); widths.append(1.5)
            else:
                net = s.grid_import_kw - s.grid_export_kw
                colors.append("#d9534f" if net > 1e-6 else "#5cb85c" if net < -1e-6 else "#bbbbbb")
                sizes.append(500 + 250 * min(s.consumption_kw, 4.0))
                edges.append("#1f4e9c" if s.battery_soc_kwh is not None else "#444444")
                widths.append(3.0 if s.battery_soc_kwh is not None else 1.5)
            if i == self.selected:
                edges[-1], widths[-1] = "black", 4.0
            if self._labels and s is not None:
                lab = f"G {s.generation_kw:.1f} / C {s.consumption_kw:.1f}"
                if s.battery_soc_kwh is not None:
                    lab += f"\nSoC {s.battery_soc_kwh:.1f}"
                self._labels[i].set_text(lab)
        self._scatter.set_facecolors(colors)
        self._scatter.set_sizes(sizes)
        self._scatter.set_edgecolors(edges)
        self._scatter.set_linewidths(widths)
        self._card.set_text(self._card_text())
        self._title.set_text(self._title_text())

    def _title_text(self) -> str:
        if self.frame is None:
            return "Микросеть"
        hours = self.frame.step * self.source.dt_hours
        state = "конец" if self.finished else ("пауза" if self.paused else f"×{self.speed:g}")
        return (f"шаг {self.frame.step} | день {int(hours // 24) + 1}, {int(hours % 24):02d}:00 | {state}"
                "   (красный — импорт, зелёный — экспорт, синий контур — батарея)")

    def _card_text(self) -> str:
        if self.selected is None:
            return "Кликните по дому,\nчтобы увидеть карточку."
        s = self._snapshot_of(self.selected)
        if s is None:
            return f"Дом {self.selected}: нет данных"
        soc = ("—" if s.battery_soc_kwh is None else
               f"{s.battery_soc_kwh:.2f} кВт·ч" + (f" / {s.battery_capacity_kwh:.1f}"
                                                   if s.battery_capacity_kwh else ""))
        return "\n".join([
            f"Дом {s.house_id}  [{_TYPE_RU.get(s.house_type, s.house_type)}]",
            f"Шаг {s.step}", "-" * 34,
            f"Генерация      {s.generation_kw:8.2f} кВт",
            f"Потребление    {s.consumption_kw:8.2f} кВт",
            f"Батарея SoC    {soc}",
            f"  заряд        {s.battery_charge_kw:8.2f} кВт",
            f"  разряд       {s.battery_discharge_kw:8.2f} кВт",
            f"Импорт (сеть)  {s.grid_import_kw:8.2f} кВт",
            f"Экспорт (сеть) {s.grid_export_kw:8.2f} кВт",
            f"Куплено локал. {s.local_bought_kw:8.2f} кВт",
            f"Продано локал. {s.local_sold_kw:8.2f} кВт",
            f"Срезано        {s.curtailed_kw:8.2f} кВт", "-" * 34,
            f"Бюджет         {s.budget:10.2f}",
            f"Баланс за шаг  {s.revenue_step:10.4f}",
            f"Накопл. баланс {s.cumulative_revenue:10.2f}"])

    # ------------------------------------------------------------------ controls
    def advance(self, n: int = 1) -> bool:
        """Продвинуть на n шагов; False, если данные закончились."""
        for _ in range(n):
            frame = self.source.next_frame()
            if frame is None:
                self.finished = True
                self.paused = True
                return False
            self.frame = frame
        return True

    def toggle_pause(self) -> None:
        if not self.finished:
            self.paused = not self.paused

    def set_speed(self, speed: float) -> None:
        self.speed = speed
        if self._anim is not None:
            self._anim.event_source.interval = self._interval_ms()

    def _interval_ms(self) -> int:
        return max(15, int(1000 * self.viz.seconds_per_sim_hour / self.speed))

    def select_house(self, house_id: int | None) -> None:
        self.selected = house_id

    def on_click(self, event: Any) -> None:
        if event.inaxes is not self.ax_map or event.xdata is None:
            return
        best, best_d = None, 0.45
        for i, (x, y) in self.positions.items():
            d = math.hypot(event.xdata - x, event.ydata - y)
            if d < best_d:
                best, best_d = i, d
        if best is not None:
            self.select_house(best)
            self.draw()
            self.fig.canvas.draw_idle()

    def on_key(self, event: Any) -> None:
        if event.key == " ":
            self.toggle_pause()
        elif event.key in ("right", "n"):
            self.advance(1)
        elif event.key in self.SPEEDS:
            self.set_speed(self.SPEEDS[event.key])
        else:
            return
        self.draw()
        self.fig.canvas.draw_idle()

    def _on_tick(self, _frame: int) -> None:
        if not self.paused:
            self.advance(1)
        self.draw()

    def show(self, block: bool = True) -> None:
        if self.fig is None:
            self.build()
        self._anim = FuncAnimation(self.fig, self._on_tick, interval=self._interval_ms(),
                                   cache_frame_data=False)
        plt.show(block=block)
