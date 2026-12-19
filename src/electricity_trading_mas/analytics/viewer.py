"""Live or replay viewer: feeder map, house card and charts of the run so far.

Based on the matplotlib viewer from the earlier ``physics_model`` package; the UI
is in Russian. Keys: space pause/play, right or n one step, 1/2/3 play 1/2/10
steps per frame.
"""

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import MouseEvent
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button

from electricity_trading_mas.physics.network import network_frame
from electricity_trading_mas.simulation.model import EnergyMarketModel

GREEN, YELLOW, RED, GREY = "#5cb85c", "#f0ad4e", "#d9534f", "#bbbbbb"
BATTERY_EDGE = "#1f4e9c"
LEGEND = (
    "Дом: красный — импорт, зелёный — экспорт, синий контур — батарея,\n"
    "размер — нагрузка. Линия: зелёная < 80 %, жёлтая ≤ 100 %, красная — перегрузка."
)
NODE_RU = {"grid": "внешняя сеть", "T": "трансформатор"}
TYPE_RU = {"consumer": "потребитель", "pv": "СЭС", "pv_battery": "СЭС + батарея"}
GRID_SERIES = {
    "load": "нагрузка",
    "pv": "СЭС",
    "grid_import": "импорт из сети",
    "grid_export": "экспорт в сеть",
}
PRICE_SERIES = {
    "retail": "розница",
    "feed_in": "выкуп сетью",
    "market": "цена рынка",
}
HOUSE_SERIES = {"load": "нагрузка", "pv": "СЭС", "grid_net": "сеть: импорт − экспорт"}


def loading_color(loading: float) -> str:
    """Green below 80 % of capacity, yellow up to 100 %, red above."""
    return GREEN if loading < 0.8 else YELLOW if loading <= 1.0 else RED


@dataclass
class Frame:
    """Log rows of one step."""

    step: int
    timestamp: pd.Timestamp
    houses: pd.DataFrame
    lines: pd.DataFrame
    market: pd.Series


class FrameSource(Protocol):
    """Gives frames in step order and the network to draw them on."""

    network: pd.DataFrame
    step_hours: float
    tz: str

    def next_frame(self) -> Frame | None:
        """Return the next step, or ``None`` at the end."""
        ...


def _frame(tables: dict[str, pd.DataFrame]) -> Frame:
    houses, market = tables["houses"], tables["market"]
    return Frame(
        int(houses.step.iloc[0]),
        houses.timestamp.iloc[0],
        houses,
        tables["lines"],
        market[market.stage == "intraday"].iloc[0],
    )


class LiveSource:
    """Steps a model and shows each step as it is simulated."""

    def __init__(self, model: EnergyMarketModel) -> None:
        self.model = model
        self.network = network_frame(model.network)
        self.step_hours = model.config.run.step_minutes / 60
        self.tz = model.config.location.timezone

    def next_frame(self) -> Frame | None:
        """Simulate one step and return it."""
        if not self.model.running:
            return None
        self.model.step()
        return _frame(self.model.log.last_step())


class ReplaySource:
    """Plays back a run folder written by ``lem-sim``."""

    def __init__(self, run_dir: Path) -> None:
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        self.tz = tz = cfg["location"]["timezone"]
        self.step_hours = cfg["run"]["step_minutes"] / 60
        self.network = pd.read_csv(run_dir / "network.csv", dtype={"house_id": "Int64"})
        self._steps: dict[str, dict[int, pd.DataFrame]] = {}
        for t in ("houses", "lines", "market"):
            df = pd.read_csv(run_dir / f"{t}.csv")
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(
                tz
            )
            self._steps[t] = {int(g.step.iloc[0]): g for _, g in df.groupby("step")}
        self._order = iter(sorted(self._steps["houses"]))

    def next_frame(self) -> Frame | None:
        """Return the next logged step."""
        step = next(self._order, None)
        if step is None:
            return None
        return _frame({t: s[step] for t, s in self._steps.items()})


class Viewer:
    """Feeder map and house card; click a house to see its card."""

    SPEEDS = {"1": 1, "2": 2, "3": 10}  # steps per frame

    def __init__(self, source: FrameSource, interval_ms: int = 400) -> None:
        self.source = source
        self.interval_ms = interval_ms
        nodes = source.network.to_dict("records")
        # depth goes down the screen, grid at the top
        self.node_pos: dict[str, tuple[float, float]] = {
            r["line"]: (r["y"], -r["x"]) for r in nodes
        }
        self.positions = {
            int(r["house_id"]): self.node_pos[r["line"]]
            for r in nodes
            if not pd.isna(r["house_id"])
        }
        self.paused = False
        self.speed = 1
        self.finished = False
        self.frame: Frame | None = None
        self.selected: int | None = None
        self.fig: Any = None
        self._anim: FuncAnimation | None = None
        self._buttons: list[Button] = []
        self.times: list[pd.Timestamp] = []
        self.history: dict[str, list[float]] = {
            k: [] for k in [*GRID_SERIES, *PRICE_SERIES]
        }
        self.houses_history: dict[int, dict[str, list[float]]] = {
            i: {k: [] for k in HOUSE_SERIES} for i in self.positions
        }

    def build(self) -> Any:
        """Create the figure and show the first step."""
        self.fig = plt.figure(figsize=(15, 9))
        self.ax_map = self.fig.add_axes((0.02, 0.42, 0.58, 0.50))
        self.ax_card = self.fig.add_axes((0.62, 0.42, 0.37, 0.50))
        self.ax_card.axis("off")
        self.ax_map.set_xticks([])
        self.ax_map.set_yticks([])
        self.ax_map.set_aspect("equal", adjustable="datalim")
        net = self.source.network
        lines = net[net.parent.notna()]
        self._line_names = list(lines.line)
        self._lines = LineCollection(
            [
                [self.node_pos[r["parent"]], self.node_pos[r["line"]]]
                for r in lines.to_dict("records")
            ],
            colors=GREY,
            linewidths=2.5,
            zorder=1,
        )
        self.ax_map.add_collection(self._lines)
        others = net[net.house_id.isna()]
        self.ax_map.scatter(
            [self.node_pos[n][0] for n in others.line],
            [self.node_pos[n][1] for n in others.line],
            s=60,
            marker="s",
            c="#444444",
            zorder=2,
        )
        for n in others.line:
            x, y = self.node_pos[n]
            label = NODE_RU.get(n, n)
            self.ax_map.text(
                x + 0.15, y, label, fontsize=7, va="center", color="#444444"
            )
        self._ids = sorted(self.positions)
        self._scatter = self.ax_map.scatter(
            [self.positions[i][0] for i in self._ids],
            [self.positions[i][1] for i in self._ids],
            s=500,
            c=GREY,
            edgecolors="#444444",
            linewidths=1.5,
            zorder=3,
        )
        for i in self._ids:
            self.ax_map.text(
                *self.positions[i],
                str(i),
                ha="center",
                va="center",
                fontsize=8,
                zorder=4,
            )
        self.ax_map.autoscale_view()
        self.ax_map.margins(0.1)
        self._card = self.ax_card.text(
            0.0, 1.0, "", va="top", ha="left", family="monospace", fontsize=9
        )
        self._title = self.fig.suptitle("", fontsize=11)
        self.ax_card.text(0.0, 0.0, LEGEND, va="bottom", fontsize=8, color="#444444")
        self._make_charts()
        self._make_buttons()
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.advance(1)
        self.draw()
        return self.fig

    def _make_charts(self) -> None:
        axes = [
            self.fig.add_axes((0.05 + k * 0.32, 0.12, 0.27, 0.22)) for k in range(3)
        ]
        self.ax_grid, self.ax_price, self.ax_house = axes
        self.ax_grid.set_title("Микросеть, кВт·ч за шаг", fontsize=9)
        self.ax_price.set_title("Цены, за кВт·ч", fontsize=9)
        self.ax_house.set_title("Дом: выберите на карте", fontsize=9)
        self._grid_lines = [
            self.ax_grid.plot([], [], label=n)[0] for n in GRID_SERIES.values()
        ]
        self._price_lines = [
            self.ax_price.plot([], [], label=n, drawstyle="steps-post")[0]
            for n in PRICE_SERIES.values()
        ]
        self._house_lines = [
            self.ax_house.plot([], [], label=n)[0] for n in HOUSE_SERIES.values()
        ]
        tz = ZoneInfo(self.source.tz)
        for ax in axes:
            ax.legend(fontsize=7, loc="upper left", framealpha=0.6)
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(tz=tz, maxticks=5))  # type: ignore[no-untyped-call]
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m\n%H:%M", tz=tz))  # type: ignore[no-untyped-call]
            ax.grid(alpha=0.3)

    def _record(self, frame: Frame) -> None:
        h, m = frame.houses, frame.market
        self.times.append(frame.timestamp)
        values = {
            "load": h.load_kwh.sum(),
            "pv": (h.pv_kwh - h.curtailed_kwh).sum(),
            "grid_import": h.grid_import_kwh.sum(),
            "grid_export": h.grid_export_kwh.sum(),
            "retail": m.retail_price,
            "feed_in": m.feed_in_price,
            "market": m.buyer_price,
        }
        for k, v in values.items():
            self.history[k].append(math.nan if pd.isna(v) else float(v))
        for r in h.to_dict("records"):
            hist = self.houses_history[int(r["house_id"])]
            hist["load"].append(r["load_kwh"])
            hist["pv"].append(r["pv_kwh"] - r["curtailed_kwh"])
            hist["grid_net"].append(r["grid_import_kwh"] - r["grid_export_kwh"])

    def _draw_charts(self) -> None:
        for line, key in zip(self._grid_lines, GRID_SERIES, strict=True):
            line.set_data(self.times, self.history[key])
        for line, key in zip(self._price_lines, PRICE_SERIES, strict=True):
            line.set_data(self.times, self.history[key])
        if self.selected is not None:
            hist = self.houses_history[self.selected]
            for line, key in zip(self._house_lines, HOUSE_SERIES, strict=True):
                line.set_data(self.times, hist[key])
            self.ax_house.set_title(f"Дом {self.selected}, кВт·ч за шаг", fontsize=9)
        if len(self.times) < 2:  # a single point has no time range to scale to
            return
        for ax in (self.ax_grid, self.ax_price, self.ax_house):
            ax.relim()
            ax.autoscale_view()

    def _make_buttons(self) -> None:
        specs: list[tuple[str, Callable[[], object]]] = [
            ("Пауза/Пуск", self.toggle_pause),
            ("Шаг", lambda: self.advance(1)),
            ("x1", lambda: self.set_speed(1)),
            ("x2", lambda: self.set_speed(2)),
            ("x10", lambda: self.set_speed(10)),
        ]
        for k, (label, fn) in enumerate(specs):
            btn = Button(self.fig.add_axes((0.05 + k * 0.11, 0.01, 0.10, 0.05)), label)
            btn.on_clicked(partial(self._on_button, fn))
            self._buttons.append(btn)

    def _on_button(self, fn: Callable[[], object], _event: Any) -> None:
        self._act(fn)

    def _act(self, fn: Callable[[], object]) -> None:
        fn()
        self.draw()
        self.fig.canvas.draw_idle()

    def _house(self, house_id: int) -> dict[Hashable, Any] | None:
        if self.frame is None:
            return None
        rows = self.frame.houses[self.frame.houses.house_id == house_id]
        return rows.to_dict("records")[0] if len(rows) else None

    def draw(self) -> None:
        """Redraw the current step."""
        if self.frame is None:
            return
        colors, sizes, edges, widths = [], [], [], []
        for i in self._ids:
            h = self._house(i)
            if h is None:
                colors.append(GREY)
                sizes.append(500.0)
                edges.append("#444444")
                widths.append(1.5)
                continue
            net = h["grid_import_kwh"] - h["grid_export_kwh"]
            colors.append(RED if net > 1e-6 else GREEN if net < -1e-6 else GREY)
            sizes.append(
                350 + 600 * min(h["load_kwh"] / self.source.step_hours, 4.0) / 4
            )
            battery = not pd.isna(h["soc_kwh"])
            edges.append(
                "black"
                if i == self.selected
                else BATTERY_EDGE
                if battery
                else "#444444"
            )
            widths.append(4.0 if i == self.selected else 3.0 if battery else 1.5)
        self._scatter.set_facecolors(colors)
        self._scatter.set_sizes(sizes)
        self._scatter.set_edgecolors(edges)
        self._scatter.set_linewidths(widths)
        lines = {r["line"]: r for r in self.frame.lines.to_dict("records")}
        line_colors = []
        for name in self._line_names:
            r = lines[name]
            cap = r["capacity_kw"] * self.source.step_hours
            loading = (
                abs(r["flow_kwh"]) / cap if math.isfinite(cap) and cap > 0 else 0.0
            )
            line_colors.append(loading_color(loading))
        self._lines.set_colors(line_colors)
        self._card.set_text(self.card_text())
        self._title.set_text(self.title_text())
        self._draw_charts()

    def title_text(self) -> str:
        """Time, prices, market result and play state."""
        if self.frame is None:
            return "Локальный рынок электроэнергии"
        m = self.frame.market
        state = (
            "конец" if self.finished else "пауза" if self.paused else f"×{self.speed:g}"
        )
        price = "-" if pd.isna(m.buyer_price) else f"{m.buyer_price:.3f}"
        time = f"{self.frame.timestamp:%Y-%m-%d %H:%M}"
        return (
            f"{time}  шаг {self.frame.step}  [{state}]\n"
            f"розница {m.retail_price:.3f}  выкуп сетью {m.feed_in_price:.3f}  "
            f"цена рынка {price}  продано на рынке {m.volume_kwh:.2f} кВт·ч"
        )

    def card_text(self) -> str:
        """Card for the selected house."""
        if self.selected is None:
            return "Кликните по дому,\nчтобы увидеть карточку."
        h = self._house(self.selected)
        if h is None:
            return f"Дом {self.selected}: нет данных"
        side = {"buy": "покупка", "sell": "продажа"}.get(h["order_side"], "")
        order = (
            f"{side} {h['order_quantity']:.2f} кВт·ч по {h['order_price']:.3f}"
            if side
            else "-"
        )
        fill = (
            "-"
            if pd.isna(h["fill_price"])
            else f"{h['filled_kwh']:.2f} кВт·ч по {h['fill_price']:.3f}"
        )
        soc = "       -" if pd.isna(h["soc_kwh"]) else f"{h['soc_kwh']:8.3f} кВт·ч"
        house_type = TYPE_RU.get(h["house_type"], h["house_type"])
        return "\n".join(
            [
                f"Дом {self.selected}  [{house_type}]  стратегия: {h['strategy']}",
                "-" * 40,
                f"Нагрузка        {h['load_kwh']:8.3f} кВт·ч",
                f"СЭС             {h['pv_kwh']:8.3f} кВт·ч",
                f"Срезано         {h['curtailed_kwh']:8.3f} кВт·ч",
                f"Батарея (+заряд){h['battery_flow_kwh']:8.3f} кВт·ч",
                f"Заряд           {soc}",
                "-" * 40,
                f"Заявка          {order}",
                f"Сделка          {fill}",
                f"Импорт из сети  {h['grid_import_kwh']:8.3f} кВт·ч",
                f"Экспорт в сеть  {h['grid_export_kwh']:8.3f} кВт·ч",
                f"Загрузка линии  {h['line_loading']:8.0%}",
                "-" * 40,
                f"Заплачено       {h['paid']:8.3f}",
                f"Получено        {h['received']:8.3f}",
                f"Баланс          {h['balance']:8.3f}",
            ]
        )

    def advance(self, n: int = 1) -> bool:
        """Move ``n`` steps; ``False`` when the data ends."""
        for _ in range(n):
            frame = self.source.next_frame()
            if frame is None:
                self.finished = self.paused = True
                return False
            self.frame = frame
            self._record(frame)
        return True

    def toggle_pause(self) -> None:
        """Pause or resume playback."""
        if not self.finished:
            self.paused = not self.paused

    def set_speed(self, speed: int) -> None:
        """Set playback speed in steps per frame."""
        self.speed = speed

    def select_house(self, house_id: int | None) -> None:
        """Show the card of ``house_id``."""
        self.selected = house_id

    def on_click(self, event: MouseEvent) -> None:
        """Select the house nearest to a click on the map."""
        if (
            event.inaxes is not self.ax_map
            or event.xdata is None
            or event.ydata is None
        ):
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
        """Keyboard controls."""
        actions: dict[str, Callable[[], object]] = {
            " ": self.toggle_pause,
            "right": lambda: self.advance(1),
            "n": lambda: self.advance(1),
            **{k: (lambda s=s: self.set_speed(s)) for k, s in self.SPEEDS.items()},
        }
        if event.key in actions:
            self._act(actions[event.key])

    def _on_tick(self, _frame: int) -> None:
        if not self.paused:
            self.advance(self.speed)
        self.draw()

    def show(self) -> None:
        """Open the window and play until it is closed."""
        if self.fig is None:
            self.build()
        self._anim = FuncAnimation(
            self.fig, self._on_tick, interval=self.interval_ms, cache_frame_data=False
        )
        plt.show()
