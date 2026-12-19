"""Live or replay viewer: feeder map with line loading and a card for the clicked house.

Based on the matplotlib viewer from the earlier ``physics_model`` package.
Keys: space pause/play, right or n one step, 1/2/3 play 1/2/10 steps per frame.
"""

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.animation import FuncAnimation
from matplotlib.backend_bases import MouseEvent
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button

from electricity_trading_mas.model import EnergyMarketModel
from electricity_trading_mas.network import network_frame

GREEN, YELLOW, RED, GREY = "#5cb85c", "#f0ad4e", "#d9534f", "#bbbbbb"
BATTERY_EDGE = "#1f4e9c"
LEGEND = (
    "House: red imports, green exports, blue edge has a battery, size is load.\n"
    "Line: green < 80 %, yellow <= 100 %, red overloaded."
)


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

    def next_frame(self) -> Frame | None:
        """Return the next step, or ``None`` at the end."""
        ...


def _frame(tables: dict[str, pd.DataFrame]) -> Frame:
    houses = tables["houses"]
    return Frame(
        int(houses.step.iloc[0]),
        houses.timestamp.iloc[0],
        houses,
        tables["lines"],
        tables["market"].iloc[0],
    )


class LiveSource:
    """Steps a model and shows each step as it is simulated."""

    def __init__(self, model: EnergyMarketModel) -> None:
        self.model = model
        self.network = network_frame(model.network)
        self.step_hours = model.config.run.step_minutes / 60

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
        tz = cfg["location"]["timezone"]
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

    def build(self) -> Any:
        """Create the figure and show the first step."""
        self.fig = plt.figure(figsize=(13, 7))
        self.ax_map = self.fig.add_axes((0.02, 0.12, 0.62, 0.80))
        self.ax_card = self.fig.add_axes((0.66, 0.12, 0.33, 0.80))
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
            self.ax_map.text(x + 0.15, y, n, fontsize=7, va="center", color="#444444")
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
        self._make_buttons()
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.advance(1)
        self.draw()
        return self.fig

    def _make_buttons(self) -> None:
        specs: list[tuple[str, Callable[[], object]]] = [
            ("Pause/Play", self.toggle_pause),
            ("Step", lambda: self.advance(1)),
            ("x1", lambda: self.set_speed(1)),
            ("x2", lambda: self.set_speed(2)),
            ("x10", lambda: self.set_speed(10)),
        ]
        for k, (label, fn) in enumerate(specs):
            btn = Button(self.fig.add_axes((0.04 + k * 0.11, 0.02, 0.10, 0.06)), label)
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

    def title_text(self) -> str:
        """Time, prices, market result and play state."""
        if self.frame is None:
            return "Local energy market"
        m = self.frame.market
        state = (
            "end" if self.finished else "paused" if self.paused else f"x{self.speed:g}"
        )
        price = "-" if pd.isna(m.buyer_price) else f"{m.buyer_price:.3f}"
        time = f"{self.frame.timestamp:%Y-%m-%d %H:%M}"
        return (
            f"{time}  step {self.frame.step}  [{state}]\n"
            f"retail {m.retail_price:.3f}  feed-in {m.feed_in_price:.3f}  "
            f"market price {price}  traded {m.volume_kwh:.2f} kWh"
        )

    def card_text(self) -> str:
        """Card for the selected house."""
        if self.selected is None:
            return "Click a house to see its card."
        h = self._house(self.selected)
        if h is None:
            return f"House {self.selected}: no data"
        side = "-" if pd.isna(h["order_side"]) else h["order_side"]
        order = (
            "-"
            if side == "-"
            else f"{side} {h['order_quantity']:.2f} kWh @ {h['order_price']:.3f}"
        )
        fill = (
            "-"
            if pd.isna(h["fill_price"])
            else f"{h['filled_kwh']:.2f} kWh @ {h['fill_price']:.3f}"
        )
        soc = "       -" if pd.isna(h["soc_kwh"]) else f"{h['soc_kwh']:8.3f} kWh"
        return "\n".join(
            [
                f"House {self.selected}  [{h['house_type']}]  {h['strategy']}",
                "-" * 36,
                f"Load           {h['load_kwh']:8.3f} kWh",
                f"PV             {h['pv_kwh']:8.3f} kWh",
                f"Curtailed      {h['curtailed_kwh']:8.3f} kWh",
                f"Battery flow   {h['battery_flow_kwh']:8.3f} kWh",
                f"SoC            {soc}",
                "-" * 36,
                f"Order          {order}",
                f"Fill           {fill}",
                f"Grid import    {h['grid_import_kwh']:8.3f} kWh",
                f"Grid export    {h['grid_export_kwh']:8.3f} kWh",
                f"Line loading   {h['line_loading']:8.0%}",
                "-" * 36,
                f"Paid           {h['paid']:8.3f}",
                f"Received       {h['received']:8.3f}",
                f"Balance        {h['balance']:8.3f}",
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
