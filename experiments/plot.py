"""Plots from a sweep's CSVs: ``uv run python experiments/plot.py results/mvp``.

Run ``experiments/stats.py`` first. Writes PNGs to ``<result_dir>/plots``. Also
plots ``results/bench_clearing/clearing.csv`` when it exists.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
STRATEGIES = ["truthful", "greedy", "adaptive", "q_learning", "roth_erev", "mixed"]
MARKETS = [
    "double_auction", "double_auction + day-ahead",
    "continuous", "continuous + day-ahead",
]  # fmt: skip
LABELS = {
    "savings": "Savings vs grid only",
    "welfare": "Welfare, money",
    "local_volume_kwh": "Local volume, kWh",
    "self_sufficiency": "Self-sufficiency",
    "peak_import_kwh": "Peak grid import per step, kWh",
    "price_std": "Std of clearing price",
    "trade_cut_kwh": "Trades cut by line limits, kWh",
    "step_seconds": "Time per step, s",
    "local_gain": "Gain from local trading per house, money",
    "seconds": "Time per clearing, s",
}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "font.size": 9,
    "axes.titlesize": 10, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6,
})  # fmt: skip


def ordered(values: pd.Series, order: list[str]) -> list[str]:
    """Values present, in the fixed ``order`` first, then the rest."""
    present = set(values)
    return [v for v in dict.fromkeys([*order, *values]) if v in present]


def color(name: str, order: list[str]) -> str:
    """Color fixed by the entity's place in ``order``, not by what is shown."""
    i = order.index(name) if name in order else len(order)
    return PALETTE[i % len(PALETTE)]


def market(df: pd.DataFrame) -> pd.Series:
    """One label per market: mechanism, plus day-ahead stage if on."""
    name = df["market.mechanism"].astype(str)
    if "market.day_ahead.enabled" in df:
        on = df["market.day_ahead.enabled"].astype(str).str.lower() == "true"
        name = name.where(~on, name + " + day-ahead")
    return name


def bars(s: pd.DataFrame, metric: str, path: Path, by: str = "strategies") -> None:
    """Mean ± 95 % CI: groups by ``by``, one bar per market, panel per size."""
    s = s[s.metric == metric].assign(market=market)
    sizes = sorted(s["houses.count"].unique())
    groups = ordered(s[by], STRATEGIES)
    markets = ordered(s.market, MARKETS)
    width = 0.8 / len(markets)
    fig, axes = plt.subplots(
        1, len(sizes), figsize=(3.6 * len(sizes), 3.4), sharey=True, squeeze=False
    )
    for ax, n in zip(axes[0], sizes, strict=True):
        for i, m in enumerate(markets):
            d = s[(s["houses.count"] == n) & (s.market == m)].set_index(by)
            d = d.reindex(groups)
            x = [j + (i - (len(markets) - 1) / 2) * width for j in range(len(groups))]
            err = [d["mean"] - d.ci95_low, d.ci95_high - d["mean"]]
            ax.bar(x, d["mean"], width, color=color(m, MARKETS), ec="white", label=m)
            ax.errorbar(x, d["mean"], err, fmt="none", ecolor="#444444", lw=1)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(groups)), groups, rotation=30, ha="right")
        ax.set_title(f"{n} houses")
    axes[0][0].set_ylabel(LABELS.get(metric, metric))
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle(f"{LABELS.get(metric, metric)}: mean and 95 % CI over seeds")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def lines(
    d: pd.DataFrame,
    x: str,
    y: str,
    series: str,
    order: list[str],
    path: Path,
    title: str,
    **kw: str,
) -> None:
    """Mean of ``y`` over ``x``, one line per ``series`` with a 95 % band."""
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name in ordered(d[series], order):
        g = d[d[series] == name].groupby(x)[y]
        mean, half = g.mean(), 1.96 * g.sem().fillna(0)
        c = color(name, order)
        ax.plot(mean.index, mean, color=c, marker="o", label=name)
        ax.fill_between(mean.index, mean - half, mean + half, color=c, alpha=0.15)
        ax.set_xticks(mean.index)
    ax.set(xlabel=kw.get("xlabel", x), ylabel=LABELS.get(y, y), title=title)
    if kw.get("log"):
        ax.set(xscale="log", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Plot every chart the result dir has data for."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result_dir", type=Path)
    out = p.parse_args().result_dir
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    summary = out / "summary.csv"
    if summary.exists() and "houses.count" in pd.read_csv(summary, nrows=0):
        s = pd.read_csv(summary, keep_default_na=False, na_values=[""])
        cols = set(s.columns)
        for metric in LABELS:
            if metric in set(s.metric) and {"market.mechanism", "strategies"} <= cols:
                bars(s, metric, plots / f"{metric}.png")
    strategies = out / "strategies.csv"
    if strategies.exists() and "strategies" in pd.read_csv(strategies, nrows=0):
        s = pd.read_csv(strategies, keep_default_na=False, na_values=[""])
        mixed = s[s.strategies == "mixed"].drop(columns="strategies")
        if len(mixed):
            bars(mixed, "local_gain", plots / "mixed_local_gain.png", by="strategy")
    learning = out / "learning.csv"
    if learning.exists():
        lc = pd.read_csv(learning, keep_default_na=False, na_values=[""])
        lc = lc[lc.strategy.isin(["q_learning", "roth_erev"])]
        lc["day"] = pd.to_datetime(lc.day).rank(method="dense").astype(int)
        lines(
            lc, "day", "local_gain", "strategy", STRATEGIES,
            plots / "learning_curve.png",
            "Training: daily gain per house, mean and 95 % CI", xlabel="Training day",
        )  # fmt: skip
    metrics = pd.read_csv(out / "metrics.csv", keep_default_na=False, na_values=[""])
    if "houses.count" in metrics and "market.mechanism" in metrics:
        lines(
            metrics.assign(market=market), "houses.count", "step_seconds", "market",
            MARKETS, plots / "step_time.png", "Time per step by network size",
            xlabel="Houses",
        )  # fmt: skip
    bench = Path("results/bench_clearing/clearing.csv")
    if bench.exists():
        b = pd.read_csv(bench)
        lines(
            b, "orders", "seconds", "mechanism", ["double_auction", "mcafee",
            "continuous"], bench.parent / "clearing.png",
            "Clearing time by number of orders", xlabel="Orders", log="yes",
        )  # fmt: skip
    print(plots)


if __name__ == "__main__":
    main()
