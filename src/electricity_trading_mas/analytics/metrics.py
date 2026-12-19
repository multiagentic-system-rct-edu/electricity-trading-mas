"""Metrics of one run, computed from its log tables (see ``docs/metrics.md``)."""

import math

import pandas as pd

Frames = dict[str, pd.DataFrame]


def _cost(houses: pd.DataFrame) -> pd.Series:
    return houses.paid - houses.received


def _local_gain(f: Frames) -> pd.Series:
    """Money each house-step gained by trading locally instead of with the grid."""
    h = f["houses"]
    m = f["market"]
    prices = m[m.stage == "intraday"].set_index("step")[
        ["retail_price", "feed_in_price"]
    ]
    p = prices.reindex(h.step).to_numpy()
    retail, feed_in = p[:, 0], p[:, 1]
    price = h.fill_price.fillna(0.0).to_numpy()
    intraday = h.filled_kwh.to_numpy() * (
        (h.order_side == "buy") * (retail - price)
        + (h.order_side == "sell") * (price - feed_in)
    )
    c = h.committed_kwh.to_numpy()
    ahead = (c > 0) * (c * retail - h.day_ahead_paid) + (c < 0) * (
        h.day_ahead_received + c * feed_in
    )
    return pd.Series(intraday + ahead, index=h.index)


def run_metrics(
    f: Frames, step_hours: float, baseline: Frames | None = None
) -> dict[str, float]:
    """Community metrics of a run; ``savings`` needs the grid-only ``baseline``."""
    h, m, lines, t = f["houses"], f["market"], f["lines"], f["trades"]
    cost = float(_cost(h).sum())
    per_step = h.groupby("step")[["grid_import_kwh", "grid_export_kwh"]].sum()
    prices = m[m.stage == "intraday"].set_index("step")[
        ["retail_price", "feed_in_price"]
    ]
    spread = (prices.retail_price - prices.feed_in_price).reindex(t.step).to_numpy()
    loading = lines.flow_kwh.abs() / (lines.capacity_kw * step_hours)
    intraday = m[m.stage == "intraday"].buyer_price.dropna()
    savings = math.nan
    if baseline is not None:
        base = float(_cost(baseline["houses"]).sum())
        savings = (base - cost) / abs(base) if base else math.nan
    return {
        "net_cost": cost,
        "savings": savings,
        "welfare": float((t.quantity_final.to_numpy() * spread).sum()),
        "local_volume_kwh": float(t.quantity_final.sum()),
        "day_ahead_volume_kwh": float(t[t.stage == "day_ahead"].quantity_final.sum()),
        "self_sufficiency": 1 - float(h.grid_import_kwh.sum() / h.load_kwh.sum()),
        "grid_import_kwh": float(per_step.grid_import_kwh.sum()),
        "grid_export_kwh": float(per_step.grid_export_kwh.sum()),
        "peak_import_kwh": float(per_step.grid_import_kwh.max()),
        "peak_export_kwh": float(per_step.grid_export_kwh.max()),
        "overload_steps": int(lines[loading >= 1 - 1e-9].step.nunique()),
        "curtailed_kwh": float(h.curtailed_kwh.sum()),
        "trade_cut_kwh": float(m.volume_cut_kwh.sum()),
        "price_mean": float(intraday.mean()) if len(intraday) else math.nan,
        "price_std": float(intraday.std(ddof=0)) if len(intraday) else math.nan,
    }


def house_metrics(f: Frames, baseline: Frames | None = None) -> pd.DataFrame:
    """Per house: net cost, savings against ``baseline`` (money), local gain."""
    h = f["houses"].assign(net_cost=_cost(f["houses"]), local_gain=_local_gain(f))
    out = h.groupby("house_id").agg(
        house_type=("house_type", "first"),
        strategy=("strategy", "first"),
        net_cost=("net_cost", "sum"),
        local_gain=("local_gain", "sum"),
    )
    if baseline is not None:
        base = _cost(baseline["houses"]).groupby(baseline["houses"].house_id).sum()
        out["savings"] = base.reindex(out.index) - out.net_cost
    else:
        out["savings"] = math.nan
    return out.reset_index()


def learning_curve(f: Frames) -> pd.DataFrame:
    """Mean local gain per house and day, by strategy (e.g. of a training log)."""
    h = f["houses"]
    day = pd.to_datetime(h.timestamp).dt.date
    per_house = (
        h.assign(local_gain=_local_gain(f), day=day)
        .groupby(["day", "strategy", "house_id"], sort=False)
        .local_gain.sum()
    )
    return per_house.groupby(["day", "strategy"], sort=False).mean().reset_index()
