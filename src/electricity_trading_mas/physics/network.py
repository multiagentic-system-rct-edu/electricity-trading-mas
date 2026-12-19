"""Radial feeder: line flows, physical curtailment and trade-based limits.

A line is named by its child node. The root is ``"grid"``, line ``"T"`` is the
transformer and house ``i`` sits on node ``"H{i}"``.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd

from electricity_trading_mas.config import NetworkConfig
from electricity_trading_mas.market.clearing import Trade

ROOT = "grid"
EPS = 1e-12


@dataclass(frozen=True)
class Network:
    """Feeder tree: parent and capacity per line, and each house's node."""

    parent: dict[str, str]
    capacity_kw: dict[str, float]
    house_node: dict[int, str]

    def path(self, node: str) -> list[str]:
        """Return the lines from ``node`` up to the root."""
        out: list[str] = []
        while node != ROOT:
            if node not in self.parent or len(out) > len(self.parent):
                raise ValueError(f"node {node!r} does not reach {ROOT!r}")
            out.append(node)
            node = self.parent[node]
        return out


def build_network(cfg: NetworkConfig, house_ids: Sequence[int]) -> Network:
    """Build the generated or explicit feeder for ``house_ids``."""
    parent: dict[str, str] = {}
    cap: dict[str, float] = {}
    conn = (
        math.inf if cfg.connection_capacity_kw is None else cfg.connection_capacity_kw
    )
    if cfg.topology == "explicit":
        for e in cfg.edges:
            parent[e.child] = e.parent
            cap[e.child] = math.inf if e.capacity_kw is None else e.capacity_kw
        default_bus: dict[int, str] = {}
    else:
        parent["T"], cap["T"] = ROOT, cfg.transformer_capacity_kw
        per_branch = math.ceil(len(house_ids) / (cfg.branches * cfg.houses_per_bus))
        for b in range(cfg.branches):
            for d in range(per_branch):
                parent[f"B{b}.{d}"] = "T" if d == 0 else f"B{b}.{d - 1}"
                cap[f"B{b}.{d}"] = cfg.line_capacity_kw
        default_bus = {}
        for n, hid in enumerate(sorted(house_ids)):
            slot = n // cfg.houses_per_bus
            default_bus[hid] = f"B{slot % cfg.branches}.{slot // cfg.branches}"
    for hid in house_ids:
        node = f"H{hid}"
        bus = cfg.house_buses.get(hid, default_bus.get(hid))
        if bus is not None:
            if bus not in parent:
                raise ValueError(f"house {hid}: unknown bus {bus!r}")
            parent[node], cap[node] = bus, conn
        elif node not in parent:
            raise ValueError(f"house {hid} is not connected to the network")
    net = Network(parent, cap, {hid: f"H{hid}" for hid in house_ids})
    for node in parent:
        net.path(node)
    return net


def line_flows(net: Network, injection_kwh: Mapping[int, float]) -> dict[str, float]:
    """Return energy per line, positive toward the grid."""
    flows = dict.fromkeys(net.parent, 0.0)
    for hid, inj in injection_kwh.items():
        for line in net.path(net.house_node[hid]):
            flows[line] += inj
    return flows


def _downstream(net: Network) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {line: [] for line in net.parent}
    for hid, node in net.house_node.items():
        for line in net.path(node):
            out[line].append(hid)
    return out


def curtail_exports(
    net: Network,
    injection_kwh: Mapping[int, float],
    curtailable_kwh: Mapping[int, float],
    step_hours: float,
) -> dict[int, float]:
    """Curtail exports pro rata, deepest lines first, until flows fit.

    Import overloads are not touched. Returns curtailed kWh per house.
    """
    inj = {h: float(injection_kwh.get(h, 0.0)) for h in net.house_node}
    left = {h: max(float(curtailable_kwh.get(h, 0.0)), 0.0) for h in net.house_node}
    cut = dict.fromkeys(net.house_node, 0.0)
    below = _downstream(net)
    for line in sorted(net.parent, key=lambda n: -len(net.path(n))):
        excess = sum(inj[h] for h in below[line]) - net.capacity_kw[line] * step_hours
        while excess > EPS:
            can = [h for h in below[line] if inj[h] > 0 and left[h] > EPS]
            total = sum(inj[h] for h in can)
            if total <= 0:
                break
            for h in can:
                c = min(excess * inj[h] / total, left[h])
                inj[h] -= c
                left[h] -= c
                cut[h] += c
            excess = (
                sum(inj[h] for h in below[line]) - net.capacity_kw[line] * step_hours
            )
    return cut


def trade_legs(net: Network, seller: int, buyer: int) -> list[tuple[str, bool]]:
    """Return ``(line, upward)`` for each line between seller and buyer."""
    up = net.path(net.house_node[seller])
    down = net.path(net.house_node[buyer])
    shared = set(up) & set(down)
    legs = [(line, True) for line in up if line not in shared]
    return legs + [(line, False) for line in down if line not in shared]


def apply_trade_limits(
    net: Network,
    trades: Sequence[Trade],
    step_hours: float,
    factor: float,
    reject: bool = False,
) -> tuple[list[Trade], dict[str, float]]:
    """Shrink trades in order to the capacity left on their path, per direction.

    With ``reject`` a trade that does not fit whole is cut to zero.
    Returns the limited trades and the trade energy used per line.
    """
    left: dict[tuple[str, bool], float] = {}
    used = dict.fromkeys(net.parent, 0.0)
    out = []
    for t in trades:
        legs = trade_legs(net, t.seller, t.buyer)
        for leg in legs:
            left.setdefault(leg, net.capacity_kw[leg[0]] * step_hours * factor)
        q = min([t.quantity, *(left[leg] for leg in legs)])
        q = max(q, 0.0)
        if reject and q < t.quantity:
            q = 0.0
        for leg in legs:
            left[leg] -= q
            used[leg[0]] += q
        out.append(replace(t, quantity=q))
    return out, used


def path_loading(
    net: Network, flows: Mapping[str, float], house_id: int, step_hours: float
) -> float:
    """Return the highest ``|flow| / capacity`` on the house's path to the grid."""
    return max(
        (
            abs(flows[line]) / (net.capacity_kw[line] * step_hours)
            for line in net.path(net.house_node[house_id])
            if math.isfinite(net.capacity_kw[line]) and net.capacity_kw[line] > 0
        ),
        default=0.0,
    )


def layout(net: Network) -> dict[str, tuple[float, float]]:
    """Tree layout: x is depth, y is leaf order, parents at their children's mean."""
    children: dict[str, list[str]] = {}
    for child, par in net.parent.items():
        children.setdefault(par, []).append(child)
    pos: dict[str, tuple[float, float]] = {}
    next_leaf = 0.0

    def place(node: str, depth: int) -> float:
        nonlocal next_leaf
        kids = children.get(node, [])
        if kids:
            y = sum(place(k, depth + 1) for k in kids) / len(kids)
        else:
            y, next_leaf = next_leaf, next_leaf + 1
        pos[node] = (float(depth), y)
        return y

    place(ROOT, 0)
    return pos


def network_frame(net: Network) -> pd.DataFrame:
    """Return one row per node with its parent line, capacity and layout position."""
    pos = layout(net)
    house_of = {node: hid for hid, node in net.house_node.items()}
    rows = [
        {
            "line": node,
            "parent": net.parent.get(node),
            "capacity_kw": net.capacity_kw.get(node, math.nan),
            "x": x,
            "y": y,
            "house_id": house_of.get(node),
        }
        for node, (x, y) in pos.items()
    ]
    df = pd.DataFrame(rows)
    df["house_id"] = df["house_id"].astype("Int64")
    return df
