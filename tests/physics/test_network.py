import math

import pytest

from electricity_trading_mas.config import EdgeConfig, NetworkConfig
from electricity_trading_mas.market.clearing import Trade
from electricity_trading_mas.physics.network import (
    apply_trade_limits,
    build_network,
    curtail_exports,
    layout,
    line_flows,
    network_frame,
    path_loading,
)


def fixture(transformer=10.0, a=6.0):
    edges = [
        EdgeConfig(parent="grid", child="T", capacity_kw=transformer),
        EdgeConfig(parent="T", child="A", capacity_kw=a),
        EdgeConfig(parent="A", child="H1"),
        EdgeConfig(parent="A", child="H2"),
        EdgeConfig(parent="T", child="H3"),
    ]
    return build_network(NetworkConfig(topology="explicit", edges=edges), [1, 2, 3])


def test_generated_topology():
    net = build_network(NetworkConfig(branches=2, houses_per_bus=2), list(range(8)))
    assert {n for n in net.parent if n.startswith("B")} == {
        "B0.0",
        "B0.1",
        "B1.0",
        "B1.1",
    }
    assert net.parent["B0.1"] == "B0.0" and net.parent["B0.0"] == "T"
    assert (
        net.parent["H0"] == "B0.0"
        and net.parent["H2"] == "B1.0"
        and net.parent["H4"] == "B0.1"
    )
    assert net.capacity_kw["T"] == 100 and net.capacity_kw["B0.0"] == 30
    assert math.isinf(net.capacity_kw["H0"])
    for hid in range(8):
        node = net.house_node[hid]
        while node != "grid":
            node = net.parent[node]


def test_house_buses_override_and_connection_capacity():
    cfg = NetworkConfig(house_buses={0: "B1.1"}, connection_capacity_kw=7.0)
    net = build_network(cfg, list(range(8)))
    assert net.parent["H0"] == "B1.1" and net.capacity_kw["H0"] == 7.0


def test_unknown_bus_rejected():
    with pytest.raises(ValueError, match="X9"):
        build_network(NetworkConfig(house_buses={0: "X9"}), list(range(4)))


def test_explicit_house_without_bus_rejected():
    with pytest.raises(ValueError, match="4"):
        edges = [EdgeConfig(parent="grid", child="T")]
        build_network(NetworkConfig(topology="explicit", edges=edges), [4])


def test_line_flows():
    f = line_flows(fixture(), {1: 5, 2: 4, 3: -2})
    assert f["A"] == 9 and f["T"] == 7 and f["H3"] == -2


def test_curtail_pro_rata_by_export():
    c = curtail_exports(fixture(), {1: 5, 2: 4, 3: -2}, {1: 5, 2: 4, 3: 0}, 1)
    assert c[1] == pytest.approx(5 / 3) and c[2] == pytest.approx(4 / 3) and c[3] == 0


def test_curtail_capped_by_curtailable():
    c = curtail_exports(fixture(), {1: 5, 2: 4, 3: 0}, {1: 1, 2: 4, 3: 0}, 1)
    assert c[1] == pytest.approx(1) and c[2] == pytest.approx(2)


def test_no_curtailment_when_within_limits():
    c = curtail_exports(fixture(), {1: 2, 2: 2, 3: 0}, {1: 2, 2: 2, 3: 0}, 1)
    assert all(v == 0 for v in c.values())


def test_nested_overload_bottom_up():
    net = fixture(transformer=3)
    inj = {1: 5, 2: 4, 3: 2}
    c = curtail_exports(net, inj, inj, 1)
    flows = line_flows(net, {h: inj[h] - c[h] for h in inj})
    assert all(flows[line] <= net.capacity_kw[line] + 1e-9 for line in flows)


def test_import_overload_not_curtailed():
    c = curtail_exports(fixture(), {1: -5, 2: -4, 3: 0}, {1: 0, 2: 0, 3: 0}, 1)
    assert all(v == 0 for v in c.values())


def test_step_hours_scale_capacity():
    c = curtail_exports(fixture(), {1: 2, 2: 2, 3: 0}, {1: 2, 2: 2, 3: 0}, 0.25)
    assert sum(c.values()) == pytest.approx(4 - 1.5)


def test_trade_limits_shrink_in_order():
    t, used = apply_trade_limits(
        fixture(), [Trade(1, 3, 5, 0.2, 0.2), Trade(2, 3, 4, 0.2, 0.2)], 1, 1.0
    )
    assert [x.quantity for x in t] == [5, 1] and used["A"] == 6 and used["T"] == 0


def test_trade_limits_factor():
    t, _ = apply_trade_limits(
        fixture(), [Trade(1, 3, 5, 0.2, 0.2), Trade(2, 3, 4, 0.2, 0.2)], 1, 0.5
    )
    assert [x.quantity for x in t] == [3, 0]


def test_trade_within_branch_ignores_upstream():
    t, used = apply_trade_limits(fixture(a=1), [Trade(1, 2, 5, 0.2, 0.2)], 1, 1.0)
    assert t[0].quantity == 5 and used["A"] == 0


def test_opposite_directions_do_not_cancel():
    t, _ = apply_trade_limits(
        fixture(),
        [Trade(1, 3, 6, 0.2, 0.2), Trade(3, 1, 6, 0.2, 0.2), Trade(2, 3, 1, 0.2, 0.2)],
        1,
        1.0,
    )
    assert [x.quantity for x in t] == [6, 6, 0]


def test_path_loading():
    net = fixture()
    assert path_loading(
        net, line_flows(net, {1: 3, 2: 0, 3: -5}), 1, 1
    ) == pytest.approx(0.5)


def test_layout_depth():
    pos = layout(fixture())
    assert pos["grid"][0] == 0 and pos["T"][0] + 1 == pos["A"][0]
    assert set(pos) == {"grid", "T", "A", "H1", "H2", "H3"}
    assert pos["A"][1] == pytest.approx((pos["H1"][1] + pos["H2"][1]) / 2)


def test_network_frame():
    df = network_frame(fixture())
    assert list(df.columns) == ["line", "parent", "capacity_kw", "x", "y", "house_id"]
    assert df.set_index("line").loc["H2", "house_id"] == 2
    assert len(df) == 6


def test_cycle_rejected():
    edges = [EdgeConfig(parent="A", child="T"), EdgeConfig(parent="T", child="A")]
    with pytest.raises(ValueError, match="reach"):
        build_network(
            NetworkConfig(topology="explicit", edges=edges, house_buses={1: "A"}), [1]
        )


def test_trade_limits_reject_drops_trades_that_do_not_fit():
    t, used = apply_trade_limits(
        fixture(),
        [Trade(1, 3, 5, 0.2, 0.2), Trade(2, 3, 4, 0.2, 0.2), Trade(2, 3, 1, 0.2, 0.2)],
        1,
        1.0,
        reject=True,
    )
    assert [x.quantity for x in t] == [5, 0, 1] and used["A"] == 6
