import pandas as pd
import pytest
import yaml

from electricity_trading_mas.analytics.experiments import Sweep, expand, run_sweep

LEARNERS = "[{name: q_learning, share: 0.5}, {name: roth_erev, share: 0.5}]"
SWEEP = {
    "name": "tiny",
    "seeds": [1, 2],
    "set": ["run.days=1", "run.step_minutes=60", "houses.count=4", "run.train_days=1"],
    "grid": {
        "market.mechanism": ["double_auction", "continuous"],
        "strategies": {
            "truthful": "[{name: truthful, share: 1.0}]",
            "learners": LEARNERS,
        },
    },
}


def test_expand_product_with_labels():
    tasks = expand(Sweep.model_validate(SWEEP))
    assert len(tasks) == 8
    t = tasks[-1]
    assert t.labels == {"market.mechanism": "continuous", "strategies": "learners"}
    assert t.seed == 2
    assert (
        "strategies=[{name: q_learning, share: 0.5}, {name: roth_erev, share: 0.5}]"
        in t.overrides
    )


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sweep")
    path = tmp / "tiny.yaml"
    path.write_text(yaml.safe_dump(SWEEP))
    return run_sweep(path, tmp / "results", jobs=1)


def test_metrics_one_row_per_run_with_savings(out):
    m = pd.read_csv(out / "metrics.csv")
    assert len(m) == 8
    assert {"market.mechanism", "strategies", "seed", "savings", "step_seconds"} <= set(
        m.columns
    )
    assert m.savings.notna().all()


def test_houses_and_learning_written(out):
    h = pd.read_csv(out / "houses.csv")
    assert len(h) == 8 * 4 and h.savings.notna().all()
    lc = pd.read_csv(out / "learning.csv")
    assert set(lc.strategies) == {"learners"}
    assert set(lc.strategy) == {"q_learning", "roth_erev"}
    assert (out / "sweep.yaml").exists()


def test_parallel_matches_sequential(out, tmp_path):
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(SWEEP))
    par = run_sweep(path, tmp_path / "results", jobs=2)
    cols = ["seed", "savings", "net_cost", "welfare"]
    pd.testing.assert_frame_equal(
        pd.read_csv(out / "metrics.csv")[cols], pd.read_csv(par / "metrics.csv")[cols]
    )
