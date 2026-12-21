import pandas as pd
import pytest
from scipy import stats as st

from electricity_trading_mas.analytics.stats import compare, summarize

M = pd.DataFrame({
    "mech": ["a"] * 4 + ["b"] * 4,
    "seed": [0, 1, 2, 3] * 2,
    "savings": [0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.5, 0.6],
})  # fmt: skip


def test_summarize_mean_std_ci():
    s = summarize(M, ["mech"], ["savings"]).set_index("mech")
    a = s.loc["a"]
    assert a.n == 4 and a["mean"] == pytest.approx(0.25)
    assert a["std"] == pytest.approx(pd.Series([0.1, 0.2, 0.3, 0.4]).std())
    half = st.t.ppf(0.975, 3) * a["std"] / 2
    assert a.ci95_low == pytest.approx(0.25 - half)
    assert a.ci95_high == pytest.approx(0.25 + half)


def test_compare_against_first_value_paired_and_welch():
    c = compare(M, "mech", [], ["savings"])
    assert len(c) == 1
    r = c.iloc[0]
    assert (r.mech, r.reference) == ("b", "a")
    assert r.mean_diff == pytest.approx(0.15)
    a, b = M.savings[:4], M.savings[4:]
    assert r.p_paired == pytest.approx(st.ttest_rel(b, a).pvalue)
    assert r.p_welch == pytest.approx(st.ttest_ind(b, a, equal_var=False).pvalue)
