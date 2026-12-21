"""Aggregate sweep metrics over seeds and test differences between configs."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats


def summarize(
    metrics: pd.DataFrame, axes: Sequence[str], columns: Sequence[str]
) -> pd.DataFrame:
    """Mean, std, n and 95 % t-interval of each metric per config (long form)."""
    rows = []
    for key, g in metrics.groupby(list(axes), sort=False):
        labels = dict(zip(axes, key if isinstance(key, tuple) else (key, ), strict=True))
        for col in columns:
            x = g[col].dropna()
            n, mean, std = len(x), float(x.mean()), float(x.std())
            half = (
                float(stats.t.ppf(0.975, n - 1)) * std / np.sqrt(n) if n > 1 else np.nan
            )
            rows.append(labels | {
                "metric": col, "n": n, "mean": mean, "std": std,
                "ci95_low": mean - half, "ci95_high": mean + half,
            })  # fmt: skip
    return pd.DataFrame(rows)


def compare(
    metrics: pd.DataFrame,
    axis: str,
    others: Sequence[str],
    columns: Sequence[str],
) -> pd.DataFrame:
    """Each value of ``axis`` against its first value, same ``others`` and seeds.

    Gives the mean difference and p-values of a paired t-test (same seeds) and
    of Welch's t-test.
    """
    values = list(dict.fromkeys(metrics[axis]))
    ref = values[0]
    rows = []
    groups = metrics.groupby(list(others), sort=False) if others else [((), metrics)]
    for key, g in groups:
        labels = dict(
            zip(others, key if isinstance(key, tuple) else (key,), strict=True)
        )
        base = g[g[axis] == ref].set_index("seed")
        for v in values[1:]:
            other = g[g[axis] == v].set_index("seed")
            seeds = base.index.intersection(other.index)
            for col in columns:
                a, b = base.loc[seeds, col], other.loc[seeds, col]
                rows.append(labels | {
                    axis: v, "reference": ref, "metric": col, "n": len(seeds),
                    "mean_diff": float((b - a).mean()),
                    "p_paired": float(stats.ttest_rel(b, a).pvalue),
                    "p_welch": float(stats.ttest_ind(b, a, equal_var=False).pvalue),
                })  # fmt: skip
    return pd.DataFrame(rows)
