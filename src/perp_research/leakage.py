"""Detect look-ahead in feature code: a feature must not change when we delete the future.

Idea: compute features once on all the data, and again on data cut off at time c.
For every row up to c the two results must be identical. If a feature at time
t uses anything after t (a centered rolling window, a shift(-1), a full-sample
normalisation), cutting off the future changes it and the check fails.

This catches leaks in how features are computed. It cannot catch leaks in how
the data was collected (e.g. a value timestamped before it was published).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime

import polars as pl


def assert_no_lookahead(
    make_features: Callable[[pl.DataFrame], pl.DataFrame],
    data: pl.DataFrame,
    cut_times: Sequence[datetime],
    time_col: str = "ts",
) -> None:
    """Raise AssertionError if any feature at time <= c depends on data after c."""
    full = make_features(data)
    for cut in cut_times:
        truncated = make_features(data.filter(pl.col(time_col) <= cut))
        expected = full.filter(pl.col(time_col) <= cut)
        if truncated.columns != expected.columns or truncated.height != expected.height:
            raise AssertionError(f"cut at {cut}: output shape or columns differ")
        for name in expected.columns:
            a, b = expected[name], truncated[name]
            # Equal values, or both missing. A comparison with a null gives null,
            # and polars' .all() skips nulls, so nulls must become False first.
            same = ((a == b) | (a.is_null() & b.is_null())).fill_null(False)
            if a.dtype.is_float():
                same = same | (a.is_nan() & b.is_nan()).fill_null(False)
            if not same.all():
                first_bad = expected[time_col].filter(~same)[0]
                raise AssertionError(
                    f"feature '{name}' changes when data after {cut} is removed "
                    f"(first differing row at {first_bad}): it looks into the future"
                )
