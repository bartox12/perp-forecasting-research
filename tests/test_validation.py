"""Tests for walk-forward splits: no training label may reach into the test block."""

from __future__ import annotations

import numpy as np
import pytest

from perp_research.validation import walk_forward

HOUR = np.timedelta64(1, "h")


def hourly_samples(n: int, horizon_hours: int):
    t = np.datetime64("2026-01-01T00") + np.arange(n) * HOUR
    return t, t + horizon_hours * HOUR


def test_test_blocks_are_consecutive_and_cover_the_end():
    t, end = hourly_samples(100, 1)
    folds = walk_forward(t, end, n_folds=5, first_test_fraction=0.5)
    tested = np.concatenate([f.test for f in folds])
    assert tested.tolist() == list(range(50, 100))
    assert all(np.all(np.diff(f.test) == 1) for f in folds)


def test_training_labels_end_before_test_starts():
    t, end = hourly_samples(200, 8)  # 8 h target, overlapping labels
    for fold in walk_forward(t, end, n_folds=4, gap=np.timedelta64(2, "h")):
        test_start = t[fold.test[0]]
        assert end[fold.train].max() <= test_start - 2 * HOUR
        assert set(fold.train).isdisjoint(fold.test)


def test_purging_drops_exactly_the_overlapping_samples():
    t, end = hourly_samples(100, 8)
    fold = walk_forward(t, end, n_folds=1, first_test_fraction=0.5)[0]
    # test starts at sample 50; samples 43..49 have labels ending after hour 50 -> purged
    assert fold.train.tolist() == list(range(0, 43))


def test_training_window_grows():
    t, end = hourly_samples(120, 1)
    sizes = [len(f.train) for f in walk_forward(t, end, n_folds=3)]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]


def test_unsorted_input_is_rejected():
    t, end = hourly_samples(10, 1)
    with pytest.raises(ValueError):
        walk_forward(t[::-1], end[::-1], n_folds=2)
