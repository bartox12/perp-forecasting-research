"""Walk-forward splits for time series, with purging and a gap.

Walk-forward: train on the past, test on the block right after it, then move
forward and repeat. The training window grows (expanding window).

Each sample has two times:
    sample_time  when we make the forecast (features may only use data up to here)
    label_end    when the thing we forecast is fully known (e.g. sample_time + 8 h)

Purging: a training sample whose label ends inside the test block has "seen"
prices from the test period, so we drop it. With an 8 h target, the last
8 hours of samples before each test block are dropped from training.

Gap: we additionally require training labels to end at least `gap` before the
test block starts. This guards against slow-moving features (e.g. 24 h rolling
averages) making the end of training and the start of testing look alike.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NO_GAP = np.timedelta64(0, "s")


@dataclass(frozen=True)
class Fold:
    train: np.ndarray  # row indices used for fitting
    test: np.ndarray  # row indices used for evaluation, one consecutive block


def walk_forward(
    sample_time: np.ndarray,
    label_end: np.ndarray,
    n_folds: int,
    first_test_fraction: float = 0.5,
    gap: np.timedelta64 = NO_GAP,
) -> list[Fold]:
    """Split sorted samples into `n_folds` test blocks covering the last part of the data.

    The first `first_test_fraction` of samples is only ever used for training.
    The rest is cut into `n_folds` consecutive test blocks of (almost) equal size.
    """
    sample_time = np.asarray(sample_time)
    label_end = np.asarray(label_end)
    if np.any(np.diff(sample_time) < np.timedelta64(0, "s")):
        raise ValueError("samples must be sorted by sample_time")
    if np.any(label_end < sample_time):
        raise ValueError("label_end must not be before sample_time")

    n = len(sample_time)
    first_test = int(n * first_test_fraction)
    blocks = np.array_split(np.arange(first_test, n), n_folds)

    folds = []
    for test in blocks:
        test_start = sample_time[test[0]]
        # Train: earlier samples whose label is fully known `gap` before the test block starts.
        train = np.flatnonzero((sample_time < test_start) & (label_end <= test_start - gap))
        folds.append(Fold(train=train, test=test))
    return folds
