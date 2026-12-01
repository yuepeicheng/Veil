"""Movie-level split guarantees and metric helpers."""

import numpy as np
import pandas as pd
import pytest

from veil.data import MOVIE_SPLIT_FILE, PROCESSED_REVIEWS, make_movie_split
from veil.evaluate import choose_threshold, compute_metrics, expected_calibration_error, trivial_baselines


def test_make_movie_split_is_deterministic_and_complete():
    ids = [f"tt{i:07d}" for i in range(1000)]
    a = make_movie_split(ids, seed=42)
    b = make_movie_split(list(reversed(ids)), seed=42)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    assert set(a["movie_id"]) == set(ids)
    assert a["split"].value_counts().to_dict() == {"train": 800, "val": 100, "test": 100}
    c = make_movie_split(ids, seed=7)
    assert not a["split"].reset_index(drop=True).equals(c["split"].reset_index(drop=True))


def test_frozen_split_file_assigns_each_movie_once():
    split = pd.read_csv(MOVIE_SPLIT_FILE)
    assert split["movie_id"].is_unique
    assert set(split["split"]) == {"train", "val", "test"}
    assert len(split) == 1572


@pytest.mark.data
@pytest.mark.skipif(not PROCESSED_REVIEWS.exists(), reason="dataset not downloaded")
def test_no_movie_in_two_splits():
    from veil.data import load_labelled

    df = load_labelled()
    per_movie = df.groupby("movie_id")["split"].nunique()
    assert (per_movie == 1).all()
    assert len(df) == 573_913


def test_choose_threshold_maximises_f1():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.55, 0.8, 0.9])
    thr = choose_threshold(y, p)
    best = compute_metrics(y, p, thr)["f1"]
    for t in np.linspace(0.05, 0.95, 91):
        assert compute_metrics(y, p, t)["f1"] <= best + 1e-12


def test_calibration_and_baselines():
    y = np.array([0, 1] * 50)
    assert expected_calibration_error(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert expected_calibration_error(y, np.full(100, 0.9)) == pytest.approx(0.4)
    base = trivial_baselines(np.array([1] + [0] * 3))
    assert base["accuracy_blur_nothing"] == pytest.approx(0.75)
    assert base["pr_auc_random"] == pytest.approx(0.25)
