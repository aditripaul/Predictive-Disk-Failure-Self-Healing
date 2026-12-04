"""The replay demo's model description (src/simulator/scorer_card.py): the pure parts."""

from __future__ import annotations

import numpy as np

from src.simulator.scorer_card import split_windows, top_features


def test_training_ends_one_horizon_before_the_split_boundary():
    splits = {
        "train_start": "2026-01-01",
        "train_end": "2026-05-20",
        "validation_end": "2026-06-16",
    }
    assert split_windows(splits, 30) == {
        "train_start": "2026-01-01",
        "train_end": "2026-04-20",
        "validation_start": "2026-05-21",
        "validation_end": "2026-06-16",
    }


def test_top_features_are_shares_of_total_gain_largest_first():
    top = top_features(["a", "b", "c"], np.array([1.0, 6.0, 3.0]), n=2)
    assert [t["name"] for t in top] == ["b", "c"]
    assert top[0]["share"] == 0.6
