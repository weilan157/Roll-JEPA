"""Tests for V2.1 P0 diagnostic helpers."""

from __future__ import annotations

import numpy as np

from experiments.robotwin_v2.detailed_eval import _event_counts


def _states() -> np.ndarray:
    # Two transitions: close at step 10, open at step 20.
    return np.array([1] * 10 + [0] * 10 + [1] * 12, dtype=bool)


def test_gripper_event_counts_exact_and_tolerant_matching():
    target = _states()
    mask = np.ones(32, dtype=bool)
    exact = _event_counts(target, target, mask)
    assert exact["tp"] == 2
    assert exact["fp"] == 0
    assert exact["fn"] == 0
    assert exact["timing_abs"] == 0.0

    shifted = np.roll(target, 1)
    tolerant = _event_counts(target, shifted, mask, tolerance=1)
    assert tolerant["tp"] == 2
    assert tolerant["fp"] == 0
    assert tolerant["fn"] == 0
    assert tolerant["timing_abs"] == 2.0

    strict = _event_counts(target, shifted, mask, tolerance=0)
    assert strict["tp"] == 0
    assert strict["fn"] == 2
    assert strict["fp"] == 2


def test_gripper_event_counts_missing_events():
    target = _states()
    mask = np.ones(32, dtype=bool)
    missing = _event_counts(target, np.ones(32, dtype=bool), mask)
    assert missing["tp"] == 0
    assert missing["fp"] == 0
    assert missing["fn"] == 2
