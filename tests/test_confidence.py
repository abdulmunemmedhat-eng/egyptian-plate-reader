"""Confidence calibration and the plausibility check."""

import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import confidence as K


def test_plausibility_bounds():
    assert K.plausible("١٢٣٤", "سطن")
    assert K.plausible("١", "و")
    assert not K.plausible("", "سطن")            # no digits
    assert not K.plausible("١٢٣٤", "")           # no letters
    assert not K.plausible("١٢٣٤٥٦", "سطن")      # six digits
    assert not K.plausible("١٢٣٤", "سطنب")       # four letters


def test_calibrator_is_monotonic_in_confidence():
    X = np.array([[0.2, 0.1, 0.75, 1.0], [0.9, 0.8, 0.75, 1.0],
                  [0.5, 0.3, 0.5, 1.0], [0.95, 0.9, 0.75, 1.0]], np.float32)
    y = np.array([0, 1, 0, 1], np.float32)
    cal = K.ConfidenceCalibrator.fit(X, y)
    low = cal(K.features(0.2, 0.1, 6, 1.0))
    high = cal(K.features(0.95, 0.9, 6, 1.0))
    assert high > low
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0


def test_calibrator_roundtrip(tmp_path):
    cal = K.ConfidenceCalibrator(np.array([1.0, -0.5, 0.2, 0.0], np.float32), -0.3)
    path = tmp_path / "cal.npz"
    cal.save(str(path))
    loaded = K.ConfidenceCalibrator.load(str(path))
    assert abs(loaded(K.features(0.5, 0.4, 6, 1.0)) - cal(K.features(0.5, 0.4, 6, 1.0))) < 1e-6
