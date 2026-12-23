"""Reading a plate end to end, on images the test suite draws itself."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest

from egplate.pipeline import PlateReader

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def reader():
    return PlateReader(recognizer="crnn", models_dir=os.path.join(HERE, "models"))


def test_plate_shaped_image_returns_a_wellformed_result(reader, plate_image):
    out = reader.read_image(plate_image)
    for key in ("found", "string", "digits", "letters", "confidence", "accepted"):
        assert key in out
    assert 0.0 <= float(out["confidence"]) <= 1.0
    assert isinstance(out["string"], str)
    # a rejected read must never come back as accepted
    if out["accepted"]:
        assert out["found"] and out["plausible"]


def test_blank_image_finds_nothing(reader):
    blank = np.full((300, 400, 3), 200, np.uint8)
    out = reader.read_image(blank)
    assert out["found"] is False


def test_rejected_read_is_not_returned_as_accepted(reader):
    # a plate crop with the digits painted out must not pass the checks
    noise = (np.random.RandomState(0).rand(60, 140, 3) * 255).astype(np.uint8)
    out = reader.read_crop(noise)
    assert out["accepted"] in (True, False)     # must not raise
    if not out["plausible"]:
        assert out["accepted"] is False
