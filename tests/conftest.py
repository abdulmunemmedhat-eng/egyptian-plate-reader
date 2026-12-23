"""Test fixtures.

Every test image is drawn by the test suite itself. No photo from any dataset is
included in this repository, so no test depends on one.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def synthetic_plate(width=320, height=110):
    """A plate-shaped image: coloured band on the left, dark glyphs on a light field.

    Deliberately crude. The tests use it to exercise plumbing (file handling, exit
    codes, the shape of the result), never accuracy.
    """
    img = np.full((height, width, 3), 235, np.uint8)
    img[:8, :] = 40
    img[-8:, :] = 40
    band_w = int(width * 0.18)
    img[:, :band_w] = (150, 90, 40)
    rng = np.random.RandomState(0)
    x = band_w + 12
    while x < width - 30:
        w = int(rng.randint(10, 20))
        h = int(height * 0.45)
        y0 = (height - h) // 2
        img[y0:y0 + h, x:x + w] = 30
        x += w + int(rng.randint(6, 12))
    return img


@pytest.fixture
def plate_image():
    return synthetic_plate()


@pytest.fixture
def plate_path(tmp_path, plate_image):
    import cv2

    path = tmp_path / "plate.jpg"
    cv2.imwrite(str(path), plate_image)
    return str(path)
