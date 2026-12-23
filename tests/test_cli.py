"""The CLI behaves the way a script expects: exit codes and file handling."""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest

from egplate import cli
from conftest import synthetic_plate


def test_missing_image_returns_2(tmp_path):
    assert cli.main([str(tmp_path / "nope.jpg")]) == 2


def test_corrupt_image_returns_2(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert cli.main([str(bad)]) == 2


def test_out_with_several_images_is_rejected(plate_path):
    with pytest.raises(SystemExit):
        cli.main([plate_path, plate_path, "--out", "x.png"])


def test_out_dir_writes_one_file_per_image(tmp_path, plate_image):
    first, second = tmp_path / "a.jpg", tmp_path / "b.jpg"
    cv2.imwrite(str(first), plate_image)
    cv2.imwrite(str(second), synthetic_plate(width=280, height=96))
    out = tmp_path / "out"
    code = cli.main([str(first), str(second), "--out-dir", str(out)])
    assert code in (0, 1)
    assert len(list(out.glob("*.png"))) == 2


def test_grayscale_and_16bit_input_do_not_crash(tmp_path, plate_image):
    gray = cv2.cvtColor(plate_image, cv2.COLOR_BGR2GRAY)
    g16 = (gray.astype(np.uint16) * 257)
    p1, p2 = tmp_path / "g.png", tmp_path / "g16.png"
    cv2.imwrite(str(p1), gray)
    cv2.imwrite(str(p2), g16)
    assert cli.main([str(p1), str(p2), "--json"]) in (0, 1)
