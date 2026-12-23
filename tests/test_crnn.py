"""CTC encoding/decoding and input preparation."""

import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import crnn


def test_encode_decode_roundtrip():
    text = "١٢٣٤|نطس"
    ids = crnn.encode(text)
    assert crnn.decode_greedy(ids) == text


def test_doubled_characters_survive_decoding():
    """Two identical characters in a row need a blank between them (CTC)."""
    four = crnn.CHAR_TO_IDX["٤"]
    sep = crnn.CHAR_TO_IDX["|"]
    # frames: ٤ ٤ | ٤ ... with a blank separating the two ٤ frames
    frames = [four, four, crnn.BLANK, four, sep]
    assert crnn.decode_greedy(frames) == "٤٤|"


def test_repeats_without_blank_collapse():
    four = crnn.CHAR_TO_IDX["٤"]
    assert crnn.decode_greedy([four, four, four]) == "٤"


def test_blank_and_repeats_collapse():
    # blank = 0, repeated frames of the same class collapse to one character
    seq = [0, 5, 5, 0, 0, 5, 0]
    assert crnn.decode_greedy(seq) == "".join(crnn.VOCAB[i - 1] for i in (5, 5))


def test_split_visual_uses_separator():
    digits, letters = crnn.split_visual("١٢٣٤|نطس")
    assert digits == "١٢٣٤"
    assert letters == "سطن"


def test_split_visual_without_separator_falls_back_to_types():
    digits, letters = crnn.split_visual("١٢٣٤نطس")
    assert digits == "١٢٣٤"
    assert letters == "سطن"


def test_preprocess_shapes_and_dtypes():
    import cv2
    img = (np.random.rand(60, 120, 3) * 255).astype(np.uint8)
    x = crnn.preprocess_plate(img)
    assert x.shape == (1, crnn.IMG_H, crnn.IMG_W)
    assert x.dtype == np.float32
    assert -1.5 <= float(x.min()) and float(x.max()) <= 1.5
    # grayscale and 16-bit input must not crash
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    assert crnn.preprocess_plate(gray).shape == (1, crnn.IMG_H, crnn.IMG_W)
    deep = (gray.astype(np.uint16) * 257)
    assert crnn.preprocess_plate(deep).shape == (1, crnn.IMG_H, crnn.IMG_W)
