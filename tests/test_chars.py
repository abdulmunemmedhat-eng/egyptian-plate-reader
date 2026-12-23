"""Character set, ordering and formatting rules."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import chars as C


def test_digits_are_read_left_to_right():
    pairs = [("٤", 40.0), ("١", 10.0), ("٢", 20.0), ("٣", 30.0)]
    digits, letters = C.order_plate(pairs)
    assert digits == "١٢٣٤"
    assert letters == ""


def test_letters_are_read_right_to_left():
    # printed left to right as ج ب ط, read as ط ب ج
    pairs = [("ج", 10.0), ("ب", 20.0), ("ط", 30.0)]
    digits, letters = C.order_plate(pairs)
    assert digits == ""
    assert letters == "طبج"


def test_full_plate_order():
    pairs = [("٤", 10.0), ("٥", 20.0), ("ج", 70.0), ("ب", 80.0), ("ط", 90.0)]
    digits, letters = C.order_plate(pairs)
    assert C.format_plate(digits, letters) == "٤٥ ط ب ج"


def test_ascii_digits():
    assert C.to_ascii_digits("١٢٣٤") == "1234"
    assert C.to_ascii_digits("س ط ن") == "س ط ن"
