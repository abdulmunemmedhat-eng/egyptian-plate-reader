"""Egyptian plate character set and string helpers.

An Egyptian plate (2008 layout) has three parts:

    +-----------------------------------+
    | EGYPT                    مصر      |   <- coloured band
    +------------------+----------------+
    |  1 2 3 4         |   ط ب ج        |   <- left cell: digits, right cell: letters
    +------------------+----------------+

Digits are Arabic-Indic (٠١٢٣٤٥٦٧٨٩) and are read left to right, like any number.
The letters are read right to left, as Arabic text is, so the rightmost letter
is the first one of the registration.  Example: the plate above is
"١٢٣٤ ط ب ج".
"""

DIGITS = "٠١٢٣٤٥٦٧٨٩"
# Letters that appear on Egyptian plates (the traffic department uses a fixed set).
LETTERS = "أبجدرسصطعفقلمنوىھ"

CHARSET = DIGITS + LETTERS

# Arabic-Indic digit -> ASCII digit, used for the "machine" reading of a plate.
DIGIT_TO_ASCII = {a: b for a, b in zip(DIGITS, "0123456789")}

# Common OCR confusions between Arabic glyphs that look alike on a plate.
CONFUSABLE = {
    "ھ": "ه",
    "ى": "ي",
    "أ": "ا",
}


def normalize_char(ch: str) -> str:
    """Fold visually equivalent Arabic forms so comparisons are fair."""
    return CONFUSABLE.get(ch, ch)


def to_ascii_digits(text: str) -> str:
    """Convert Arabic-Indic digits to ASCII digits, leaving other characters alone."""
    return "".join(DIGIT_TO_ASCII.get(c, c) for c in text)


def is_digit(ch: str) -> bool:
    return ch in DIGITS


def split_digits_letters(chars):
    """Split an unordered list of characters into (digits, letters)."""
    digits = [c for c in chars if c in DIGITS]
    letters = [c for c in chars if c not in DIGITS]
    return digits, letters


def order_plate(chars_with_x):
    """Build the plate string from (char, x_center) pairs.

    Digits are ordered left to right (numeric order), letters right to left
    (Arabic reading order), which matches how the plate is written in
    Egyptian documents.
    """
    digits = sorted([(c, x) for c, x in chars_with_x if c in DIGITS], key=lambda t: t[1])
    letters = sorted([(c, x) for c, x in chars_with_x if c not in DIGITS], key=lambda t: -t[1])
    return "".join(c for c, _ in digits), "".join(c for c, _ in letters)


def format_plate(digits: str, letters: str) -> str:
    """Human-readable plate string, e.g. '١٢٣٤ ط ب ج'."""
    return (digits + " " + " ".join(letters)).strip()
