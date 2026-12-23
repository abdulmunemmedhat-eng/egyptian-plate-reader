"""Keep plate numbers out of the result files.

The metrics in ``results/*.json`` are counts and rates, but the failure lists also
quote the plate itself. This replaces a plate string with its shape (how many digits,
how many letters) and, where the record holds both a ground truth and a prediction,
with an edit count. The plate id stays, so any record can still be looked up in the
dataset, and the numbers in the file are untouched.
"""

import difflib

ARABIC_DIGITS = set("٠١٢٣٤٥٦٧٨٩")
PLATE_KEYS = ("gt", "pred", "ground_truth", "predicted", "plate", "string", "read")


def looks_like_plate(value):
    if not isinstance(value, str) or not value.strip():
        return False
    return any(ch in ARABIC_DIGITS for ch in value)


def shape(plate):
    """'4d+3l' for a plate with four digits and three letters."""
    digits = sum(1 for ch in plate if ch in ARABIC_DIGITS)
    letters = sum(1 for ch in plate if ch.isalpha())
    return f"{digits}d+{letters}l"


def edit_counts(truth, read):
    """How many characters were substituted, deleted or inserted."""
    sub = dele = ins = 0
    truth = "".join(truth.split())            # spaces are layout, not characters
    read = "".join(read.split())
    matcher = difflib.SequenceMatcher(None, truth, read)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace":
            sub += max(i2 - i1, j2 - j1)
        elif tag == "delete":
            dele += i2 - i1
        elif tag == "insert":
            ins += j2 - j1
    return {"sub": sub, "del": dele, "ins": ins}


def redact_record(record):
    """Replace the plate strings in one failure record, in place."""
    if not isinstance(record, dict):
        return record
    truth = record.get("gt") or record.get("ground_truth")
    read = record.get("pred") or record.get("predicted")
    if looks_like_plate(truth):
        record["gt_shape"] = shape(truth)
        record.pop("gt", None)
        record.pop("ground_truth", None)
    if looks_like_plate(read):
        record["pred_shape"] = shape(read)
        record.pop("pred", None)
        record.pop("predicted", None)
    if looks_like_plate(truth) and looks_like_plate(read):
        record["edits"] = edit_counts(truth, read)
    for key in PLATE_KEYS:                       # any remaining plate string
        if looks_like_plate(record.get(key)):
            record[f"{key}_shape"] = shape(record[key])
            record.pop(key, None)
    return record


def redact(obj):
    """Walk a loaded JSON document and redact every record in it."""
    if isinstance(obj, dict):
        for value in obj.values():
            if isinstance(value, list):
                for item in value:
                    redact(item)
        return redact_record(obj)
    if isinstance(obj, list):
        for item in obj:
            redact(item)
    return obj
