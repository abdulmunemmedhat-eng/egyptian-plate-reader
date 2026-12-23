#!/usr/bin/env python3
"""Where do the reading errors come from?

Runs the shipped recogniser over the validation split and splits every wrong read
into three kinds of error:

* **deletion**   - a character of the ground truth is missing from the read
* **substitution** - a character is read as a different one
* **insertion**  - the read has a character that is not there

It then looks at *where* deletions happen.  On an Egyptian plate the digits are
in the left cell and the letters in the right cell, and the letters are read right
to left, so the LAST letter of the registration is the one printed next to the
divider - in the middle of the plate, not at its edge.  If deletions cluster
there, the problem is the model skipping a character after the divider, not the
crop cutting the plate.

    python3 scripts/diagnose_errors.py --split val
    python3 scripts/diagnose_errors.py --split val --trace 3
"""

import argparse
import collections
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import crnn
from egplate.pipeline import PlateReader


def align(a, b):
    """Character alignment via edit distance, returning the operations."""
    n, m = len(a), len(b)
    dp = np.zeros((n + 1, m + 1), np.int32)
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else 1):
            ops.append(("sub" if a[i - 1] != b[j - 1] else "ok", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    return list(reversed(ops))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--models", default="models")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--trace", type=int, default=0, help="print CTC output for N failures")
    ap.add_argument("--out", default="results/error_diagnosis.json")
    args = ap.parse_args()

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    reader = PlateReader(recognizer="crnn", models_dir=args.models)

    kinds = collections.Counter()
    del_pos_letters = collections.Counter()
    del_pos_digits = collections.Counter()
    sub_pairs = collections.Counter()
    del_chars = collections.Counter()
    n = wrong = 0
    pure_del = pure_sub = mixed = 0
    examples = []

    for pid in splits[args.split]:
        rec = plates[pid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        out = reader.read_crop(img)
        n += 1
        gt_d, gt_l = rec["digits"], rec["letters"]
        pr_d, pr_l = out["digits"], out["letters"]
        if (gt_d, gt_l) == (pr_d, pr_l):
            continue
        wrong += 1
        plate_kinds = set()
        for gt, pr, is_letters in ((gt_d, pr_d, False), (gt_l, pr_l, True)):
            for op, i, j in align(gt, pr):
                if op == "ok":
                    continue
                plate_kinds.add(op)
                kinds[op] += 1
                if op == "del":
                    (del_pos_letters if is_letters else del_pos_digits)[i] += 1
                    del_chars[gt[i]] += 1
                elif op == "sub":
                    sub_pairs[(gt[i], pr[j])] += 1
        if plate_kinds == {"del"}:
            pure_del += 1
        elif plate_kinds == {"sub"}:
            pure_sub += 1
        else:
            mixed += 1
        if len(examples) < args.trace:
            examples.append((pid, rec["string"], out["string"], out["visual"]))

    total_del = kinds["del"]
    total_sub = kinds["sub"]
    report = {
        "split": args.split,
        "plates": n,
        "wrong": wrong,
        "error_rate": wrong / max(1, n),
        "edits": dict(kinds),
        "deletions_vs_substitutions": {"deletions": total_del, "substitutions": total_sub,
                                       "ratio_del_over_sub": (total_del / total_sub) if total_sub else None},
        "plates_with_only_deletions": pure_del,
        "plates_with_only_substitutions": pure_sub,
        "plates_with_both": mixed,
        "deletion_position_letters": dict(sorted(del_pos_letters.items())),
        "deletion_position_digits": dict(sorted(del_pos_digits.items())),
        "deleted_characters": del_chars.most_common(12),
        "top_substitutions": [[g, p, c] for (g, p), c in sub_pairs.most_common(12)],
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("deletion positions in the letters cell (0 = first letter, last = the one "
          "printed next to the divider):", dict(sorted(del_pos_letters.items())))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=2)

    # step-by-step CTC output for a few failures
    if args.trace:
        rt = reader.crnn
        for pid, gt, pred, visual in examples:
            rec = plates[pid]
            img = cv2.imread(rec["image"])
            x = crnn.preprocess_plate(img, h=rt.img_h, w=rt.img_w)[None, ...].astype(np.float32)
            logits = rt.session.run(None, {rt.input_name: x})[0][0]
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            idx = probs.argmax(axis=1)
            chars = [crnn.VOCAB[i - 1] if i != crnn.BLANK else "-" for i in idx]
            print(f"\n{pid}: gt={gt} pred={pred}")
            print("  per step:", " ".join(f"{c}:{p:.2f}" for c, p in zip(chars, probs.max(axis=1))))


if __name__ == "__main__":
    main()
