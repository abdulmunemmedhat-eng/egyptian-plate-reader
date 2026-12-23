#!/usr/bin/env python3
"""What the confidence threshold actually buys, on one split.

    python3 scripts/confidence_table.py --split val

For each threshold: what share of plates the reader accepts (confidence at or above
the threshold, and the plate shape possible), and of those, what share is exactly
right. Writes results/confidence_thresholds.json.
"""

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.pipeline import PlateReader

THRESHOLDS = [0.3, 0.5, 0.6, 0.7, 0.8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--split", default="val")
    ap.add_argument("--models", default="models")
    ap.add_argument("--recognizer", default="crnn")
    ap.add_argument("--out", default="results/confidence_thresholds.json")
    args = ap.parse_args()

    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    reader = PlateReader(recognizer=args.recognizer, models_dir=args.models)

    rows = []
    for pid in splits[args.split]:
        rec = plates.get(pid)
        if not rec:
            continue
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        out = reader.read_crop(img)
        ok = (out["digits"] == rec["digits"]) and (out["letters"] == rec["letters"])
        rows.append((float(out.get("confidence", 0.0)), bool(out.get("plausible", True)), ok))

    table = []
    for t in THRESHOLDS:
        taken = [ok for conf, plausible, ok in rows if plausible and conf >= t]
        table.append({
            "threshold": t,
            "coverage": len(taken) / max(1, len(rows)),
            "precision": (sum(taken) / len(taken)) if taken else None,
            "accepted": len(taken),
        })

    result = {"split": args.split, "recognizer": args.recognizer,
              "n": len(rows), "exact": sum(ok for _, _, ok in rows) / max(1, len(rows)),
              "thresholds": table}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w", encoding="utf-8"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
