#!/usr/bin/env python3
"""Fit the confidence calibrator on the validation split.

The model's own score is optimistic: a linear classifier answers 1.00 on plates
it gets wrong.  Here we collect, for every validation plate, the raw features and
whether the read was correct, then fit a small logistic model that maps those
features to the real probability of being right.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.confidence import ConfidenceCalibrator, features as conf_features
from egplate.pipeline import PlateReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--models", default="models")
    ap.add_argument("--recognizer", default="crnn", choices=["crnn", "hog", "ensemble"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    reader = PlateReader(recognizer=args.recognizer, models_dir=args.models,
                         calibrator_path=None)

    X, y = [], []
    for pid in splits[args.split]:
        rec = plates[pid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        out = reader.read_crop(img)
        feats = conf_features(out["raw_confidence"], out.get("min_confidence", 0.0),
                              out.get("n_chars", 0), 1.0)
        X.append(feats)
        y.append(1 if (out["digits"] == rec["digits"] and out["letters"] == rec["letters"]) else 0)

    X = np.stack(X)
    y = np.array(y)
    cal = ConfidenceCalibrator.fit(X, y)
    # report how well calibrated we are now
    pred = np.array([cal(x) for x in X])
    print(f"val plates: {len(y)}  raw exact: {y.mean():.3f}")
    for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 0.85), (0.85, 1.01)):
        m = (pred >= lo) & (pred < hi)
        if m.sum():
            print(f"  calibrated {lo:.2f}-{hi:.2f}: n={int(m.sum()):3d}  actual accuracy {y[m].mean():.2f}")
    out = args.out or os.path.join(args.models, f"confidence_{args.recognizer}.npz")
    cal.save(out)
    print(f"saved {out}")
    json.dump({"n": int(len(y)), "val_exact": float(y.mean())},
              open("results/confidence_calibration.json", "w"), indent=2)


if __name__ == "__main__":
    main()
