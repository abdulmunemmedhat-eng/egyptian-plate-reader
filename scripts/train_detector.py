#!/usr/bin/env python3
"""Train the plate verifier used by egplate/detect.py.

The proposer hands back ~30 rectangles per photo.  This script labels them
against the ground-truth plate box, turns each into a HOG descriptor and fits a
small linear classifier: "this rectangle is a plate" vs "it is not".

Positives: proposals overlapping the plate (IoU >= 0.6) plus jittered copies of
the ground-truth box, so the model also learns tight plate crops.
Negatives: proposals that barely touch the plate (IoU < 0.3).
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.classifier import train_softmax, _softmax
from egplate.detect import propose
from egplate.features import hog_rect_batch


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def jitter(box, rng, amount=0.12):
    x, y, w, h = box
    dx = rng.uniform(-amount, amount) * w
    dy = rng.uniform(-amount, amount) * h
    dw = rng.uniform(-amount, amount) * w
    dh = rng.uniform(-amount, amount) * h
    return (int(x + dx), int(y + dy), int(w + dw), int(h + dh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--out", default="models/plate_verifier.npz")
    ap.add_argument("--photos", type=int, default=500, help="training photos to scan")
    ap.add_argument("--neg-per-photo", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()

    vehicles = json.load(open(os.path.join(args.index, "vehicles.json"), encoding="utf-8"))
    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    train_plates = set(splits["train"])
    ids = [v for v in vehicles if v + "_license_plate_1" in train_plates]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(ids)
    ids = ids[: args.photos]
    print(f"scanning {len(ids)} training photos for proposals")

    patches, labels = [], []
    t0 = time.time()
    for k, vid in enumerate(ids):
        rec = vehicles[vid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        H, W = img.shape[:2]
        cx, cy, w, h = rec["box"]
        gt = ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)
        boxes, small, gray, scale = propose(img)
        gtb = (gt[0] * scale, gt[1] * scale, gt[2] * scale, gt[3] * scale)
        Hs, Ws = gray.shape
        pos = neg = 0
        for b in boxes:
            x, y, bw, bh = b
            roi = gray[max(0, y):min(Hs, y + bh), max(0, x):min(Ws, x + bw)]
            if roi.size == 0 or roi.shape[0] < 6 or roi.shape[1] < 12:
                continue
            i = iou(b, gtb)
            if i >= 0.6:
                patches.append(roi); labels.append(1); pos += 1
            elif i < 0.3 and neg < args.neg_per_photo:
                patches.append(roi); labels.append(0); neg += 1
        # jittered ground-truth crops as extra positives
        for _ in range(2):
            b = jitter(gtb, rng)
            x, y, bw, bh = b
            roi = gray[max(0, y):min(Hs, y + bh), max(0, x):min(Ws, x + bw)]
            if roi.size and roi.shape[0] >= 6 and roi.shape[1] >= 12:
                patches.append(roi); labels.append(1)
        if (k + 1) % 100 == 0:
            print(f"  {k + 1}/{len(ids)} photos, {len(patches)} samples, {time.time() - t0:.0f}s")

    y = np.array(labels)
    print(f"samples: {len(patches)}  positives: {int(y.sum())}  negatives: {int((1 - y).sum())}")
    X = hog_rect_batch(patches)
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    Xn = (X - mu) / sd

    idx = rng.permutation(len(Xn))
    cut = int(0.85 * len(idx))
    tr, va = idx[:cut], idx[cut:]
    params = train_softmax(Xn[tr], y[tr], 2, epochs=60, lr=0.5)
    prob = _softmax(Xn[va] @ params["W1"] + params["b1"])
    acc = ((prob.argmax(1)) == y[va]).mean()
    print(f"verifier validation accuracy: {acc:.4f}")

    np.savez_compressed(args.out, W1=params["W1"], b1=params["b1"], mu=mu, sd=sd)
    os.makedirs("results", exist_ok=True)
    json.dump({"photos": len(ids), "samples": len(patches), "positives": int(y.sum()),
               "val_accuracy": float(acc), "train_seconds": round(time.time() - t0, 1)},
              open("results/detector_train_metrics.json", "w"), indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
