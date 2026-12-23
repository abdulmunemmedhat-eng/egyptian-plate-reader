#!/usr/bin/env python3
"""Train the character classifier on EALPR training plates.

Character crops are cut from the *plate images* using the dataset's per-character
boxes, so the training crops look exactly like the crops the pipeline produces at
run time (same blur, same lighting, same background).  Augmentation adds small
shifts, scales, rotations and brightness changes to cover segmentation errors.

Two models are trained and compared on the validation split; the better one is
saved to models/char_classifier.npz.
"""

import argparse
import json
import os
import time

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import chars as C
from egplate.classifier import train_mlp, train_softmax, predict_mlp, _softmax
from egplate.features import hog_batch


def crop_box(img, cx, cy, w, h, pad=0.12, shift=(0, 0), scale=1.0, angle=0.0):
    """Cut one character from a plate image with optional geometric jitter.

    The crop is the annotated box grown by ``pad`` on every side, which is the
    same framing the pipeline uses at run time.
    """
    H, W = img.shape[:2]
    bw, bh = w * W * scale, h * H * scale
    x0 = (cx - w / 2) * W - (bw - w * W) / 2 + shift[0] * bw
    y0 = (cy - h / 2) * H - (bh - h * H) / 2 + shift[1] * bh
    x0 -= pad * bw
    y0 -= pad * bh
    bw *= 1 + 2 * pad
    bh *= 1 + 2 * pad

    x0i, y0i = int(round(x0)), int(round(y0))
    x1i, y1i = int(round(x0 + bw)), int(round(y0 + bh))
    sx0, sy0 = max(0, x0i), max(0, y0i)
    sx1, sy1 = min(W, x1i), min(H, y1i)
    if sx1 - sx0 < 3 or sy1 - sy0 < 3:
        return None
    crop = img[sy0:sy1, sx0:sx1].copy()
    if angle:
        ch, cw = crop.shape[:2]
        M = cv2.getRotationMatrix2D((cw / 2, ch / 2), angle, 1.0)
        crop = cv2.warpAffine(crop, M, (cw, ch), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
    return crop


BG_LABEL = "∅"     # "not a character" class, used to reject junk candidates at run time


def sample_negatives(img, char_boxes, rng, count=4):
    """Random plate patches that do not overlap a character -> background class."""
    H, W = img.shape[:2]
    out = []
    for _ in range(count * 3):
        if len(out) >= count:
            break
        ch = char_boxes[rng.integers(len(char_boxes))]
        w = ch["w"] * rng.uniform(0.6, 1.5)
        h = ch["h"] * rng.uniform(0.6, 1.5)
        cx = rng.uniform(w / 2, 1 - w / 2)
        cy = rng.uniform(h / 2, 1 - h / 2)
        # reject patches that touch a real character
        x0, y0 = (cx - w / 2) * W, (cy - h / 2) * H
        x1, y1 = (cx + w / 2) * W, (cy + h / 2) * H
        clash = False
        for c in char_boxes:
            gx0, gy0 = (c["cx"] - c["w"] / 2) * W, (c["cy"] - c["h"] / 2) * H
            gx1, gy1 = (c["cx"] + c["w"] / 2) * W, (c["cy"] + c["h"] / 2) * H
            ix = max(0, min(x1, gx1) - max(x0, gx0))
            iy = max(0, min(y1, gy1) - max(y0, gy0))
            if ix * iy > 0.10 * (x1 - x0) * (y1 - y0):
                clash = True
                break
        if clash:
            continue
        patch = crop_box(img, cx, cy, w, h)
        if patch is not None:
            out.append(patch)
    return out


def build_set(plates, ids, augments_per_char, rng):
    patches, labels = [], []
    for pid in ids:
        rec = plates[pid]
        img = cv2.imread(rec["image"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        for ch in rec["chars"]:
            for a in range(augments_per_char):
                if a == 0:
                    jitter = dict(shift=(0, 0), scale=1.0, angle=0.0)
                else:
                    jitter = dict(
                        shift=(rng.uniform(-0.10, 0.10), rng.uniform(-0.10, 0.10)),
                        scale=rng.uniform(0.85, 1.18),
                        angle=rng.uniform(-6, 6),
                    )
                patch = crop_box(img, ch["cx"], ch["cy"], ch["w"], ch["h"], **jitter)
                if patch is None:
                    continue
                if a:
                    alpha = rng.uniform(0.8, 1.25)
                    beta = rng.uniform(-25, 25)
                    patch = np.clip(patch.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                    if rng.random() < 0.25:
                        patch = cv2.GaussianBlur(patch, (3, 3), 0)
                patches.append(patch)
                labels.append(ch["char"])
        for neg in sample_negatives(img, rec["chars"], rng, count=4):
            patches.append(neg)
            labels.append(BG_LABEL)
    return patches, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--out", default="models/char_classifier.npz")
    ap.add_argument("--augments", type=int, default=5, help="crops per character (1 = no augmentation)")
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    tr_p, tr_y = build_set(plates, splits["train"], args.augments, rng)
    va_p, va_y = build_set(plates, splits["val"], 1, rng)
    print(f"train crops: {len(tr_p)}  val crops: {len(va_p)}  ({time.time() - t0:.1f}s)")

    classes = sorted(set(tr_y) | set(va_y))
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([cls_idx[c] for c in tr_y])
    y_va = np.array([cls_idx[c] for c in va_y])

    t0 = time.time()
    X_tr = hog_batch(tr_p)
    X_va = hog_batch(va_p)
    print(f"features: {X_tr.shape}  ({time.time() - t0:.1f}s)")

    mu = X_tr.mean(0)
    sd = X_tr.std(0) + 1e-6
    Xtr = (X_tr - mu) / sd
    Xva = (X_va - mu) / sd

    results = {}

    t0 = time.time()
    lin = train_softmax(Xtr, y_tr, len(classes), epochs=80)
    acc_lin = ((Xva @ lin["W1"] + lin["b1"]).argmax(1) == y_va).mean()
    results["softmax"] = {"val_acc": float(acc_lin), "train_seconds": round(time.time() - t0, 1)}
    print(f"linear softmax: val acc {acc_lin:.4f}  ({results['softmax']['train_seconds']}s)")

    t0 = time.time()
    mlp = train_mlp(Xtr, y_tr, len(classes), hidden=128, epochs=40)
    pred_mlp, _ = predict_mlp(mlp, Xva)
    acc_mlp = (pred_mlp == y_va).mean()
    results["mlp"] = {"val_acc": float(acc_mlp), "train_seconds": round(time.time() - t0, 1)}
    print(f"mlp(128): val acc {acc_mlp:.4f}  ({results['mlp']['train_seconds']}s)")

    if acc_mlp >= acc_lin:
        kind, params, acc = "mlp", mlp, acc_mlp
    else:
        kind, params, acc = "softmax", lin, acc_lin

    from egplate.classifier import CharClassifier
    model = CharClassifier(kind, classes, params, mu, sd)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    print(f"saved {kind} model to {args.out} (val acc {acc:.4f})")

    os.makedirs("results", exist_ok=True)
    json.dump(
        {
            "chosen": kind,
            "val_accuracy": float(acc),
            "models": results,
            "train_crops": len(tr_p),
            "val_crops": len(va_p),
            "classes": classes,
            "augments_per_char": args.augments,
        },
        open("results/train_metrics.json", "w"), ensure_ascii=False, indent=2,
    )


if __name__ == "__main__":
    main()
