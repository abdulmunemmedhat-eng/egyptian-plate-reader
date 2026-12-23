#!/usr/bin/env python3
"""Build CRNN training crops that look like what the detector hands over.

The dataset ships tight plate crops, but at run time the reader gets whatever
the detector proposed: a little wider, a little taller, with some car around it.
Training only on the tight crops leaves that gap, so this script runs the real
proposer over the training photos and keeps the proposal that matches the plate.
"""

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.detect import propose, refine_box


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--out", default="data/crnn_crops")
    ap.add_argument("--split", default="train")
    ap.add_argument("--min-iou", type=float, default=0.45)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    vehicles = json.load(open(os.path.join(args.index, "vehicles.json"), encoding="utf-8"))
    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    wanted = set(splits[args.split])
    ids = [v for v in sorted(vehicles) if v + "_license_plate_1" in wanted]
    ids = ids[args.offset:] if not args.limit else ids[args.offset:args.offset + args.limit]
    os.makedirs(args.out, exist_ok=True)

    manifest_path = os.path.join(args.out, "manifest.json")
    manifest = []
    if os.path.exists(manifest_path) and args.offset:
        manifest = json.load(open(manifest_path, encoding="utf-8"))
    kept = 0
    for vid in ids:
        rec = vehicles[vid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        H, W = img.shape[:2]
        cx, cy, w, h = rec["box"]
        gt = ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)
        boxes, small, gray, scale = propose(img)
        gtb = (gt[0] * scale, gt[1] * scale, gt[2] * scale, gt[3] * scale)
        best = max(boxes, key=lambda b: iou(b, gtb)) if boxes else None
        if best is None or iou(best, gtb) < args.min_iou:
            continue
        # use the same refinement the reader applies, so training crops look
        # exactly like what the model gets at run time
        x, y, bw, bh = refine_box(gray, best)
        Hs, Ws = gray.shape
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(Ws, x + bw), min(Hs, y + bh)
        crop = small[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        path = os.path.join(args.out, vid + ".jpg")
        cv2.imwrite(path, crop)
        pid = vid + "_license_plate_1"
        manifest.append({"id": vid, "path": path, "plate": pid,
                         "digits": plates[pid]["digits"], "letters": plates[pid]["letters"],
                         "iou": round(iou(best, gtb), 3)})
        kept += 1

    json.dump(manifest, open(manifest_path, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {kept} detector-style crops from {len(ids)} photos -> {args.out}")


if __name__ == "__main__":
    main()
