#!/usr/bin/env python3
"""Measure the pipeline on held-out EALPR data, stage by stage.

  --mode plates     recognition only: the dataset's cropped plate images
  --mode vehicles   detection + recognition on full car photos
  --mode stages     detection recall, character segmentation quality, classification

Numbers: plate exact match, digit-only and letter-only match, character error
rate, detection recall at IoU 0.5, and the precision of *accepted* reads (reads
that pass the confidence threshold and the plausibility check).
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import chars as C
from egplate.pipeline import PlateReader, _levenshtein
from egplate.redact import redact


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_plates(plates, ids, reader, limit=None):
    ids = ids[:limit] if limit else ids
    exact = digits_ok = letters_ok = accepted = accepted_right = 0
    char_err = 0.0
    n = 0
    failures = []
    t0 = time.time()
    for pid in ids:
        rec = plates[pid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        out = reader.read_crop(img)
        n += 1
        ok = (out["digits"] == rec["digits"]) and (out["letters"] == rec["letters"])
        exact += ok
        digits_ok += out["digits"] == rec["digits"]
        letters_ok += out["letters"] == rec["letters"]
        char_err += _levenshtein(out["digits"] + out["letters"],
                                 rec["digits"] + rec["letters"]) / max(1, len(rec["digits"] + rec["letters"]))
        if out.get("accepted"):
            accepted += 1
            accepted_right += ok
        if not ok and len(failures) < 40:
            failures.append({"id": pid, "gt": rec["string"], "pred": out["string"],
                             "confidence": round(out.get("confidence", 0.0), 3),
                             "plausible": out.get("plausible", True)})
    elapsed = time.time() - t0
    return {
        "n": n,
        "plate_exact": exact / max(1, n),
        "digits_exact": digits_ok / max(1, n),
        "letters_exact": letters_ok / max(1, n),
        "char_error_rate": char_err / max(1, n),
        "accepted_rate": accepted / max(1, n),
        "precision_when_accepted": (accepted_right / accepted) if accepted else None,
        "coverage_correct": accepted_right / max(1, n),
        "ms_per_plate": 1000 * elapsed / max(1, n),
        "failures": failures,
    }


def evaluate_vehicles(vehicles, ids, reader, limit=None, iou_thr=0.5):
    ids = ids[:limit] if limit else ids
    n = det_ok = exact = accepted = accepted_right = 0
    t0 = time.time()
    failures = []
    for vid in ids:
        rec = vehicles[vid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        H, W = img.shape[:2]
        cx, cy, w, h = rec["box"]
        gt_box = ((cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H)
        out = reader.read_image(img)
        n += 1
        hit = bool(out.get("found")) and iou(out["box"], gt_box) >= iou_thr
        det_ok += hit
        ok = hit and out["string"].replace(" ", "") == rec.get("string", "").replace(" ", "")
        exact += ok
        if out.get("accepted"):
            accepted += 1
            accepted_right += ok
        if not ok and len(failures) < 40:
            failures.append({"id": vid, "gt": rec.get("string", ""), "pred": out.get("string", ""),
                             "detected": bool(out.get("found")),
                             "iou": round(iou(out["box"], gt_box), 3) if out.get("found") else 0.0,
                             "confidence": round(out.get("confidence", 0.0), 3)})
    elapsed = time.time() - t0
    return {
        "n": n,
        "detection_recall_iou50": det_ok / max(1, n),
        "end_to_end_exact": exact / max(1, n),
        "accepted_rate": accepted / max(1, n),
        "precision_when_accepted": (accepted_right / accepted) if accepted else None,
        "ms_per_image": 1000 * elapsed / max(1, n),
        "failures": failures,
    }


def evaluate_stages(plates, ids, reader, limit=None):
    """Detection, segmentation and classification measured separately."""
    from egplate import segment
    from egplate.classifier import BG_LABEL

    ids = ids[:limit] if limit else ids
    seg_recall = seg_precision = 0.0
    seg_chars = seg_hits = seg_boxes = 0
    cls_ok = cls_total = 0
    n = 0
    for pid in ids:
        rec = plates[pid]
        img = cv2.imread(rec["image"])
        if img is None:
            continue
        n += 1
        H, W = img.shape[:2]
        gt_boxes = [((c["cx"] - c["w"] / 2) * W, (c["cy"] - c["h"] / 2) * H,
                     (c["cx"] + c["w"] / 2) * W, (c["cy"] + c["h"] / 2) * H) for c in rec["chars"]]
        # segmentation (the legacy character cutter)
        from egplate import pipeline as P
        cands, work, _ = segment.candidates(img, debug=True)
        cands = P.merge_marks(cands)
        patches = segment.crop_boxes(work, cands)
        usable = [(c, p) for c, p in zip(cands, patches) if p is not None]
        boxes = [(c[0], c[1], c[0] + c[2], c[1] + c[3]) for c, _ in usable]
        hits = 0
        for g in gt_boxes:
            if any(iou(b, g) >= 0.5 for b in boxes):
                hits += 1
        seg_chars += len(gt_boxes)
        seg_hits += hits
        seg_boxes += len(boxes)
        # classification on ground-truth boxes: the ceiling of the recogniser
        gt_patches = []
        for (x0, y0, x1, y1) in gt_boxes:
            patch = img[int(max(0, y0)):int(y1), int(max(0, x0)):int(x1)]
            if patch.size:
                gt_patches.append(patch)
        hog = getattr(reader, "hog", None)
        if hog is not None:
            labels, _ = hog.model.predict(gt_patches)
            cls_total += len(labels)
            cls_ok += sum(1 for l, c in zip(labels, rec["chars"]) if l == c["char"])
    return {
        "n": n,
        "segmentation_recall": seg_hits / max(1, seg_chars),
        "segmentation_precision": seg_hits / max(1, seg_boxes),
        "classification_accuracy_on_gt_boxes": (cls_ok / cls_total) if cls_total else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--models", default="models")
    ap.add_argument("--recognizer", default="crnn", choices=["crnn", "hog", "ensemble"])
    ap.add_argument("--deskew", action="store_true")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--mode", default="plates", choices=["plates", "vehicles", "stages"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    reader = PlateReader(recognizer=args.recognizer, models_dir=args.models,
                         use_deskew=args.deskew)
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))

    if args.mode == "plates":
        res = evaluate_plates(plates, splits[args.split], reader, args.limit)
    elif args.mode == "stages":
        res = evaluate_stages(plates, splits[args.split], reader, args.limit)
    else:
        vehicles = json.load(open(os.path.join(args.index, "vehicles.json"), encoding="utf-8"))
        test_plates = set(splits[args.split])
        ids = [v for v in vehicles if v + "_license_plate_1" in test_plates]
        for vid in ids:
            pid = vid + "_license_plate_1"
            if pid in plates:
                vehicles[vid]["string"] = plates[pid]["string"]
        res = evaluate_vehicles(vehicles, ids, reader, args.limit)
        res["n_vehicle_images"] = len(ids)

    res["recognizer"] = args.recognizer
    res["deskew"] = args.deskew
    printable = {k: v for k, v in res.items() if k != "failures"}
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    if res.get("failures"):
        print("sample failures:")
        for f in res["failures"][:6]:
            print("  ", json.dumps(f, ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(redact(res), open(args.out, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
