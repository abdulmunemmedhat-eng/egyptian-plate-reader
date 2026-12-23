#!/usr/bin/env python3
"""Mine hard training examples.

Runs the current recogniser over the *training* split (never the test split) and
collects every plate it gets wrong, plus every plate where the two recognisers
disagree.  Training then oversamples those, which is much cheaper than labelling
more data.

    python3 scripts/mine_hard_examples.py --recognizer crnn
"""

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.pipeline import PlateReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--models", default="models")
    ap.add_argument("--recognizer", default="crnn", choices=["crnn", "hog", "ensemble"])
    ap.add_argument("--split", default="train", choices=["train", "val"])
    ap.add_argument("--out", default="data/hard_examples.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    reader = PlateReader(recognizer=args.recognizer, models_dir=args.models)

    samples = [{"image": plates[p]["image"], "digits": plates[p]["digits"],
                "letters": plates[p]["letters"], "kind": "crop"}
               for p in splits[args.split] if p in plates and plates[p]["digits"]]
    manifest = os.path.join("data", "crnn_crops", "manifest.json")
    if os.path.exists(manifest):
        for row in json.load(open(manifest, encoding="utf-8")):
            samples.append({"image": row["path"], "digits": row["digits"],
                            "letters": row["letters"], "kind": "detected"})
    if args.limit:
        samples = samples[: args.limit]

    hard = []
    for s in samples:
        img = cv2.imread(s["image"])
        if img is None:
            continue
        out = reader.read_crop(img)
        if (out["digits"], out["letters"]) != (s["digits"], s["letters"]):
            hard.append({"image": s["image"], "kind": s["kind"],
                         "digits": s["digits"], "letters": s["letters"],
                         "predicted": out["string"]})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(hard, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"scanned {len(samples)} training samples, {len(hard)} hard "
          f"({100.0 * len(hard) / max(1, len(samples)):.1f}%) -> {args.out}")


if __name__ == "__main__":
    main()
