#!/usr/bin/env python3
"""Compare two recognisers plate by plate on the same split.

An overall accuracy difference of a few points on ~300 plates can be luck, so
this prints the paired counts: how many plates A gets right and B wrong, and the
other way round, plus a McNemar test on those two numbers.  It also times both.

    python3 scripts/compare_recognisers.py --a models/crnn.onnx --b models/crnn_48x128.onnx \
        --split val
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate.crnn_runtime import CRNNRecognizer


def read_all(model_path, plates, ids):
    rec = CRNNRecognizer(model_path)
    results = {}
    t0 = time.time()
    for pid in ids:
        img = cv2.imread(plates[pid]["image"])
        if img is None:
            continue
        out = rec.read(img)
        results[pid] = (out["digits"], out["letters"])
    elapsed = time.time() - t0
    return results, elapsed


def mcnemar(b, c):
    """Exact binomial p-value for the discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact binomial with p=0.5
    from math import comb
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2.0 ** n)
    return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="model A (.onnx)")
    ap.add_argument("--b", required=True, help="model B (.onnx)")
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="results/comparison.json")
    args = ap.parse_args()

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    ids = [p for p in splits[args.split] if p in plates]
    gt = {p: (plates[p]["digits"], plates[p]["letters"]) for p in ids}

    res_a, time_a = read_all(args.a, plates, ids)
    res_b, time_b = read_all(args.b, plates, ids)

    right_a = {p for p in res_a if res_a[p] == gt[p]}
    right_b = {p for p in res_b if res_b[p] == gt[p]}
    only_a = sorted(right_a - right_b)
    only_b = sorted(right_b - right_a)
    n = len(ids)
    report = {
        "split": args.split,
        "plates": n,
        "a": {"model": args.a, "exact": len(right_a) / n, "seconds": round(time_a, 2),
              "ms_per_plate": round(1000 * time_a / n, 2)},
        "b": {"model": args.b, "exact": len(right_b) / n, "seconds": round(time_b, 2),
              "ms_per_plate": round(1000 * time_b / n, 2)},
        "a_right_b_wrong": len(only_a),
        "b_right_a_wrong": len(only_b),
        "mcnemar_p": round(mcnemar(len(only_a), len(only_b)), 4),
        "examples_a_right_b_wrong": only_a[:10],
        "examples_b_right_a_wrong": only_b[:10],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
