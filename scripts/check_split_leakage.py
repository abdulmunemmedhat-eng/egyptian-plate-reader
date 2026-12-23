#!/usr/bin/env python3
"""Check that the same car does not appear in two splits.

A video frame and the next frame of the same car produce almost identical plate
crops.  This script hashes every plate crop and every car photo (difference hash,
64 bits) and reports the closest pairs across splits.  Distances are compared
with the same-split distribution, so "close" means close for this dataset.
"""

import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np


def dhash(path, size=8):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (img[:, 1:] > img[:, :-1]).ravel().astype(np.int16)


def hamming_matrix(paths):
    H = np.stack([dhash(p) for p in paths])
    return (H.shape[1] - H @ H.T).astype(np.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--kind", default="plates", choices=["plates", "vehicles"])
    ap.add_argument("--out", default="results/leakage.json")
    args = ap.parse_args()

    items = json.load(open(os.path.join(args.index, args.kind + ".json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    ids = sorted(items)
    paths = [items[i]["image"] for i in ids]
    dist = hamming_matrix(paths)
    np.fill_diagonal(dist, 10 ** 6)

    where = {}
    for split, members in splits.items():
        for m in members:
            if args.kind == "plates":
                where[m] = split
            else:                       # a car photo is keyed by its plate id
                where[m[:-len("_license_plate_1")]] = split

    same, cross = [], []
    n = len(ids)
    for a, b in itertools.combinations(range(n), 2):
        d = int(dist[a, b])
        sa, sb = where.get(ids[a]), where.get(ids[b])
        if sa is None or sb is None:
            continue
        (same if sa == sb else cross).append((d, ids[a], ids[b], sa, sb))

    same_d = np.array([d for d, *_ in same]) if same else np.array([9999])
    cross_d = np.array([d for d, *_ in cross]) if cross else np.array([9999])
    print(f"{args.kind}: {n} items")
    print(f"  same-split pairs:  {len(same):6d}  min distance {same_d.min():3d}")
    print(f"  cross-split pairs: {len(cross):6d}  min distance {cross_d.min():3d}")
    closest = sorted(cross)[:10]
    print("  closest cross-split pairs:")
    for d, a, b, sa, sb in closest:
        print(f"    {d:3d}  {a} ({sa})  vs  {b} ({sb})")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"kind": args.kind, "items": n,
               "same_split_min": int(same_d.min()), "cross_split_min": int(cross_d.min()),
               "closest_cross_split": [{"distance": d, "a": a, "b": b, "split_a": sa, "split_b": sb}
                                       for d, a, b, sa, sb in closest]},
              open(args.out, "w"), indent=2)
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
