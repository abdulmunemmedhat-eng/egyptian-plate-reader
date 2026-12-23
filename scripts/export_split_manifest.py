#!/usr/bin/env python3
"""Write the exact train/val/test split to results/split_manifest.json.

The split is deterministic (seed 7, grouped by car), but a change to the
preparation script could still shift it silently.  This file records the plate
ids in each split plus hashes of the index files and the dataset commit, so the
numbers in the README can be reproduced and checked.

    python3 scripts/export_split_manifest.py
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys


def sha16(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def dataset_commit(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--data", default="data/EALPR")
    ap.add_argument("--out", default="results/split_manifest.json")
    args = ap.parse_args()

    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))
    manifest = {
        "dataset": "ahmedramadan96/EALPR",
        "dataset_commit": dataset_commit(args.data),
        "prepare_seed": 7,
        "counts": {k: len(v) for k, v in splits.items()},
        "index_sha256_16": {name: sha16(os.path.join(args.index, name))
                            for name in ("plates.json", "vehicles.json", "splits.json")},
        "note": "splits are grouped by car: near-duplicate photos stay in one split",
        "splits": splits,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(manifest, open(args.out, "w"), ensure_ascii=False, indent=1)
    print(f"wrote {args.out}: " + ", ".join(f"{k}={v}" for k, v in manifest["counts"].items()))


if __name__ == "__main__":
    main()
