#!/usr/bin/env python3
"""Check that the shipped model was not trained on validation or test plates.

The shipped model was trained before the split was grouped by car, so the exact
list of plates it trained on has to be reconstructed and compared with the
current split in `results/split_manifest.json`.

Two splits are rebuilt here:

* **legacy** - the recipe the shipped model was trained with: plates sorted by id,
  shuffled with `random.Random(7)`, then cut 70 / 15 / 15.
* **current** - read from the manifest (grouped by car, seed 7).

The important number is the overlap between the *legacy training set* and the
*current validation and test sets*: any plate in both means the shipped model saw
a plate it is now evaluated on.

    python3 scripts/verify_training_split.py
"""

import argparse
import json
import os
import random
import sys


def legacy_split(plate_ids, seed=7, ratios=(0.70, 0.85)):
    ids = sorted(plate_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    return {
        "train": ids[: int(n * ratios[0])],
        "val": ids[int(n * ratios[0]): int(n * ratios[1])],
        "test": ids[int(n * ratios[1]):],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--manifest", default="results/split_manifest.json")
    ap.add_argument("--out", default="results/training_split_check.json")
    ap.add_argument("--measure", default=None,
                    help="model .onnx to also score on the clean and overlapping subsets")
    args = ap.parse_args()

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    manifest = json.load(open(args.manifest, encoding="utf-8"))
    current = manifest["splits"]

    legacy = legacy_split(list(plates))

    cur_val = set(current["val"])
    cur_test = set(current["test"])
    legacy_train = set(legacy["train"])

    leak_val = sorted(legacy_train & cur_val)
    leak_test = sorted(legacy_train & cur_test)

    same_as_current = all(set(legacy[k]) == set(current[k]) for k in ("train", "val", "test"))

    report = {
        "legacy_split_recipe": "sorted plate ids, random.Random(7).shuffle, cut 70/15/15",
        "current_split_recipe": manifest.get("note", "grouped by car, seed 7"),
        "legacy_counts": {k: len(v) for k, v in legacy.items()},
        "current_counts": {k: len(v) for k, v in current.items()},
        "legacy_equals_current": same_as_current,
        "legacy_train_plates": len(legacy_train),
        "overlap_legacy_train_with_current_val": len(leak_val),
        "overlap_legacy_train_with_current_test": len(leak_test),
        "examples": (leak_val + leak_test)[:20],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if leak_val or leak_test:
        print(f"\nOverlap found: {len(leak_val)} validation and {len(leak_test)} test plates "
              "were in the training set of the shipped model.")
        if not args.measure:
            print("Run again with --measure models/crnn.onnx to see whether that overlap "
                  "actually inflates the score.")
    else:
        print("\nNo overlap: every plate the shipped model trained on is outside the "
              "current validation and test sets.")
    if args.measure:
        import cv2
        from egplate.crnn_runtime import CRNNRecognizer
        rec = CRNNRecognizer(args.measure)
        measured = {}
        for split in ("val", "test"):
            for label, group in (("clean", [p for p in current[split] if p not in legacy_train]),
                                 ("overlap", [p for p in current[split] if p in legacy_train])):
                ok = cnt = 0
                for pid in group:
                    rec_plate = plates.get(pid)
                    if not rec_plate:
                        continue
                    img = cv2.imread(rec_plate["image"])
                    if img is None:
                        continue
                    out = rec.read(img)
                    cnt += 1
                    ok += (out["digits"] == rec_plate["digits"]
                           and out["letters"] == rec_plate["letters"])
                measured[f"{split}_{label}"] = {"correct": ok, "plates": cnt,
                                                "exact": ok / max(1, cnt)}
                print(f"  {split:5s} {label:8s} {ok:3d}/{cnt:3d} = {ok / max(1, cnt):.3f}")
        report["measured"] = measured
        clean = measured.get("test_clean", {}).get("exact")
        over = measured.get("test_overlap", {}).get("exact")
        if clean is not None and over is not None:
            verdict = ("the overlap does NOT inflate the headline: the plates the model "
                       "never saw score the same or better"
                       if clean >= over - 0.02 else
                       "the overlap DOES inflate the headline: plates the model saw score "
                       "clearly better than plates it did not")
            print(f"\nTest, clean subset {clean:.3f} vs overlap {over:.3f} -> {verdict}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
