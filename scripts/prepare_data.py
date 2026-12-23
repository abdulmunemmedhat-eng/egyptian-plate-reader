#!/usr/bin/env python3
"""Turn the EALPR dataset into a small JSON index the training/eval scripts use.

EALPR (Youssef, Sayed & Ali, 2022) ships three folders:

  EALPR- Plates dataset/                 cropped plate images
  EALPR Vechicles dataset/Vehicles/      full vehicle photos
  EALPR Vechicles dataset/Vehicles Labeling/  one YOLO box per photo
  EALPR- LP characters dataset/Characters Labeling/  per-character boxes

Character boxes are labelled with numeric class ids.  The mapping below was
recovered by matching, for every plate, the multiset of class ids in the label
file against the multiset of characters in the crop file names; it is a clean
one-to-one map (17 letters, then the 10 Arabic-Indic digits in order).

Outputs (in --out, default ./data/index):
  plates.json    plate id -> image path, characters with boxes, plate string
  vehicles.json  vehicle id -> image path, plate box
  splits.json    train / val / test plate ids
"""

import argparse
import glob
import json
import os
import random

import cv2
import numpy as np

# class id -> character (verified against the dataset's crop file names)
CLASS_MAP = {
    0: "أ", 1: "ب", 2: "ج", 3: "د", 4: "ر", 5: "س", 6: "ص", 7: "ط", 8: "ع",
    9: "ف", 10: "ق", 11: "ل", 12: "م", 13: "ن", 14: "ھ", 15: "و", 16: "ى",
    17: "٠", 18: "١", 19: "٢", 20: "٣", 21: "٤", 22: "٥", 23: "٦", 24: "٧",
    25: "٨", 26: "٩",
}
DIGITS = set("٠١٢٣٤٥٦٧٨٩")


def read_label_file(path):
    boxes = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 5:
                cls, cx, cy, w, h = parts
                boxes.append((int(cls), float(cx), float(cy), float(w), float(h)))
    return boxes


def plate_string(boxes):
    """Build the plate string: digits left-to-right, then letters right-to-left."""
    chars = [(CLASS_MAP[cls], cx) for cls, cx, cy, w, h in boxes]
    digits = sorted([c for c in chars if c[0] in DIGITS], key=lambda t: t[1])
    letters = sorted([c for c in chars if c[0] not in DIGITS], key=lambda t: -t[1])
    d = "".join(c for c, _ in digits)
    l = "".join(c for c, _ in letters)
    return d, l


def dhash(path, size=8):
    """64-bit difference hash, used to find repeated frames of the same car."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (img[:, 1:] > img[:, :-1]).ravel().astype(np.int16)


def group_plates(vehicles, plates, max_distance=8):
    """Group plate ids whose car photos are near-duplicates.

    The dataset was collected from video, so the same car can appear several
    times.  Splitting by group (not by image) keeps one car in one split.
    """
    vids = [v for v in sorted(vehicles) if v + "_license_plate_1" in plates]
    hashes = {}
    for v in vids:
        h = dhash(vehicles[v]["image"])
        if h is not None:
            hashes[v] = h
    vids = list(hashes)
    H = np.stack([hashes[v] for v in vids])
    dist = (H.shape[1] - H @ H.T).astype(np.int32)
    parent = list(range(len(vids)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in zip(*np.where(dist <= max_distance)):
        if i < j:
            ri, rj = find(int(i)), find(int(j))
            if ri != rj:
                parent[rj] = ri

    groups = {}
    for i, v in enumerate(vids):
        groups.setdefault(find(i), []).append(v + "_license_plate_1")
    # plates without a photo form their own single-item groups
    seen = {p for members in groups.values() for p in members}
    for pid in plates:
        if pid not in seen:
            groups[("solo", pid)] = [pid]
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/EALPR", help="folder containing the EALPR folders")
    ap.add_argument("--out", default="data/index")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    root = args.data
    plate_dir = os.path.join(root, "EALPR- Plates dataset")
    plate_lab = os.path.join(root, "EALPR- LP characters dataset", "Characters Labeling")
    veh_dir = os.path.join(root, "EALPR Vechicles dataset", "Vehicles")
    veh_lab = os.path.join(root, "EALPR Vechicles dataset", "Vehicles Labeling")

    os.makedirs(args.out, exist_ok=True)

    plates = {}
    for lab in sorted(glob.glob(os.path.join(plate_lab, "*.txt"))):
        pid = os.path.basename(lab)[:-4]
        img = os.path.abspath(os.path.join(plate_dir, pid + ".png"))
        if not os.path.exists(img):
            continue
        boxes = read_label_file(lab)
        if not boxes:
            continue
        d, l = plate_string(boxes)
        plates[pid] = {
            "id": pid,
            "image": img,
            "chars": [
                {"cls": c, "char": CLASS_MAP[c], "cx": cx, "cy": cy, "w": w, "h": h}
                for c, cx, cy, w, h in boxes
            ],
            "digits": d,
            "letters": l,
            "string": (d + " " + " ".join(l)).strip(),
        }

    vehicles = {}
    for lab in sorted(glob.glob(os.path.join(veh_lab, "*.txt"))):
        vid = os.path.basename(lab)[:-4]
        img = os.path.abspath(os.path.join(veh_dir, vid + ".jpg"))
        if not os.path.exists(img):
            continue
        boxes = read_label_file(lab)
        if not boxes:
            continue
        # keep the largest box (a photo can contain more than one plate)
        cls, cx, cy, w, h = max(boxes, key=lambda b: b[3] * b[4])
        vehicles[vid] = {"id": vid, "image": img, "box": [cx, cy, w, h]}

    groups = group_plates(vehicles, plates)
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    n = len(groups)
    split_groups = {
        "train": groups[: int(n * 0.70)],
        "val": groups[int(n * 0.70): int(n * 0.85)],
        "test": groups[int(n * 0.85):],
    }
    splits = {k: [pid for g in v for pid in g] for k, v in split_groups.items()}
    for k in splits:
        splits[k].sort()

    json.dump(plates, open(os.path.join(args.out, "plates.json"), "w"), ensure_ascii=False)
    json.dump(vehicles, open(os.path.join(args.out, "vehicles.json"), "w"), ensure_ascii=False)
    json.dump(splits, open(os.path.join(args.out, "splits.json"), "w"), ensure_ascii=False, indent=0)
    print(f"plates: {len(plates)}  vehicles: {len(vehicles)}")
    print(f"duplicate groups: {n} (from {sum(len(g) for g in groups)} plates)")
    print("split sizes:", {k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    main()
