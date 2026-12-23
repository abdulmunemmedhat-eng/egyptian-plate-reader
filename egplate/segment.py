"""Find candidate character boxes inside a cropped plate image.

Characters are cut out with a classic, inspectable recipe:

1. resize the plate to a fixed working width and normalise contrast,
2. adaptive threshold (dark ink on a light plate becomes white on black),
3. connected components,
4. keep components with character-like geometry (measured on EALPR plates:
   a character is 13-60% of the plate height, at most 32% of its width, and
   narrower than it is tall),
5. split a component that holds two touching characters,
6. merge a dot or hamza back into the letter it belongs to.

The classifier then rejects whatever survived but is not a character: it has an
explicit "background" class (see classifier.py).
"""

import cv2
import numpy as np

TARGET_WIDTH = 400      # plates are resized to this width before segmentation


def preprocess(plate_bgr, target_width=TARGET_WIDTH):
    """Resize a plate crop to a fixed working width and normalise contrast."""
    h, w = plate_bgr.shape[:2]
    scale = target_width / float(w)
    img = cv2.resize(plate_bgr, (target_width, max(8, int(round(h * scale)))),
                     interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    gray = cv2.bilateralFilter(gray, 5, 40, 40)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return img, clahe.apply(gray)


def ink_mask(gray, block_div=4, c=15):
    """Binary mask with the ink in white."""
    h, w = gray.shape
    block = max(15, (w // block_div) | 1)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, block, c)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return th


def _components(mask, min_area=12):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        comps.append((int(x), int(y), int(w), int(h), int(area)))
    return comps


def _split_wide(comps, mask, med_w):
    """Split a component that holds two characters touching each other."""
    out = []
    for c in comps:
        x, y, w, h, area = c
        if w < 1.55 * med_w or w > 3.0 * med_w:
            out.append(c)
            continue
        strip = mask[y:y + h, x:x + w]
        proj = strip.sum(axis=0) / 255.0
        lo, hi = int(0.30 * w), int(0.70 * w)
        if hi - lo < 2:
            out.append(c)
            continue
        cut = lo + int(np.argmin(proj[lo:hi]))
        if proj[cut] > 0.55 * np.median(proj[lo:hi]):
            out.append(c)
            continue
        for (x0, x1) in ((x, x + cut), (x + cut, x + w)):
            sub = mask[y:y + h, x0:x1]
            cols = np.where(sub.sum(axis=0) > 0)[0]
            rows = np.where(sub.sum(axis=1) > 0)[0]
            if len(cols) < 2 or len(rows) < 4:
                continue
            bx0, bx1 = x0 + cols[0], x0 + cols[-1] + 1
            by0, by1 = y + rows[0], y + rows[-1] + 1
            out.append((int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0),
                        int(sub.sum() / 255)))
    return out


def candidates(plate_bgr, debug=False):
    """Candidate character boxes (x, y, w, h, area) inside a plate crop."""
    img, gray = preprocess(plate_bgr)
    H, W = gray.shape
    mask = ink_mask(gray)
    comps = _components(mask)

    cand = [c for c in comps
            if 0.13 * H <= c[3] <= 0.60 * H
            and 4 <= c[2] <= 0.32 * W
            and c[2] / max(1, c[3]) <= 1.6]
    if not cand:
        return ([], img, gray) if debug else []
    med_w = float(np.median([c[2] for c in cand]))
    cand = _split_wide(cand, mask, med_w)
    if debug:
        return cand, img, gray
    return cand


def crop_boxes(img, boxes, pad=0.12):
    """Cut patches for the given (x, y, w, h) boxes."""
    patches = []
    for box in boxes:
        x, y, w, h = box[0], box[1], box[2], box[3]
        px, py = int(round(pad * w)), int(round(pad * h))
        xa, ya = max(0, x - px), max(0, y - py)
        xb, yb = min(img.shape[1], x + w + px), min(img.shape[0], y + h + py)
        if xb - xa < 3 or yb - ya < 3:
            patches.append(None)
            continue
        patches.append(img[ya:yb, xa:xb])
    return patches
