"""Find the plate inside a full car photo.

Two stages, both cheap enough for a laptop CPU:

1. **Propose.**  An ensemble of simple cues proposes candidate rectangles: bright
   blobs (the plate body), rows of vertical edges (the characters), and rows of
   character-sized ink blobs.  Each cue is run at a couple of settings because no
   single threshold works for every photo (night shots, white cars, small plates).

2. **Verify.**  Every proposal is resized to 64x32 and scored by a small linear
   classifier trained on HOG features: "plate" versus "not a plate".  The best
   proposal wins.

Stage 1 aims for recall, stage 2 for precision.
"""

import cv2
import numpy as np

MAX_SIDE = 900           # photos are downscaled to this size before detection
ASPECT_MIN, ASPECT_MAX = 1.1, 5.0
PROPOSAL_LIMIT = 40      # keep the verifier cheap


def _resize(img):
    h, w = img.shape[:2]
    scale = MAX_SIDE / float(max(h, w))
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return img, scale
    return img, 1.0


def _accept(box, shape):
    H, W = shape
    x, y, w, h = box
    if w < 24 or h < 10:
        return False
    if not (ASPECT_MIN <= w / float(h) <= ASPECT_MAX):
        return False
    return x < W and y < H and x + w > 0 and y + h > 0


def _bright(gray, pct):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thr = max(50, float(np.percentile(blur, pct)))
    _, m = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)))
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    min_area = 0.0015 * gray.size
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= min_area]


def _text_rows(gray, kw, kh):
    g = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3))
    _, m = cv2.threshold(g, 60, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (kw // 2, 3)))
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    min_area = 0.0015 * gray.size
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= min_area]


def _char_blobs(gray, block_div=12, c=10):
    H, W = gray.shape
    block = max(15, (min(H, W) // block_div) | 1)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, block, c)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < 0.006 * H or h > 0.14 * H or w < 2 or w > 0.14 * W:
            continue
        if w / float(h) > 1.8 or area < 20:
            continue
        out.append((int(x), int(y), int(w), int(h), int(area)))
    return out


def _group_rows(blobs):
    """Group blobs into rows by baseline.

    Blobs are sorted by their vertical centre; a gap larger than half a
    character height starts a new row.  Linear time, which matters because a
    busy photo produces thousands of blobs.
    """
    if not blobs:
        return []
    blobs = sorted(blobs, key=lambda b: b[1] + b[3] / 2.0)
    heights = np.array([b[3] for b in blobs], float)
    med_h = float(np.median(heights))
    rows, current = [], [blobs[0]]
    prev_cy = blobs[0][1] + blobs[0][3] / 2.0
    for b in blobs[1:]:
        cy = b[1] + b[3] / 2.0
        if cy - prev_cy > 0.55 * med_h:
            rows.append(current)
            current = []
        current.append(b)
        prev_cy = cy
    rows.append(current)
    return rows


def _row_to_plate(row):
    if len(row) < 3:
        return None
    xs = [b[0] for b in row]
    xe = [b[0] + b[2] for b in row]
    ys = [b[1] for b in row]
    ye = [b[1] + b[3] for b in row]
    x0, x1, y0, y1 = min(xs), max(xe), min(ys), max(ye)
    ch = y1 - y0
    span = x1 - x0
    if span < 2.0 * ch:
        return None
    pad_x, pad_y, band = 0.12 * span, 0.25 * ch, 0.85 * ch
    return (int(x0 - pad_x), int(y0 - pad_y - band), int(span + 2 * pad_x),
            int(ch + 2 * pad_y + band))


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def propose(image_bgr):
    """Candidate plate rectangles (x, y, w, h) in the resized image."""
    img, scale = _resize(image_bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    boxes = []
    for pct in (60, 78, 90):
        boxes += _bright(gray, pct)
    for kw, kh in ((11, 3), (19, 5), (31, 7)):
        boxes += _text_rows(gray, kw, kh)
    for div, c in ((12, 10), (8, 8)):
        for row in _group_rows(_char_blobs(gray, div, c)):
            b = _row_to_plate(row)
            if b:
                boxes.append(b)

    boxes = [b for b in boxes if _accept(b, gray.shape)]
    # de-duplicate, keep the biggest of a cluster
    boxes.sort(key=lambda b: -b[2] * b[3])
    keep = []
    for b in boxes:
        if all(_iou(b, k) < 0.75 for k in keep):
            keep.append(b)
    return keep[:PROPOSAL_LIMIT], img, gray, scale


def refine_box(gray, box, min_iou=0.25):
    """Shrink a proposal to the character row inside it.

    The proposer often returns a rectangle wider than the plate: a bit of bumper,
    a bit of tailgate.  Reading that crop makes the recogniser invent characters,
    so inside the box we look for the row of character blobs and take its
    bounding box (plus the coloured band above it).
    """
    H, W = gray.shape
    x, y, w, h = [int(v) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 - x0 < 24 or y1 - y0 < 10:
        return box
    sub = gray[y0:y1, x0:x1]
    rows = _group_rows(_char_blobs(sub))
    if not rows:
        return box
    best = max(rows, key=len)
    inner = _row_to_plate(best)
    if inner is None:
        return box
    ix, iy, iw, ih = inner
    refined = (x0 + ix, y0 + iy, iw, ih)
    # The proposal is often much wider than the plate, so a low IoU is expected:
    # accept the refined box when it still looks like a plate and covers a
    # sensible part of the proposal.
    aspect = iw / max(1.0, float(ih))
    covers = (iw * ih) / max(1.0, float(w * h))
    if 1.2 <= aspect <= 9.0 and covers >= 0.08:
        return refined
    return box


def detect_plate(image_bgr, verifier=None, debug=False):
    """Return {'box', 'quad', 'crop', 'score'} for the most plate-like region."""
    boxes, img, gray, scale = propose(image_bgr)
    if not boxes:
        return (None, []) if debug else None

    H, W = gray.shape
    if verifier is None:
        # without a trained verifier fall back to a simple brightness/aspect score
        scores = []
        for (x, y, w, h) in boxes:
            roi = gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]
            if roi.size == 0:
                scores.append(0.0)
                continue
            aspect = (roi.shape[1] / float(roi.shape[0]))
            scores.append(max(0.0, 1.0 - abs(aspect - 2.0) / 1.6) * 0.5
                          + np.clip((roi.mean() - 50) / 110.0, 0, 1) * 0.5)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
    else:
        crops = [gray[max(0, y):min(H, y + h), max(0, x):min(W, x + w)] for (x, y, w, h) in boxes]
        crops = [c if c.size else np.zeros((16, 32), np.uint8) for c in crops]
        probs = verifier(crops)
        best_idx = int(np.argmax(probs))
        best_score = float(probs[best_idx])
        if best_score < 0.5:
            return (None, boxes) if debug else None

    x, y, w, h = boxes[best_idx]
    x, y, w, h = refine_box(gray, (x, y, w, h))
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    inv = 1.0 / scale
    box_out = (x0 * inv, y0 * inv, x1 * inv, y1 * inv)
    crop = image_bgr[int(box_out[1]):int(box_out[3]), int(box_out[0]):int(box_out[2])]
    if crop.size == 0:
        return (None, boxes) if debug else None
    quad = np.array([[box_out[0], box_out[1]], [box_out[2], box_out[1]],
                     [box_out[2], box_out[3]], [box_out[0], box_out[3]]], np.float32)
    out = {"box": box_out, "quad": quad, "crop": crop, "score": best_score}
    return (out, boxes) if debug else out


class PlateVerifier:
    """Small linear classifier on HOG features: 'is this rectangle a plate?'."""

    def __init__(self, W1, b1, mu, sd):
        self.W1, self.b1, self.mu, self.sd = W1, b1, mu, sd

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["W1"], z["b1"], z["mu"], z["sd"])

    def __call__(self, crops):
        from .features import hog_rect_batch
        F = hog_rect_batch(crops)
        F = (F - self.mu) / self.sd
        z = F @ self.W1 + self.b1
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(axis=1, keepdims=True)
        return p[:, 1]
