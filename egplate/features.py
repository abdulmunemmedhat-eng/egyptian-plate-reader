"""HOG (Histogram of Oriented Gradients) descriptor, written with numpy + OpenCV.

HOG describes a small image by the distribution of gradient directions in a grid
of cells.  Characters differ mostly in where their strokes point, so HOG gives a
compact, lighting-tolerant descriptor: 32x32 pixels -> 324 numbers.
"""

import numpy as np
import cv2

SIZE = 32        # every character is resized to SIZE x SIZE
CELL = 8         # cell size in pixels (SIZE / CELL = 4 cells per side)
BINS = 9         # orientation bins over 0-180 degrees


def to_gray_patch(img, size=SIZE):
    """Fit a character crop into a square patch without distorting it.

    The crop keeps its aspect ratio, is scaled so its longer side fills the
    patch, and is padded with the crop's background colour.  Squashing a crop to
    a square would stretch narrow characters (١) and flatten wide ones (م), so
    the padding step matters for accuracy.
    """
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.size == 0:
        return np.zeros((size, size), np.float32)
    h, w = img.shape[:2]
    scale = size / float(max(h, w))
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp).astype(np.float32)
    out = np.full((size, size), float(np.median(img)), np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = resized
    # Local contrast normalisation: removes exposure differences between plates.
    out -= out.mean()
    std = out.std()
    if std > 1e-6:
        out /= std
    return out


def hog(img, cell=CELL, bins=BINS):
    """Compute a HOG descriptor for a grayscale patch."""
    img = to_gray_patch(img, size=SIZE)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0

    h, w = img.shape
    nc = h // cell
    hist = np.zeros((nc, nc, bins), np.float32)
    bin_idx = (ang / (180.0 / bins)).astype(np.int32) % bins
    for i in range(nc):
        for j in range(nc):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            np.add.at(hist[i, j], bin_idx[sl].ravel(), mag[sl].ravel())

    # 2x2 block normalisation with stride 1 keeps the descriptor robust to
    # local brightness changes (standard HOG practice).
    blocks = []
    for i in range(nc - 1):
        for j in range(nc - 1):
            v = hist[i:i + 2, j:j + 2].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(blocks)


def hog_batch(patches):
    """HOG for a list of crops -> (n, dim) float32 matrix."""
    return np.stack([hog(p) for p in patches]).astype(np.float32)


def hog_rect(img, out_w=64, out_h=32, cell=8, bins=9):
    """HOG for a 2:1 plate-sized patch (756 numbers for 64x32)."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.size == 0:
        return np.zeros(1, np.float32)
    img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32)
    img -= img.mean()
    std = img.std()
    if std > 1e-6:
        img /= std
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    nc_y, nc_x = out_h // cell, out_w // cell
    hist = np.zeros((nc_y, nc_x, bins), np.float32)
    bin_idx = (ang / (180.0 / bins)).astype(np.int32) % bins
    for i in range(nc_y):
        for j in range(nc_x):
            sl = (slice(i * cell, (i + 1) * cell), slice(j * cell, (j + 1) * cell))
            np.add.at(hist[i, j], bin_idx[sl].ravel(), mag[sl].ravel())
    blocks = []
    for i in range(nc_y - 1):
        for j in range(nc_x - 1):
            v = hist[i:i + 2, j:j + 2].ravel()
            blocks.append(v / (np.linalg.norm(v) + 1e-6))
    return np.concatenate(blocks)


def hog_rect_batch(patches):
    return np.stack([hog_rect(p) for p in patches]).astype(np.float32)
