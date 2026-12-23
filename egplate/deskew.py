"""Correct the tilt of a plate crop before reading it.

A plate photographed from the side is rotated a few degrees.  The characters
still sit on one line, so rotating the crop until that line is horizontal makes
the row of ink as "peaked" as possible: we rotate over a small range of angles
and keep the one where the horizontal projection of the ink has the highest
variance (a sharp row of text gives a spiky profile, a tilted one gives a
smeared profile).
"""

import cv2
import numpy as np


def _ink(gray):
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 25, 10)
    return cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _profile_score(gray, angle):
    h, w = gray.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rot = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    ink = _ink(rot)
    rows = ink.sum(axis=1).astype(np.float32)
    rows = rows[int(0.2 * h):int(0.95 * h)]      # ignore the coloured band area
    if rows.size < 4:
        return -1.0
    return float(rows.var())


def estimate_skew(plate_bgr, max_angle=12.0, step=1.0):
    """Best correction angle in degrees (positive = rotate counter-clockwise)."""
    if plate_bgr.ndim == 3:
        gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_bgr
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gray = cv2.resize(gray, (240, max(24, int(240 * gray.shape[0] / max(1, gray.shape[1])))))
    angles = np.arange(-max_angle, max_angle + 0.1, step)
    scores = [_profile_score(gray, a) for a in angles]
    return float(angles[int(np.argmax(scores))])


def deskew(plate_bgr, max_angle=12.0):
    """Return (corrected image, angle applied)."""
    angle = estimate_skew(plate_bgr, max_angle=max_angle)
    if abs(angle) < 0.75:
        return plate_bgr, 0.0
    h, w = plate_bgr.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(plate_bgr, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, angle
