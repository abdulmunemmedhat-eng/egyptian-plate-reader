#!/usr/bin/env python3
"""Render synthetic Egyptian plates for extra training data.

Why: the benchmark has ~2,000 plates and they are mostly the same kind of photo.
The confusions measured on the test split are narrow (٣/٢, ٦/١, ٧/٦, و/ر, س/ص and
letters dropped at the end of the line), so what is needed is not "more photos"
but more examples of those pairs at the sizes and qualities where they break.

The renderer draws the real plate layout (coloured band with EGYPT / مصر, digit
cell on the left, letter cell on the right), then degrades the image the way a
phone camera and a worn plate do: small size, blur, noise, JPEG, uneven light,
rotation, perspective and scratches.

    python3 scripts/make_synthetic_plates.py --count 500 --out data/synthetic
"""

import argparse
import json
import os
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from egplate import chars as C

BAND_COLOURS = [(40, 90, 170), (30, 60, 150), (200, 170, 40), (190, 60, 60), (230, 230, 230)]


def load_fonts(font_dir):
    fonts = []
    for name in sorted(os.listdir(font_dir)):
        if name.lower().endswith(".ttf"):
            try:
                fonts.append((name, os.path.join(font_dir, name)))
            except Exception:
                continue
    return fonts


def render_plate(rng, font_path, font_size, digits, letters, band_colour):
    """Draw one clean plate image.

    Glyphs are laid out by their measured widths inside each cell, so nothing
    runs over the cell border: digits left to right in the left cell, letters
    right to left in the right cell (the first letter of the registration is the
    rightmost, as on a real plate).
    """
    W, H = 520, 260
    img = Image.new("RGB", (W, H), (245, 243, 236))
    d = ImageDraw.Draw(img)

    font = ImageFont.truetype(font_path, font_size)
    small = ImageFont.truetype(font_path, int(font_size * 0.42))

    d.rectangle([0, 0, W, int(H * 0.26)], fill=band_colour)
    d.text((14, int(H * 0.04)), "EGYPT", font=small, fill=(250, 250, 250))
    d.text((W - 90, int(H * 0.04)), "مصر", font=small, fill=(250, 250, 250))

    d.rectangle([4, int(H * 0.26), W - 4, H - 4], outline=(30, 30, 30), width=3)
    mid = int(W * 0.52)
    d.line([(mid, int(H * 0.26)), (mid, H - 4)], fill=(30, 30, 30), width=3)

    top = int(H * 0.32)

    def widths(text):
        out = []
        for ch in text:
            box = d.textbbox((0, 0), ch, font=font)
            out.append(max(4, box[2] - box[0]))
        return out

    def draw_cell(text, x0, x1, right_to_left):
        w = widths(text)
        gap = max(6, (x1 - x0 - sum(w)) / max(1, len(text) + 1))
        if sum(w) + gap * (len(text) + 1) > (x1 - x0):     # too wide: shrink
            scale = (x1 - x0) / float(sum(w) + gap * (len(text) + 1))
            small_font = ImageFont.truetype(font_path, max(10, int(font_size * scale)))
            return draw_cell_with(text, x0, x1, right_to_left, small_font)
        cursor = x1 - gap if right_to_left else x0 + gap
        for ch, cw in zip(text, w):
            if right_to_left:
                cursor -= cw
                d.text((cursor, top), ch, font=font, fill=(20, 20, 20))
                cursor -= gap
            else:
                d.text((cursor, top), ch, font=font, fill=(20, 20, 20))
                cursor += cw + gap

    def draw_cell_with(text, x0, x1, right_to_left, f):
        w = []
        for ch in text:
            box = d.textbbox((0, 0), ch, font=f)
            w.append(max(4, box[2] - box[0]))
        gap = max(4, (x1 - x0 - sum(w)) / max(1, len(text) + 1))
        cursor = x1 - gap if right_to_left else x0 + gap
        for ch, cw in zip(text, w):
            if right_to_left:
                cursor -= cw
                d.text((cursor, top), ch, font=f, fill=(20, 20, 20))
                cursor -= gap
            else:
                d.text((cursor, top), ch, font=f, fill=(20, 20, 20))
                cursor += cw + gap

    draw_cell(digits, 10, mid - 8, right_to_left=False)
    draw_cell(letters, mid + 8, W - 10, right_to_left=True)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def degrade(rng, img, target_h):
    """Make it look like a plate photographed by a phone."""
    h, w = img.shape[:2]
    scale = target_h / float(h)
    img = cv2.resize(img, (max(24, int(w * scale)), target_h), interpolation=cv2.INTER_AREA)

    if rng.random() < 0.6:                                  # perspective
        h2, w2 = img.shape[:2]
        d = 0.06
        src = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]])
        dst = (src + rng.uniform(-d, d, src.shape).astype(np.float32)
               * np.float32([w2, h2])).astype(np.float32)
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w2, h2),
                                  borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.7:                                  # tilt
        h2, w2 = img.shape[:2]
        M = cv2.getRotationMatrix2D((w2 / 2, h2 / 2), rng.uniform(-9, 9), 1.0)
        img = cv2.warpAffine(img, M, (w2, h2), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:                                  # uneven light
        h2, w2 = img.shape[:2]
        yy, xx = np.mgrid[0:h2, 0:w2].astype(np.float32)
        grad = 1.0 + 0.35 * np.sin(xx / max(8.0, w2 / 3.0) + rng.uniform(0, 6))
        img = np.clip(img.astype(np.float32) * grad[..., None], 0, 255).astype(np.uint8)
    img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25),
                  0, 255).astype(np.uint8)
    if rng.random() < 0.5:                                  # blur
        k = int(rng.choice([3, 3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.3:                                  # noise
        img = np.clip(img.astype(np.float32) +
                      rng.normal(0, rng.uniform(3, 14), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.25:                                 # scratches
        h2, w2 = img.shape[:2]
        for _ in range(rng.integers(1, 3)):
            x0, y0 = rng.integers(0, w2), rng.integers(0, h2)
            x1, y1 = x0 + rng.integers(-w2 // 2, w2 // 2), y0 + rng.integers(-h2 // 2, h2 // 2)
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)),
                     (int(rng.integers(80, 200)),) * 3, 1)
    if rng.random() < 0.6:                                  # jpeg
        quality = int(rng.integers(30, 85))
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--fonts", default="assets/fonts")
    ap.add_argument("--min-h", type=int, default=26, help="smallest plate height in pixels")
    ap.add_argument("--max-h", type=int, default=90)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hard-pairs", action="store_true", default=True,
                    help="bias the digit/letter mix towards the confusable pairs")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    fonts = load_fonts(args.fonts)
    if not fonts:
        raise SystemExit(f"no .ttf fonts in {args.fonts}")
    os.makedirs(args.out, exist_ok=True)

    confusable_digits = list("٣٢٦١٧٩٥٤")
    confusable_letters = list("ورسصطلىأ")
    other_digits = [d for d in C.DIGITS if d not in confusable_digits]
    other_letters = [l for l in C.LETTERS if l not in confusable_letters]

    manifest = []
    for i in range(args.count):
        n_digits = int(rng.choice([3, 4, 4, 3, 2]))
        n_letters = int(rng.choice([2, 3, 3, 2, 1]))
        pool_d = confusable_digits if (args.hard_pairs and rng.random() < 0.6) else C.DIGITS
        pool_l = confusable_letters if (args.hard_pairs and rng.random() < 0.6) else C.LETTERS
        digits = "".join(rng.choice(list(pool_d), n_digits))
        letters = "".join(rng.choice(list(pool_l), n_letters))
        _, font_path = fonts[int(rng.integers(0, len(fonts)))]
        img = render_plate(rng, font_path, int(rng.integers(80, 120)), digits, letters,
                           BAND_COLOURS[int(rng.integers(0, len(BAND_COLOURS)))])
        img = degrade(rng, img, int(rng.integers(args.min_h, args.max_h)))
        path = os.path.join(args.out, f"syn_{i:05d}.jpg")
        cv2.imwrite(path, img)
        manifest.append({"image": path, "digits": digits, "letters": letters})

    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"),
              ensure_ascii=False)
    print(f"wrote {len(manifest)} synthetic plates -> {args.out}")


if __name__ == "__main__":
    main()
