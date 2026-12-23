"""Command line entry point.

    python -m egplate.cli photo.jpg --out annotated.png
    python -m egplate.cli photo1.jpg photo2.jpg --out-dir out/ --json
    python -m egplate.cli photo.jpg --recognizer hog

Exit codes: 0 when at least one plate was read, 2 when an image is missing or
cannot be decoded, 1 when nothing was read.
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

from .pipeline import PlateReader

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODELS = os.path.join(HERE, "models")


def load_image(path):
    """Read an image as 8-bit BGR, accepting grayscale and 16-bit files."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.dtype == np.uint16:
        img = (img / 257.0).astype(np.uint8)
    elif img.dtype in (np.float32, np.float64):
        img = np.clip(img * (255.0 if img.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read an Egyptian license plate from a photo.")
    ap.add_argument("images", nargs="+", help="image path(s)")
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--recognizer", default="crnn", choices=["crnn", "hog", "ensemble"])
    ap.add_argument("--deskew", action="store_true", help="correct plate tilt before reading")
    ap.add_argument("--out", default=None, help="annotated image path (single image only)")
    ap.add_argument("--out-dir", default=None, help="write one annotated image per input here")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    args = ap.parse_args(argv)

    if args.out and len(args.images) > 1:
        ap.error("--out takes a single image; use --out-dir for several")

    try:
        reader = PlateReader(recognizer=args.recognizer, models_dir=args.models,
                             use_deskew=args.deskew)
    except Exception as exc:                     # missing model files, bad onnx, ...
        print(f"cannot load the models from {args.models}: {exc}", file=sys.stderr)
        return 2

    from .visualize import draw_result

    results, missing, read_any = [], 0, 0
    for path in args.images:
        img = load_image(path)
        if img is None:
            print(f"cannot read image: {path}", file=sys.stderr)
            missing += 1
            continue
        out = reader.read_image(img)
        read_any += 1 if out.get("accepted") else 0
        entry = {"image": path, "found": bool(out.get("found")),
                 "plate": out.get("string", ""), "digits": out.get("digits", ""),
                 "letters": out.get("letters", ""),
                 "confidence": round(float(out.get("confidence", 0.0)), 3),
                 "accepted": bool(out.get("accepted"))}
        target = None
        if args.out:
            target = args.out
        elif args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            target = os.path.join(args.out_dir,
                                  os.path.splitext(os.path.basename(path))[0] + "_plate.png")
        if target:
            cv2.imwrite(target, draw_result(img, out))
            entry["output_image"] = target
        results.append(entry)
        if not args.json:
            if out.get("accepted"):
                print(f"{path}: {out['string']}  (confidence {entry['confidence']:.2f})")
            elif out.get("found"):
                print(f"{path}: rejected  {out['string']}  "
                      f"(confidence {entry['confidence']:.2f}, plausible={out.get('plausible')})")
            else:
                print(f"{path}: no plate found")

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    if missing == len(args.images):
        return 2
    return 0 if read_any else 1


if __name__ == "__main__":
    raise SystemExit(main())
