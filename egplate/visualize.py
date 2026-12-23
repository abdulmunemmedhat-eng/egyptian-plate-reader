"""Draw the result on the photo: plate box, character boxes and the reading."""

import cv2
import numpy as np

GREEN = (60, 200, 60)
RED = (40, 40, 220)
WHITE = (255, 255, 255)
BLACK = (20, 20, 20)


def _put_label(img, text, org, scale=0.6, fg=WHITE, bg=BLACK):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    y = max(th + base + 4, y)
    cv2.rectangle(img, (x, y - th - base - 4), (x + tw + 8, y + 2), bg, -1)
    cv2.putText(img, text, (x + 4, y - base), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1)


def draw_result(image_bgr, result, scale=0.7):
    """Annotated copy of the photo (or of the plate crop when nothing was found)."""
    img = image_bgr.copy()
    if not result.get("found"):
        _put_label(img, "no plate found", (10, 26), 0.7, WHITE, RED)
        return img

    x0, y0, x1, y1 = [int(v) for v in result["box"]]
    cv2.rectangle(img, (x0, y0), (x1, y1), GREEN, 2)

    # character boxes are in plate-crop coordinates; map them back
    crop = result.get("crop")
    if crop is not None and result.get("boxes"):
        ch, cw = crop.shape[:2]
        # character boxes are in the segmentation working image, which is
        # resized to a fixed width; map them back to the plate box on the photo
        from .segment import TARGET_WIDTH
        pw = float(TARGET_WIDTH)
        ph = float(max(8, int(round(ch * pw / cw))))
        sx = (x1 - x0) / pw
        sy = (y1 - y0) / ph
        for (bx0, by0, bx1, by1) in result["boxes"]:
            cv2.rectangle(img, (int(x0 + bx0 * sx), int(y0 + by0 * sy)),
                          (int(x0 + bx1 * sx), int(y0 + by1 * sy)), RED, 1)

    text = result.get("string", "")
    _put_label(img, text, (x0, y0 - 6), max(0.5, min(1.0, (y1 - y0) / 60.0)))
    return img
