"""End-to-end reading of an Egyptian plate.

    reader = PlateReader()                 # CRNN recogniser + plate detector
    reader.read_image(photo)               # detect, read, calibrate, check
    reader.read_crop(plate_crop)           # plate already cropped

Two recognisers are available:

* ``crnn`` (default) - reads the whole plate with a CRNN + CTC model exported to
  ONNX; no character segmentation, so a bad cut cannot ruin the plate.
* ``hog`` - the original segment-then-classify pipeline, kept as a baseline and
  because it is easier to inspect: it reports where every character was found.
"""

import os

import cv2
import numpy as np

from . import chars as C
from . import deskew as deskew_mod
from . import segment
from .classifier import BG_LABEL, CharClassifier
from .confidence import ConfidenceCalibrator, features as conf_features, plausible
from .crnn_runtime import CRNNRecognizer

DEFAULT_MODELS = "models"


def _levenshtein(a, b):
    """Edit distance, used for the character error rate in evaluation."""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# --------------------------------------------------------------------------- #
# legacy segment-then-classify recogniser
# --------------------------------------------------------------------------- #
def merge_marks(boxes):
    """Merge a dot or hamza sitting above/below a letter into that letter."""
    if not boxes:
        return boxes
    boxes = [tuple(b) for b in sorted(boxes, key=lambda b: -b[2] * b[3])]
    med_h = float(np.median([b[3] for b in boxes]))
    merged = []
    for b in boxes:
        target_idx = None
        for i, m in enumerate(merged):
            x_overlap = min(b[0] + b[2], m[0] + m[2]) - max(b[0], m[0])
            if x_overlap <= 0.45 * min(b[2], m[2]):
                continue
            gap = max(0, max(b[1], m[1]) - min(b[1] + b[3], m[1] + m[3]))
            if gap > 0.45 * med_h:
                continue
            if min(b[3], m[3]) > 0.75 * max(b[3], m[3]):
                continue                      # two full-size characters, not a dot
            target_idx = i
            break
        if target_idx is None:
            merged.append(b)
            continue
        m = merged[target_idx]
        x0, y0 = min(b[0], m[0]), min(b[1], m[1])
        x1 = max(b[0] + b[2], m[0] + m[2])
        y1 = max(b[1] + b[3], m[1] + m[3])
        merged[target_idx] = (x0, y0, x1 - x0, y1 - y0, 0)
    return merged


def _iou_box(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def nms_by_score(items, thr=0.30):
    """Keep the most confident box where several candidates overlap."""
    ordered = sorted(items, key=lambda t: -t[2])
    keep = []
    for item in ordered:
        if all(_iou_box(item[0], k[0]) < thr for k in keep):
            keep.append(item)
    return keep


def row_filter(items, cy_tol=0.30, h_lo=0.70, h_hi=1.40):
    """Keep the characters that line up in the same row."""
    if not items:
        return items
    med_h = float(np.median([c[3] for c, _, _ in items]))
    med_cy = float(np.median([c[1] + c[3] / 2.0 for c, _, _ in items]))
    return [(c, l, s) for c, l, s in items
            if h_lo * med_h <= c[3] <= h_hi * med_h
            and abs(c[1] + c[3] / 2.0 - med_cy) <= cy_tol * med_h]


class HOGRecognizer:
    """Segment characters, then classify each one."""

    name = "hog"

    def __init__(self, model_path):
        self.model = CharClassifier.load(model_path)

    def read(self, plate_bgr):
        cands, img, _ = segment.candidates(plate_bgr, debug=True)
        cands = merge_marks(cands)
        patches = segment.crop_boxes(img, cands)
        usable = [(c, p) for c, p in zip(cands, patches) if p is not None]
        cands = [c for c, _ in usable]
        labels, conf = self.model.predict([p for _, p in usable])
        kept = [(c, l, s) for c, l, s in zip(cands, labels, conf) if l != BG_LABEL]
        kept = row_filter(nms_by_score(kept))

        pairs = [(l, c[0] + c[2] / 2.0) for c, l, _ in kept]
        digits, letters = C.order_plate(pairs)
        return {
            "digits": digits,
            "letters": letters,
            "string": C.format_plate(digits, letters),
            "visual": "",
            "boxes": [(c[0], c[1], c[0] + c[2], c[1] + c[3]) for c, _, _ in kept],
            "char_confidences": [float(s) for _, _, s in kept],
            "confidence": float(np.mean([s for _, _, s in kept])) if kept else 0.0,
            "min_confidence": float(np.min([s for _, _, s in kept])) if kept else 0.0,
            "n_chars": len(kept),
        }


# --------------------------------------------------------------------------- #
# the reader used by the CLI and the evaluation scripts
# --------------------------------------------------------------------------- #
class PlateReader:
    def __init__(self, recognizer="crnn", models_dir=DEFAULT_MODELS,
                 calibrator_path=None, use_deskew=True, confidence_threshold=0.60):
        self.use_deskew = use_deskew
        self.confidence_threshold = confidence_threshold
        self.ensemble = recognizer == "ensemble"
        if recognizer in ("crnn", "ensemble"):
            self.crnn = CRNNRecognizer(os.path.join(models_dir, "crnn.onnx"))
        if recognizer in ("hog", "ensemble"):
            self.hog = HOGRecognizer(os.path.join(models_dir, "char_classifier.npz"))
        if not self.ensemble and recognizer not in ("crnn", "hog"):
            raise ValueError(f"unknown recognizer {recognizer!r}")
        self.recognizer_name = recognizer

        self.verifier = None
        verifier_path = os.path.join(models_dir, "plate_verifier.npz")
        if os.path.exists(verifier_path):
            from .detect import PlateVerifier
            self.verifier = PlateVerifier.load(verifier_path)

        self.calibrators = {}
        for name in (("crnn", "hog") if self.ensemble else (recognizer,)):
            path = calibrator_path or os.path.join(models_dir, f"confidence_{name}.npz")
            if path and os.path.exists(path):
                self.calibrators[name] = ConfidenceCalibrator.load(path)
        self.calibrator = self.calibrators.get("crnn") or self.calibrators.get(recognizer)

    # -- reading ---------------------------------------------------------- #
    def read_crop(self, plate_bgr, det_score=1.0):
        """Read an already cropped plate."""
        skew = 0.0
        work = plate_bgr
        if self.use_deskew:
            work, skew = deskew_mod.deskew(plate_bgr)
        if self.ensemble:
            out = self._read_ensemble(work, det_score)
        else:
            out = self._finish(self._read_one(self.recognizer_name, work, det_score))
        out["skew"] = skew
        return out

    def _read_one(self, name, work, det_score):
        recogniser = self.crnn if name == "crnn" else self.hog
        out = recogniser.read(work)
        out["detect_score"] = det_score
        return self._calibrate(out, name)

    def _read_ensemble(self, work, det_score):
        """Run both readers.

        When they agree the answer is almost certainly right.  When they disagree,
        the one whose calibrated confidence is higher wins - the two models fail
        on different plates, so this is better than either alone.
        """
        a = self._read_one("crnn", work, det_score)
        b = self._read_one("hog", work, det_score)
        if (a["digits"], a["letters"]) == (b["digits"], b["letters"]):
            chosen = a if a["confidence"] >= b["confidence"] else b
            chosen["agreement"] = True
            chosen["confidence"] = min(1.0, max(a["confidence"], b["confidence"]) + 0.25)
        else:
            # a read with an impossible number of digits or letters is not a
            # candidate, however confident the model is
            a_ok = plausible(a["digits"], a["letters"])
            b_ok = plausible(b["digits"], b["letters"])
            if a_ok != b_ok:
                chosen = a if a_ok else b
            elif "crnn" in self.calibrators and "hog" in self.calibrators:
                chosen = a if a["confidence"] >= b["confidence"] else b
            else:
                # without calibrators the two scores are not comparable, and the
                # CRNN is the stronger reader on its own
                chosen = a
            chosen["agreement"] = False
        chosen["alternatives"] = {"crnn": a["string"], "hog": b["string"]}
        chosen = self._finish(chosen)
        chosen["recognizer"] = "ensemble"
        return chosen

    def read_image(self, image_bgr):
        """Detect the plate in a photo and read it."""
        from .detect import detect_plate

        det = detect_plate(image_bgr, verifier=self.verifier)
        if det is None:
            return {"found": False, "accepted": False, "string": "", "digits": "",
                    "letters": "", "confidence": 0.0, "raw_confidence": 0.0,
                    "box": None, "crop": None, "quad": None, "boxes": [],
                    "plausible": False, "skew": 0.0, "detect_score": 0.0,
                    "recognizer": self.recognizer_name}
        out = self.read_crop(det["crop"], det_score=det["score"])
        out.update(found=True, box=det["box"], quad=det["quad"], crop=det["crop"],
                   detect_score=det["score"])
        return out

    # -- confidence and sanity checks ------------------------------------- #
    def _calibrate(self, out, name):
        out["raw_confidence"] = float(out.get("confidence", 0.0))
        cal = self.calibrators.get(name)
        if cal is not None:
            feats = conf_features(out["raw_confidence"], out.get("min_confidence", 0.0),
                                  out.get("n_chars", len(out["digits"]) + len(out["letters"])),
                                  out.get("detect_score", 1.0))
            out["confidence"] = float(cal(feats))
        return out

    def _finish(self, out):
        digits, letters = out["digits"], out["letters"]
        out["plausible"] = plausible(digits, letters)
        out.setdefault("raw_confidence", float(out.get("confidence", 0.0)))
        out["recognizer"] = self.recognizer_name
        out["accepted"] = bool(out["plausible"] and out["confidence"] >= self.confidence_threshold)
        out["string"] = C.format_plate(digits, letters)
        out["machine"] = C.to_ascii_digits(digits) + (" " + letters if letters else "")
        return out


# --------------------------------------------------------------------------- #
# convenience wrappers kept for scripts that only need the legacy recogniser
# --------------------------------------------------------------------------- #
def _hog_reader(model):
    rec = HOGRecognizer.__new__(HOGRecognizer)
    rec.model = model
    return rec


def read_plate_crop(plate_bgr, model):
    """Read a plate crop with the legacy segment-then-classify recogniser."""
    return _hog_reader(model).read(plate_bgr)


def read_plate(image_bgr, model, verifier=None, detector=None):
    """Read a plate from a photo with the legacy segment-then-classify recogniser."""
    from .detect import detect_plate

    det = detect_plate(image_bgr, verifier=verifier) if detector is None else detector(image_bgr)
    if det is None:
        return {"found": False, "string": "", "digits": "", "letters": "",
                "confidence": 0.0, "box": None, "crop": None, "quad": None, "boxes": []}
    out = _hog_reader(model).read(det["crop"])
    out.update(found=True, box=det["box"], quad=det["quad"], crop=det["crop"],
               detect_score=det["score"])
    return out
