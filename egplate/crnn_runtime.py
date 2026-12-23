"""Run the exported CRNN with onnxruntime (no PyTorch needed)."""

import os

import cv2
import numpy as np

from . import crnn


class CRNNRecognizer:
    """Wraps the ONNX model and turns a plate crop into a plate string."""

    def __init__(self, path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1          # keep it polite on a laptop
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        spec = self.session.get_inputs()[0]
        self.input_name = spec.name
        # take the input size from the model itself, so a retrained model with a
        # different resolution keeps working without touching this code
        shape = spec.shape
        self.img_h = int(shape[2]) if isinstance(shape[2], int) else crnn.IMG_H
        self.img_w = int(shape[3]) if isinstance(shape[3], int) else crnn.IMG_W

    def read(self, plate_bgr):
        """Return dict with digits, letters, string, confidence, raw."""
        # a plate detected in a photo can be tiny; upscale it first so the model
        # sees roughly the same character size it was trained on
        if plate_bgr is not None and plate_bgr.size:
            h = plate_bgr.shape[0]
            target = max(64, self.img_h)
            if h < target:
                scale = target / max(1, h)
                plate_bgr = cv2.resize(plate_bgr, (int(plate_bgr.shape[1] * scale), target),
                                       interpolation=cv2.INTER_CUBIC)
        x = crnn.preprocess_plate(plate_bgr, h=self.img_h, w=self.img_w)[None, ...].astype(np.float32)
        logits = self.session.run(None, {self.input_name: x})[0][0]      # (T, C)
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        idx = probs.argmax(axis=1)

        # greedy decode, keeping the probability of every emitted character
        kept, conf, prev = [], [], -1
        for t, i in enumerate(idx):
            if i != prev and i != crnn.BLANK:
                kept.append(int(i))
                conf.append(float(probs[t, i]))
            prev = i
        # NB: do not run decode_greedy again here - the repeats were already
        # collapsed above, and a second pass would eat real doubled characters
        # such as the two ٤ in ٤٤٧٥.
        visual = "".join(crnn.VOCAB[i - 1] for i in kept)
        digits, letters = crnn.split_visual(visual)

        return {
            "digits": digits,
            "letters": letters,
            "string": (digits + " " + " ".join(letters)).strip(),
            "visual": visual,
            "char_confidences": conf,
            "confidence": float(np.mean(conf)) if conf else 0.0,
            "min_confidence": float(np.min(conf)) if conf else 0.0,
            "n_chars": len(kept),
        }
