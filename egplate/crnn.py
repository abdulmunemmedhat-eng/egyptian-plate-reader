"""CRNN + CTC recogniser: read a whole plate without cutting it into characters.

The old pipeline segments characters first, so one bad cut ruins the plate.  A
CRNN reads the plate left to right and lets CTC align the letters by itself: the
only supervision is the final string.

Labels are the characters in *visual* left-to-right order, with ``|`` marking the
border between the digit cell and the letter cell, for example ``١٢٣٤|نطس``.
`decode` turns that back into the Egyptian reading order (digits, then letters
from the right).

Torch is only needed for training; inference runs on onnxruntime (see
crnn_runtime.py), which keeps the published project free of PyTorch.
"""

import numpy as np

from . import chars as C

SEP = "|"
BLANK = 0
# index 0 is the CTC blank, then the separator, then the characters
VOCAB = [SEP] + list(C.CHARSET)
NUM_CLASSES = len(VOCAB) + 1
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(VOCAB)}

IMG_H, IMG_W = 40, 96


def encode(text):
    """String -> list of class indices (for CTC targets)."""
    return [CHAR_TO_IDX[c] for c in text]


def decode_greedy(indices):
    """Collapse repeats and blanks, then map indices back to characters."""
    out = []
    prev = -1
    for i in indices:
        if i != prev and i != BLANK:
            out.append(VOCAB[i - 1])
        prev = i
    return "".join(out)


def split_visual(text):
    """Visual left-to-right label -> (digits, letters) in Egyptian reading order."""
    if SEP in text:
        digits, letters = text.split(SEP, 1)
    else:
        # no separator predicted: fall back to the character type
        digits = "".join(c for c in text if c in C.DIGITS)
        letters = "".join(c for c in text if c not in C.DIGITS)
        return digits, letters[::-1]
    return digits, letters[::-1]


def preprocess_plate(img, h=IMG_H, w=IMG_W):
    """Plate crop -> float32 tensor-ready array (1, h, w), aspect preserved."""
    import cv2

    if img is None or img.size == 0:
        return np.zeros((1, h, w), np.float32)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:                     # 16-bit or float input
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    ih, iw = img.shape[:2]
    scale = h / float(ih)
    nw = max(8, min(w, int(round(iw * scale))))
    resized = cv2.resize(img, (nw, h), interpolation=cv2.INTER_AREA)
    fill = float(np.median(resized))
    canvas = np.full((h, w), fill, np.float32)
    canvas[:, :nw] = resized
    canvas = (canvas / 255.0 - 0.5) / 0.5
    return canvas[None, :, :]


def build_model(num_classes=NUM_CLASSES, hidden=128):
    """CNN + BiLSTM + linear, the classic CRNN shape."""
    import torch.nn as nn

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            def block(cin, cout, pool):
                layers = [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True)]
                if pool:
                    layers.append(nn.MaxPool2d(pool))
                return layers

            self.cnn = nn.Sequential(
                *block(1, 32, 2),
                *block(32, 64, 2),
                *block(64, 128, (2, 1)),
            )
            feat = 128 * (IMG_H // 8)
            self.rnn = nn.LSTM(feat, hidden, num_layers=1, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(hidden * 2, num_classes)

        def forward(self, x):
            f = self.cnn(x)                       # (B, 128, H/8, W/4)
            b, c, hh, ww = f.shape
            f = f.permute(0, 3, 1, 2).reshape(b, ww, c * hh)
            f, _ = self.rnn(f)
            return self.fc(f)                     # (B, T, num_classes)

    return CRNN()
