"""Turn raw model scores into a calibrated confidence, and reject impossible reads.

Two problems this fixes:

* a wrong read used to come back at 1.00, because the linear classifier is
  over-confident.  A tiny logistic model, fitted on the validation split, maps
  raw features (mean and minimum character probability, character count, detector
  score) to the actual chance of being right.
* Egyptian plates have between one and five digits and one to three letters.
  A read outside those limits is refused instead of returned.
"""

import numpy as np

MAX_DIGITS = 5
MAX_LETTERS = 3


def plausible(digits, letters):
    """Do the counts fit a real Egyptian plate?"""
    return (1 <= len(digits) <= MAX_DIGITS
            and 1 <= len(letters) <= MAX_LETTERS)


def features(mean_conf, min_conf, n_chars, det_score):
    return np.array([mean_conf, min_conf, n_chars / 8.0, det_score], np.float32)


class ConfidenceCalibrator:
    """Logistic regression on four features, fitted with plain numpy."""

    def __init__(self, w, b):
        self.w = np.asarray(w, np.float32)
        self.b = float(b)

    @staticmethod
    def fit(X, y, epochs=400, lr=0.5):
        X = np.asarray(X, np.float32)
        y = np.asarray(y, np.float32)
        w = np.zeros(X.shape[1], np.float32)
        b = 0.0
        n = max(1, len(X))
        for _ in range(epochs):
            p = 1.0 / (1.0 + np.exp(-(X @ w + b)))
            gw = X.T @ (p - y) / n + 1e-3 * w
            gb = float((p - y).mean())
            w -= lr * gw
            b -= lr * gb
        return ConfidenceCalibrator(w, b)

    def __call__(self, feats):
        z = float(np.dot(self.w, np.asarray(feats, np.float32)) + self.b)
        return 1.0 / (1.0 + np.exp(-z))

    def save(self, path):
        np.savez_compressed(path, w=self.w, b=np.array([self.b], np.float32))

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["w"], float(z["b"][0]))
