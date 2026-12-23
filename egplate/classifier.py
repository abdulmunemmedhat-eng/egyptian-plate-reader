"""Character classifier: HOG features -> class probabilities.

Two models live here, both trained from scratch with numpy:

* ``softmax``  - a linear classifier (one weight vector per character class)
* ``mlp``      - a small neural net with one hidden layer (128 ReLU units)

Both are trained on CPU in seconds, which keeps the project dependency-light
(numpy + OpenCV only) and easy to explain.
"""

import json
import numpy as np

# The classifier also learns one "not a character" class, so junk candidates
# (stroke fragments, the cell divider, the frame) can be rejected at run time.
BG_LABEL = "∅"


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def train_softmax(X, y, n_classes, epochs=80, lr=0.5, l2=1e-4, batch=256, seed=0, verbose=False):
    """Mini-batch gradient descent on the cross-entropy loss."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W = np.zeros((d, n_classes), np.float32)
    b = np.zeros(n_classes, np.float32)
    Y = np.eye(n_classes, dtype=np.float32)[y]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            p = _softmax(X[idx] @ W + b)
            g = (p - Y[idx]) / len(idx)
            W -= lr * (X[idx].T @ g + l2 * W)
            b -= lr * g.sum(axis=0)
        if epoch % 25 == 24:
            lr *= 0.5
        if verbose and epoch % 10 == 0:
            acc = ((X @ W + b).argmax(1) == y).mean()
            print(f"  epoch {epoch:3d}  train acc {acc:.4f}")
    return {"W1": W, "b1": b}


def train_mlp(X, y, n_classes, hidden=128, epochs=60, lr=0.02, l2=1e-5,
              batch=256, seed=0, verbose=False):
    """One hidden layer, ReLU, softmax output, Adam updates."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = (rng.standard_normal((d, hidden)) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.standard_normal((hidden, n_classes)) * np.sqrt(2.0 / hidden)).astype(np.float32)
    b2 = np.zeros(n_classes, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    Y = np.eye(n_classes, dtype=np.float32)[y]
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            xb, yb = X[idx], Y[idx]
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            p = _softmax(h_relu @ W2 + b2)
            dz = (p - yb) / len(idx)
            gW2 = h_relu.T @ dz + l2 * W2
            gb2 = dz.sum(0)
            dh = (dz @ W2.T) * (h > 0)
            gW1 = xb.T @ dh + l2 * W1
            gb1 = dh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            step += 1
            for i, (p_, g_) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g_
                v[i] = 0.999 * v[i] + 0.001 * g_ ** 2
                mh = m[i] / (1 - 0.9 ** step)
                vh = v[i] / (1 - 0.999 ** step)
                p_ -= lr * mh / (np.sqrt(vh) + 1e-8)
        if verbose and epoch % 10 == 0:
            acc = (predict_mlp({"W1": W1, "b1": b1, "W2": W2, "b2": b2}, X)[0] == y).mean()
            print(f"  epoch {epoch:3d}  train acc {acc:.4f}")
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def predict_mlp(params, X):
    h = np.maximum(X @ params["W1"] + params["b1"], 0)
    p = _softmax(h @ params["W2"] + params["b2"])
    return p.argmax(1), p


# --------------------------------------------------------------------------- #
# model wrapper
# --------------------------------------------------------------------------- #
class CharClassifier:
    """Loads a trained model and turns character crops into labels."""

    def __init__(self, kind, classes, params, mu, sd):
        self.kind = kind
        self.classes = list(classes)
        self.params = params
        self.mu = mu
        self.sd = sd

    # -- features ---------------------------------------------------------- #
    def _features(self, patches):
        from .features import hog_batch
        F = hog_batch(patches)
        return (F - self.mu) / self.sd

    # -- inference --------------------------------------------------------- #
    def predict(self, patches):
        """patches: list of grayscale crops -> (labels, confidences)."""
        if not patches:
            return [], np.zeros(0, np.float32)
        X = self._features(patches)
        if self.kind == "mlp":
            idx, prob = predict_mlp(self.params, X)
        else:
            prob = _softmax(X @ self.params["W1"] + self.params["b1"])
            idx = prob.argmax(1)
        labels = [self.classes[i] for i in idx]
        return labels, prob.max(1)

    # -- persistence ------------------------------------------------------- #
    def save(self, path):
        np.savez_compressed(
            path,
            kind=self.kind,
            classes=np.array(self.classes),
            mu=self.mu,
            sd=self.sd,
            meta=json.dumps({"kind": self.kind, "n_classes": len(self.classes)}),
            **self.params,
        )

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        kind = str(z["kind"])
        params = {k: z[k] for k in z.files if k not in ("kind", "classes", "mu", "sd", "meta")}
        return cls(kind, [str(c) for c in z["classes"]], params, z["mu"], z["sd"])
