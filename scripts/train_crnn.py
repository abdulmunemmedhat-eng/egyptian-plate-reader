#!/usr/bin/env python3
"""Train the CRNN + CTC plate recogniser and export it to ONNX.

Training runs on CPU in a couple of minutes.  Augmentation (tilt, perspective,
scale, blur, brightness) is deliberately aggressive: photos of real cars are
taken at an angle, in bad light, and that is exactly where the character
segmentation pipeline used to break.

    python3 scripts/train_crnn.py --epochs 30
    python3 scripts/train_crnn.py --export-only     # rebuild the ONNX file
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from egplate import chars as C
from egplate import crnn

torch = None
nn = None


def _import_torch():
    global torch, nn
    import torch as _torch
    import torch.nn as _nn
    torch, nn = _torch, _nn


def visual_label(rec):
    """Ground-truth label in visual left-to-right order: digits | letters."""
    return rec["digits"] + crnn.SEP + rec["letters"][::-1]


def build_samples(plates, splits, index_dir, use_detector_crops=True,
                  hard_path=None, hard_repeat=2, with_synthetic=False):
    """Training samples: tight dataset crops + detector-style crops from photos.

    Both are used, so the model is good on a clean crop *and* on the wider, noisier
    rectangle the detector actually hands over at run time.
    """
    samples = []
    for pid in splits["train"]:
        rec = plates.get(pid)
        if rec and rec["digits"]:
            samples.append({"image": rec["image"], "digits": rec["digits"],
                            "letters": rec["letters"], "kind": "crop"})
    manifest_path = os.path.join("data", "crnn_crops", "manifest.json")
    if use_detector_crops and os.path.exists(manifest_path):
        for row in json.load(open(manifest_path, encoding="utf-8")):
            samples.append({"image": row["path"], "digits": row["digits"],
                            "letters": row["letters"], "kind": "detected"})
    syn = os.path.join("data", "synthetic", "manifest.json")
    if with_synthetic and os.path.exists(syn):
        for row in json.load(open(syn, encoding="utf-8")):
            samples.append({"image": row["image"], "digits": row["digits"],
                            "letters": row["letters"], "kind": "synthetic"})
    # hard examples: plates the previous model got wrong, repeated so they are
    # not drowned out by the ones it already reads
    if hard_path and os.path.exists(hard_path) and hard_repeat > 0:
        for row in json.load(open(hard_path, encoding="utf-8")):
            for _ in range(hard_repeat):
                samples.append({"image": row["image"], "digits": row["digits"],
                                "letters": row["letters"], "kind": "hard"})
    return samples


def augment(img, rng):
    """Random tilt, perspective, scale, light and blur."""
    h, w = img.shape[:2]
    # tilt
    angle = rng.uniform(-12, 12)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    # perspective
    if rng.random() < 0.6:
        d = 0.05
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + rng.uniform(-d, d, src.shape).astype(np.float32) * [w, h]
        M2 = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        img = cv2.warpPerspective(img, M2, (w, h), borderMode=cv2.BORDER_REPLICATE)
    # scale: zoom OUT only.  Zooming in on a full-bleed plate crop always cuts
    # characters off the edge while the label still contains them, which teaches
    # the model to invent or drop letters, so it is not used.
    s = rng.uniform(0.82, 1.0)
    if abs(s - 1) > 0.02:
        nw, nh = max(8, int(w * s)), max(8, int(h * s))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((h, w, 3), int(np.median(img)), np.uint8)
        x0, y0 = (w - nw) // 2, (h - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = resized
        img = canvas
    # light
    alpha, beta = rng.uniform(0.75, 1.3), rng.uniform(-35, 35)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    # blur
    if rng.random() < 0.35:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    if rng.random() < 0.2:
        noise = rng.normal(0, rng.uniform(3, 12), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


class PlateDataset:
    def __init__(self, samples, train, rng):
        self.samples = samples
        self.train = train
        self.rng = rng
        self.cache = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rec = self.samples[idx]
        key = rec["image"]
        if key in self.cache:
            img = self.cache[key].copy()
        else:
            img = cv2.imread(key)
            if img is None:
                img = np.zeros((32, 64, 3), np.uint8)
            if self.train:
                self.cache[key] = img.copy()
        if self.train:
            img = augment(img, self.rng)
        x = crnn.preprocess_plate(img)
        y = crnn.encode(visual_label(rec))
        return x, y, key


def collate(batch):
    xs = np.stack([b[0] for b in batch]).astype(np.float32)
    ys, lengths, pids = [], [], []
    for _, y, pid in batch:
        ys.extend(y)
        lengths.append(len(y))
        pids.append(pid)
    return (torch.from_numpy(xs),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long),
            pids)


def evaluate(model, plates, ids, limit=None):
    model.eval()
    ids = ids[:limit] if limit else ids
    ok = 0
    n = 0
    preds = []
    with torch.no_grad():
        for pid in ids:
            rec = plates.get(pid)
            if not rec:
                continue
            img = cv2.imread(rec["image"])
            if img is None:
                continue
            x = torch.from_numpy(crnn.preprocess_plate(img)[None]).float()
            logits = model(x)[0]
            text = crnn.decode_greedy(logits.argmax(1).tolist())
            d, l = crnn.split_visual(text)
            n += 1
            good = (d == rec["digits"] and l == rec["letters"])
            ok += good
            if not good and len(preds) < 10:
                preds.append({"id": pid, "gt": rec["string"], "pred": (d + " " + l).strip()})
    return ok / max(1, n), n, preds


def _write_log(path, history, n_samples, best):
    """Append the epoch history to disk after every epoch (killed runs keep it)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    old = []
    if os.path.exists(path):
        try:
            data = json.load(open(path, encoding="utf-8"))
            old = data.get("history", [])
            n_samples = data.get("samples", n_samples)
        except Exception:
            old = []
    merged = old + [h for h in history if h not in old]
    json.dump({"input": [crnn.IMG_H, crnn.IMG_W], "samples": n_samples,
               "epochs_logged": len(merged),
               "best_val_exact": max([h["val_exact"] for h in merged] + [best]),
               "history": merged},
              open(path, "w"), indent=1)


def export_onnx(model, path, opset=17):
    model.eval()
    dummy = torch.randn(1, 1, crnn.IMG_H, crnn.IMG_W)
    torch.onnx.export(
        model, dummy, path, input_names=["plate"], output_names=["logits"],
        dynamic_axes={"plate": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
    )
    print(f"exported {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/index")
    ap.add_argument("--ckpt", default="models/crnn.pt")
    ap.add_argument("--onnx", default="models/crnn.onnx")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--log", default=None, help="JSON file to append the epoch log to")
    ap.add_argument("--with-synthetic", action="store_true",
                    help="also train on the rendered synthetic plates")
    ap.add_argument("--hard", default="data/hard_examples.json",
                    help="hard examples mined with scripts/mine_hard_examples.py")
    ap.add_argument("--hard-repeat", type=int, default=2)
    ap.add_argument("--max-per-epoch", type=int, default=0,
                    help="sample at most N training items per epoch (0 = all)")
    ap.add_argument("--no-detector-crops", action="store_true",
                    help="train on tight dataset crops only")
    args = ap.parse_args()

    _import_torch()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    torch.manual_seed(args.seed)

    plates = json.load(open(os.path.join(args.index, "plates.json"), encoding="utf-8"))
    splits = json.load(open(os.path.join(args.index, "splits.json"), encoding="utf-8"))

    model = crnn.build_model()
    if args.resume and os.path.exists(args.ckpt):
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
        print(f"resumed from {args.ckpt}")
    if args.export_only:
        best_path = args.ckpt.replace(".pt", "_best.pt")
        path = best_path if os.path.exists(best_path) else args.ckpt
        model.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"loaded {path} for export")
        export_onnx(model, args.onnx)
        return

    rng = np.random.default_rng(args.seed)
    samples = build_samples(plates, splits, args.index,
                            use_detector_crops=not args.no_detector_crops,
                            hard_path=args.hard, hard_repeat=args.hard_repeat,
                            with_synthetic=args.with_synthetic)
    train_ds = PlateDataset(samples, True, rng)
    val_ids = splits["val"]
    kinds = {}
    for s_ in samples:
        kinds[s_["kind"]] = kinds.get(s_["kind"], 0) + 1
    print(f"train samples: {len(train_ds)} {kinds}  val plates: {len(val_ids)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=12, gamma=0.4)
    ctc = nn.CTCLoss(blank=crnn.BLANK, zero_infinity=True)

    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    # start from the accuracy of the checkpoint we resumed from, so a later run
    # cannot overwrite a better model with a worse one
    best, _, _ = evaluate(model, plates, val_ids)
    start_epoch = 0
    log_path = args.log or "results/crnn_train_log.json"
    if os.path.exists(log_path):
        try:
            start_epoch = len(json.load(open(log_path, encoding="utf-8")).get("history", []))
        except Exception:
            start_epoch = 0
    print(f"starting val exact: {best:.3f}  (epochs already logged: {start_epoch})")
    history = []
    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        order = rng.permutation(len(train_ds))
        if args.max_per_epoch and len(order) > args.max_per_epoch:
            order = order[: args.max_per_epoch]
        total, count = 0.0, 0
        for start in range(0, len(order), args.batch):
            batch = [train_ds[int(i)] for i in order[start:start + args.batch]]
            if not batch:
                continue
            x, y, ylen, _ = collate(batch)
            logits = model(x)
            logp = logits.log_softmax(2).permute(1, 0, 2)      # T, N, C
            input_len = torch.full((x.shape[0],), logits.shape[1], dtype=torch.long)
            loss = ctc(logp, y, input_len, ylen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += float(loss.item()) * len(batch)
            count += len(batch)
        sched.step()
        acc, n_val, _ = evaluate(model, plates, val_ids)
        history.append({"epoch": start_epoch + epoch + 1, "loss": total / max(1, count),
                        "val_exact": acc, "seconds": round(time.time() - t0, 1)})
        _write_log(args.log or "results/crnn_train_log.json", history, len(train_ds), best)
        print(f"epoch {start_epoch + epoch + 1:2d}  loss {total / max(1, count):.3f}  "
              f"val exact {acc:.3f}  ({time.time() - t0:.0f}s)")
        torch.save(model.state_dict(), args.ckpt)      # checkpoint every epoch
        if acc >= best:
            best = acc
            torch.save(model.state_dict(), args.ckpt.replace(".pt", "_best.pt"))

    print(f"best val exact: {best:.3f}")
    best_path = args.ckpt.replace(".pt", "_best.pt")
    model.load_state_dict(torch.load(best_path if os.path.exists(best_path) else args.ckpt,
                                     map_location="cpu"))
    export_onnx(model, args.onnx)
    log_path = args.log or "results/crnn_train_log.json"
    _write_log(log_path, history, len(train_ds), best)
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()
