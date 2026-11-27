"""Racket-path step, EDD round 3: a groundstroke's topspin / slice from the hitter's raw frames.

The owner reads the stroke from the hitter at and around impact ("mostly racket face + overall
arm trajectory"), not from the fitted racket path or the ball. The image reader does the same
locally: eleven native frames from -0.30 to +0.30 s around the hit (the step's own window),
cropped on the hitter's published pose box (followed and lightly smoothed), are embedded by a
frozen DINOv3 ViT-S (timm ``vit_small_patch16_dinov3.lvd1689m``), and a frozen logistic model
over pooled embeddings (around the hit, and how the picture changes from before to after it)
gives p(topspin). Fit:
``cv/experiments/racket_path_edd/img_reader.py`` (labels: the calibrated judges' agreed readings
on open sets). The coefficients live in ``racket_path_img_reader.json`` next to this file.

Only the crops and the arithmetic live here; ``racket_path`` decides when the reader states a
type (knobs ``img_reader*``, default off).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

READER_S = (-0.30, -0.22, -0.14, -0.08, -0.04, 0.0, 0.04, 0.08, 0.14, 0.22, 0.30)
SIZE = 224
MIN_FRAMES = 6
BACKBONE = "vit_small_patch16_dinov3.lvd1689m"
MODEL_FILE = Path(__file__).with_name("racket_path_img_reader.json")
# EDD round 4 (near swing-fit errors): a second view centred on the swinging wrist (racket face and
# forearm), half side WRIST_HALF_BOXH x the hitter's box height; open near strokes, leave one
# match out: AUC 0.97 vs 0.95 for the body view, slice recall 41 / 51 vs 33 / 51
WRIST_MODEL_FILE = Path(__file__).with_name("racket_path_img_reader_wrist.json")
WRIST_HALF_BOXH = 0.5
WRIST_KP = (9, 10)  # COCO-17 left / right wrist


def follow(pose, clip: str, frames: list[int], side: int):
    """(centre(f), half side) of the hitter's box over ``frames`` (None, None without a box)."""
    fr, cen, hs = [], [], []
    for f in frames:
        i = pose.row(clip, f, side)
        if i is not None and np.isfinite(pose.box[i]).all():
            b = pose.box[i]
            fr.append(f)
            cen.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2 - 0.1 * (b[3] - b[1])))
            hs.append(b[3] - b[1])
    if not fr:
        return None, None
    cen = np.array(cen)

    def centre(f):
        k = range(f - 2, f + 3)
        return float(np.mean(np.interp(k, fr, cen[:, 0]))), float(
            np.mean(np.interp(k, fr, cen[:, 1]))
        )

    return centre, max(1.0 * float(np.median(hs)), 70.0)


def crops(pose, clip: str, frame: float, fps: float, side: int, frame_path, frames: list[int]):
    """The hitter crops at ``READER_S`` (None where the frame or the box is missing).
    ``frame_path(f)`` -> the native JPEG of frame ``f``; ``frames``: the frames the box is
    followed over (the step's window)."""
    from PIL import Image

    cf = round(frame)
    centre, half = follow(pose, clip, frames, side)
    out = []
    for s in READER_S:
        f = cf + round(s * fps)
        p = Path(frame_path(f))
        if centre is None or not p.is_file():
            out.append(None)
            continue
        cx, cy = centre(f)
        im = Image.open(p).convert("RGB")
        im = im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
        out.append(im.resize((SIZE, SIZE), Image.BICUBIC))
    return out


def wrist_crops(
    pose, clip: str, frame: float, fps: float, side: int, frame_path, frames: list[int]
):
    """The wrist-view crops at ``READER_S``: centred on the swinging wrist (of the two, the one
    that moves most in the picture over +-0.1 s; lightly smoothed), half side
    ``WRIST_HALF_BOXH`` x the median box height (at least 48 px). None where missing."""
    from PIL import Image

    fr, xy, hs = [], {j: [] for j in WRIST_KP}, []
    for f in frames:
        i = pose.row(clip, f, side)
        if i is None or not np.isfinite(pose.box[i]).all():
            continue
        k = pose.kp2[i]
        if not all(np.isfinite(k[j, :2]).all() for j in WRIST_KP):
            continue
        fr.append(f)
        hs.append(pose.box[i][3] - pose.box[i][1])
        for j in WRIST_KP:
            xy[j].append(k[j, :2])
    if len(fr) < 4:
        return [None] * len(READER_S)
    track = {j: np.array(v) for j, v in xy.items()}
    cf = round(frame)
    n = max(1, round(0.1 * fps))

    def disp(j):
        a = [np.interp(cf - n, fr, track[j][:, c]) for c in (0, 1)]
        b = [np.interp(cf + n, fr, track[j][:, c]) for c in (0, 1)]
        return float(np.hypot(b[0] - a[0], b[1] - a[1]))

    j = max(WRIST_KP, key=disp)
    half = max(WRIST_HALF_BOXH * float(np.median(hs)), 48.0)
    out = []
    for s in READER_S:
        f = cf + round(s * fps)
        p = Path(frame_path(f))
        if not p.is_file():
            out.append(None)
            continue
        k = range(f - 1, f + 2)
        cx = float(np.mean(np.interp(k, fr, track[j][:, 0])))
        cy = float(np.mean(np.interp(k, fr, track[j][:, 1])))
        im = Image.open(p).convert("RGB")
        im = im.crop((int(cx - half), int(cy - half), int(cx + half), int(cy + half)))
        out.append(im.resize((SIZE, SIZE), Image.BICUBIC))
    return out


class Embedder:
    """The frozen backbone (loaded on first use; ``device`` "cpu" or "cuda")."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.m = None

    def __call__(self, images) -> np.ndarray:
        import torch

        if self.m is None:
            import timm

            self.m = timm.create_model(BACKBONE, pretrained=True, num_classes=0).eval()
            self.m = self.m.to(self.device)
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        x = torch.from_numpy(np.stack([np.asarray(i, np.float32) / 255.0 for i in images]))
        x = (x.permute(0, 3, 1, 2).to(self.device) - self.mean) / self.std
        with torch.no_grad():
            return self.m(x).float().cpu().numpy()


BEFORE, AROUND, AFTER = slice(0, 4), slice(4, 7), slice(7, None)  # READER_S index groups


def design(F: np.ndarray, M: np.ndarray) -> np.ndarray:
    """(n, frames, D) embeddings and (n, frames) masks -> rows: the mean embedding around the
    hit, after minus before, and after minus around (missing frames: the mean of the present
    ones). Pooled differences beat the per-frame concatenation on open dev4 far strokes
    (leave-one-match-out AUC 0.93 vs 0.89)."""
    X = F.copy()
    for n in range(len(X)):
        if not M[n].all():
            X[n, ~M[n]] = X[n, M[n]].mean(0)
    a, b, c = X[:, BEFORE].mean(1), X[:, AROUND].mean(1), X[:, AFTER].mean(1)
    return np.concatenate([b, c - a, c - b], 1)


class Reader:
    """p(topspin) from per-contact crops, with the frozen coefficients."""

    def __init__(self, device: str = "cpu", path: Path = MODEL_FILE, embed=None):
        import json

        z = json.loads(Path(path).read_text())
        self.view = z.get("view", "body")  # "body": ``crops``; "wrist": ``wrist_crops``
        self.mu, self.sd = np.asarray(z["mu"], np.float32), np.asarray(z["sd"], np.float32)
        self.coef, self.intercept = np.asarray(z["coef"], np.float32), float(z["intercept"])
        self.embed = embed or Embedder(device)  # one backbone can serve both views

    def p_topspin(self, crop_lists: list[list]) -> list[float | None]:
        out: list[float | None] = []
        for cs in crop_lists:
            ok = np.array([c is not None for c in cs])
            if ok.sum() < MIN_FRAMES:
                out.append(None)
                continue
            e = self.embed([c for c in cs if c is not None])
            F = np.zeros((1, len(cs), e.shape[1]), np.float32)
            F[0, ok] = e
            x = (design(F, ok[None]) - self.mu) / self.sd
            out.append(float(1.0 / (1.0 + np.exp(-(x @ self.coef + self.intercept)[0]))))
        return out
