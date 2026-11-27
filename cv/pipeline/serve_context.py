"""Picture context for the serve detector: embedding start heads and the timeline view head.

Point-capture round 3 (``cv/experiments/point_capture_r3/REPORT.md``), all default off.

The serve detector's start heads read audio flux, motion energy, shot view probabilities, 2 fps
player boxes and the scoreboard; none of them sees what the picture looks like.  Two additions
read production's cached 2 fps frame embeddings (frozen DINOv3 ViT-S/16, the view classifier's
backbone, ``frame_embeddings_v1.npz``), so no new decode or GPU pass is needed:

* ``EmbeddingContext`` + ``ContextHead``: a start head over the 76 serve features plus a PCA
  projection of the embedding at a few times around each grid step, the picture's similarity to
  its neighbours (cuts, stills) and to the broadcast's median play-camera frame.  It is fitted on
  the point-capture timeline truth on every view, so it starts serves shown in close-ups, side
  cameras or wide shots the view head calls crowd, without the play-view gate.
* ``TimelineHead``: per 2 fps frame, live play vs replay vs idle (between points), fitted on the
  same timelines.  Production's view head classes whole shots by camera type; this one classes
  frames by what is happening, so a missed cut or a replay shown from the main camera is seen.
  The serve detector uses its replay probability to veto starts inside replays.

RESOLUTION NOTE.  As for the view classifier, the embeddings come from a 256x256 resize of the
whole frame: a scene-type observation proxy that never becomes geometric evidence.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

EMB_OFFSETS = (-1.0, 0.0, 1.0, 2.0)
SIM_OFFSETS = (-2.0, 2.0)


def frame_index(times: np.ndarray, meta: dict, count: int) -> np.ndarray:
    """Nearest 2 fps frame for each time (``view_classifier.frame_times`` convention)."""
    k = np.round((times - float(meta["start_seconds"])) * float(meta["fps"]) - 0.5).astype(int)
    return np.clip(k, 0, count - 1)


def _embeddings(folder: Path) -> tuple[dict, np.ndarray]:
    meta = json.loads((folder / "frames_native.json").read_text())
    with np.load(folder / "frame_embeddings_v1.npz") as z:
        return meta, z["embeddings"].astype(np.float32)


class EmbeddingContext:
    """Label-free embedding features for grid times (PCA fitted on development frames)."""

    def __init__(self, mean: np.ndarray, components: np.ndarray, offsets=EMB_OFFSETS) -> None:
        self.mean, self.components, self.offsets = mean, components, tuple(offsets)

    @classmethod
    def fit(cls, folders: list[Path], dims: int, per_match: int = 3000, seed: int = 0, offsets=EMB_OFFSETS):  # fmt: skip
        rng = np.random.default_rng(seed)
        rows = []
        for d in folders:
            _, e = _embeddings(d)
            rows.append(e[rng.choice(len(e), min(per_match, len(e)), replace=False)])
        x = np.concatenate(rows).astype(np.float64)
        mean = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        return cls(mean.astype(np.float32), vt[:dims].astype(np.float32), offsets)

    def features(self, folder: Path, times: np.ndarray, play_mask: np.ndarray) -> np.ndarray:
        meta, e = _embeddings(folder)
        unit = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-6)
        proj = (e - self.mean) @ self.components.T
        wanted = set(self.offsets) | set(SIM_OFFSETS) | {0.0}
        idx = {o: frame_index(times + o, meta, len(e)) for o in wanted}
        cols = [proj[idx[o]] for o in self.offsets]
        here = unit[idx[0.0]]
        cols += [np.sum(here * unit[idx[o]], axis=1, keepdims=True) for o in SIM_OFFSETS]
        play_frames = np.unique(frame_index(times[play_mask], meta, len(e)))
        ref = np.median(unit[play_frames], axis=0) if len(play_frames) else unit.mean(axis=0)
        ref /= np.linalg.norm(ref) + 1e-6
        cols.append((here @ ref)[:, None])
        return np.concatenate(cols, axis=1).astype(np.float32)


class ContextHead:
    """A start head over serve features + embedding context; ``bind`` it to a span first.

    ``predict_proba(features)`` then behaves like the serve detector's other heads (one row per
    grid step of the bound span), so ``predict_span`` uses it unchanged."""

    def __init__(self, model, context: EmbeddingContext, metadata: dict | None = None) -> None:
        self.model, self.context, self.metadata = model, context, dict(metadata or {})
        self._extra: np.ndarray | None = None

    def bind(self, folder: Path, times: np.ndarray, play_mask: np.ndarray) -> "ContextHead":
        self._extra = self.context.features(Path(folder), times, play_mask)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self._extra is None or len(self._extra) != len(features):
            raise ValueError("ContextHead is not bound to this span (call bind first)")
        return self.model.predict_proba(np.concatenate([features, self._extra], axis=1))


def save_context_head(path: Path, head: ContextHead) -> None:
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump({"schema": "serve_context_head_v1", "head": head}, handle)


def load_context_head(path: Path) -> ContextHead:
    import pickle

    with Path(path).open("rb") as handle:
        bundle = pickle.load(handle)
    if bundle.get("schema") != "serve_context_head_v1":
        raise ValueError(f"{path}: not a serve context head")
    return bundle["head"]


# ---------------- timeline view head --------------------------------------------------------

TIMELINE_CLASSES = ("idle", "live", "replay")


def timeline_features(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """Per 2 fps frame of the span: (times, features).

    The L2-normalised embedding, its cosine to the broadcast's median production-play frame and
    to the frames 0.5 and 1 s either side, native motion (mean over +-0.5 s and +-2 s, whole
    picture, top and bottom halves, each also against the broadcast's play-camera median) and
    the largest cut distance within +-1 s."""
    from cv.pipeline import view_classifier as vc

    folder = Path(folder)
    meta, e = _embeddings(folder)
    times = vc.frame_times(len(e), fps=meta["fps"], start_seconds=meta["start_seconds"])
    unit = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-6)
    with (folder / "shot_views_v1.csv").open() as h:
        shots = list(csv.DictReader(h))
    play = np.zeros(len(times), dtype=bool)
    for s in shots:
        if s["view"] == "play":
            play |= (times >= float(s["t_start"])) & (times < float(s["t_end"]))
    ref = np.median(unit[play], axis=0) if play.any() else np.median(unit, axis=0)
    ref /= np.linalg.norm(ref) + 1e-6
    with np.load(folder / "shot_signals_v1.npz") as z:
        fps, t0 = float(z["fps"]), float(z["start_seconds"])
        sig = {k: z[k].astype(np.float32) for k in ("distance", "motion", "motion_top", "motion_bottom")}  # fmt: skip
    n = len(sig["motion"])
    csum = {k: np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)]) for k, v in sig.items()}

    def window_mean(key, half):
        a = np.clip(np.round((times - half - t0) * fps).astype(int), 0, n)
        b = np.clip(np.round((times + half - t0) * fps).astype(int), 0, n)
        return ((csum[key][b] - csum[key][a]) / np.maximum(b - a, 1)).astype(np.float32)

    def window_max(key, half):
        a = np.clip(np.round((times - half - t0) * fps).astype(int), 0, n - 1)
        b = np.clip(np.round((times + half - t0) * fps).astype(int), 1, n)
        v = sig[key]
        return np.array([v[i:j].max() if j > i else 0.0 for i, j in zip(a, b)], dtype=np.float32)

    cols = []
    for key in ("motion", "motion_top", "motion_bottom"):
        for half in (0.5, 2.0):
            m = window_mean(key, half)
            cols += [np.log1p(m), np.log1p(m / max(1e-3, float(np.median(m[play] if play.any() else m))))]  # fmt: skip
    cols.append(np.log1p(window_max("distance", 1.0)))
    prev = np.vstack([unit[:1], unit[:-1]])
    nxt = np.vstack([unit[1:], unit[-1:]])
    prev2 = np.vstack([unit[:2], unit[:-2]])
    nxt2 = np.vstack([unit[2:], unit[-2:]])
    for other in (prev, nxt, prev2, nxt2):
        cols.append(np.sum(unit * other, axis=1))
    cols.append(unit @ ref)
    extra = np.column_stack(cols).astype(np.float32)
    return times, np.concatenate([unit, extra], axis=1)


class TimelineHead:
    """Multinomial logistic head: idle / live / replay per frame (class-balanced)."""

    def __init__(self, mean, scale, model) -> None:
        self.mean, self.scale, self.model = mean, scale, model

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, C: float = 0.5) -> "TimelineHead":
        from sklearn.linear_model import LogisticRegression

        mean, scale = x.mean(axis=0), x.std(axis=0) + 1e-6
        w = {k: len(y) / (3.0 * max(1, int((y == k).sum()))) for k in range(3)}
        model = LogisticRegression(max_iter=3000, C=C, class_weight=w)
        model.fit((x - mean) / scale, y)
        return cls(mean, scale, model)

    def proba(self, x: np.ndarray) -> np.ndarray:
        p = self.model.predict_proba((x - self.mean) / self.scale)
        out = np.zeros((len(x), 3), dtype=np.float32)
        out[:, self.model.classes_] = p
        return out

    def timeline(self, folder: Path) -> dict:
        times, x = timeline_features(folder)
        p = self.proba(x)
        return {"times": times, "live": p[:, 1], "replay": p[:, 2]}


def save_timeline_head(path: Path, head: TimelineHead, metadata: dict | None = None) -> None:
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump({"schema": "serve_timeline_head_v1", "head": head, "metadata": metadata or {}}, handle)  # fmt: skip


def load_timeline_head(path: Path) -> TimelineHead:
    import pickle

    with Path(path).open("rb") as handle:
        bundle = pickle.load(handle)
    if bundle.get("schema") != "serve_timeline_head_v1":
        raise ValueError(f"{path}: not a serve timeline head")
    return bundle["head"]
