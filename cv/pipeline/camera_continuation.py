"""Camera continuation: carry a registered court camera through a short registration drop-out.

The per-frame court track (``court_topology_runner``) refuses to interpolate across a failed
registration sample, so a stretch where the main camera pans or zooms (the per-sample view
check rejects it, or the court-line witness falls just short) becomes unsupported even though
the camera never cut away. Events there get no crop and S6 holds them ``outside_live_wide_shot``.
Interpolating the two registered ends is wrong in exactly that case: the camera moved. This
module follows the picture instead.

For one unsupported run with registered frames on both sides it chains frame-to-frame image
homographies (sparse corners tracked with pyramidal Lucas-Kanade, RANSAC) from each registered
end into the run. A broadcast camera that pans and zooms about a fixed mount moves the whole
scene by a homography, so the chained court homography is ``H_end @ M(frame -> end)``. The run
is accepted only when

* no shot boundary falls inside it and every consecutive frame pair matched (enough RANSAC
  inliers, inlier ratio): a cut or an unreadable picture breaks the chain, and the run is left
  unsupported -- never carried across a cut;
* the forward chain lands on the registered far end, and the backward chain on the near end,
  within ``closure_px`` at the court keypoints (native pixels, 1080 scale);
* when a ``witness`` is given, the propagated camera passes it on every ``witness_every``-th
  frame. Closure alone is not enough: on the L2 development gaps both registered ends were
  sometimes the same wrong (band-shifted) camera, which closes perfectly. The pipeline witness
  is ``court_topology.assess_court_image_support``, the check the interpolated frames face.

Accepted frames blend the two chains in keypoint space (weight by position in the run) and are
tagged ``continuation_propagated`` with their own provenance; the registered frames are not
touched. Labels and truth are never read.

Default off: ``TENNIS_CAMERA_CONTINUATION`` unset. ``=on`` applies the defaults below.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

SWITCH = "TENNIS_CAMERA_CONTINUATION"
SOURCE = "continuation_propagated"
SCHEMA = "camera_continuation_v1"

# Court keypoints in the production convention (corner origin, metres): the four singles and
# doubles corners, the service-line ends and the net posts. Closure is measured on these.
_W, _L = 10.97, 23.77
KEYPOINTS_M = np.array(
    [
        [0.0, 0.0],
        [_W, 0.0],
        [0.0, _L],
        [_W, _L],
        [1.372, 5.485],
        [_W - 1.372, 5.485],
        [1.372, _L - 5.485],
        [_W - 1.372, _L - 5.485],
        [-0.914, _L / 2],
        [_W + 0.914, _L / 2],
    ]
)


@dataclass(frozen=True)
class Policy:
    max_run_seconds: float = 4.0
    closure_px: float = 12.0
    min_inliers: int = 40
    min_inlier_ratio: float = 0.5
    work_width: int = 960
    max_corners: int = 800
    witness_every: int = 10

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def enabled(environ: dict | None = None) -> bool:
    value = (environ if environ is not None else os.environ).get(SWITCH, "off")
    return str(value).strip().lower() in ("on", "1", "true")


def project(h_img_to_court: np.ndarray, court_points: np.ndarray) -> np.ndarray:
    """Court metres -> native image pixels through the inverse of an image->court homography."""
    inv = np.linalg.inv(h_img_to_court)
    pts = np.c_[court_points, np.ones(len(court_points))] @ inv.T
    return pts[:, :2] / pts[:, 2:3]


def keypoint_error_px(h_a: np.ndarray, h_b: np.ndarray, scale: float = 1.0) -> float:
    """Maximum image distance between two cameras at the court keypoints, in 1080-scale pixels."""
    pa, pb = project(h_a, KEYPOINTS_M), project(h_b, KEYPOINTS_M)
    if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
        return math.inf
    return float(np.max(np.linalg.norm(pa - pb, axis=1)) * scale)


@dataclass
class PairMatch:
    ok: bool
    m: np.ndarray | None  # maps native pixels of frame i to frame j
    inliers: int = 0
    ratio: float = 0.0


def match_pair(a: np.ndarray, b: np.ndarray, policy: Policy) -> PairMatch:
    """Image homography mapping native pixels of grey frame ``a`` onto frame ``b``."""
    scale = policy.work_width / a.shape[1]
    sa = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sb = cv2.resize(b, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pts = cv2.goodFeaturesToTrack(sa, policy.max_corners, 0.01, 8)
    if pts is None or len(pts) < policy.min_inliers:
        return PairMatch(False, None)
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(sa, sb, pts, None, winSize=(21, 21), maxLevel=3)
    good = status.ravel() == 1
    p0, p1 = pts[good].reshape(-1, 2), nxt[good].reshape(-1, 2)
    if len(p0) < policy.min_inliers:
        return PairMatch(False, None)
    m, mask = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
    if m is None:
        return PairMatch(False, None)
    inliers = int(mask.sum())
    ratio = inliers / len(pts)
    s = np.diag([scale, scale, 1.0])
    native = np.linalg.inv(s) @ m @ s
    ok = inliers >= policy.min_inliers and ratio >= policy.min_inlier_ratio
    return PairMatch(ok, native, inliers, ratio)


@dataclass
class RunResult:
    first: int
    last: int
    accepted: bool
    reason: str
    closure_forward_px: float | None = None
    closure_backward_px: float | None = None
    min_inliers: int | None = None
    homographies: dict[int, np.ndarray] = field(default_factory=dict)
    witness_failed_frames: list[int] = field(default_factory=list)

    def record(self) -> dict:
        return {
            "first": self.first,
            "last": self.last,
            "accepted": self.accepted,
            "reason": self.reason,
            "closure_forward_px": self.closure_forward_px,
            "closure_backward_px": self.closure_backward_px,
            "min_inliers": self.min_inliers,
            "witness_failed_frames": self.witness_failed_frames[:20],
        }


def _blend(h_f: np.ndarray, h_b: np.ndarray, w: float) -> np.ndarray:
    """Court homography whose keypoint projections are (1-w)*forward + w*backward."""
    pf, pb = project(h_f, KEYPOINTS_M), project(h_b, KEYPOINTS_M)
    img = (1.0 - w) * pf + w * pb
    h, _ = cv2.findHomography(img, KEYPOINTS_M, 0)
    return h


def propagate_run(
    first: int,
    last: int,
    h_before: np.ndarray,
    h_after: np.ndarray,
    grey: Callable[[int], np.ndarray | None],
    policy: Policy,
    *,
    fps: float,
    cut_inside: bool = False,
    witness: Callable[[int, np.ndarray], bool] | None = None,
) -> RunResult:
    """Propagate the camera through frames ``first..last`` (both unsupported).

    ``h_before`` is the registered image->court homography of ``first - 1`` and ``h_after`` that
    of ``last + 1``. ``grey(n)`` returns the native greyscale picture of frame ``n``.
    """
    n = last - first + 1
    if cut_inside:
        return RunResult(first, last, False, "shot_boundary_inside")
    if n / fps > policy.max_run_seconds:
        return RunResult(first, last, False, "run_too_long")
    frames = list(range(first - 1, last + 2))
    pictures = {f: grey(f) for f in frames}
    if any(p is None for p in pictures.values()):
        return RunResult(first, last, False, "unreadable_frame")
    step: dict[int, np.ndarray] = {}  # step[f]: maps frame f pixels onto frame f+1
    inliers = []
    for f in frames[:-1]:
        pm = match_pair(pictures[f], pictures[f + 1], policy)
        if not pm.ok:
            return RunResult(first, last, False, "pair_match_failed", min_inliers=pm.inliers)
        step[f] = pm.m
        inliers.append(pm.inliers)
    # Forward: H_k = H_before @ M(k -> first-1); M(k -> k-1) = inv(step[k-1]).
    fwd = {first - 1: h_before}
    back_map = np.eye(3)
    for k in range(first, last + 2):
        back_map = back_map @ np.linalg.inv(step[k - 1])
        fwd[k] = h_before @ back_map
    # Backward: H_k = H_after @ M(k -> last+1); M(k -> k+1) = step[k].
    bwd = {last + 1: h_after}
    fwd_map = np.eye(3)
    for k in range(last, first - 2, -1):
        fwd_map = fwd_map @ step[k]
        bwd[k] = h_after @ fwd_map
    closure_f = keypoint_error_px(fwd[last + 1], h_after)
    closure_b = keypoint_error_px(bwd[first - 1], h_before)
    result = RunResult(
        first,
        last,
        False,
        "closure_exceeded",
        closure_forward_px=round(closure_f, 2),
        closure_backward_px=round(closure_b, 2),
        min_inliers=min(inliers),
    )
    if max(closure_f, closure_b) > policy.closure_px:
        return result
    blended = {}
    for k in range(first, last + 1):
        w = (k - first + 1) / (n + 1)
        blended[k] = _blend(fwd[k], bwd[k], w)
    if witness is not None:
        checked = sorted(set(range(first, last + 1, max(1, policy.witness_every))) | {last})
        failed = [k for k in checked if not witness(k, blended[k])]
        if failed:
            result.reason = "witness_failed"
            result.witness_failed_frames = failed
            return result
    result.homographies = blended
    result.accepted, result.reason = True, "accepted"
    return result


def unsupported_runs(frames: Sequence[int], reliable: Sequence[bool]) -> list[tuple[int, int]]:
    """Maximal runs of consecutive unreliable frames with a reliable frame on each side."""
    rel = {int(f): bool(r) for f, r in zip(frames, reliable)}
    runs = []
    for f in sorted(rel):
        if rel[f] or not rel.get(f - 1, False):
            continue
        last = f
        while (last + 1) in rel and not rel[last + 1]:
            last += 1
        if rel.get(last + 1, False):
            runs.append((f, last))
    return runs


def continue_clip(
    frames: Sequence[int],
    homographies: Sequence[np.ndarray],
    reliable: Sequence[bool],
    sources: Sequence[str],
    grey: Callable[[int], np.ndarray | None],
    *,
    fps: float,
    cut_frames: Sequence[float] = (),
    policy: Policy = Policy(),
    witness: Callable[[int, np.ndarray], bool] | None = None,
) -> tuple[list[np.ndarray], list[bool], list[str], list[dict]]:
    """Per-frame track of one clip with accepted continuation runs filled in."""
    index = {int(f): i for i, f in enumerate(frames)}
    h = [np.asarray(x, dtype=float) for x in homographies]
    rel, src = list(map(bool, reliable)), list(map(str, sources))
    records = []
    for first, last in unsupported_runs(frames, reliable):
        cut = any(first - 1 < c <= last + 1 for c in cut_frames)
        res = propagate_run(
            first,
            last,
            h[index[first - 1]],
            h[index[last + 1]],
            grey,
            policy,
            fps=fps,
            cut_inside=cut,
            witness=witness,
        )
        records.append(
            res.record()
            | {"previous_sources": sorted({src[index[k]] for k in range(first, last + 1)})}
        )
        for k, hk in res.homographies.items():
            i = index[k]
            h[i], rel[i], src[i] = hk, True, SOURCE
    return h, rel, src, records


def continue_track(
    frames: Sequence,
    per_frame: dict[int, np.ndarray],
    reliable: dict[int, bool],
    source: dict[int, str],
    *,
    fps: float = 50.0,
    policy: Policy = Policy(),
    read=None,
) -> dict:
    """Runner entry: fill bounded unsupported runs of one clip's track in place.

    ``frames`` are the clip's native picture paths, index-aligned with the track dicts. Inside
    a clip there is no shot-boundary table; a cut breaks the frame-to-frame match
    (``pair_match_failed``) and the production witness (``assess_court_image_support``) checks
    the carried camera on its own picture. Returns the evidence record.
    """
    from cv.pipeline.court_topology import assess_court_image_support

    read = read or (lambda path: cv2.imread(str(path)))
    cache: dict[int, np.ndarray | None] = {}

    def bgr(index: int):
        if index not in cache:
            cache[index] = read(frames[index]) if 0 <= index < len(frames) else None
        return cache[index]

    def grey(index: int):
        image = bgr(index)
        return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def witness(index: int, h: np.ndarray) -> bool:
        image = bgr(index)
        return image is not None and bool(assess_court_image_support(image, h)["accepted"])

    indices = sorted(per_frame)
    records = []
    for first, last in unsupported_runs(indices, [reliable[i] for i in indices]):
        res = propagate_run(
            first,
            last,
            per_frame[first - 1],
            per_frame[last + 1],
            grey,
            policy,
            fps=fps,
            witness=witness,
        )
        records.append(res.record())
        for index, h in res.homographies.items():
            per_frame[index], reliable[index], source[index] = h, True, SOURCE
        for index in [k for k in cache if k < first - 1]:
            del cache[index]
    return {
        "schema": SCHEMA,
        "policy": policy.as_dict(),
        "runs": len(records),
        "accepted_runs": sum(r["accepted"] for r in records),
        "frames_filled": sum(r["last"] - r["first"] + 1 for r in records if r["accepted"]),
        "records": records,
    }
