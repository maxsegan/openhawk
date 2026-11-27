"""Flight-support witness: does a fitted flight follow the ball in INDEPENDENT detector evidence?

Advisory 2026-10-27 14:30: the scorer (AA/AL matching) and the product's assembly both credit
flights whose fit sits on the wrong object, or whose origin is not where the ball was hit. A
residual against the observations the fit consumed cannot catch that, because the observations
are the selected track. This witness reprojects the published flight through the attempt's
per-frame cameras and checks it against the raw ball candidates of BOTH upstream detectors (WASB
and TrackNetV2, every crop variant: ``ball_candidates_*.csv``), which the track selector chose
from but which the fit never read. It never reads a label and never changes a fit.

Measures (native pixels, scaled to the picture height):

- ``support``: share of in-span frames with a candidate within ``radius`` of the reprojection.
  An off-object fit has detector support only where the detectors also fired on that object.
- ``rival``: share of in-span frames with no supporting candidate but a confident candidate
  elsewhere (the ball is somewhere else).
- ``origin_run``: before the flight's start, the fitted state run BACKWARDS ballistically. If
  candidates already sit on that backward continuation several frames before the claimed
  contact, and away from the start pixel, the ball was already flying this path: the origin is
  late (a mid-air start). A real contact leaves no such pre-history (the incoming ball or toss
  comes from elsewhere).
- ``end_run``: the same forward from the flight's end (a missed end event).

Switch ``TENNIS_FLIGHT_SUPPORT_WITNESS``: ``off`` (default, rollback), ``annotate`` (each flight
gets a ``flight_support`` block), ``demote`` (annotate, and a rejected validated flight leaves the
validated tier with reason ``flight_support``). Thresholds and calibration:
``cv/experiments/flight_support_witness/REPORT.md``.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "flight_support_witness_v1"
SWITCH = "TENNIS_FLIGHT_SUPPORT_WITNESS"
MODES = ("off", "annotate", "demote")
#: ``positions_m`` hold every 4th sample of the 240 Hz dense path.
SAMPLES_PER_S = 60.0
GRAVITY = 9.81
BALL_RADIUS_M = 0.0335
#: Candidate files the witness reads (raw detector output, not the selected joint track).
CANDIDATE_GLOB = "ball_candidates_*_native*_v*.csv"


@dataclass(frozen=True)
class Params:
    #: Support radius at 1080p; grows with the reprojection's per-frame image speed (blur).
    radius_px: float = 14.0
    #: ... or this many metres at the ball's depth, whichever is larger (zoomed close-ups).
    radius_m: float = 0.35
    speed_fraction: float = 0.5
    min_score: float = 0.1
    #: Aligned support: a candidate within ``offset_reach`` whose offset from the fit agrees with
    #: the running median offset of its neighbours (+-``offset_window`` frames) within the radius.
    #: A fit that follows the ball's motion at a steady small offset (camera or fit bias on a
    #: panning shot) is following the ball; a wrong object moves differently.
    offset_reach_px: float = 80.0
    offset_window: int = 6
    #: False: judge the path on raw support only (no offset tolerance).
    aligned: bool = True
    #: A rival is a confident candidate farther than ``rival_factor`` radii from the fit.
    rival_score: float = 0.5
    rival_factor: float = 4.0
    #: Frames before the start (after the end) read for a continuation, nearest excluded.
    run_near: int = 3
    run_far: int = 8
    run_score: float = 0.3
    #: A continuation candidate must lie this many radii from the start (end) pixel ...
    run_min_offset: float = 2.0
    #: ... and the matched candidates must MOVE along the continuation: their spread is at least
    #: this share of the continuation points' spread (a near-stationary toss is not a flight).
    run_min_span: float = 0.5
    #: A steady offset larger than this (metres at the ball, median over aligned frames) is
    #: not "following the ball": the path runs beside it (``path_offset``).
    max_offset_m: float = 1.0
    #: Verdict thresholds.
    min_frames: int = 6
    min_support: float = 0.5
    max_rival: float = 0.35
    max_origin_run: int = 3


DEFAULT = Params()

#: ``candidates[frame] -> [(u, v, score, detector), ...]``
Candidates = Mapping[int, list[tuple[float, float, float, str]]]
#: ``camera(frame) -> 3x4 matrix or None``
CameraLookup = Callable[[int], np.ndarray | None]


def mode(environ: Mapping[str, str] | None = None) -> str:
    value = (environ if environ is not None else os.environ).get(SWITCH, "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"{SWITCH}={value!r}; expected one of {MODES}")
    return value


def project(matrix: np.ndarray | None, xyz) -> tuple[float, float] | None:
    if matrix is None:
        return None
    image = np.asarray(matrix, float) @ np.asarray([*xyz, 1.0], float)
    if not np.isfinite(image).all() or image[2] <= 1e-9:
        return None
    return float(image[0] / image[2]), float(image[1] / image[2])


def load_candidates(upstream: Path, clip: str) -> dict[int, list[tuple[float, float, float, str]]]:
    """Every raw detector candidate of one clip, keyed by 1-based native frame."""
    out: dict[int, list[tuple[float, float, float, str]]] = defaultdict(list)
    for path in sorted(Path(upstream).glob(CANDIDATE_GLOB)):
        detector = path.name.split("_")[2]
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row["clip"] != clip:
                    continue
                stem = row["frame"].rsplit(".", 1)[0]
                try:
                    frame = int(stem.rsplit("_", 1)[-1])
                    u, v = float(row["x_native"]), float(row["y_native"])
                    score = float(row["score"])
                except (KeyError, ValueError):
                    continue
                out[frame].append((u, v, score, detector))
    return dict(out)


def load_clip_candidates(upstream: Path) -> dict[str, dict[int, list]]:
    """``load_candidates`` for every clip at once (one pass over the files)."""
    out: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(Path(upstream).glob(CANDIDATE_GLOB)):
        detector = path.name.split("_")[2]
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    frame = int(row["frame"].rsplit(".", 1)[0].rsplit("_", 1)[-1])
                    item = (float(row["x_native"]), float(row["y_native"]), float(row["score"]))
                except (KeyError, ValueError):
                    continue
                out[row["clip"]][frame].append((*item, detector))
    return {k: dict(v) for k, v in out.items()}


def camera_lookup(cameras_doc: Mapping) -> CameraLookup:
    """Per-frame matrices of an S6 ``cameras.json``; a frame without a camera gives None."""
    table = {}
    for row in cameras_doc.get("cameras") or []:
        if row.get("P") is not None:
            table[int(row["frame"])] = np.asarray(row["P"], float)
    return table.get


def flight_states(flight: Mapping, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """(native frame of each kept sample, xyz) of an assembled flight record."""
    path = np.asarray(flight.get("positions_m") or [], float).reshape(-1, 3)
    epochs = flight.get("frames")  # best-effort records carry their own sample epochs
    if epochs and len(epochs) == len(path):
        return np.asarray(epochs, float), path
    start = float(flight["start_frame"])
    frames = start + np.arange(len(path)) * fps / SAMPLES_PER_S
    return frames, path


def _ballistic(xyz: np.ndarray, velocity: np.ndarray, dt: float) -> np.ndarray:
    return xyz + velocity * dt + np.array([0.0, 0.0, -0.5 * GRAVITY * dt * dt])


#: Trace reach (native px at 1080p) and score floor: the trace keeps every candidate a
#: parameter variant could use, so summaries can be recomputed offline from the trace.
TRACE_REACH_PX = 200.0
TRACE_MIN_SCORE = 0.05
TRACE_TOP = 3
TRACE_RUN = 10


def _nearest_offset(cands, point, reach: float) -> list[float] | None:
    best = None
    for u, v, score, _ in cands:
        if score < TRACE_MIN_SCORE:
            continue
        d = math.hypot(u - point[0], v - point[1])
        if d <= reach and (best is None or d < best[3]):
            best = [round(u - point[0], 2), round(v - point[1], 2), round(score, 4), d]
    return None if best is None else best[:3]


def _pixels_per_metre(matrix: np.ndarray, xyz, px) -> float:
    """Image scale at a court point: pixels per metre of a vertical offset there."""
    up = project(matrix, np.asarray(xyz, float) + np.array([0.0, 0.0, 0.5]))
    return round(math.hypot(up[0] - px[0], up[1] - px[1]) / 0.5, 3) if up else 0.0


def _continuation(
    camera: CameraLookup,
    candidates: Candidates,
    anchor_frame: float,
    anchor_xyz: np.ndarray,
    velocity: np.ndarray,
    direction: int,
    fps: float,
    reach: float,
) -> list[list]:
    """[k, u, v, anchor distance, nearest candidate offset or None] beyond one end."""
    anchor_i = math.floor(anchor_frame) if direction < 0 else math.ceil(anchor_frame)
    m0 = camera(int(round(anchor_frame)))
    anchor_px = project(m0, anchor_xyz) if m0 is not None else None
    rows = []
    for k in range(1, TRACE_RUN + 1):
        frame = anchor_i + direction * k
        matrix = camera(frame) if frame >= 1 else None
        if matrix is None:
            continue
        xyz = _ballistic(anchor_xyz, velocity, (frame - anchor_frame) / fps)
        if xyz[2] < 0.0:
            continue  # below the court: no continuation to look for
        px = project(matrix, xyz)
        if px is None:
            continue
        far = math.hypot(px[0] - anchor_px[0], px[1] - anchor_px[1]) if anchor_px else math.inf
        rows.append(
            [
                k,
                round(px[0], 2),
                round(px[1], 2),
                round(far, 2),
                _nearest_offset(candidates.get(frame, ()), px, reach),
            ]
        )
    return rows


def trace(
    flight: Mapping,
    fps: float,
    camera: CameraLookup,
    candidates: Candidates,
    image_height: float = 1080.0,
) -> dict:
    """Per-frame evidence of one assembled flight record: its reprojection, the nearest raw
    candidate offset, the top candidates, and the ballistic continuations beyond both ends."""
    scale = image_height / 1080.0
    reach = TRACE_REACH_PX * scale
    frames, path = flight_states(flight, fps)
    width = image_height * 16.0 / 9.0
    out = {
        "scale": scale,
        "no_camera": 0,
        "out_of_picture": 0,
        "frames": [],
        "fit": [],
        "near": [],
        "top": [],
        "ppm": [],
    }
    if len(path) < 2:
        out["status"] = "no_states"
        return out
    for frame in range(math.ceil(frames[0]), math.floor(frames[-1]) + 1):
        matrix = camera(frame)
        xyz = np.array([np.interp(frame, frames, path[:, a]) for a in range(3)])
        px = project(matrix, xyz) if matrix is not None else None
        if px is None:
            out["no_camera"] += 1
            continue
        if not (0.0 <= px[0] < width and 0.0 <= px[1] < image_height):
            out["out_of_picture"] += 1  # a ball out of the picture is no evidence either way
            continue
        cands = candidates.get(frame, ())
        top = sorted((c for c in cands if c[2] >= TRACE_MIN_SCORE), key=lambda c: -c[2])
        out["frames"].append(frame)
        out["fit"].append([round(px[0], 2), round(px[1], 2)])
        out["near"].append(_nearest_offset(cands, px, reach))
        out["ppm"].append(_pixels_per_metre(matrix, xyz, px))
        out["top"].append(
            [
                [round(c[0] - px[0], 1), round(c[1] - px[1], 1), round(c[2], 3)]
                for c in top[:TRACE_TOP]
            ]
        )
    dt = (frames[1] - frames[0]) / fps
    v0 = (path[1] - path[0]) / dt + np.array([0.0, 0.0, 0.5 * GRAVITY * dt])
    v1 = (path[-1] - path[-2]) / dt - np.array([0.0, 0.0, 0.5 * GRAVITY * dt])
    m0, m1 = camera(int(round(frames[0]))), camera(int(round(frames[-1])))
    for key, matrix, xyz in (("origin_ppm", m0, path[0]), ("end_ppm", m1, path[-1])):
        px = project(matrix, xyz) if matrix is not None else None
        out[key] = _pixels_per_metre(matrix, xyz, px) if px else 0.0
    out["origin"] = _continuation(camera, candidates, frames[0], path[0], v0, -1, fps, reach)
    out["end"] = _continuation(camera, candidates, frames[-1], path[-1], v1, +1, fps, reach)
    out["status"] = "traced"
    return out


def _run_hits(rows: list, r: float, p: Params) -> tuple[int, int]:
    """(continuation frames with a moving candidate on the path, frames read)."""
    read = [x for x in rows if p.run_near <= x[0] <= p.run_far]
    hits = []
    for k, u, v, far, near in read:
        if far < p.run_min_offset * r or near is None or near[2] < p.run_score:
            continue
        if math.hypot(near[0], near[1]) <= r:
            hits.append(((u, v), (u + near[0], v + near[1])))
    if len(hits) >= 2:
        span = lambda pts: max(  # noqa: E731
            math.hypot(a[0] - b[0], a[1] - b[1]) for a in pts for b in pts
        )
        path_span = span([h[0] for h in hits])
        if path_span < 2 * r or span([h[1] for h in hits]) < p.run_min_span * path_span:
            return 0, len(read)
    return len(hits), len(read)


def summarize(t: Mapping, p: Params = DEFAULT) -> dict:
    """Witness measures of one trace under ``p``."""
    out = {
        "schema": SCHEMA,
        "frames": len(t.get("frames") or []),
        "no_camera": t.get("no_camera", 0),
        "out_of_picture": t.get("out_of_picture", 0),
    }
    if t.get("status") != "traced":
        out["status"] = t.get("status")
        return out
    scale, fit, near = t["scale"], t["fit"], t["near"]
    n = len(fit)
    radius = []
    for i in range(n):
        steps = [
            math.hypot(fit[i][0] - fit[j][0], fit[i][1] - fit[j][1])
            for j in (i - 1, i + 1)
            if 0 <= j < n and abs(t["frames"][j] - t["frames"][i]) == 1
        ]
        floor = max(p.radius_px * scale, p.radius_m * (t.get("ppm") or [0.0] * n)[i])
        radius.append(floor + p.speed_fraction * (max(steps) if steps else 0.0))
    # The closest candidate above the score floor, among the nearest one and the top-scoring
    # ones the trace keeps (the nearest may be low-score clutter beside a confident detection).
    usable = []
    for i in range(n):
        pool = [x for x in [near[i], *t["top"][i]] if x is not None and x[2] >= p.min_score]
        pool = [x for x in pool if math.hypot(x[0], x[1]) <= p.offset_reach_px * scale]
        best = min(pool, key=lambda x: math.hypot(x[0], x[1]), default=None)
        usable.append(None if best is None else (best[0], best[1]))
    raw = aligned = rival = 0
    offsets, offsets_m = [], []
    for i in range(n):
        x = usable[i]
        if x is not None and math.hypot(*x) <= radius[i]:
            raw += 1
        ok = False
        if x is not None:
            window = [
                usable[j]
                for j in range(max(0, i - p.offset_window), min(n, i + p.offset_window + 1))
            ]
            window = [w for w in window if w is not None]
            mx = float(np.median([w[0] for w in window]))
            my = float(np.median([w[1] for w in window]))
            ok = math.hypot(x[0] - mx, x[1] - my) <= radius[i]
        if ok:
            aligned += 1
            offsets.append(math.hypot(*x))
            ppm_i = (t.get("ppm") or [0.0] * n)[i]
            if ppm_i > 0:
                offsets_m.append(math.hypot(*x) / ppm_i)
        elif any(
            c[2] >= p.rival_score and math.hypot(c[0], c[1]) > p.rival_factor * radius[i]
            for c in t["top"][i]
        ):
            rival += 1
    out["support_raw"] = round(raw / n, 4) if n else None
    out["support"] = round(aligned / n, 4) if n else None
    out["rival_share"] = round(rival / n, 4) if n else None
    out["median_offset_px"] = round(float(np.median(offsets)), 2) if offsets else None
    out["median_offset_m"] = round(float(np.median(offsets_m)), 3) if offsets_m else None
    r0 = p.radius_px * scale
    out["origin_run"], out["origin_read"] = _run_hits(
        t.get("origin") or [], max(r0, p.radius_m * t.get("origin_ppm", 0.0)), p
    )
    out["end_run"], out["end_read"] = _run_hits(
        t.get("end") or [], max(r0, p.radius_m * t.get("end_ppm", 0.0)), p
    )
    out["status"] = "scored" if n >= p.min_frames else "too_few_frames"
    return out


def measure(
    flight: Mapping,
    fps: float,
    camera: CameraLookup,
    candidates: Candidates,
    image_height: float = 1080.0,
    p: Params = DEFAULT,
) -> dict:
    """Witness measures of one assembled flight record (``positions_m``, start/end frames)."""
    return summarize(trace(flight, fps, camera, candidates, image_height), p)


def verdict(m: Mapping, p: Params = DEFAULT) -> dict:
    """Named failures of one measure block; ``supported`` None when it abstains."""
    if m.get("status") != "scored":
        return {"supported": None, "failures": [], "abstain": m.get("status")}
    failures = []
    if (m["support"] if p.aligned else m["support_raw"]) < p.min_support:
        failures.append("path_unsupported")
    if (m.get("median_offset_m") or 0.0) > p.max_offset_m:
        failures.append("path_offset")
    if m["rival_share"] > p.max_rival:
        failures.append("ball_elsewhere")
    if m["origin_run"] >= p.max_origin_run:
        failures.append("origin_continuation")
    return {"supported": not failures, "failures": failures}


def witness(
    flight: Mapping,
    fps: float,
    camera: CameraLookup,
    candidates: Candidates,
    image_height: float = 1080.0,
    p: Params = DEFAULT,
    keep_trace: bool = False,
) -> dict:
    t = trace(flight, fps, camera, candidates, image_height)
    m = summarize(t, p)
    return {**m, **verdict(m, p), **({"trace": t} if keep_trace else {})}


def annotate(
    flights: Iterable[dict],
    fps: float,
    camera: CameraLookup,
    candidates: Candidates,
    image_height: float = 1080.0,
    demote: bool = False,
    p: Params = DEFAULT,
) -> dict[str, int]:
    """Give each flight record a ``flight_support`` block in place; with ``demote`` a rejected
    validated flight gets ``confirmed`` False and reason ``flight_support``. Returns a tally."""
    tally = {"scored": 0, "rejected": 0, "abstained": 0, "demoted": 0}
    for flight in flights:
        block = witness(flight, fps, camera, candidates, image_height, p)
        flight["flight_support"] = block
        if block["supported"] is None:
            tally["abstained"] += 1
            continue
        tally["scored"] += 1
        if block["supported"]:
            continue
        tally["rejected"] += 1
        if demote and flight.get("confirmed", True):
            flight["confirmed"] = False
            validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
            validation["ok"] = False
            validation["reasons"] = list(validation.get("reasons") or []) + ["flight_support"]
            tally["demoted"] += 1
    return tally


def params_document(p: Params = DEFAULT) -> dict:
    return {k: getattr(p, k) for k in Params.__dataclass_fields__}


def annotate_result(
    result: dict,
    flights: list[dict],
    cameras_doc: Mapping | None,
    candidates: Candidates,
    image_height: float = 1080.0,
    demote: bool = False,
    p: Params = DEFAULT,
    fallback_fps: float | None = None,
) -> dict[str, int]:
    """``annotate`` with one final S6 result's frame rate (``point_end_guard.result_fps``;
    ``fallback_fps`` when the result does not carry one)."""
    from cv.pipeline import point_end_guard

    events = point_end_guard.point_end_tag.result_events(result)
    fps = point_end_guard.result_fps(result, events) or fallback_fps
    if not fps:
        return {"scored": 0, "rejected": 0, "abstained": len(flights), "demoted": 0, "no_fps": 1}
    if cameras_doc is None:  # fitter camera not recoverable: abstain, never judge
        for flight in flights:
            flight["flight_support"] = {
                "schema": SCHEMA,
                "supported": None,
                "failures": [],
                "abstain": "camera_unbound",
            }
        return {
            "scored": 0,
            "rejected": 0,
            "abstained": len(flights),
            "demoted": 0,
            "camera_unbound": 1,
        }
    return annotate(
        flights, float(fps), camera_lookup(cameras_doc), candidates, image_height, demote, p
    )


def upstream_candidates(upstream: Path) -> tuple[dict[str, dict], float]:
    """Every clip's raw candidates of one match upstream folder, and the picture height."""
    clips = load_clip_candidates(upstream)
    height = 1080.0
    for path in sorted(Path(upstream).glob("ball_candidates_*.coordinates.json")):
        size = json.loads(path.read_text()).get("image_size") or {}
        if size.get("height"):
            height = float(size["height"])
            break
    return clips, height


def _preparations(result: Mapping | None) -> list[dict]:
    if not result:
        return []
    out = [result.get("preparation") or {}]
    for item in (result.get("component_results") or []) + list(
        ((result.get("split_fallback") or {}).get("records")) or []
    ):
        out.append(((item or {}).get("result") or {}).get("preparation") or {})
    return [p for p in out if p]


def effective_cameras(
    raw: Mapping, result: Mapping | None, cache_dirs: Iterable[Path]
) -> tuple[Mapping | None, str]:
    """The per-frame cameras the fitter projected through, and how they were bound.

    S6 may refine the attempt's camera document before fitting (near-baseline refinement, then
    the court-paint refit). The refit output is kept content-addressed in the case's
    ``court_paint_cache``; production camera documents arrive already near-baseline refined.
    Returns (document, status); None with ``camera_unbound`` when the fitter's camera cannot be
    recovered (the witness then abstains instead of judging through the wrong camera).
    """
    entries = []
    for folder in cache_dirs:
        for path in sorted(Path(folder).glob("*.json")) if Path(folder).is_dir() else []:
            try:
                doc = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(doc.get("cameras"), Mapping) and "receipt" in doc:
                entries.append(doc)
    changed = [e for e in entries if e["receipt"].get("changed_frames")]
    distinct = {json.dumps(e["cameras"], sort_keys=True) for e in changed}
    if len(distinct) > 1:
        return None, "camera_unbound"
    if changed:
        return changed[0]["cameras"], "paint_cache"
    preps = _preparations(result)
    near_changed = any(
        (p.get("near_baseline_refinement") or {}).get("changed_frames") for p in preps
    )
    paint_changed = any(
        (p.get("court_paint_refinement") or {}).get("changed_frames") for p in preps
    )
    if paint_changed:
        return None, "camera_unbound"
    if raw.get("near_baseline_refinement") == "on" or not near_changed:
        return raw, "raw"
    unchanged = {json.dumps(e["cameras"], sort_keys=True) for e in entries}
    if len(unchanged) == 1:
        return entries[0]["cameras"], "paint_cache"
    return None, "camera_unbound"
