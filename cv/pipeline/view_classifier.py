"""Shot view classification: play camera vs replay, close-up, crowd, graphic.

Stage 1 only wants attempts from the behind-baseline play camera.  ``camera.py`` decides this
by k-means over 32x18 thumbnails at 1 fps, which cannot tell a tight player close-up from a
crowd shot and cannot see a two-second graphic at all.  Here every shot from
``shot_boundaries.py`` is represented by frozen DINOv3 ViT-S/16 embeddings of a few of its
frames plus its native-cadence motion statistics, and a logistic head maps that to one of
five view classes.

The embedding backbone is frozen and read from the local timm cache; only the logistic head
is fitted, on development-window shots labelled automatically by the local VLM.  Slow-motion
replay is separable from live play by inter-frame displacement, so the shot motion median,
p90 and near-duplicate fraction are appended to the embedding as explicit features.

RESOLUTION NOTE.  The backbone sees a 256x256 resize of the whole frame.  A whole-frame view
decision is a scene-type question, not a geometric measurement, and it never becomes tracking,
court, player or ball evidence; every geometric consumer downstream reads native pixels.  The
manifest records this as an explicit sub-native observation proxy, like the scoreboard frames.

    .venv/bin/python -m cv.pipeline.view_classifier predict --out out_dir --model head.json
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from cv.pipeline import cuda_blocking_sync, nvdec_video, source_coverage

VIEW_CLASSES = ("play", "replay", "closeup", "crowd", "graphic")
BACKBONE = "vit_small_patch16_dinov3.lvd1689m"
EMBED_SIZE = 256
MOTION_FEATURES = (
    "motion_median",
    "motion_p90",
    "motion_top_median",
    "motion_bottom_median",
    "duplicate_fraction",
)
VLM_URL = os.environ.get("VLM_URL", "http://localhost:8399/v1/chat/completions")
# Optional long-shot windows (``--long-shot-windows``). The head's length features were fitted
# on broadcast shots of seconds to a minute; a continuous single-camera stream arrives as one
# shot of most of an hour, where log1p(frames) and the frames-to-median ratio sit 7 and 15
# standard deviations out and turn an ordinary main camera into "graphic" (Mladenovic-Zhang,
# dry run 5). Shots longer than LONG_SHOT_SECONDS are classified in equal windows of about
# VIEW_WINDOW_SECONDS; shorter shots are untouched. Only a continuous feed is windowed: one shot
# longer than CONTINUOUS_FEED_SECONDS. Ordinary broadcasts hold multi-minute pre- and post-match
# shots (up to 954 s on the dry runs), and windowing them added warm-up attempts, so a broadcast
# without such a shot is classified exactly as with the switch off.
# cv/experiments/long_shot_view/REPORT.md.
CONTINUOUS_FEED_SECONDS = 1200.0
LONG_SHOT_SECONDS = 180.0
VIEW_WINDOW_SECONDS = 20.0
VIEW_WINDOWS_NAME = "view_windows_v1.csv"

LABEL_PROMPT = """These are two frames from a tennis broadcast, half a second apart (the first
image is earlier). Classify the CAMERA VIEW of the shot they come from.
Answer with STRICT JSON only: {"view": "<one of play, replay, closeup, crowd, graphic>"}

- "play": THE main wide court camera used for live play - high above one baseline, looking
  down the length of the court, with the net across the middle and both service boxes visible.
  Use this even when nobody is hitting (players walking, towelling, bouncing the ball before a
  serve) as long as it is that high wide camera and the picture runs at normal speed.
  A LOW camera at courtside or player height is NOT "play", however much court it shows.
- "replay": a repeat of an action just played. Two strong signs: (i) the two frames are almost
  identical because the picture is in slow motion, while the players are clearly mid-action;
  (ii) an angle the live coverage does not use for play - net level, ground level behind the
  server, low courtside, tight on one player mid-stroke - or a ball-tracking animation, a
  "REPLAY" bug, or a wipe.
- "closeup": a tight shot of one or two people (player, coach, umpire, box), face or torso
  filling a large part of the frame, at normal speed.
- "crowd": spectators, stadium wide or aerial shots, ball kids, empty-court beauty shots, or
  any other live normal-speed camera that is neither the main play camera nor a person
  close-up - including low courtside cameras showing players between points.
- "graphic": a full-screen or near-full-screen title card, statistics table, sponsor slate,
  advertisement, or player-comparison graphic.

Decide "play" only for the main high wide court camera at normal speed. If the two frames are
nearly identical but the players are mid-stroke, prefer "replay".
Answer with JSON only."""


# ---------------- native frame sampling ----------------------------------------------------

# Resume of a partial frame directory (capture-holes lane 2026-10-27,
# cv/experiments/capture_holes/REPORT.md). ``extract_native_frames`` used to keep any n_*.jpg
# already on disk, so a run stopped during this stage and resumed kept the frames it had: on
# Rinderknech-Marozsan (Paris 2025) 2,655 frames (1327.5 of 8400 s), and shot views, serve
# attempts and everything after them saw only the first 22 minutes. A completed extraction now
# writes a receipt (``EXTRACTED.json``: fps, span, frame count); ``verify`` (default) reuses
# frames only when that receipt matches the request and the frames on disk, and otherwise treats
# them as an interrupted extraction: deleted, recorded as a fallback, extracted again.
# ``reuse`` keeps the old behaviour (rollback).
RESUME_SWITCH = "TENNIS_NATIVE_FRAMES_RESUME"
EXTRACTION_RECEIPT = "EXTRACTED.json"


#: A native-frame extraction that ends short of its span (``source_coverage`` tolerance,
#: max(30 s, 1 %)). Rinderknech-Marozsan (atpdev, 2026-10-27) published 1,327.5 of 8,400 s because
#: a resumed run reused an interrupted extraction (fixed by ``TENNIS_NATIVE_FRAMES_RESUME=verify``
#: above); this guard is the stage's last line against any short read, whatever its cause (a
#: resume, an NVDEC or CPU decode that ends early with exit 0). NVDEC and the CPU write the same
#: bytes (nvdec_video). Modes:
#:
#: - ``fail`` (default, capture-throughput reopen 2026-11-02): a short read on ANY decode path
#:   (NVDEC or CPU) is extracted again once on the CPU; a retry that is still short deletes its
#:   frames and receipt and raises ``NativeFramesShortError``, so the stage fails loudly instead of
#:   publishing a truncated match (and a resume extracts again). Census of 1,208 published matches:
#:   1,207 reach >= 99.99 % of the container duration, so a complete source never trips it.
#: - ``cpu``: retry only an NVDEC read on the CPU and keep whatever the retry wrote (the guard's
#:   first version, 2026-11-02; rollback of ``fail``).
#: - ``off``: keep the first read, short or not (rollback).
SHORT_RETRY_SWITCH = "TENNIS_NATIVE_FRAMES_SHORT_RETRY"
SHORT_RETRY_MODES = ("fail", "cpu", "off")


class NativeFramesShortError(source_coverage.CoverageError):
    """A native-frame extraction stayed short of its span after a CPU retry."""


def short_retry_mode() -> str:
    value = os.environ.get(SHORT_RETRY_SWITCH, "fail").strip().lower()
    if value not in SHORT_RETRY_MODES:
        raise ValueError(
            f"{SHORT_RETRY_SWITCH} must be one of {', '.join(SHORT_RETRY_MODES)}, not {value!r}"
        )
    return value


def _clear_extraction(out_dir: Path, written: list[Path]) -> None:
    for path in written:
        path.unlink(missing_ok=True)
    (out_dir / EXTRACTION_RECEIPT).unlink(missing_ok=True)


def extract_with_short_retry(
    video: Path,
    out_dir: Path,
    *,
    fps: float,
    expected_seconds: float,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
) -> list[Path]:
    """``extract_native_frames``, re-extracted once on the CPU when a read ends short.

    ``TENNIS_NATIVE_FRAMES_SHORT_RETRY``: ``fail`` (default) retries a short read from any decode
    path and raises ``NativeFramesShortError`` when the retry is still short; ``cpu`` retries only
    an NVDEC read and keeps the result; ``off`` keeps the first read."""
    mode = short_retry_mode()
    written = extract_native_frames(
        video, out_dir, fps=fps, start_seconds=start_seconds, duration_seconds=duration_seconds
    )
    tolerance = source_coverage.tolerance(expected_seconds)
    decoder = "NVDEC" if nvdec_video.requested_gpu() is not None else "CPU"
    if (
        expected_seconds - len(written) / fps <= tolerance
        or mode == "off"
        or (mode == "cpu" and decoder == "CPU")
    ):
        return written
    from cv.pipeline import switch_fallbacks

    switch_fallbacks.record(
        SHORT_RETRY_SWITCH,
        "short_nvdec_read_cpu_retry" if decoder == "NVDEC" else "short_cpu_read_cpu_retry",
        f"{decoder} extraction reached {len(written) / fps:.1f} s of {expected_seconds:.1f} s; "
        "extracting again on the CPU",
        where="native_view_frames",
    )
    _clear_extraction(out_dir, written)
    saved = os.environ.get(nvdec_video.SWITCH)
    os.environ[nvdec_video.SWITCH] = "cpu"
    try:
        written = extract_native_frames(
            video, out_dir, fps=fps, start_seconds=start_seconds, duration_seconds=duration_seconds
        )
    finally:
        if saved is None:
            os.environ.pop(nvdec_video.SWITCH, None)
        else:
            os.environ[nvdec_video.SWITCH] = saved
    reached = len(written) / fps
    if mode == "fail" and expected_seconds - reached > tolerance:
        _clear_extraction(out_dir, written)
        raise NativeFramesShortError(
            f"native_view_frames reached {reached:.1f} s of {expected_seconds:.1f} s after a CPU "
            f"retry ({expected_seconds - reached:.1f} s short, tolerance {tolerance:.1f} s); "
            f"refusing to publish a truncated match ({SHORT_RETRY_SWITCH}=cpu keeps it)"
        )
    return written


def resume_mode() -> str:
    value = os.environ.get(RESUME_SWITCH, "verify").strip().lower()
    if value not in ("reuse", "verify"):
        raise ValueError(f"{RESUME_SWITCH} must be reuse or verify, not {value!r}")
    return value


def _extraction_request(fps: float, start_seconds: float, duration_seconds: float | None) -> dict:
    return {
        "schema": "native_frames_extraction_v1",
        "fps": float(fps),
        "start_seconds": float(start_seconds),
        "duration_seconds": None if duration_seconds is None else float(duration_seconds),
    }


def extract_native_frames(
    video: Path,
    out_dir: Path,
    *,
    fps: float,
    start_seconds: float = 0.0,
    duration_seconds: float | None = None,
    quality: int = 4,
) -> list[Path]:
    """Sample the span at --fps and write full 1920x1080 JPEGs (no downscale on disk).

    With ``TENNIS_NATIVE_FRAMES_RESUME=verify`` (default) frames already on disk are reused only
    with a matching completion receipt; frames without one are an interrupted extraction."""
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / EXTRACTION_RECEIPT
    request = _extraction_request(fps, start_seconds, duration_seconds)
    existing = sorted(out_dir.glob("n_*.jpg"))
    if existing:
        if resume_mode() == "reuse":
            return existing
        try:
            receipt = json.loads(receipt_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            receipt = None
        if receipt == {**request, "frames": len(existing)}:
            return existing
        from cv.pipeline import switch_fallbacks

        switch_fallbacks.record(
            RESUME_SWITCH,
            "interrupted_extraction",
            f"{len(existing)} frames on disk without a matching completion receipt "
            f"({len(existing) / fps:.1f} s); extracting again",
            where="native_view_frames",
        )
        for path in existing:
            path.unlink()
    receipt_path.unlink(missing_ok=True)
    command = ["ffmpeg", "-nostdin", "-v", "error"]
    if start_seconds:
        command += ["-ss", f"{start_seconds:.6f}"]
    command += ["-i", str(video)]
    if duration_seconds is not None:
        command += ["-t", f"{duration_seconds:.6f}"]
    command += [
        "-map",
        "0:v:0",
        "-vf",
        f"fps={fps}",
        "-q:v",
        str(quality),
        str(out_dir / "n_%06d.jpg"),
    ]
    nvdec_video.run(command, check=True)
    written = sorted(out_dir.glob("n_*.jpg"))
    receipt_path.write_text(json.dumps({**request, "frames": len(written)}, indent=1) + "\n")
    return written


def frame_times(count: int, *, fps: float, start_seconds: float) -> np.ndarray:
    return start_seconds + (np.arange(count, dtype=np.float64) + 0.5) / fps


# ---------------- frozen embedding ---------------------------------------------------------


def load_backbone(device: str = "cuda"):
    import timm
    import torch

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model = timm.create_model(BACKBONE, pretrained=True, num_classes=0)
    model.eval().to(device)
    if device.startswith("cuda"):
        model = model.half()
    return model, torch


def embed_frames(paths: list[Path], *, device: str = "cuda", batch: int = 128) -> np.ndarray:
    """Frozen DINOv3 embeddings, one row per frame (see the resolution note in the docstring)."""
    model, torch = load_backbone(device)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def read(path: Path) -> np.ndarray:
        image = cv2.imread(os.fspath(path))
        if image is None:
            raise ValueError(f"unreadable frame: {path}")
        image = cv2.resize(image, (EMBED_SIZE, EMBED_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((rgb - mean) / std).transpose(2, 0, 1)

    output = np.empty((len(paths), model.num_features), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=16) as pool, torch.no_grad():
        for start in range(0, len(paths), batch):
            chunk = list(pool.map(read, paths[start : start + batch]))
            tensor = torch.from_numpy(np.stack(chunk)).to(device)
            if device.startswith("cuda"):
                tensor = tensor.half()
            output[start : start + batch] = model(tensor).float().cpu().numpy()
    return output


# ---------------- shot representation ------------------------------------------------------


def shot_frame_indices(
    shots: list[dict], times: np.ndarray, *, per_shot: int = 4
) -> list[list[int]]:
    """Frame indices sampled inside each shot, avoiding the transition frames at its edges."""
    picks = []
    for shot in shots:
        start, end = float(shot["t_start"]), float(shot["t_end"])
        inset = min(0.25, 0.15 * (end - start))
        inside = np.where((times >= start + inset) & (times <= end - inset))[0]
        if not len(inside):
            centre = int(np.argmin(np.abs(times - 0.5 * (start + end))))
            picks.append([centre])
            continue
        chosen = np.unique(
            np.round(np.linspace(0, len(inside) - 1, min(per_shot, len(inside)))).astype(int)
        )
        picks.append([int(inside[index]) for index in chosen])
    return picks


def shot_features(
    shots: list[dict],
    embeddings: np.ndarray,
    picks: list[list[int]],
    *,
    reference: list[dict] | None = None,
) -> np.ndarray:
    """One row per shot: mean frame embedding, motion statistics, and their broadcast ratios.

    Slow-motion replay is separable from live play by how far things move between frames, but
    only relative to the broadcast: absolute motion energy varies threefold across sources.
    The last three columns are the shot's motion against this broadcast's own median, which is
    what makes a slow-motion repeat of a rally distinguishable from the rally.
    ``reference`` names the shots those broadcast medians come from (default ``shots``):
    long-shot windows are scored against the broadcast's real camera shots.
    """
    base = shots if reference is None else reference
    reference = float(np.median([float(shot["motion_median"]) for shot in base])) if base else 1.0
    reference_high = float(np.median([float(shot["motion_p90"]) for shot in base])) if base else 1.0
    median_frames = np.median([float(row["frames"]) for row in base]) if base else 1.0
    rows = []
    for shot, indices in zip(shots, picks):
        pooled = embeddings[indices].mean(axis=0)
        motion = np.array([float(shot[name]) for name in MOTION_FEATURES], dtype=np.float32)
        ratios = np.array(
            [
                float(shot["motion_median"]) / max(1e-3, reference),
                float(shot["motion_p90"]) / max(1e-3, reference_high),
                float(shot["frames"]) / max(1.0, median_frames),
            ],
            dtype=np.float32,
        )
        motion = np.concatenate([np.log1p(motion[:4]), motion[4:]])
        rows.append(
            np.concatenate([pooled, motion, [np.log1p(float(shot["frames"]))], np.log1p(ratios)])
        )
    return np.asarray(rows, dtype=np.float32)


def view_windows(
    shots: list[dict],
    signals,
    *,
    longer_than: float = LONG_SHOT_SECONDS,
    window: float = VIEW_WINDOW_SECONDS,
    continuous_feed: float = CONTINUOUS_FEED_SECONDS,
) -> list[dict]:
    """Shots, with each one longer than ``longer_than`` seconds cut into equal windows.

    Windows are view-classification units only, never camera cuts: each carries its parent
    ``shot_index`` and a ``window_index``, and its motion statistics are computed from the
    shot signals exactly as ``shot_boundaries`` computes a shot's. Shorter shots are returned
    as the same row objects, so a broadcast without a long shot is classified unchanged. Nothing
    is split unless some shot exceeds ``continuous_feed`` seconds.
    """
    from cv.pipeline import shot_boundaries

    fps, origin = float(signals.fps), float(signals.start_seconds)
    if not any(float(s["t_end"]) - float(s["t_start"]) > continuous_feed for s in shots):
        longer_than = float("inf")
    rows: list[dict] = []
    for shot in shots:
        start, end = float(shot["t_start"]), float(shot["t_end"])
        if end - start <= longer_than:
            rows.append({**shot, "window_index": 0})
            continue
        left = int(round((start - origin) * fps))
        right = min(len(signals.distance), int(round((end - origin) * fps)))
        count = max(1, int(np.ceil((end - start) / window)))
        edges = [left + int(round(part * (right - left) / count)) for part in range(count + 1)]
        sliced = shot_boundaries.Signals(
            fps=fps,
            start_seconds=origin + left / fps,
            distance=signals.distance[left:right],
            motion=signals.motion[left:right],
            motion_top=signals.motion_top[left:right],
            motion_bottom=signals.motion_bottom[left:right],
        )
        cuts = np.asarray([edge - left for edge in edges[1:-1]], dtype=np.int64)
        for index, piece in enumerate(shot_boundaries.shots_from_cuts(sliced, cuts)):
            rows.append({**piece, "shot_index": shot["shot_index"], "window_index": index})
    return rows


MIXED_SHOT_SECONDS = 8.0  # point-capture lane: shots this long are checked for a view change
MIXED_PIECE_SECONDS = 2.0
MIXED_MIN_RUN_SECONDS = 4.0


def mixed_shot_windows(
    shots: list[dict],
    signals,
    embeddings: np.ndarray,
    times: np.ndarray,
    head,
    *,
    longer_than: float = MIXED_SHOT_SECONDS,
    piece: float = MIXED_PIECE_SECONDS,
    min_run: float = MIXED_MIN_RUN_SECONDS,
) -> tuple[list[dict], np.ndarray, int]:
    """Windows for shots whose view changes inside them, with their view probabilities.

    A dissolve (cross-fade) is not detected as a cut, so a close-up that dissolves into the
    wide court camera stays one shot, classed by its pooled frames as crowd or replay, and the
    serve detector's play gate drops the serve inside it (point-capture lane, 2026-10-21: 11 of
    339 dev truth serves).  Each shot longer than ``longer_than`` is scored in ~``piece``-second
    pieces with the shot's own head; when it holds a play run and a non-play run, each at
    least ``min_run`` seconds long, it is cut into windows at the view changes (classification
    units, never camera cuts, as for long shots).  Other shots keep one window with their
    unchanged probabilities.  Returns (windows, probabilities in VIEW_CLASSES order, splits).
    """
    shot_probabilities = np.asarray(
        _ordered(
            head,
            head.probabilities(shot_features(shots, embeddings, shot_frame_indices(shots, times))),
        ),
        dtype=float,
    )
    play = VIEW_CLASSES.index("play")
    windows, probabilities, splits = [], [], 0
    for index, shot in enumerate(shots):
        start, end = float(shot["t_start"]), float(shot["t_end"])
        if end - start <= longer_than:
            windows.append({**shot, "window_index": 0})
            probabilities.append(shot_probabilities[index])
            continue
        pieces = view_windows([shot], signals, longer_than=0.0, window=piece, continuous_feed=0.0)
        scored = np.asarray(
            _ordered(head, head.probabilities(
                shot_features(pieces, embeddings, shot_frame_indices(pieces, times), reference=shots)
            )),
            dtype=float,
        )  # fmt: skip
        is_play = scored[:, play] >= 0.5
        runs, k = [], 0
        while k < len(pieces):
            j = k
            while j + 1 < len(pieces) and is_play[j + 1] == is_play[k]:
                j += 1
            runs.append((k, j, bool(is_play[k])))
            k = j + 1
        long_runs = [
            r for r in runs
            if float(pieces[r[1]]["t_end"]) - float(pieces[r[0]]["t_start"]) >= min_run
        ]  # fmt: skip
        if not (any(r[2] for r in long_runs) and any(not r[2] for r in long_runs)):
            windows.append({**shot, "window_index": 0})
            probabilities.append(shot_probabilities[index])
            continue
        splits += 1
        # merge short runs into their neighbour so every window is a sustained view
        merged: list[list[int]] = []
        for a, b, label in runs:
            long = float(pieces[b]["t_end"]) - float(pieces[a]["t_start"]) >= min_run
            if merged and (not long or merged[-1][2] == label):
                merged[-1][1] = b
            else:
                merged.append([a, b, label])
        edges = [int(round((float(pieces[a]["t_start"]) - float(signals.start_seconds)) * float(signals.fps)))
                 for a, _, _ in merged[1:]]  # fmt: skip
        parts = view_windows(
            [shot], signals, longer_than=0.0, window=end - start, continuous_feed=0.0
        )
        if edges:
            from cv.pipeline import shot_boundaries

            fps, origin = float(signals.fps), float(signals.start_seconds)
            left = int(round((start - origin) * fps))
            right = min(len(signals.distance), int(round((end - origin) * fps)))
            sliced = shot_boundaries.Signals(
                fps=fps, start_seconds=origin + left / fps, distance=signals.distance[left:right],
                motion=signals.motion[left:right], motion_top=signals.motion_top[left:right],
                motion_bottom=signals.motion_bottom[left:right],
            )  # fmt: skip
            cuts = np.asarray([e - left for e in edges if left < e < right], dtype=np.int64)
            parts = [
                {**p, "shot_index": shot["shot_index"], "window_index": n}
                for n, p in enumerate(shot_boundaries.shots_from_cuts(sliced, cuts))
            ]
        part_probabilities = _ordered(head, head.probabilities(
            shot_features(parts, embeddings, shot_frame_indices(parts, times), reference=shots)
        ))  # fmt: skip
        windows += parts
        probabilities += [np.asarray(row, dtype=float) for row in part_probabilities]
    return windows, np.asarray(probabilities, dtype=float), splits


def split_any(windows: list[dict]) -> bool:
    return any(int(row["window_index"]) for row in windows)


def shot_rows_from_windows(
    shots: list[dict], windows: list[dict], probabilities: np.ndarray
) -> np.ndarray:
    """One probability row per shot: a split shot gets its windows' duration-weighted mean."""
    output = np.zeros((len(shots), probabilities.shape[1]), dtype=np.float64)
    weights = np.zeros(len(shots), dtype=np.float64)
    position = {str(shot["shot_index"]): index for index, shot in enumerate(shots)}
    for row, values in zip(windows, probabilities):
        index = position[str(row["shot_index"])]
        weight = float(row["t_end"]) - float(row["t_start"])
        output[index] += weight * values
        weights[index] += weight
    return output / np.maximum(weights, 1e-9)[:, None]


# ---------------- automatic labelling via the local VLM ------------------------------------


def _query_view(paths: list[Path], index: int, timeout: float = 180.0) -> tuple[int, str | None]:
    """Label one shot from a pair of frames half a second apart.

    A single still cannot show slow motion, which is why the first pass found six replays in
    1107 shots.  Two frames can: in a slow-motion replay the players barely move between them
    while they are clearly mid-stroke.
    """
    content = []
    for path in paths:
        image = cv2.imread(os.fspath(path))
        if image is None:
            return index, None
        scaled = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
        payload = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(payload).decode()
                },
            }
        )
    content.append({"type": "text", "text": LABEL_PROMPT})
    from cv.pipeline.vlm_policy import configured_vlm_model, reasoning_request_options

    model = configured_vlm_model()
    body = {
        "model": model,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    }
    body.update(reasoning_request_options(model, "none", answer_tokens=64))
    try:
        request = urllib.request.Request(
            VLM_URL,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = json.load(response)["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001 - a server hiccup leaves this shot unlabelled
        return index, None
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return index, None
    try:
        view = str(json.loads(match.group()).get("view", "")).strip().lower()
    except json.JSONDecodeError:
        return index, None
    return index, view if view in VIEW_CLASSES else None


def label_shots_with_vlm(
    frame_paths: list[Path], picks: list[list[int]], *, concurrency: int = 12
) -> list[str | None]:
    """One VLM read per shot, on its middle sampled frame. Training labels only."""
    pairs = []
    for indices in picks:
        middle = indices[len(indices) // 2]
        follower = min(middle + 1, len(frame_paths) - 1, max(indices))
        if follower == middle and middle > 0:
            follower = middle - 1
        pairs.append(sorted({middle, follower}))
    labels: list[str | None] = [None] * len(pairs)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for index, view in pool.map(
            lambda item: _query_view([frame_paths[j] for j in item[1]], item[0]),
            list(enumerate(pairs)),
        ):
            labels[index] = view
    return labels


# ---------------- logistic head ------------------------------------------------------------


class ViewHead:
    """Multinomial logistic head over frozen features; the only fitted part of this stage."""

    def __init__(self, classes: list[str], mean, scale, coefficients, intercept) -> None:
        self.classes = classes
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.asarray(scale, dtype=np.float32)
        self.coefficients = np.asarray(coefficients, dtype=np.float32)
        self.intercept = np.asarray(intercept, dtype=np.float32)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        labels: list[str],
        *,
        seed: int = 0,
        class_weight: str | dict | None = None,
    ) -> "ViewHead":
        """Fit the head.  ``class_weight="balanced"`` is the replay-recall arm.

        Replay is 78 of 5,887 labelled shots, so an unweighted fit recovers 0.269 of them
        leave-one-broadcast-out.  Balancing the classes trades play and crowd recall for
        replay recall; the numbers are in ``cv.validation.s1_attempt_precision``.  The
        default is unweighted, which is the head that shipped.
        """
        from sklearn.linear_model import LogisticRegression

        mean = features.mean(axis=0)
        scale = features.std(axis=0) + 1e-6
        model = LogisticRegression(
            max_iter=4000, C=1.0, random_state=seed, class_weight=class_weight
        )
        model.fit((features - mean) / scale, labels)
        return cls(list(model.classes_), mean, scale, model.coef_, model.intercept_)

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        scores = ((features - self.mean) / self.scale) @ self.coefficients.T + self.intercept
        if scores.shape[1] == 1:  # binary fallback
            scores = np.hstack([-scores, scores])
        scores -= scores.max(axis=1, keepdims=True)
        exponent = np.exp(scores)
        return exponent / exponent.sum(axis=1, keepdims=True)

    def predict(self, features: np.ndarray) -> list[str]:
        probabilities = self.probabilities(features)
        return [self.classes[index] for index in probabilities.argmax(axis=1)]

    def to_json(self) -> dict:
        return {
            "schema": "view_classifier_head_v1",
            "backbone": BACKBONE,
            "classes": self.classes,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coefficients": self.coefficients.tolist(),
            "intercept": self.intercept.tolist(),
        }

    @classmethod
    def from_json(cls, document: dict) -> "ViewHead":
        return cls(
            document["classes"],
            document["mean"],
            document["scale"],
            document["coefficients"],
            document["intercept"],
        )


def read_shots(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_views(
    out_dir: Path,
    shots: list[dict],
    views: list[str],
    probabilities,
    *,
    name: str = "shot_views_v1.csv",
) -> Path:
    path = out_dir / name
    windowed = name == VIEW_WINDOWS_NAME
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "shot_index",
                *(["window_index"] if windowed else []),
                "t_start",
                "t_end",
                "view",
                *VIEW_CLASSES,
            ]
        )
        for shot, view, row in zip(shots, views, probabilities):
            writer.writerow(
                [
                    shot["shot_index"],
                    *([shot["window_index"]] if windowed else []),
                    f"{float(shot['t_start']):.3f}",
                    f"{float(shot['t_end']):.3f}",
                    view,
                    *[f"{value:.4f}" for value in row],
                ]
            )
    return path


def main() -> int:
    cuda_blocking_sync.enable()  # GPU waits sleep (TENNIS_CUDA_BLOCKING_SYNC=1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("frames", "embed", "label", "predict"))
    parser.add_argument("--out", type=Path, required=True, help="per-span artifact directory")
    parser.add_argument("--model", type=Path, help="trained head JSON (predict)")
    parser.add_argument("--video", type=Path, help="source broadcast (frames)")
    parser.add_argument("--frame-fps", type=float, default=2.0)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--long-shot-windows",
        action="store_true",
        help=f"classify shots longer than {LONG_SHOT_SECONDS:.0f} s in ~{VIEW_WINDOW_SECONDS:.0f} s "
        f"windows and write {VIEW_WINDOWS_NAME} for the serve detector (default off)",
    )
    parser.add_argument(
        "--mixed-shot-windows",
        action="store_true",
        help=f"split shots whose view changes inside them (missed dissolves) into windows and "
        f"write {VIEW_WINDOWS_NAME} for the serve detector (point-capture, default off)",
    )
    args = parser.parse_args()
    if args.mixed_shot_windows and args.long_shot_windows:
        parser.error("--mixed-shot-windows and --long-shot-windows are not combined")
    if args.action == "frames":
        if args.video is None:
            parser.error("--video is required for frames")
        expected = args.duration
        if expected is None:
            expected = source_coverage.source_seconds(args.video) - args.start
        written = extract_with_short_retry(
            args.video,
            args.out / "frames_native",
            fps=args.frame_fps,
            expected_seconds=expected,
            start_seconds=args.start,
            duration_seconds=args.duration,
        )
        coverage = source_coverage.check(
            "native_view_frames", len(written) / args.frame_fps, expected
        )
        (args.out / "frames_native.json").write_text(
            json.dumps(
                {
                    "schema": "native_sampled_frames_v1",
                    **({"coverage": coverage} if coverage else {}),
                    "fps": args.frame_fps,
                    "start_seconds": args.start,
                    "frames": len(written),
                    "resolution_status": "NATIVE",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        print(f"{len(written)} native frames -> {args.out / 'frames_native'}")
        return 0
    shots = read_shots(args.out / "shot_boundaries_v1.csv")
    frames = sorted((args.out / "frames_native").glob("n_*.jpg"))
    meta = json.loads((args.out / "frames_native.json").read_text())
    times = frame_times(len(frames), fps=meta["fps"], start_seconds=meta["start_seconds"])
    picks = shot_frame_indices(shots, times)
    if args.action == "embed":
        embeddings = embed_frames(frames, device=args.device)
        np.savez_compressed(args.out / "frame_embeddings_v1.npz", embeddings=embeddings)
        print(f"{embeddings.shape} -> {args.out / 'frame_embeddings_v1.npz'}")
        return 0
    embeddings = np.load(args.out / "frame_embeddings_v1.npz")["embeddings"]
    if args.action == "label":
        labels = label_shots_with_vlm(frames, picks)
        (args.out / "shot_view_labels_v1.json").write_text(
            json.dumps({"schema": "shot_view_vlm_labels_v1", "labels": labels}, indent=2) + "\n"
        )
        print(f"labelled {sum(label is not None for label in labels)}/{len(labels)} shots")
        return 0
    head = ViewHead.from_json(json.loads(args.model.read_text()))
    windows_path = args.out / VIEW_WINDOWS_NAME
    if args.mixed_shot_windows:
        from cv.pipeline import shot_boundaries

        with np.load(args.out / "shot_signals_v1.npz") as stored:
            signals = shot_boundaries.Signals(
                fps=float(stored["fps"]),
                start_seconds=float(stored["start_seconds"]),
                distance=stored["distance"],
                motion=stored["motion"],
                motion_top=stored["motion_top"],
                motion_bottom=stored["motion_bottom"],
            )
        features = shot_features(shots, embeddings, picks)
        path = write_views(
            args.out, shots, head.predict(features), _ordered(head, head.probabilities(features))
        )
        windows, probabilities, splits = mixed_shot_windows(shots, signals, embeddings, times, head)
        windows_path.unlink(missing_ok=True)
        if splits:  # an unsplit broadcast keeps exactly the off-switch serve features
            views = [VIEW_CLASSES[int(np.argmax(row))] for row in probabilities]
            write_views(args.out, windows, views, probabilities, name=VIEW_WINDOWS_NAME)
        print(f"{len(shots)} shots ({splits} mixed shots split) -> {path}")
        return 0
    if not args.long_shot_windows:
        windows_path.unlink(missing_ok=True)  # a stale file would steer the serve detector
        features = shot_features(shots, embeddings, picks)
        ordered = _ordered(head, head.probabilities(features))
        path = write_views(args.out, shots, head.predict(features), ordered)
        print(f"{len(shots)} shots -> {path}")
        return 0
    from cv.pipeline import shot_boundaries

    with np.load(args.out / "shot_signals_v1.npz") as stored:
        signals = shot_boundaries.Signals(
            fps=float(stored["fps"]),
            start_seconds=float(stored["start_seconds"]),
            distance=stored["distance"],
            motion=stored["motion"],
            motion_top=stored["motion_top"],
            motion_bottom=stored["motion_bottom"],
        )
    windows = view_windows(shots, signals)
    # Unsplit shots keep exactly the off-switch features and probabilities; only the windows
    # of long shots are scored, against the broadcast's real camera shots.
    shot_probabilities = np.asarray(
        _ordered(head, head.probabilities(shot_features(shots, embeddings, picks))), dtype=float
    )
    views = [VIEW_CLASSES[int(np.argmax(row))] for row in shot_probabilities]
    position = {str(shot["shot_index"]): index for index, shot in enumerate(shots)}
    window_probabilities = np.asarray(
        [shot_probabilities[position[str(row["shot_index"])]] for row in windows], dtype=float
    )
    split_shots = {row["shot_index"] for row in windows if int(row["window_index"]) > 0}
    split_rows = [index for index, row in enumerate(windows) if row["shot_index"] in split_shots]
    if split_rows:
        pieces = [windows[index] for index in split_rows]
        scored = _ordered(
            head,
            head.probabilities(
                shot_features(
                    pieces,
                    embeddings,
                    shot_frame_indices(pieces, times),
                    reference=shots,
                )
            ),
        )
        window_probabilities[split_rows] = scored
        merged = shot_rows_from_windows(shots, windows, window_probabilities)
        for shot_index in split_shots:
            row = position[str(shot_index)]
            shot_probabilities[row] = merged[row]
            views[row] = VIEW_CLASSES[int(np.argmax(merged[row]))]
    write_views(
        args.out,
        windows,
        [VIEW_CLASSES[int(np.argmax(row))] for row in window_probabilities],
        window_probabilities,
        name=VIEW_WINDOWS_NAME,
    )
    path = write_views(args.out, shots, views, shot_probabilities)
    print(f"{len(shots)} shots ({len(split_shots)} split; {len(windows)} windows) -> {path}")
    return 0


def _ordered(head: ViewHead, probabilities: np.ndarray) -> list[list[float]]:
    """Head probabilities in VIEW_CLASSES order (a class the head lacks reads 0)."""
    return [
        [
            float(probabilities[row][head.classes.index(name)]) if name in head.classes else 0.0
            for name in VIEW_CLASSES
        ]
        for row in range(len(probabilities))
    ]


if __name__ == "__main__":
    raise SystemExit(main())
