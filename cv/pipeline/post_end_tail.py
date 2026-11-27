"""Post-ending tail: ball tracking for a few seconds past every attempt window, invisible to S6.

Question (owner 2026-11-05, lane ending-tail-20261105): some strict complete points end while
play goes on (first read ~7%; the extended-picture re-judge puts it near 1%,
``cv/experiments/continuation_veto/REPORT.md``). No veto can see it: an
attempt window ends a median 1.1 s after the fitted ending and the next one starts 10-150 s
later, so nothing upstream looks past the window. ``TENNIS_POST_END_TAIL_S=<seconds>`` (default
unset = off) tracks the ball for that many seconds after every attempt window and SAVES it, so
a continuation check can be built and validated after the run and applied by a CPU-only
re-score. Nothing in the run reads it.

Where the window end is set: S1 ``serve_detector.assemble_attempts`` (end head peak inside
min(next start, end of camera shot, first score change, start + 45 s), else the last audio
onset + 1.6 s); the point ledger carries it as ``rally_t_end`` into the point map
``upstream/<match>/point_video_map.csv``, and ``players.extract_clip_frames`` cuts the native
frames of ``[rally_t_start, rally_t_end)``. This module leaves all of that alone and works on
its own copy of the windows:

* tail of attempt ``pt``: native frames ``[e - overlap, min(e + N s, next start, source end))``
  where ``e = round(rally_t_end * fps)`` is the first native frame after the window and
  ``next start`` is the first native frame of the next attempt in time (any attempt whose
  window starts after ``rally_t_start``). The overlap (``OVERLAP_S``, 0.5 s) is re-detected so
  the temporal ensemble has context and the tail can be linked to the in-window track.
* frames come from the same reel with the same extractor (``players.extract_clip_frames``,
  exact native seek, measured source PTS), into ``OUT/post_end_tail/frames``;
* ball: the four stage-1 passes of ``tracking_composition`` (sliding and far-native WASB and
  TrackNetV2, k=5, one decode, ``ball_neural_shared`` with the run's ``TENNIS_BALL_*``
  engine switches) and the joint ``integrity`` consensus decode over them. The in-window
  track goes further (crop refiner, motion tracker, torso lock); the tail keeps every raw
  candidate so a post-run reader can decode it again.
* one GPU lease (``gpu_lease``, stage ``post_end_tail``); without a lease spec the process's
  own ``CUDA_VISIBLE_DEVICES`` (device 0), like every other GPU stage.

Output (outside ``upstream/`` and every S6 tree, so nothing that prepares, fits, assembles or
publishes flights can read it; ``test_post_end_tail.py`` guards that statically)::

    OUT/post_end_tail/post_end_tail_v1.npz   attempt_*, frame_*, track_*, cand_* arrays
    OUT/post_end_tail/post_end_tail_v1.json  receipt: switch, windows, code, models, cost

The frame folder and the intermediate CSVs are deleted after the npz is written. One match
file instead of one per attempt: a network file system creates small files at ~15-30/s.

    python -m cv.pipeline.post_end_tail --match-out OUT/upstream/<match> --out OUT/post_end_tail \\
        --seconds 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SWITCH = "TENNIS_POST_END_TAIL_S"
DIRECTORY = "post_end_tail"
ARTIFACT = "post_end_tail_v1.npz"
RECEIPT = "post_end_tail_v1.json"
SCHEMA = "post_end_tail_v1"
STAGE = "post_end_tail"
OVERLAP_S = 0.5
MAX_SECONDS = 10.0
FRAMES = "frames"
TRACK_CSV = "ball_track_joint_native1080_integrity_v1.csv"
#: (candidate file written by ball_neural_shared, consensus source name), as tracking_composition.
SLIDING = (
    ("ball_candidates_wasb_native1080_sliding_k5_v1.csv", "sliding_wasb"),
    ("ball_candidates_tracknetv2_native1080_sliding_k5_v1.csv", "sliding_tracknetv2"),
)
FAR = (
    ("ball_candidates_wasb_native1080_far_native_v1.csv", "far_native_wasb"),
    ("ball_candidates_tracknetv2_native1080_far_native_v1.csv", "far_native_tracknetv2"),
)
SOURCES = tuple(source for _, source in (*SLIDING, *FAR))
#: Upstream files the far tiles and the court flag read; copied in for the run, removed after.
BORROWED = ("camera_P_per_point.npz", "court_H_per_point.npz")
CLIPPED_BY = ("seconds", "next_attempt", "source_end")


def seconds(environ=None) -> float | None:
    """The switch: unset, empty, ``off`` or ``0`` is off; else seconds in (0, MAX_SECONDS]."""
    environ = os.environ if environ is None else environ
    text = environ.get(SWITCH, "").strip()
    if text in ("", "off", "0"):
        return None
    value = float(text)
    if not 0 < value <= MAX_SECONDS:
        raise ValueError(f"{SWITCH} must be in (0, {MAX_SECONDS:g}] seconds, got {text!r}")
    return value


def point_rows(point_map: Path) -> list[dict]:
    with point_map.open(newline="") as handle:
        return [
            {"pt": int(r["pt"]), "t0": float(r["rally_t_start"]), "t1": float(r["rally_t_end"])}
            for r in csv.DictReader(handle)
            if r.get("rally_t_start") and r.get("rally_t_end")
        ]


def tail_windows(
    rows: list[dict],
    fps: float,
    tail_seconds: float,
    overlap_seconds: float = OVERLAP_S,
    source_frames: int | None = None,
) -> list[dict]:
    """Per attempt: the native frame range of its tail (end exclusive) and what bounded it."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    starts = sorted(round(r["t0"] * fps) for r in rows)
    overlap = round(overlap_seconds * fps)
    windows = []
    for r in sorted(rows, key=lambda r: (r["t0"], r["pt"])):
        first = round(r["t0"] * fps)
        end = round(r["t1"] * fps)  # first native frame after the attempt window
        limits = {"seconds": end + round(tail_seconds * fps)}
        later = [s for s in starts if s > first]
        if later:
            limits["next_attempt"] = later[0]
        if source_frames is not None:
            limits["source_end"] = source_frames
        clipped_by = min(limits, key=lambda k: (limits[k], CLIPPED_BY.index(k)))
        stop = max(end, limits[clipped_by])
        windows.append(
            {
                "pt": r["pt"],
                "window_start_frame": first,
                "window_end_frame": end,
                "tail_start_frame": max(first, end - overlap),
                "tail_stop_frame": stop,
                "tail_seconds_after_window": round((stop - end) / fps, 4),
                "clipped_by": clipped_by,
            }
        )
    return windows


def _source_duration(video: Path) -> float | None:
    """Container duration in seconds (None when unknown)."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video],
        capture_output=True,
        text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def _source_frames(duration: float | None, fps: float) -> int | None:
    """Native frame count bound from the container duration (None when unknown)."""
    return None if duration is None else int(duration * fps)


def _cpu_seconds() -> float:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def _frame_number(name: str) -> int:
    return int(Path(name).stem.rsplit("_", 1)[-1])


def _read_rows(path: Path, starts: dict[int, int]) -> list[dict]:
    """CSV rows with the attempt and the native frame ordinal of each tail frame."""
    if not path.is_file():
        return []
    rows = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            pt = int(row["clip"][2:])
            row["pt"] = pt
            row["native_frame"] = starts[pt] + _frame_number(row["frame"]) - 1
            rows.append(row)
    return rows


def _column(rows: list[dict], key: str, dtype, default=np.nan) -> np.ndarray:
    return np.asarray([row.get(key, default) if row.get(key, "") != "" else default for row in rows], dtype=dtype)  # fmt: skip


def detector_command(out: Path, fps: float, far: bool, python: str = sys.executable) -> list[str]:
    """``ball_neural_shared`` with the stage-1 passes tracking_composition runs (device 0)."""
    from cv.pipeline.tracking_composition import module_command, resolve_weights

    passes = [f"{model}:sliding:0" for model in ("wasb", "tracknetv2")]
    if far:
        passes += [f"{m}:far:0:{resolve_weights(None, m)}" for m in ("wasb", "tracknetv2")]
    command = [
        *module_command("ball_neural_shared"),
        "--out",
        os.fspath(out),
        "--frames-dir",
        FRAMES,
        "--fps",
        str(fps),
        "--subpixel",
        "centroid",
        "--batch",
        "32",
    ]
    command[0] = python
    for spec in passes:
        command += ["--pass", spec]
    return command


def _reusable(
    receipt: dict,
    match_out: Path,
    tail_seconds: float,
    overlap_seconds: float,
    points: set[int] | None,
) -> bool:
    """A finished receipt answers this call only for the same seconds, overlap, attempt scope
    and point map (a ``--point``-restricted research run is never a full product tail)."""
    from cv.pipeline import provenance
    from cv.pipeline.broadcast_runner import POINT_MAP_NAME

    if receipt.get("error") or receipt.get("switch", {}).get("seconds") != tail_seconds:
        return False
    if receipt.get("overlap_seconds") != overlap_seconds:
        return False
    if receipt.get("points_restricted") != (sorted(points) if points is not None else None):
        return False
    point_map = Path(match_out) / POINT_MAP_NAME
    recorded = receipt.get("point_map")
    if not point_map.is_file():
        return recorded is None and "skipped" in receipt
    return bool(recorded) and recorded.get("sha256") == provenance.file_sha256(point_map)


def run(
    match_out: Path,
    out: Path,
    tail_seconds: float,
    *,
    fps: float | None = None,
    overlap_seconds: float = OVERLAP_S,
    keep_frames: bool = False,
    points: set[int] | None = None,
) -> dict:
    """Extract, track and save every attempt's tail; returns the receipt (also written)."""
    from cv.pipeline import gpu_lease, players, provenance
    from cv.pipeline.broadcast_runner import POINT_MAP_NAME, REEL_NAME
    from cv.pipeline.tracking_composition import decode, production_weights

    match_out, out = Path(match_out), Path(out)
    receipt_path = out / RECEIPT
    if receipt_path.is_file() and (out / ARTIFACT).is_file():
        receipt = json.loads(receipt_path.read_text())
        if _reusable(receipt, match_out, tail_seconds, overlap_seconds, points):
            return receipt
    (out / ARTIFACT).unlink(missing_ok=True)  # never leave a stale artifact beside a new receipt
    started, cpu_started = time.time(), _cpu_seconds()
    if fps is None:
        manifest = json.loads((match_out.parent / "broadcast_manifest.json").read_text())
        fps = float(manifest["matches"][0]["source_fps"])
    point_map = match_out / POINT_MAP_NAME
    reel = match_out / REEL_NAME
    out.mkdir(parents=True, exist_ok=True)
    receipt: dict = {
        "schema": SCHEMA,
        "switch": {"name": SWITCH, "seconds": tail_seconds},
        "overlap_seconds": overlap_seconds,
        "consumers": "none in the run: post-run continuation research only (not read by S6, "
        "assemble, portal or publish)",
        "observation_origin": "automatic",
        "evaluation_labels_read": False,
        "match_id": match_out.name,
        "source_fps": fps,
        "code": provenance.git_record(Path(__file__).resolve().parents[2]),
    }
    if not point_map.is_file():
        receipt.update(attempts=[], skipped="no point map (no processable attempts)")
        _write(receipt_path, receipt)
        return receipt
    video = reel.resolve()
    receipt["reel"] = {"path": os.fspath(video), "bytes": video.stat().st_size}
    receipt["point_map"] = provenance.file_record(point_map, role="automatic_point_map")
    source_receipt = match_out / "run_manifests" / "stage_receipts" / "broadcast_source.json"
    if source_receipt.is_file():
        receipt["source_receipt"] = provenance.file_record(source_receipt)
    duration = _source_duration(video)
    windows = tail_windows(
        point_rows(point_map), fps, tail_seconds, overlap_seconds, _source_frames(duration, fps)
    )
    if points is not None:  # debugging/research: windows still clip at every attempt
        windows = [w for w in windows if w["pt"] in points]
        receipt["points_restricted"] = sorted(points)
    work = [w for w in windows if w["tail_stop_frame"] > w["tail_start_frame"]]
    frames_root = out / FRAMES
    extract_started = time.time()
    dispositions: list[dict] = []
    index = players.extract_clip_frames(
        os.fspath(video),
        os.fspath(frames_root),
        [
            {"pt": w["pt"], "t0": w["tail_start_frame"] / fps, "t1": w["tail_stop_frame"] / fps}
            for w in work
        ],
        fps,
        native=True,
        preserve_source_fps=True,
        # The source duration lets the last window that reaches the end of the video accept the
        # decoder's terminal one-frame shortfall (players' terminal_source_truncation) instead of
        # failing every tail of the match (run-launch ASK 8, Cressy-Carreno Busta pt0446 91/92).
        video_duration=duration,
        dispositions=dispositions,
        measured_native_epochs=True,
    )
    extract_wall = time.time() - extract_started
    frame_bytes = sum(p.stat().st_size for p in frames_root.rglob("*.jpg"))
    starts = {w["pt"]: w["tail_start_frame"] for w in work}
    ends = {w["pt"]: w["window_end_frame"] for w in work}
    borrowed = []
    for name in BORROWED:
        if (match_out / name).is_file():
            shutil.copyfile(match_out / name, out / name)
            borrowed.append(name)
    far = "camera_P_per_point.npz" in borrowed
    command = detector_command(out, fps, far)
    detect_started = time.time()
    if index:
        gpu_lease.run(command, stage=STAGE, check=True)
    detect_wall = time.time() - detect_started
    candidates = [(out / name, source) for name, source in (*SLIDING, *(FAR if far else ()))]
    decode_started = time.time()
    present = [(n.name, s) for n, s in candidates if n.is_file()]
    if present:
        decode(out, fps, "integrity", present, TRACK_CSV)
    decode_wall = time.time() - decode_started
    _write_npz(out, windows, index, starts, candidates, fps)
    manifests = {}
    for path in sorted((out / "run_manifests").glob("*.json")):
        manifests[path.stem] = json.loads(path.read_text())
    receipt.update(
        attempts=windows,
        extraction_dispositions=dispositions,
        counts={
            "attempts": len(windows),
            "attempts_with_tail": len(work),
            "tail_frames": len(index),
            "tail_frames_after_window": sum(
                starts[pt] + _frame_number(path) - 1 >= ends[pt] for pt, path, _ in index
            ),
            "clipped_by": {k: sum(w["clipped_by"] == k for w in windows) for k in CLIPPED_BY},
        },
        detector={
            "command": command,
            "passes": [s for _, s in candidates],
            "far_native": far,
            "engine": os.environ.get("TENNIS_BALL_ENGINE", "torch"),
            "unique_windows": os.environ.get("TENNIS_BALL_UNIQUE_WINDOWS", "0"),
            # Sliding and far-native passes load the same production checkpoints (as
            # tracking_composition with its default far_native_weights).
            "weights": [
                provenance.file_record(production_weights(m), role=f"{m}_ball_detector")
                for m in ("wasb", "tracknetv2")
            ],
            "stage_manifests": manifests,
            "consensus": {"consumer": "integrity", "output": TRACK_CSV},
        },
        cost={
            "wall_seconds": round(time.time() - started, 1),
            "extract_wall_seconds": round(extract_wall, 1),
            "detect_wall_seconds": round(detect_wall, 1),
            "decode_wall_seconds": round(decode_wall, 1),
            "cpu_seconds_this_process_tree": round(_cpu_seconds() - cpu_started, 1),
            "frame_bytes_pruned": frame_bytes,
            "artifact_bytes": (out / ARTIFACT).stat().st_size,
        },
        artifact=ARTIFACT,
    )
    if not keep_frames:
        shutil.rmtree(frames_root, ignore_errors=True)
    for name in borrowed:
        (out / name).unlink(missing_ok=True)
    for path in out.iterdir():
        if path.name not in (ARTIFACT, RECEIPT, FRAMES):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    _write(receipt_path, receipt)
    return receipt


def _write(path: Path, document: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=1, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def _write_npz(out, windows, index, starts, candidates, fps) -> None:
    """Flat arrays: one row per attempt, tail frame, decoded track row and raw candidate."""
    ends = {w["pt"]: w["window_end_frame"] for w in windows}
    frame_pt = np.asarray([pt for pt, _, _ in index], dtype=np.int32)
    frame_native = np.asarray(
        [starts[pt] + _frame_number(path) - 1 for pt, path, _ in index], dtype=np.int64
    )
    frame_t = np.asarray([t for _, _, t in index], dtype=np.float64)
    arrays = {
        "attempt_pt": np.asarray([w["pt"] for w in windows], dtype=np.int32),
        "attempt_window_end_frame": np.asarray([w["window_end_frame"] for w in windows], np.int64),
        "attempt_tail_start_frame": np.asarray([w["tail_start_frame"] for w in windows], np.int64),
        "attempt_tail_stop_frame": np.asarray([w["tail_stop_frame"] for w in windows], np.int64),
        "attempt_clipped_by": np.asarray(
            [CLIPPED_BY.index(w["clipped_by"]) for w in windows], np.int8
        ),  # fmt: skip
        "frame_pt": frame_pt,
        "frame_native": frame_native,
        "frame_t": frame_t,
        "frame_after_window": np.asarray(
            [n >= ends[p] for p, n in zip(frame_pt.tolist(), frame_native.tolist())], dtype=bool
        ),
        "fps": np.float64(fps),
        "sources": np.asarray(SOURCES),
        "clipped_by_names": np.asarray(CLIPPED_BY),
    }
    times = {(int(p), int(n)): t for p, n, t in zip(frame_pt, frame_native, frame_t)}
    track = _read_rows(out / TRACK_CSV, starts)
    arrays.update(_rows_arrays("track", track, times))
    arrays["track_sources"] = np.asarray(
        [
            sum(1 << SOURCES.index(s) for s in r["sources"].split("+") if s in SOURCES)
            for r in track
        ],
        dtype=np.int16,
    )
    cand = []
    for path, source in candidates:
        for row in _read_rows(path, starts):
            row["source"] = SOURCES.index(source)
            cand.append(row)
    arrays.update(_rows_arrays("cand", cand, times))
    arrays["cand_source"] = np.asarray([r["source"] for r in cand], dtype=np.int8)
    arrays["cand_on_court"] = np.asarray(
        [str(r.get("on_court")) in ("True", "1", "true") for r in cand], dtype=bool
    )
    np.savez_compressed(out / ARTIFACT, **arrays)


def _rows_arrays(prefix: str, rows: list[dict], times: dict) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_pt": _column(rows, "pt", np.int32, 0),
        f"{prefix}_native_frame": _column(rows, "native_frame", np.int64, 0),
        f"{prefix}_t": np.asarray(
            [times.get((r["pt"], r["native_frame"]), np.nan) for r in rows], dtype=np.float64
        ),
        f"{prefix}_x": _column(rows, "x_native", np.float32),
        f"{prefix}_y": _column(rows, "y_native", np.float32),
        f"{prefix}_score": _column(rows, "score", np.float32),
        f"{prefix}_rank": _column(rows, "rank", np.int16, 0),
    }


def match_result_field(out: Path) -> dict:
    """``MATCH_RESULT.json``'s record of the tail (empty when the switch was off)."""
    from cv.pipeline import provenance

    receipt = Path(out) / DIRECTORY / RECEIPT
    if not receipt.is_file():
        return {}
    document = json.loads(receipt.read_text())
    artifact = receipt.parent / ARTIFACT
    return {
        "post_end_tail": {
            "schema": SCHEMA,
            "switch": document["switch"],
            "consumers": document["consumers"],
            "receipt": provenance.file_record(receipt, role="post_end_tail_receipt"),
            **(
                {"artifact": provenance.file_record(artifact, role="post_end_tail_artifact")}
                if artifact.is_file()
                else {}
            ),
            "counts": document.get("counts"),
            "cost": document.get("cost"),
            **({"error": document["error"]} if document.get("error") else {}),
        }
    }


#: Re-lease retries after a CUDA/TensorRT out-of-memory (bounded; the stage stays non-fatal either way).
OOM_RETRIES = 1
_OOM = re.compile(r"out of memory|OutOfMemory|CUDA_ERROR_OUT_OF_MEMORY|cudaError 2", re.IGNORECASE)


def _oom_in(log: Path, offset: int) -> bool:
    """Whether the log text written since ``offset`` reports a CUDA/TensorRT out-of-memory."""
    try:
        with log.open("rb") as handle:
            handle.seek(offset)
            return bool(_OOM.search(handle.read().decode("utf-8", "replace")))
    except OSError:
        return False


def run_for_product(out: Path, match_id: str, env: dict | None = None) -> dict | None:
    """The product step's call (``product_runner.step_upstream``, ``product_reprocess``): a
    subprocess with the step's environment (lease spec, engine switches); None when off."""
    environ = os.environ if env is None else env
    tail = seconds(environ)
    if tail is None:
        return None
    out = Path(out)
    log = out / "logs" / "post_end_tail.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "cv.pipeline.post_end_tail",
        "--match-out",
        os.fspath(out / "upstream" / match_id),
        "--out",
        os.fspath(out / DIRECTORY),
        "--seconds",
        repr(tail),
    ]
    started = time.time()
    retried = False
    for attempt in range(1 + OOM_RETRIES):
        offset = log.stat().st_size if log.exists() else 0
        with log.open("a") as handle:
            completed = subprocess.run(
                command,
                env=dict(environ),
                cwd=Path(__file__).resolve().parents[2],
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=False,
            )
        # One bounded re-lease retry on a CUDA/TensorRT out-of-memory: the lease's free-memory check runs once, at
        # lease start, so a co-tenant that grows afterwards can still starve this stage (throughput-push C6: TRT
        # asked for 7.5 GB with the card at ~95 GB). The rerun takes a fresh lease (and a fresh memory check).
        if completed.returncode == 0 or attempt == OOM_RETRIES or not _oom_in(log, offset):
            break
        retried = True
    receipt_path = out / DIRECTORY / RECEIPT
    if completed.returncode != 0:
        # Research-only output: a tail failure (detector OOM, decode) is recorded and the
        # match continues; it must never fail the upstream step that already succeeded.
        failure = {
            "seconds": tail,
            "wall_seconds": round(time.time() - started, 1),
            "error": f"post_end_tail exited {completed.returncode}",
            "log": os.fspath(log.relative_to(out)),
            "retried_after_oom": retried,
        }
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        (out / DIRECTORY / ARTIFACT).unlink(missing_ok=True)
        _write(
            receipt_path,
            {
                "schema": SCHEMA,
                "switch": {"name": SWITCH, "seconds": tail},
                "consumers": "none in the run: post-run continuation research only",
                "match_id": match_id,
                "error": failure["error"],
                "returncode": completed.returncode,
            },
        )
        return failure
    document = json.loads(receipt_path.read_text())
    return {
        "seconds": tail,
        "wall_seconds": round(time.time() - started, 1),
        "retried_after_oom": retried,
        "counts": document.get("counts"),
        "receipt": os.fspath(Path(DIRECTORY) / RECEIPT),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--match-out", type=Path, required=True, help="upstream/<match_id>")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--fps", type=float, help="default: the upstream broadcast manifest")
    parser.add_argument("--overlap", type=float, default=OVERLAP_S)
    parser.add_argument("--keep-frames", action="store_true", help="debugging: keep the JPEGs")
    parser.add_argument(
        "--point", type=int, action="append", help="research: only these attempts (not product)"
    )
    args = parser.parse_args()
    if not 0 < args.seconds <= MAX_SECONDS:
        parser.error(f"--seconds must be in (0, {MAX_SECONDS:g}]")
    receipt = run(
        args.match_out,
        args.out,
        args.seconds,
        fps=args.fps,
        overlap_seconds=args.overlap,
        keep_frames=args.keep_frames,
        points=set(args.point) if args.point else None,
    )
    print(json.dumps({k: receipt.get(k) for k in ("counts", "cost")}, indent=1))


if __name__ == "__main__":
    main()
