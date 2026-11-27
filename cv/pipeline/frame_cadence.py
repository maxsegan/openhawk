#!/usr/bin/env python3
"""Detect repeated visual frames before timing-sensitive event evaluation.

Some nominal 59.94 fps broadcasts contain lower-cadence pictures repeated into a CFR stream.
The timestamps are real, but adjacent frame indices are not independent observations. Treating
them as independent biases velocity, creates false trajectory kinks, and overstates event timing
precision.

This audit runs FFmpeg's blockwise duplicate detector on extracted native frames, records every
duplicate-equivalence group, and emits a label-free timing verdict. It never deletes or renumbers
frames. Downstream stages can zero-weight repeated observations, while annotation tools can store
an event interval spanning visually equivalent frames instead of an arbitrary member of the run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

SHOWINFO_TIME = re.compile(r"pts_time:([0-9.]+)")
MPDECIMATE = "mpdecimate=hi=1280:lo=640:frac=0.5,showinfo"
MONOTONIC_SOURCE_FILTER = "select=isnan(prev_selected_pts)+gt(pts\\,prev_selected_pts)"
SYSTEMATIC_DUPLICATE_RATE = 0.05
MINIMUM_SYSTEMATIC_DUPLICATES = 5
SOURCE_TIMESTAMP_GAP = "source_timestamp_gap"
NATIVE_EPOCH_DISCONTINUITY = "native_epoch_discontinuity"
#: Longest equivalence group a standard exposure-rate conversion produces (4:5 pulldown and
#: every 2x/2:3 doubling stay well inside it). Longer groups are static holds: a frozen
#: picture, a replay still or a graphic.
MAXIMUM_CONVERSION_HOLD = 5
#: ``TENNIS_FRAME_CADENCE_LONG_HOLD`` (cadence-leak-20261103). Default ``short_groups``: the
#: systematic-repeat verdict is measured on conversion-length groups only, over the active
#: frames outside long static holds, so one long hold no longer hides a doubled source.
#: ``legacy`` restores the former rule (any active group longer than five frames switches the
#: verdict off, e.g. a 25p source doubled to 50 fps with one 51-frame still passed as 50 fps).
LONG_HOLD_ENV = "TENNIS_FRAME_CADENCE_LONG_HOLD"
LONG_HOLD_POLICIES = ("short_groups", "legacy")
#: With a long hold present, conversion-length repeats must also be sustained: present in at
#: least this share of the one-second windows outside the holds (0.8). A 25p doubling or pulldown
#: repeats in every window; a 30p broadcast graphic stinger played into a native 59.94 feed
#: (a burst of pairs beside its own still, rotation clips 2026-11-03) repeats in one or two.
SUSTAINED_WINDOW_SHARE = 0.8


def long_hold_policy() -> str:
    value = os.environ.get(LONG_HOLD_ENV, "").strip().lower() or LONG_HOLD_POLICIES[0]
    if value not in LONG_HOLD_POLICIES:
        raise ValueError(f"{LONG_HOLD_ENV} must be one of {LONG_HOLD_POLICIES}, not {value!r}")
    return value


@dataclass(frozen=True)
class CadenceResult:
    match_id: str
    clip: str
    fps: float
    frame_count: int
    duplicate_frames: list[int]
    duplicate_pair_starts: list[int]
    equivalence_groups: list[list[int]]
    active_frame_count: int
    active_duplicate_frames: list[int]
    active_duplicate_rate: float
    isolated_duplicate_fraction: float
    effective_unique_fps: float
    decision: str
    reasons: list[str]
    long_hold_policy: str = field(default_factory=lambda: long_hold_policy())
    long_hold_frames: int = 0
    short_hold_duplicate_rate: float = 0.0
    sustained_window_share: float | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def kept_frames_from_showinfo(stderr: str, fps: float) -> list[int]:
    """Map retained FFmpeg PTS values back to one-based input frame indices."""
    if fps <= 0:
        raise ValueError("fps must be positive")
    return [round(float(match.group(1)) * fps) + 1 for match in SHOWINFO_TIME.finditer(stderr)]


def equivalence_groups(duplicate_frames: list[int]) -> list[list[int]]:
    """Group a retained canonical frame with the repeated frames that follow it."""
    groups: list[list[int]] = []
    for duplicate in sorted(set(duplicate_frames)):
        if groups and duplicate == groups[-1][-1] + 1:
            groups[-1].append(duplicate)
        else:
            groups.append([duplicate - 1, duplicate])
    return groups


def _inside_spans(frame: int, spans: list[list[float]]) -> bool:
    return any(float(start) <= frame <= float(end) for start, end in spans)


def _sustained_share(
    active_frames: list[int], long_frames: set[int], short_duplicates: list[int], fps: float
) -> float:
    """Share of one-second windows (outside long holds) that contain a short repeat."""
    frames = [frame for frame in active_frames if frame not in long_frames]
    width = max(1, round(fps))
    repeated = set(short_duplicates)
    windows = [frames[start : start + width] for start in range(0, len(frames), width)]
    windows = [window for window in windows if 2 * len(window) >= width] or windows
    hits = sum(any(frame in repeated for frame in window) for window in windows)
    return hits / max(1, len(windows))


def classify_cadence(
    *,
    match_id: str,
    clip: str,
    fps: float,
    frame_count: int,
    kept_frames: list[int],
    active_spans: list[list[float]],
    minimum_systematic_duplicates: int = MINIMUM_SYSTEMATIC_DUPLICATES,
    systematic_duplicate_rate: float = SYSTEMATIC_DUPLICATE_RATE,
    minimum_isolated_fraction: float | None = None,
) -> CadenceResult:
    duplicates = sorted(set(range(1, frame_count + 1)) - set(kept_frames))
    groups = equivalence_groups(duplicates)
    active_frames = [
        frame for frame in range(1, frame_count + 1) if _inside_spans(frame, active_spans)
    ]
    active_duplicates = [frame for frame in duplicates if _inside_spans(frame, active_spans)]
    active_groups = [
        group for group in groups if any(frame in active_duplicates for frame in group)
    ]
    isolated = sum(len(group) == 2 for group in active_groups)
    isolated_fraction = isolated / max(1, len(active_groups))
    duplicate_rate = len(active_duplicates) / max(1, len(active_frames))
    # A sustained static picture can look like a very large equivalence group, but
    # it is not an exposure-rate conversion.  Standard broadcast conversions have
    # short holds: up through five frames for 23.976 -> 29.97 4:5 pulldown.  Such holds
    # are excluded from the systematic-repeat measure (``LONG_HOLD_ENV``).  Keep the compatibility argument above for callers that used the former
    # heuristic; regularity is determined later by cadence_action().
    del minimum_isolated_fraction
    policy = long_hold_policy()
    long_groups = [group for group in active_groups if len(group) > MAXIMUM_CONVERSION_HOLD]
    long_frames = {
        frame for group in long_groups for frame in group if _inside_spans(frame, active_spans)
    }
    short_duplicates = [frame for frame in active_duplicates if frame not in long_frames]
    short_rate = len(short_duplicates) / max(1, len(active_frames) - len(long_frames))
    sustained = (
        round(_sustained_share(active_frames, long_frames, short_duplicates, fps), 6)
        if long_groups
        else None
    )
    if policy == "legacy":
        systematic = (
            len(active_duplicates) >= minimum_systematic_duplicates
            and duplicate_rate >= systematic_duplicate_rate
            and not long_groups
        )
    else:
        # A long static hold is not evidence either way: judge the conversion-length
        # repeats on the frames outside the holds.  Without a long hold this is exactly the
        # legacy rule; with one, the repeats must also be sustained across the clip.
        systematic = (
            len(short_duplicates) >= minimum_systematic_duplicates
            and short_rate >= systematic_duplicate_rate
            and (sustained is None or sustained >= SUSTAINED_WINDOW_SHARE)
        )
    reasons = ["systematic_repeated_visual_frames"] if systematic else []
    duration_seconds = frame_count / fps
    return CadenceResult(
        match_id=match_id,
        clip=clip,
        fps=fps,
        frame_count=frame_count,
        duplicate_frames=duplicates,
        duplicate_pair_starts=[frame - 1 for frame in duplicates],
        equivalence_groups=groups,
        active_frame_count=len(active_frames),
        active_duplicate_frames=active_duplicates,
        active_duplicate_rate=round(duplicate_rate, 6),
        isolated_duplicate_fraction=round(isolated_fraction, 6),
        effective_unique_fps=round((frame_count - len(duplicates)) / duration_seconds, 6),
        decision="timing_hold" if systematic else "timing_usable",
        reasons=reasons,
        long_hold_policy=policy,
        long_hold_frames=len(long_frames),
        short_hold_duplicate_rate=round(short_rate, 6),
        sustained_window_share=sustained,
    )


def audit_clip(
    frames_dir: Path,
    *,
    match_id: str,
    clip: str,
    fps: float,
    active_spans: list[list[float]],
) -> CadenceResult:
    frame_count = len(list(frames_dir.glob("f_*.jpg")))
    if frame_count == 0:
        return CadenceResult(
            match_id=match_id,
            clip=clip,
            fps=fps,
            frame_count=0,
            duplicate_frames=[],
            duplicate_pair_starts=[],
            equivalence_groups=[],
            active_frame_count=0,
            active_duplicate_frames=[],
            active_duplicate_rate=0.0,
            isolated_duplicate_fraction=0.0,
            effective_unique_fps=0.0,
            decision="timing_hold",
            reasons=["no_extracted_frames"],
        )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "f_%04d.jpg"),
        "-vf",
        MPDECIMATE,
        "-an",
        "-f",
        "null",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    kept = kept_frames_from_showinfo(completed.stderr, fps)
    result = classify_cadence(
        match_id=match_id,
        clip=clip,
        fps=fps,
        frame_count=frame_count,
        kept_frames=kept,
        active_spans=active_spans,
    )
    if extraction_clock_gaps(frames_dir, fps, active_spans):
        result = replace(
            result, decision="timing_hold", reasons=[*result.reasons, SOURCE_TIMESTAMP_GAP]
        )
    if extraction_epoch_cut(frames_dir):
        result = replace(
            result, decision="timing_hold", reasons=[*result.reasons, NATIVE_EPOCH_DISCONTINUITY]
        )
    return result


def extraction_epoch_cut(frames_dir: Path) -> bool:
    """Frame extraction cut this clip at a non-increasing source epoch (``players``).

    The kept pictures keep their measured epochs, but the point window is incomplete, so the
    whole point is held here; the rest of the match proceeds.
    """
    receipt = frames_dir / "extraction_receipt.json"
    if not receipt.is_file():
        return False
    return "native_epoch_cut" in json.loads(receipt.read_text())


def extraction_clock_gaps(frames_dir: Path, fps: float, active_spans: list[list[float]]) -> int:
    """Active picture intervals whose source timestamps break the nominal clock.

    A point-gated source (``broadcast_source``) may carry a local timestamp gap; the point's
    own extraction receipt records each picture's source PTS, so only a point whose active
    play crosses the gap is held. A receipt without a native clock checks nothing.
    """
    receipt = frames_dir / "extraction_receipt.json"
    if not receipt.is_file():
        return 0
    clock = json.loads(receipt.read_text()).get("native_clock") or {}
    try:
        numerator, denominator = (int(v) for v in str(clock["time_base"]).split("/"))
        pts = {
            int(Path(frame["name"]).stem.removeprefix("f_")): int(frame["source_pts"])
            * numerator
            / denominator
            for frame in clock["frames"]
        }
    except (KeyError, TypeError, ValueError):
        return 0
    tolerance = max(0.0011, 0.02 / fps) + numerator / denominator
    return sum(
        1
        for frame in sorted(pts)
        if frame - 1 in pts
        and _inside_spans(frame, active_spans)
        and abs(pts[frame] - pts[frame - 1] - 1.0 / fps) > tolerance
    )


def audit_source_clip(
    source: Path,
    *,
    match_id: str,
    clip: str,
    fps: float,
    frame_count: int,
    active_spans: list[list[float]],
    decoder: str | None = None,
    minimum_systematic_duplicates: int = MINIMUM_SYSTEMATIC_DUPLICATES,
    systematic_duplicate_rate: float = SYSTEMATIC_DUPLICATE_RATE,
) -> CadenceResult:
    """Audit cadence before image serialization, preserving only increasing source PTS."""

    command = ["ffmpeg", "-hide_banner", "-nostdin", "-filter_threads", "1"]
    if decoder is not None:
        command.extend(["-c:v", decoder, "-threads", "1"])
        if decoder == "libdav1d":
            command.extend(["-tilethreads", "1", "-framethreads", "1", "-filmgrain", "0"])
    command.extend(
        [
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-vf",
            f"{MONOTONIC_SOURCE_FILTER},{MPDECIMATE},showinfo",
            "-vsync",
            "0",
            "-an",
            "-f",
            "null",
            "-",
        ]
    )
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    kept = kept_frames_from_showinfo(completed.stderr, fps)
    return classify_cadence(
        match_id=match_id,
        clip=clip,
        fps=fps,
        frame_count=frame_count,
        kept_frames=kept,
        active_spans=active_spans,
        minimum_systematic_duplicates=minimum_systematic_duplicates,
        systematic_duplicate_rate=systematic_duplicate_rate,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path)
    parser.add_argument("--active-play", type=Path)
    parser.add_argument("--frames-root", type=Path)
    parser.add_argument("--match-id")
    parser.add_argument("--fps", type=float)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--fail-on-timing-hold", action="store_true")
    args = parser.parse_args()

    jobs = []
    if args.frames_root:
        if not args.match_id or not args.fps:
            parser.error("--frames-root requires --match-id and --fps")
        for clip_dir in sorted(args.frames_root.glob("pt*")):
            frame_count = len(list(clip_dir.glob("f_*.jpg")))
            if frame_count:
                jobs.append(
                    (
                        clip_dir,
                        args.match_id,
                        clip_dir.name,
                        args.fps,
                        [[1.0, float(frame_count)]],
                    )
                )
    else:
        if not args.audit_root or not args.active_play:
            parser.error("provide --frames-root or both --audit-root and --active-play")
        active_play = json.loads(args.active_play.read_text())
        for key, decision in sorted(active_play.items()):
            match_id, clip = key.split("/", 1)
            jobs.append(
                (
                    args.audit_root / match_id / "audit_frames_native_1080" / clip,
                    match_id,
                    clip,
                    float(decision["fps"]),
                    decision.get("active_spans", []),
                )
            )
    if not jobs:
        parser.error("no point frame directories found")

    def run(job: tuple[Path, str, str, float, list[list[float]]]) -> CadenceResult:
        frames_dir, match_id, clip, fps, spans = job
        return audit_clip(
            frames_dir,
            match_id=match_id,
            clip=clip,
            fps=fps,
            active_spans=spans,
        )

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, jobs))
    held = [row for row in rows if row.decision == "timing_hold"]
    held_matches = sorted({row.match_id for row in held})
    payload = {
        "schema": "frame_cadence_audit_v1",
        "detector": MPDECIMATE,
        "long_hold_policy": long_hold_policy(),
        "points": len(rows),
        "timing_holds": len(held),
        "timing_hold_matches": held_matches,
        "rows": [row.as_dict() for row in rows],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"{len(rows)} points audited; {len(held)} timing holds across {len(held_matches)} matches"
    )
    for row in held:
        print(
            f"  {row.match_id}/{row.clip}: {len(row.active_duplicate_frames)}/"
            f"{row.active_frame_count} active frames repeated "
            f"({row.active_duplicate_rate:.1%})"
        )
    print(f"wrote {args.out}")
    if held and args.fail_on_timing_hold:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
