"""Fill composed-track frames that have no measured row with an agreeing real candidate.

The composed S4 track follows its coarse guide on nearly every row.  Where the guide
interpolated through a short gap, the row is a *derived* estimate (the event stage and
S6 treat it as absent); where the tracker emitted nothing, the frame is absent.  The
ball-r2 lane measured both right after contacts and bounces, and found that a raw
detector candidate (sliding / far-native / branched-crop streams) very often sits within
a few native px of where the track says the ball is.  This post-process adopts such a
candidate, and nothing else:

- ``promote``: a derived row whose position agrees (<= ``radius_px``) with a real
  candidate is replaced by that candidate's own position and sources;
- ``fill``: an absent frame inside a gap of at most ``max_gap`` frames, bracketed by
  measured rows, gets the candidate nearest to the gap's linear interpolation or to the
  preceding side's constant-velocity extrapolation, when within ``radius_px`` and
  supported by at least ``fill_min_streams`` candidate streams agreeing within
  ``agreement_px``.

Measured rows are never moved or removed, so presence cannot fall and no fitted or
interpolated position is ever written as an observation: every written position is a
detector output.  Default off (``TENNIS_BALL_GAP_CANDIDATES``); ball-r2 REPORT.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from cv.pipeline import automatic_ball_track

SWITCH = "TENNIS_BALL_GAP_CANDIDATES"
TOKEN = "gap_candidate"
PRE_GAP_CANDIDATES_NAME = "ball_track_joint_native1080_pre_gap_candidates_v1.csv"
REPORT_NAME = "ball_gap_candidates_v1.json"
CANDIDATE_STREAMS = (
    ("ball_candidates_wasb_native1080_sliding_k5_v1.csv", "sliding_wasb"),
    ("ball_candidates_tracknetv2_native1080_sliding_k5_v1.csv", "sliding_tracknetv2"),
    ("ball_candidates_wasb_native1080_far_native_v1.csv", "far_native_wasb"),
    ("ball_candidates_tracknetv2_native1080_far_native_v1.csv", "far_native_tracknetv2"),
    ("ball_candidates_wasb_native1080_branched_crop_v2.csv", "branched_crop_wasb"),
    ("ball_candidates_tracknetv2_native1080_branched_crop_v2.csv", "branched_crop_tracknetv2"),
)


@dataclass(frozen=True)
class GapCandidateConfig:
    promote: bool = True
    fill: bool = True
    radius_px: float = 6.0
    max_gap: int = 4
    fill_min_streams: int = 2
    agreement_px: float = 4.0
    #: Bracketing measured rows must move at least this many native px per frame. 0 = off.
    #: Static locks (a shoe, a glint) are where an adopted candidate inherits a wrong object.
    min_motion_px: float = 1.5


def enabled() -> bool:
    return os.environ.get(SWITCH, "off") == "on"


def load_candidates(root: Path) -> dict[tuple[str, int], list[tuple[float, float, float, str]]]:
    """(clip, frame) -> [(x_native, y_native, score, stream)] over the streams present."""
    out: dict[tuple[str, int], list] = defaultdict(list)
    for name, stream in CANDIDATE_STREAMS:
        path = root / name
        if not path.is_file():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                x, y = float(row["x_native"]), float(row["y_native"])
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                frame = automatic_ball_track.native_frame(row["frame"])
                out[(row["clip"], frame)].append((x, y, float(row.get("score") or 0.0), stream))
    return out


def _streams_agreeing(cands: list, point: tuple[float, float], agreement: float) -> set[str]:
    return {c[3] for c in cands if math.hypot(c[0] - point[0], c[1] - point[1]) <= agreement}


def _nearest(cands: list, targets: list[tuple[float, float]], radius: float):
    best = None
    for c in cands:
        d = min(math.hypot(c[0] - t[0], c[1] - t[1]) for t in targets)
        if d <= radius and (best is None or d < best[0]):
            best = (d, c)
    return best


def _local_speed(measured: dict[int, tuple[float, float]], frame: int, reach: int = 3):
    """px/frame between the nearest measured rows around ``frame`` (one side if needed)."""
    before = [f for f in range(frame - 1, frame - reach - 1, -1) if f in measured]
    after = [f for f in range(frame + 1, frame + reach + 1) if f in measured]
    pair = (before[0], after[0]) if before and after else None
    if pair is None:
        side = before if len(before) >= 2 else after if len(after) >= 2 else None
        if side is None:
            return None
        pair = tuple(sorted(side[:2]))
    a, b = pair
    return math.hypot(measured[b][0] - measured[a][0], measured[b][1] - measured[a][1]) / (b - a)


def _moving(measured, frame: int, config: GapCandidateConfig) -> bool:
    if config.min_motion_px <= 0:
        return True
    speed = _local_speed(measured, frame)
    return speed is not None and speed >= config.min_motion_px


def _row(template: dict, clip: str, frame: int, cand: tuple, kind: str, streams: set[str]) -> dict:
    x, y, score, stream = cand
    values = {
        "clip": clip,
        "frame": f"f_{frame:04d}.jpg",
        "x": x / 2.0,
        "y": y / 2.0,
        "x_native": x,
        "y_native": y,
        "track_id": 0,
        "score": score,
        "rank": 0,
        "sources": "+".join([f"{TOKEN}:{kind}", stream, *sorted(streams - {stream})]),
        "confidence": score,
        "detector_support": len(streams),
    }
    return {key: values.get(key, "") for key in template}


def complete_clip(
    rows: list[dict],
    status: dict[int, str],
    candidates: dict,
    clip: str,
    config: GapCandidateConfig,
) -> tuple[list[dict], dict]:
    """One clip's rows with promoted/filled frames; ``status`` maps frame -> visible/derived."""
    by_frame = {automatic_ball_track.native_frame(r["frame"]): r for r in rows}
    template = rows[0]
    measured = {
        f: (float(r["x_native"]), float(r["y_native"]))
        for f, r in by_frame.items()
        if status.get(f) == automatic_ball_track.VISIBLE
    }
    counts = {"promoted": 0, "filled": 0, "derived_kept": 0}
    out = dict(by_frame)
    if config.promote:
        for f, r in by_frame.items():
            if status.get(f) != automatic_ball_track.DERIVED:
                continue
            if not _moving(measured, f, config):
                counts["derived_kept"] += 1
                continue
            cands = candidates.get((clip, f), [])
            here = (float(r["x_native"]), float(r["y_native"]))
            hit = _nearest(cands, [here], config.radius_px)
            if hit is None:
                counts["derived_kept"] += 1
                continue
            streams = _streams_agreeing(cands, hit[1][:2], config.agreement_px)
            out[f] = _row(template, clip, f, hit[1], "promote", streams)
            counts["promoted"] += 1
    if config.fill and measured:
        frames = sorted(measured)
        for a, b in zip(frames, frames[1:]):
            gap = b - a - 1
            if gap < 1 or gap > config.max_gap:
                continue
            pa, pb = measured[a], measured[b]
            if (
                config.min_motion_px > 0
                and math.hypot(pb[0] - pa[0], pb[1] - pa[1]) / (b - a) < config.min_motion_px
            ):
                continue
            velocity = None
            if a - 1 in measured:
                velocity = (pa[0] - measured[a - 1][0], pa[1] - measured[a - 1][1])
            for f in range(a + 1, b):
                if f in by_frame:
                    continue  # a derived row: promoted above or left as it was
                w = (f - a) / (b - a)
                targets = [(pa[0] + w * (pb[0] - pa[0]), pa[1] + w * (pb[1] - pa[1]))]
                if velocity is not None:
                    k = f - a
                    targets.append((pa[0] + k * velocity[0], pa[1] + k * velocity[1]))
                cands = candidates.get((clip, f), [])
                hit = _nearest(cands, targets, config.radius_px)
                if hit is None:
                    continue
                streams = _streams_agreeing(cands, hit[1][:2], config.agreement_px)
                if len(streams) < config.fill_min_streams:
                    continue
                out[f] = _row(template, clip, f, hit[1], "fill", streams)
                counts["filled"] += 1
    return [out[f] for f in sorted(out)], counts


def complete_track(
    track: Path, candidate_root: Path, output: Path, config: GapCandidateConfig
) -> dict:
    """File form; keeps the track's columns and its coordinate sidecar (guide chain)."""
    track = Path(track)
    statuses: dict[str, dict[int, str]] = {
        clip: {r["frame"]: r["status"] for r in rows}
        for clip, rows in automatic_ball_track.broadcast_ball_rows(track).items()
    }
    with track.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        by_clip: dict[str, list[dict]] = defaultdict(list)
        for row in reader:
            by_clip[row["clip"]].append(row)
    candidates = load_candidates(Path(candidate_root))
    totals = {"promoted": 0, "filled": 0, "derived_kept": 0}
    written = []
    for clip in sorted(by_clip):
        rows, counts = complete_clip(
            by_clip[clip], statuses.get(clip, {}), candidates, clip, config
        )
        written.extend(rows)
        for key, value in counts.items():
            totals[key] += value
    output = Path(output)
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(written)
    sidecar = Path(f"{track}.coordinates.json")
    if track != output:
        shutil.copyfile(sidecar, Path(f"{output}.coordinates.json"))
    tmp.replace(output)
    return {"config": asdict(config), "rows_in": sum(map(len, by_clip.values())), **totals}


def apply_in_place(match_root: Path, candidate_root: Path, config: GapCandidateConfig) -> dict:
    """Composition hook: keep the pre-pass track beside the consumed one, then complete it."""
    consumed = Path(match_root) / automatic_ball_track.CURRENT_TRACK_NAME
    pre = Path(match_root) / PRE_GAP_CANDIDATES_NAME
    shutil.copyfile(consumed, pre)
    shutil.copyfile(Path(f"{consumed}.coordinates.json"), Path(f"{pre}.coordinates.json"))
    report = complete_track(pre, candidate_root, consumed, config)
    (Path(match_root) / REPORT_NAME).write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--no-fill", action="store_true")
    parser.add_argument("--radius-px", type=float, default=GapCandidateConfig.radius_px)
    parser.add_argument("--max-gap", type=int, default=GapCandidateConfig.max_gap)
    parser.add_argument("--fill-min-streams", type=int, default=GapCandidateConfig.fill_min_streams)
    args = parser.parse_args()
    config = GapCandidateConfig(
        promote=not args.no_promote,
        fill=not args.no_fill,
        radius_px=args.radius_px,
        max_gap=args.max_gap,
        fill_min_streams=args.fill_min_streams,
    )
    print(json.dumps(complete_track(args.track, args.candidate_root, args.output, config)))


if __name__ == "__main__":
    main()
