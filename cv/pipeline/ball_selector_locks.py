"""Drop candidate chains the ball track must not follow: shoes and static objects.

Default off (``TENNIS_BALL_SELECTOR_LOCKS``). The automatic lock stream sits on a wrong
object while the real ball is a separate candidate (al-recovery-20261028: 17 L1 AL losses).
Two kinds recur:

* ``foot``: a chain that stays in one player's foot region, the bottom of the person box,
  for ``FOOT_MIN_RUN`` frames. That is the far player's neon shoe while the near player strikes
  (source07, source16). It uses torso_lock's chain machinery on a foot box instead of the torso,
  and keeps a chain whose two ends join an outside candidate at ball speed (a real ball
  bouncing at the feet).
* ``static``: a chain that stays put for ``STATIC_MIN_SECONDS`` once camera motion is
  removed through the per-frame court homographies, or stays put in raw image coordinates
  (a graphic while the camera pans). That is a court mark, the net strap or a shot clock while
  the real ball is out of view. Chains touching a widened person box are left alone; the
  toss and the bounce before a serve are near-static and sit there.

Like torso_lock, the filter writes copies of the candidate streams without those chains, and
the caller re-decodes the lock from them; the other blobs are left for the tracker. Every
dropped chain is reported (clip, rule, frames, centre) so a run can be reviewed.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np

from cv.pipeline.torso_lock import (
    LINK_PX,
    _inside,
    _joined_both_ends,
    load_torso_boxes,
    torso_chains,
)

SWITCH = "TENNIS_BALL_SELECTOR_LOCKS"
RULES = ("foot", "static")
SCHEMA = "ball_selector_locks_v1"

# Foot region: the bottom FOOT_TOP of the person box, widened by FOOT_WIDEN of its width on
# each side and extended FOOT_BELOW of its height under it (shoe and shadow).
FOOT_TOP = 0.22
FOOT_WIDEN = 0.15
FOOT_BELOW = 0.06
FOOT_MIN_RUN = 6

# A static chain: consecutive-frame steps of at most STATIC_STEP_PX after camera motion is
# removed, a total spread of at most STATIC_SPREAD_PX, for at least STATIC_MIN_SECONDS (and
# STATIC_MIN_FRAMES). A ball in play never holds still that long outside a player's reach.
STATIC_STEP_PX = 4.0
STATIC_SPREAD_PX = 10.0
STATIC_MIN_SECONDS = 0.4
STATIC_MIN_FRAMES = 8
# The person box widened for the static exclusion: half a width each side, 1.2 heights above
# (the toss), 0.3 below (the bounce before a serve).
PERSON_WIDEN = 0.5
PERSON_ABOVE = 1.2
PERSON_BELOW = 0.3

Box = tuple[float, float, float, float]


def enabled_rules() -> frozenset[str]:
    """Rules named by the switch: ``off`` (default), ``on`` (all) or a comma list."""

    value = os.environ.get(SWITCH, "off").strip().lower()
    if value in ("", "off", "0"):
        return frozenset()
    if value in ("on", "1", "all"):
        return frozenset(RULES)
    rules = frozenset(part.strip() for part in value.split(",") if part.strip())
    unknown = rules - set(RULES)
    if unknown:
        raise ValueError(f"{SWITCH}: unknown rules {sorted(unknown)}")
    return rules


def foot_box(box: Box) -> Box:
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    return (
        x0 - FOOT_WIDEN * width,
        y1 - FOOT_TOP * height,
        x1 + FOOT_WIDEN * width,
        y1 + FOOT_BELOW * height,
    )


def person_reach(box: Box) -> Box:
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    return (
        x0 - PERSON_WIDEN * width,
        y0 - PERSON_ABOVE * height,
        x1 + PERSON_WIDEN * width,
        y1 + PERSON_BELOW * height,
    )


def foot_chain_mask(
    frames: list[int],
    points: list[tuple[float, float]],
    boxes_by_frame: dict[int, list[Box]],
    *,
    min_run: int = FOOT_MIN_RUN,
    link_px: float = LINK_PX,
) -> tuple[list[bool], list[list[int]]]:
    """True where a candidate belongs to a persistent foot chain; also the chains dropped."""

    mask = [False] * len(points)
    outside: dict[int, list[tuple[float, float]]] = {}
    for frame, point in zip(frames, points, strict=True):
        if not any(_inside(point, foot_box(box)) for box in boxes_by_frame.get(int(frame), ())):
            outside.setdefault(int(frame), []).append(point)
    dropped = []
    for members, _ in torso_chains(
        frames, points, boxes_by_frame, link_px=link_px, region=foot_box
    ):
        if len({int(frames[index]) for index in members}) < min_run:
            continue
        if _joined_both_ends(members, frames, points, outside):
            continue
        for index in members:
            mask[index] = True
        dropped.append(members)
    return mask, dropped


def _warp(h_from: np.ndarray | None, h_to: np.ndarray | None, point: tuple[float, float]):
    """Image point of frame ``from`` in frame ``to``'s image, through the court plane."""

    if h_from is None or h_to is None:
        return point
    value = np.linalg.inv(h_to) @ h_from @ np.asarray([point[0], point[1], 1.0])
    if abs(value[2]) < 1e-12:
        return point
    return float(value[0] / value[2]), float(value[1] / value[2])


def static_chain_mask(
    frames: list[int],
    points: list[tuple[float, float]],
    boxes_by_frame: dict[int, list[Box]],
    fps: float,
    homographies: dict[int, np.ndarray] | None = None,
    *,
    step_px: float = STATIC_STEP_PX,
    spread_px: float = STATIC_SPREAD_PX,
    min_seconds: float = STATIC_MIN_SECONDS,
    min_frames: int = STATIC_MIN_FRAMES,
) -> tuple[list[bool], list[list[int]]]:
    """True where a candidate belongs to a static chain outside every player's reach.

    Run once with camera compensation (``homographies``: frame -> image-to-court H) and once
    in raw image coordinates; a chain static in either is dropped.
    """

    min_run = max(min_frames, math.ceil(min_seconds * fps))
    count = len(points)
    reach = [
        any(_inside(point, person_reach(box)) for box in boxes_by_frame.get(int(frame), ()))
        for frame, point in zip(frames, points, strict=True)
    ]
    by_frame: dict[int, list[int]] = {}
    for index, frame in enumerate(frames):
        if not reach[index]:
            by_frame.setdefault(int(frame), []).append(index)
    mask = [False] * count
    dropped: list[list[int]] = []
    for compensated in (True, False):
        if compensated and not homographies:
            continue
        parent = list(range(count))

        def find(item: int) -> int:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        for frame, members in by_frame.items():
            following = by_frame.get(frame + 1)
            if not following:
                continue
            h_prev = homographies.get(frame) if compensated else None
            h_next = homographies.get(frame + 1) if compensated else None
            for left in members:
                x, y = _warp(h_prev, h_next, points[left])
                for right in following:
                    ox, oy = points[right]
                    if (ox - x) ** 2 + (oy - y) ** 2 <= step_px**2:
                        a, b = find(left), find(right)
                        if a != b:
                            parent[b] = a
        groups: dict[int, list[int]] = {}
        for members in by_frame.values():
            for index in members:
                groups.setdefault(find(index), []).append(index)
        for members in groups.values():
            distinct = sorted({int(frames[index]) for index in members})
            if len(distinct) < min_run:
                continue
            reference = distinct[0]
            h_ref = homographies.get(reference) if compensated else None
            placed = [
                _warp(
                    homographies.get(int(frames[index])) if compensated else None,
                    h_ref,
                    points[index],
                )
                for index in members
            ]
            cx = float(np.median([p[0] for p in placed]))
            cy = float(np.median([p[1] for p in placed]))
            if max(math.hypot(px - cx, py - cy) for px, py in placed) > spread_px:
                continue
            if all(mask[index] for index in members):
                continue
            for index in members:
                mask[index] = True
            dropped.append(sorted(members, key=lambda index: (frames[index], index)))
    return mask, dropped


def load_homographies(path: Path | None) -> dict[str, dict[int, np.ndarray]]:
    """Per clip and frame image-to-court homographies (court_H_per_frame_v1.npz)."""

    if path is None or not Path(path).is_file():
        return {}
    data = np.load(path, allow_pickle=False)
    out: dict[str, dict[int, np.ndarray]] = {}
    for clip, frame, homography in zip(data["clips"], data["frames"], data["H"], strict=True):
        value = np.asarray(homography, dtype=float)
        if value.shape == (3, 3) and np.isfinite(value).all():
            out.setdefault(str(clip), {})[int(frame)] = value
    return out


def _frame_number(value: str) -> int:
    return int("".join(ch for ch in str(value) if ch.isdigit()))


def filter_candidate_streams(
    match_dir: Path,
    names: list[str],
    boxes_path: Path,
    output: Path,
    *,
    fps: float,
    rules: frozenset[str],
    homographies_path: Path | None = None,
) -> dict:
    """Write every named stream to ``output`` without its foot/static chains.

    Masks are computed on the pooled candidates of each clip. Coordinate sidecars are copied.
    Returns the report: rows dropped per stream and every dropped chain.
    """

    unknown = set(rules) - set(RULES)
    if unknown:
        raise ValueError(f"unknown selector rules {sorted(unknown)}")
    boxes = load_torso_boxes(boxes_path)
    homographies = load_homographies(homographies_path) if "static" in rules else {}
    tables: dict[str, tuple[list[str], list[dict]]] = {}
    for name in names:
        with (Path(match_dir) / name).open(newline="") as handle:
            reader = csv.DictReader(handle)
            tables[name] = (list(reader.fieldnames or []), list(reader))
    by_clip: dict[str, list[tuple[str, int]]] = {}
    for name, (_, rows) in tables.items():
        for index, row in enumerate(rows):
            by_clip.setdefault(row["clip"], []).append((name, index))
    drop: set[tuple[str, int]] = set()
    chains = []
    for clip, members in sorted(by_clip.items()):
        rows = [tables[name][1][index] for name, index in members]
        frames = [_frame_number(row["frame"]) for row in rows]
        points = [(float(row["x_native"]), float(row["y_native"])) for row in rows]
        clip_boxes = boxes.get(clip, {})
        found: list[tuple[str, list[int]]] = []
        if "foot" in rules:
            _, foot = foot_chain_mask(frames, points, clip_boxes)
            found.extend(("foot", chain) for chain in foot)
        if "static" in rules:
            _, static = static_chain_mask(
                frames, points, clip_boxes, fps, homographies.get(clip) or None
            )
            found.extend(("static", chain) for chain in static)
        for rule, chain in found:
            drop.update(members[index] for index in chain)
            chain_frames = sorted({frames[index] for index in chain})
            chains.append(
                {
                    "clip": clip,
                    "rule": rule,
                    "first_frame": chain_frames[0],
                    "last_frame": chain_frames[-1],
                    "frames": len(chain_frames),
                    "rows": len(chain),
                    "x": round(float(np.median([points[index][0] for index in chain])), 1),
                    "y": round(float(np.median([points[index][1] for index in chain])), 1),
                    "points": {
                        str(frames[index]): [round(points[index][0], 1), round(points[index][1], 1)]
                        for index in chain
                    },
                }
            )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dropped = {}
    for name, (fields, rows) in tables.items():
        with (output / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row for index, row in enumerate(rows) if (name, index) not in drop)
        sidecar = Path(match_dir) / f"{name}.coordinates.json"
        if sidecar.is_file():
            (output / sidecar.name).write_bytes(sidecar.read_bytes())
        dropped[name] = sum(1 for member in drop if member[0] == name)
    return {
        "schema": SCHEMA,
        "rules": sorted(rules),
        "params": params(),
        "dropped_rows": dropped,
        "chains": chains,
    }


def params() -> dict:
    return {
        "foot": {
            "top": FOOT_TOP,
            "widen": FOOT_WIDEN,
            "below": FOOT_BELOW,
            "min_run": FOOT_MIN_RUN,
            "link_px": LINK_PX,
        },
        "static": {
            "step_px": STATIC_STEP_PX,
            "spread_px": STATIC_SPREAD_PX,
            "min_seconds": STATIC_MIN_SECONDS,
            "min_frames": STATIC_MIN_FRAMES,
            "person_widen": PERSON_WIDEN,
            "person_above": PERSON_ABOVE,
            "person_below": PERSON_BELOW,
        },
    }


def drop_rows_on_chains(track_path: Path, report: dict, radius_px: float = 8.0) -> int:
    """Remove consumed-track rows that sit on a dropped chain point (gap restore re-entry).

    The torso-lock gap restore copies rows of a tracker run on the unfiltered pool, which can
    follow the shoe the selector removed. A row within ``radius_px`` of a dropped chain point
    on its frame is removed. Returns the number removed.
    """

    points: dict[tuple[str, int], list[tuple[float, float]]] = {}
    for chain in report.get("chains", ()):
        for frame, (x, y) in chain["points"].items():
            points.setdefault((chain["clip"], int(frame)), []).append((x, y))
    if not points:
        return 0
    with Path(track_path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    kept = []
    for row in rows:
        near = points.get((row["clip"], _frame_number(row["frame"])), ())
        x, y = float(row["x_native"]), float(row["y_native"])
        if any((x - px) ** 2 + (y - py) ** 2 <= radius_px**2 for px, py in near):
            continue
        kept.append(row)
    removed = len(rows) - len(kept)
    if removed:
        with Path(track_path).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
    return removed
