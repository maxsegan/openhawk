"""Shared inputs for the swing-spin lane (development data only).

Inputs are read-only: the racket-tracking lane's re-cut contact windows and detections
(``TRACKING``), round one's harvest and racket solutions (``ROUND_ONE``) and published
production pose and stage archives (``PRODUCTION``). Hawk-Eye (``HAWKEYE``) is read for scoring
only, through ``he_truth``. Outputs go to ``ARTIFACTS``.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
# overridable so the same code runs from copies on a borrowed box
PRODUCTION = Path(
    os.environ.get("SWING_PRODUCTION", "data/runs/production")
)
ARTIFACTS = DATA / "processed" / "swing-spin-20261012"
TRACKING = DATA / "processed" / "racket-tracking-20261012"
ROUND_ONE = DATA / "processed" / "racket-impact-20261012"
V2 = DATA / "processed" / "racket-impact-v2-20261012"
HAWKEYE = Path(os.environ.get("SWING_HAWKEYE", "data/external/ryurko-hawkeye"))
HE_LABELS = ROUND_ONE / "he_labels_all"
REPO = Path(__file__).resolve().parents[3]

# COCO-17 indices of the published 3D pose
SHOULDER = {"left": 5, "right": 6}
WRIST = {"left": 9, "right": 10}
HIPS = (11, 12)


def code_identity() -> dict:
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--", "cv/experiments/swing_spin"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"commit": head, "dirty": bool(dirty)}


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).open()]


def key(attempt: str, frame: float) -> tuple[str, float]:
    return attempt, round(float(frame), 2)


@lru_cache(maxsize=4)
def harvest_rows(name: str) -> dict:
    """Round one's harvest rows (``contacts_prod`` / ``contacts_hepose``) by (attempt, frame)."""
    out = {}
    path = ROUND_ONE / f"{name}.jsonl"
    if not path.is_file():
        path = V2 / f"{name}.jsonl"  # contacts_he_v2: v2's harvest of the 23 dry-run-4 matches
    if not path.is_file():
        return out
    for line in path.open():
        r = json.loads(line)
        out[key(r["attempt"], r["frame"])] = r
    return out


def solved_rows(name: str, wanted: set | None = None) -> dict:
    out = {}
    for line in (ROUND_ONE / f"{name}.jsonl").open():
        r = json.loads(line)
        k = key(r["attempt"], r["frame"])
        if wanted is None or k in wanted:
            out[k] = r
    return out


def contact_sets() -> dict[str, list[dict]]:
    """The two recut sets with racket detections: ``dev`` (300) and ``he`` (202 + gap cases)."""
    dev = jsonl(TRACKING / "recut" / "meta.jsonl")
    he = [m for m in jsonl(TRACKING / "recut_timing" / "meta.jsonl") if m.get("group") == "he"]
    for m in dev:
        m["set"] = "dev"
        m["recut"] = str(TRACKING / "recut")
        m["dets"] = str(TRACKING / "survey")
    for m in he:
        m["set"] = "he"
        m["recut"] = str(TRACKING / "recut_timing")
        m["dets"] = str(TRACKING / "survey_timing")
    return {"dev": dev, "he": he}


# ----------------------------------------------------------------------------- Hawk-Eye
def _pbp(he_match: str) -> dict:
    out = defaultdict(list)
    path = HAWKEYE / "play_by_play" / f"{he_match}_pbp.csv"
    for row in csv.DictReader(path.open()):
        out[row["point_ID"]].append(row)
    return out


def _float(text) -> float | None:
    try:
        value = float(str(text).split()[0])
    except (ValueError, IndexError):
        return None
    return value


@lru_cache(maxsize=64)
def he_match_strikes(match: str) -> list[dict]:
    """Hawk-Eye strikes aligned to our clips (labels) with the play-by-play facts per strike.

    Per strike: clip, contact frame, tier, strike index, whether it is the point's last strike,
    its measured spin (rpm, unsigned; last strike only), the serve type (serves), the last
    stroke's type and hand (last strike only) and the hitter (server on odd strike indices).
    The play-by-play has one row per serve attempt; the trajectory belongs to the point's
    final serve, so the row with the highest ``serve_num`` is used.
    """
    from cv.experiments.pixel_to_flight.he_truth import tier

    folder = HE_LABELS / match
    if not (folder / "summary.json").is_file():
        return []
    he_match = json.loads((folder / "summary.json").read_text())["hawkeye_match_id"]
    pbp = _pbp(he_match)
    last_index = defaultdict(int)
    traj = HAWKEYE / "ball_trajectory" / f"{he_match}_ball_trajectory.csv"
    for row in csv.DictReader(traj.open()):
        try:
            last_index[row["point_ID"]] = max(
                last_index[row["point_ID"]], int(float(row["strike_index"]))
            )
        except ValueError:
            continue
    groups = defaultdict(dict)
    for row in csv.DictReader((folder / "events.csv").open()):
        k = (row["clip"], row["hawkeye_point_id"], int(row["strike_index"]))
        groups[k].setdefault(row["event_type"], row)
    out = []
    for (clip, point, index), ev in groups.items():
        if "contact" not in ev:
            continue
        rows = pbp.get(point) or []
        p = max(rows, key=lambda r: int(r["serve_num"])) if rows else {}
        is_last = index == last_index.get(point)
        server = p.get("server_id")
        returner = p.get("returner_id")
        item = {
            "clip": clip,
            "point": point,
            "strike_index": index,
            "frame": float(ev["contact"]["frame_float"]),
            "tier": tier(ev["contact"]),
            "is_last": is_last,
            "hitter": server if index % 2 == 1 else returner,
            "serve_type": p.get("serve_type") if index == 1 else None,
            "spin_rpm": _float(p.get("spin_rpm")) if is_last else None,
            "last_stroke_type": p.get("last_stroke_type") if is_last else None,
            "last_hand": p.get("last_hand") if is_last else None,
            "serve_speed_kph": _float(p.get("serve_speed_kph")) if index == 1 else None,
        }
        for name in ("contact", "bounce", "net"):
            if name in ev and ev[name]["court_xyz_m"]:
                item[name] = json.loads(ev[name]["court_xyz_m"])
        out.append(item)
    return out


def he_strike_for(match: str, attempt: str, frame: float, max_frames: float = 3.0) -> dict | None:
    clip = attempt.rsplit("__", 1)[-1]
    cands = [s for s in he_match_strikes(match) if s["clip"] == clip]
    if not cands:
        return None
    best = min(cands, key=lambda s: abs(s["frame"] - frame))
    return best if abs(best["frame"] - frame) <= max_frames else None


def dominant_hands(rows: list[dict]) -> dict:
    """Dominant hand per Hawk-Eye hitter: the hand nearest the ball at that player's serves."""
    votes = defaultdict(Counter)
    for r in rows:
        if r.get("stroke") == "serve" and r.get("he_hitter") and r.get("hand"):
            votes[r["he_hitter"]][r["hand"]] += 1
    return {p: v.most_common(1)[0][0] for p, v in votes.items()}


def ground_stroke(xyz, side: str, hips: np.ndarray | None, dominant: str | None) -> str:
    """Forehand when the ball is on the dominant-hand side of the hips (v2's rule)."""
    if dominant is None or hips is None or not np.isfinite(hips).all():
        return "groundstroke"
    facing = 1.0 if side == "near" else -1.0
    right = (float(xyz[0]) - float(hips[0])) * facing > 0
    return "forehand" if right == (dominant == "right") else "backhand"
