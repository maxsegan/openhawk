"""Hawk-Eye landmarks on our flight slots, and time-light flight-vs-landmark errors.

Question: on matches where ``hawkeye_labels/align.py`` placed Hawk-Eye strikes on our video,
how far is a flight (S6, best-effort arc, learned) from Hawk-Eye's measured bounce, net-crossing
and hit positions? Hawk-Eye has no timestamps; align.py's placement gives each landmark a frame,
which is used only to pick *which* bounce/net/hit of the slot a landmark belongs to. Positions
come from Hawk-Eye (line-call grade bounces). Labels are evaluation/training inputs only, never
inference inputs.

Tiers follow ``hawkeye_labels/validate.py``: ``firm`` (>= 4 inlier frames, median <= 15 px,
margin >= 0.1, flight fit <= 0.15 m, >= 2 track points within 3 frames), ``tentative`` (>= 2
inliers, median <= 30 px, margin >= 0.03); ``weak`` rows are dropped.

Library only; ``stage1.py`` uses it.
"""

from __future__ import annotations

import ast
import csv
from pathlib import Path

import numpy as np

NET_Y = 11.885
HIT_FRAMES = 4.0  # a contact this close to a slot end belongs to that end
BOUNCE_Z = 0.15  # a path point this low counts as ground contact


def _num(value: str, default: float = float("nan")) -> float:
    return float(value) if value not in ("", None) else default


def tier(row: dict) -> str:
    inl, med = _num(row["strike_inliers"], 0), _num(row["strike_median_px"])
    margin, fit = _num(row["strike_margin"]), _num(row["strike_fit_max_resid_m"])
    near = _num(row["inliers_within_3_frames"], 0)
    if not row["court_xyz_m"] or med != med:
        return "weak"
    if inl >= 4 and med <= 15 and margin >= 0.1 and fit <= 0.15 and near >= 2:
        return "firm"
    if inl >= 2 and med <= 30 and margin >= 0.03:
        return "tentative"
    return "weak"


def load_events(labels_dir: Path) -> dict[str, list[dict]]:
    """``{clip: [{type, frame, xyz, tier}]}`` from align.py's ``events.csv`` (weak dropped)."""
    path = labels_dir / "events.csv"
    out: dict[str, list[dict]] = {}
    if not path.is_file():
        return out
    with path.open() as handle:
        for row in csv.DictReader(handle):
            t = tier(row)
            if t == "weak":
                continue
            out.setdefault(row["clip"], []).append(
                {
                    "type": row["event_type"],
                    "frame": float(row["frame_float"]),
                    "xyz": np.asarray(ast.literal_eval(row["court_xyz_m"]), float),
                    "tier": t,
                }
            )
    return out


def attach(slot: dict, events: list[dict]) -> dict | None:
    """Landmarks belonging to one slot: bounces and net crossings strictly inside it, hits at
    its two ends. ``None`` when the slot has none."""
    start, end = slot["start"], slot["end"]
    found = {"bounce": [], "net": [], "hit_start": None, "hit_end": None}
    for e in events:
        if e["type"] == "bounce" and start + 1 < e["frame"] < end - 0.5:
            found["bounce"].append(e)
        elif e["type"] == "net" and start < e["frame"] < end:
            found["net"].append(e)
        elif e["type"] == "contact":
            if abs(e["frame"] - start) <= HIT_FRAMES:
                found["hit_start"] = e
            elif abs(e["frame"] - end) <= HIT_FRAMES:
                found["hit_end"] = e
    if not (found["bounce"] or found["net"] or found["hit_start"] or found["hit_end"]):
        return None
    return found


def path_errors(positions: np.ndarray, frames: np.ndarray, he: dict, fps: float) -> dict:
    """Errors (m) of one path (positions at ``frames``) against a slot's landmarks.

    - ``bounce_xy``: the path's ground contact (lowest point within +-0.25 s of the landmark's
      placed frame, if it comes within 0.15 m of the court) vs the Hawk-Eye bounce; a path that
      never comes down there gets the xy distance at the placed frame and ``bounce_missed``.
    - ``net_z`` / ``net_x``: the path where it crosses the net plane vs Hawk-Eye's net landmark.
    - ``hit``: path end vs the Hawk-Eye hit at that end (3D).
    - ``curve``: time-free distance from every landmark to the nearest path point.
    """
    positions = np.asarray(positions, float)
    frames = np.asarray(frames, float)
    out: dict = {"curve": []}
    if len(positions) < 2:
        return out
    for b in he["bounce"]:
        window = np.abs(frames - b["frame"]) <= 0.25 * fps
        idx = np.flatnonzero(window)
        if len(idx):
            k = idx[np.argmin(positions[idx, 2])]
            if positions[k, 2] <= BOUNCE_Z:
                out.setdefault("bounce_xy", []).append(
                    float(np.linalg.norm(positions[k, :2] - b["xyz"][:2]))
                )
                out.setdefault("bounce_missed", []).append(0)
                continue
        k = int(np.argmin(np.abs(frames - b["frame"])))
        out.setdefault("bounce_xy", []).append(
            float(np.linalg.norm(positions[k, :2] - b["xyz"][:2]))
        )
        out.setdefault("bounce_missed", []).append(1)
    y = positions[:, 1] - NET_Y
    cross = np.flatnonzero(np.sign(y[:-1]) != np.sign(y[1:]))
    for n in he["net"]:
        if len(cross):
            k = cross[np.argmin(np.abs(frames[cross] - n["frame"]))]
            w = y[k] / (y[k] - y[k + 1]) if y[k] != y[k + 1] else 0.0
            p = positions[k] + w * (positions[k + 1] - positions[k])
            out.setdefault("net_z", []).append(float(abs(p[2] - n["xyz"][2])))
            out.setdefault("net_x", []).append(float(abs(p[0] - n["xyz"][0])))
        else:
            out.setdefault("net_missed", []).append(1)
    for key, k in (("hit_start", 0), ("hit_end", -1)):
        if he[key] is not None:
            out.setdefault("hit", []).append(float(np.linalg.norm(positions[k] - he[key]["xyz"])))
    for e in he["bounce"] + he["net"] + [h for h in (he["hit_start"], he["hit_end"]) if h]:
        out["curve"].append(float(np.min(np.linalg.norm(positions - e["xyz"], axis=1))))
    return out


def summarise(rows: list[dict]) -> dict:
    """Median / p90 per error kind over all landmarks of ``rows``; counts alongside."""
    out = {"slots": len(rows)}
    for key in ("bounce_xy", "net_z", "net_x", "hit", "curve"):
        values = np.array([v for r in rows for v in r.get(key, [])])
        if len(values):
            out[key] = {
                "n": int(len(values)),
                "median": round(float(np.median(values)), 3),
                "p90": round(float(np.percentile(values, 90)), 3),
                "share_over_1m": round(float(np.mean(values > 1.0)), 3),
            }
    for key in ("bounce_missed", "net_missed"):
        values = [v for r in rows for v in r.get(key, [])]
        if values:
            out[key] = int(sum(values))
    return out


def landmark_count(he: dict) -> int:
    return len(he["bounce"]) + len(he["net"]) + bool(he["hit_start"]) + bool(he["hit_end"])
