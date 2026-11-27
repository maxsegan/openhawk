"""Harvest contacts between two validated flights from published matches (read-only).

Question (racket-impact lane, step 1): what do the fitted incoming and outgoing ball states at
each racket contact look like, together with the hitter's fitted 3D skeleton?

For every published match, every portal document's contacts are kept when the flight that ends
there and the flight that starts there are both accepted by the document AND confirmed in
``MATCH_RESULT.json`` (same attempt, same start/end frame). Serves are kept when the outgoing
flight is confirmed (no incoming flight: the toss is treated as at rest). Each record holds the
fitted contact position, velocities in/out, the free-flight fitted spin at the end of the
incoming flight and the start of the outgoing one, the bounces in the incoming flight, and the
hitter's skeleton (17 COCO joints, court metres) on native frames contact-4..contact+4.

    python -m cv.experiments.racket_impact.harvest --root data/runs/production \\
        --runs $TENNIS_DATA_ROOT/processed/production-20261005/runs --out contacts_prod.jsonl
    python -m cv.experiments.racket_impact.harvest --root data/runs/dryrun \\
        --matches HELDOUT_JSON --out contacts_he.jsonl      # Hawk-Eye held-out (no pose)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

POSE_HALF_WINDOW = 4
SPIN_BOUND = 6.0  # fitter bound on each spin component, hundreds of rad/s
SPIN_DECAY_PER_M = None  # set lazily from the fitter's flight constants


def spin_decay_per_metre() -> float:
    global SPIN_DECAY_PER_M
    if SPIN_DECAY_PER_M is None:
        from cv.experiments.connected_shooting.fast_flight import SPIN_DECAY

        SPIN_DECAY_PER_M = float(SPIN_DECAY)
    return SPIN_DECAY_PER_M


def spin_basis(velocity) -> np.ndarray:
    """Rows: topspin, sidespin, rifle axes of ``physics_events.spin_vector``."""
    travel = np.asarray(velocity, float) / np.linalg.norm(velocity)
    top = np.cross([0.0, 0.0, 1.0], travel)
    top = top / np.linalg.norm(top) if np.linalg.norm(top) > 1e-6 else np.array([1.0, 0, 0])
    side = np.cross(travel, top)
    side = side / np.linalg.norm(side)
    return np.vstack([top, side, travel])


def path_length(points) -> float:
    pts = np.asarray(points, float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0


def fit_flights(result: dict) -> list[dict] | None:
    """Per flight of a fit result: launch velocity, free-flight spin (court vector and
    [top, side, rifle] components), components at their bound, and the spin arriving at the
    flight's end (after its last bounce, decayed along the path as the fitter integrates it)."""
    try:
        params = np.asarray(result["parameters"], float)
        dense = result["measurement"]["dense_flights"]
    except (KeyError, TypeError):
        return None
    count = len(dense)
    if len(params) < 3 + 6 * count:
        return None
    decay = spin_decay_per_metre()
    out = []
    for k, flight in enumerate(dense):
        v0 = params[3 + 3 * k : 6 + 3 * k]
        comps = params[3 + 3 * count + 3 * k : 6 + 3 * count + 3 * k]
        if not np.allclose(v0, flight["velocities"][0], atol=0.05):
            return None  # unexpected parameter layout
        w0 = 100.0 * comps @ spin_basis(v0)
        positions = np.asarray(flight["positions"], float)
        w_end = w0
        tail = positions
        if flight.get("bounces"):
            last = flight["bounces"][-1]
            w_end = np.asarray(last["w_out"], float)
            bx = np.asarray(last["x"], float)
            start = int(np.argmin(np.linalg.norm(positions - bx, axis=1)))
            tail = positions[start:]
        w_end = w_end * math.exp(decay * path_length(tail))
        out.append(
            {
                "start_frame": flight["start_frame"],
                "end_frame": flight["end_frame"],
                "v0": v0.tolist(),
                "w0": w0.tolist(),
                "spin_tsr": (100.0 * comps).tolist(),
                "at_bound": [bool(abs(c) >= SPIN_BOUND - 1e-3) for c in comps],
                "w_end": w_end.tolist(),
                "v_end": flight["velocities"][-1],
                "bounces": len(flight.get("bounces") or []),
            }
        )
    return out


def attach_spins(match_dir: Path, match_id: str, rows: list[dict], members: set[str]) -> None:
    """Extract the needed fit results from the match's s6_stages archive and attach spins."""
    tarball = match_dir / "archive/s6_stages.tar.zst"
    if not members or not tarball.exists():
        return
    tmp = Path(tempfile.mkdtemp(prefix="racket_", dir=TMP_ROOT))
    try:
        listing = tmp / "members.txt"
        listing.write_text("\n".join(sorted(members)) + "\n")
        cmd = f"zstd --long=31 -dc {tarball} | tar -x -C {tmp} -T {listing} 2>/dev/null; true"
        subprocess.run(cmd, shell=True, check=False)
        cache: dict[str, list | None] = {}
        for row in rows:
            member = row.pop("_result_member", None)
            if member is None:
                continue
            if member not in cache:
                try:
                    cache[member] = fit_flights(json.load(open(tmp / member)))
                except (OSError, json.JSONDecodeError):
                    cache[member] = None
            flights = cache[member]
            if not flights:
                continue
            match_out = [f for f in flights if abs(f["start_frame"] - row["out_flight"][0]) < 0.02]
            if match_out:
                row["fit_out"] = match_out[0]
            if row.get("in_flight"):
                match_in = [f for f in flights if abs(f["end_frame"] - row["frame"]) < 0.02]
                if match_in:
                    row["fit_in"] = match_in[0]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def confirmed_flights(match_result: dict) -> set[tuple[str, float, float]]:
    out = set()
    for attempt in match_result.get("attempts", []):
        for flight in attempt.get("accepted_flights") or []:
            if flight.get("confirmed"):
                out.add(
                    (attempt["key"], round(flight["start_frame"], 2), round(flight["end_frame"], 2))
                )
    return out


def segment_rows(frames: dict, name: str) -> list[int]:
    return [i for i, seg in enumerate(frames["segment"]) if seg == name]


def state_at(frames: dict, i: int) -> dict:
    return {
        "frame": frames["frame"][i],
        "xyz": [frames["x"][i], frames["y"][i], frames["z"][i]],
        "v": [frames["vx"][i], frames["vy"][i], frames["vz"][i]],
        "w": [frames["spin_x"][i], frames["spin_y"][i], frames["spin_z"][i]],
    }


class PoseLayer:
    def __init__(self, path: Path):
        data = json.load(gzip.open(path))
        self.joint_names = data["skeleton_format"]["joint_names"]
        self.sides = {}
        for side in ("near", "far"):
            roots = data["players"].get(side) or {}
            root = {
                int(f): (x, y)
                for f, x, y in zip(roots.get("frame", []), roots.get("x", []), roots.get("y", []))
                if x is not None and y is not None
            }
            skel = {int(row["frame"]): row["j"] for row in data["skeletons"].get(side, [])}
            self.sides[side] = (root, skel)

    def joints(self, side: str, frame: int):
        root, skel = self.sides.get(side, ({}, {}))
        if frame not in root or frame not in skel:
            return None
        rx, ry = root[frame]
        out = []
        for row in skel[frame]:
            if row is None or row[3] == 0:
                out.append(None)
            else:
                out.append([rx + row[0] / 100, ry + row[1] / 100, row[2] / 100, row[3]])
        return out


TMP_ROOT = None


def harvest_match(job: tuple[str, str, bool, str]) -> list[dict]:
    global TMP_ROOT
    match_dir, match_id, want_pose, TMP_ROOT = job
    root = Path(match_dir)
    try:
        result = json.load(open(root / "MATCH_RESULT.json"))
    except OSError:
        return []
    confirmed = confirmed_flights(result)
    data_dir = root / "portal/3d/data"
    seen: set[tuple[str, float]] = set()
    rows = []
    layers: dict[str, PoseLayer | None] = {}
    members: set[str] = set()
    for doc_path in sorted(data_dir.glob("automatic_s6_*.json")):
        try:
            doc = json.load(open(doc_path))
        except (OSError, json.JSONDecodeError):
            continue
        per = doc.get("per_flight")
        if not per or not per.get("flights"):
            continue
        attempt = doc["point"]
        flights = {f["flight_index"]: f for f in per["flights"]}
        frames = doc["frames"]
        ok = {}
        for idx, f in flights.items():
            ok[idx] = f["accepted"] and (
                (attempt, round(f["start_frame"], 2), round(f["end_frame"], 2)) in confirmed
            )
        layer = None
        if want_pose and doc.get("pose_layer"):
            name = doc["pose_layer"]["file"]
            if name not in layers:
                try:
                    layers[name] = PoseLayer(data_dir / name)
                except (OSError, json.JSONDecodeError, KeyError):
                    layers[name] = None
            layer = layers[name]
        bounces = [b for b in doc.get("bounces", []) if b.get("frame") is not None]
        result_path = ((doc.get("provenance") or {}).get("result") or {}).get("path") or ""
        member = (
            result_path.split(f"/{match_id}/", 1)[1] if f"/{match_id}/" in result_path else None
        )
        for contact in doc.get("contacts", []):
            cf = float(contact["frame"])
            out_idx = next(
                (i for i, f in flights.items() if abs(f["start_frame"] - cf) < 0.02), None
            )
            in_idx = next((i for i, f in flights.items() if abs(f["end_frame"] - cf) < 0.02), None)
            if out_idx is None or not ok.get(out_idx):
                continue
            serve = in_idx is None and out_idx == min(flights)
            if not serve and (in_idx is None or not ok.get(in_idx)):
                continue
            key = (attempt, round(cf, 1))
            if key in seen:
                continue
            seen.add(key)
            out_rows = segment_rows(frames, f"flight_{out_idx:02d}")
            if not out_rows:
                continue
            record = {
                "match": match_id,
                "attempt": attempt,
                "doc": doc_path.name,
                "fps": doc["fps"],
                "frame": cf,
                "side": contact.get("side"),
                "phase": contact.get("phase"),
                "player": contact.get("player"),
                "xyz": [contact["x"], contact["y"], contact["z"]],
                "v_in": contact["v_in"] if contact["v_in"][0] is not None else None,
                "v_out": contact["v_out"],
                "serve": bool(serve),
                "out_role": flights[out_idx]["role"],
                "out_first": state_at(frames, out_rows[0]),
                "out_flight": [flights[out_idx]["start_frame"], flights[out_idx]["end_frame"]],
                "out_rms_px": flights[out_idx].get("reprojection_rms_px"),
                "_result_member": member,
            }
            if member:
                members.add(member)
            if in_idx is not None:
                in_rows = segment_rows(frames, f"flight_{in_idx:02d}")
                if in_rows:
                    record["in_last"] = state_at(frames, in_rows[-1])
                record["in_flight"] = [flights[in_idx]["start_frame"], flights[in_idx]["end_frame"]]
                record["in_role"] = flights[in_idx]["role"]
                record["in_bounces"] = [
                    {"frame": b["frame"], "xyz": [b["x"], b["y"], b["z"]]}
                    for b in bounces
                    if flights[in_idx]["start_frame"] < b["frame"] < cf
                ]
            if layer is not None and record["side"] in ("near", "far"):
                base = int(math.floor(cf))
                pose = {}
                for f in range(base - POSE_HALF_WINDOW, base + POSE_HALF_WINDOW + 2):
                    joints = layer.joints(record["side"], f)
                    if joints is not None:
                        pose[str(f)] = joints
                record["pose"] = pose
            rows.append(record)
    attach_spins(root, match_id, rows, members)
    for row in rows:
        row.pop("_result_member", None)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="published processing root")
    parser.add_argument("--runs", help="runs dir with PUBLISHED.json per match (production)")
    parser.add_argument("--matches", help="JSON file with a 'heldout' list of match ids")
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tmp", default=None, help="scratch dir for archive extraction")
    args = parser.parse_args()
    tmp_root = args.tmp or str(Path(args.out).parent / "scratch")
    Path(tmp_root).mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    if args.matches:
        ids = json.load(open(args.matches))["heldout"]
    elif args.runs:
        ids = sorted(p.parent.name for p in Path(args.runs).glob("*/PUBLISHED.json"))
    else:
        ids = sorted(p.name for p in root.iterdir() if (p / "MATCH_RESULT.json").exists())
    jobs = [
        (str(root / m), m, not args.no_pose, tmp_root)
        for m in ids
        if (root / m / "portal/3d/data").is_dir()
        and (args.no_pose or (root / m / "pose/player_pose_3d_v1.npz").exists())
    ][: args.limit]
    count = 0
    with open(args.out, "w") as handle, ProcessPoolExecutor(args.workers) as pool:
        for rows in pool.map(harvest_match, jobs):
            for row in rows:
                handle.write(json.dumps(row) + "\n")
                count += 1
    print(f"{len(jobs)} matches, {count} contacts -> {args.out}")


if __name__ == "__main__":
    main()
