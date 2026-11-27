"""Step 2: lift the detected racket to 3D and measure head speed and face orientation.

Question: with the racket seen in the picture, can we measure the racket head's position, speed
and face around a contact, and do they agree with what the ball implies (round one's racket
solutions) and with published racket-head speeds?

Per recut frame with a racket (``fuse.racket_at``: YOLO26x-seg or RacketVision with reach and
not-the-head gates; RacketVision keypoints top, bottom, handle, left, right when it is the pick):

* the head point defines a camera ray (the fitter's per-frame camera
  ``P`` of the attempt). The hitter's 3D wrist (published pose, ``joints_3d``) holds the grip,
  so the head centre is the point of that ray ``HEAD_FROM_WRIST`` (0.50 m: a 0.685 m racket,
  hand ~0.08 m above the butt, head centre ~0.17 m below the tip) from the wrist. The sphere
  meets the ray twice (racket tipped toward or away from the camera). At the frame nearest the
  fitted contact the root nearer the fitted contact point is taken (the only use of the ball
  fit), and from there outwards the root nearer the previous frame's head (continuity). A ray
  that misses the sphere takes its closest point and records the miss distance.
* head speed: chord speed of the 3D head between consecutive lifted frames at most 3 frames
  apart (bridging the blurred frames at contact; a chord under-reads an arc slightly); also a lower bound from
  the picture alone (the head's motion across the camera ray at its depth), immune to the
  root choice.
* face: the long axis ``a`` runs wrist -> head; the head's width direction ``e`` (perpendicular
  to ``a``) is the angle about ``a`` whose projected left/right points best match the detected
  ones (head 0.255 m wide; RacketVision frames only). The normal is ``a x e`` up to sign. Mirror solutions (same picture,
  face turned the other way about ``a``) are kept: ``faces`` lists every local minimum within
  2 px of the best.

Comparisons per contact: round one's ball-implied racket (``solved_prod.jsonl``: slowest
physical racket speed, spin-matched speed and face normal), and the angle between our face
normals and the spin-matched normal (sign-free), against the same angle for random normals
perpendicular to our axis (what an uninformative face would score).

    python -m cv.experiments.racket_tracking.lift --recut ART/recut --dets ART/survey \\
        --out ART/lift.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from cv.experiments.racket_tracking.common import PRODUCTION, ROUND_ONE
from cv.experiments.racket_tracking.fuse import racket_at
from cv.experiments.racket_tracking.sheets import index

HEAD_FROM_WRIST = 0.50
HEAD_HALF_LENGTH = 0.165
HEAD_HALF_WIDTH = 0.1275
WRIST3D = {"left": 9, "right": 10}
PEAK_S = 0.1
MAX_STEP = 3


def camera_table(path: Path) -> dict[int, np.ndarray]:
    doc = json.loads(path.read_text())
    return {int(c["frame"]): np.array(c["P"], float) for c in doc["cameras"] if c.get("P")}


def centre_of(P: np.ndarray) -> np.ndarray:
    M, p4 = P[:, :3], P[:, 3]
    return -np.linalg.solve(M, p4)


def ray(P: np.ndarray, uv) -> tuple[np.ndarray, np.ndarray]:
    M = P[:, :3]
    d = np.linalg.solve(M, np.array([uv[0], uv[1], 1.0]))
    d = d / np.linalg.norm(d)
    C = centre_of(P)
    # point the ray toward the court (in front of the camera)
    if np.dot(P[2, :3], d) < 0:
        d = -d
    return C, d


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    h = P @ np.append(X, 1.0)
    return h[:2] / h[2]


def sphere_roots(C, d, W, L) -> tuple[list[np.ndarray], float]:
    """Points of the ray C + t d at distance L from W (t > 0); miss distance if none."""
    w = C - W
    b = float(d @ w)
    c = float(w @ w - L * L)
    disc = b * b - c
    if disc < 0:
        t = -b
        X = C + t * d
        return [X], float(np.linalg.norm(X - W) - L)
    s = np.sqrt(disc)
    return [C + t * d for t in (-b - s, -b + s) if t > 0], 0.0


def pose_index(match: str) -> tuple[dict, np.ndarray]:
    from cv.pipeline.player_pose_3d import load_pose

    pose = load_pose(PRODUCTION / match / "pose" / "player_pose_3d_v1.npz")
    idx = {}
    for i, (clip, frame, side) in enumerate(zip(pose["clip"], pose["frame"], pose["side"])):
        idx[(str(clip), int(frame), int(side))] = i
    return idx, pose["joints_3d"]


def face_candidates(P, H, a, kp_left, kp_right) -> list[tuple[np.ndarray, float]]:
    """Face normals (sign-free) whose projected head width matches the detected left/right."""
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    phis = np.radians(np.arange(0, 180, 2.0))
    errs = []
    for phi in phis:
        e = np.cos(phi) * e1 + np.sin(phi) * e2
        pl, pr = project(P, H + HEAD_HALF_WIDTH * e), project(P, H - HEAD_HALF_WIDTH * e)
        err = min(
            np.linalg.norm(pl - kp_left) + np.linalg.norm(pr - kp_right),
            np.linalg.norm(pl - kp_right) + np.linalg.norm(pr - kp_left),
        )
        errs.append(err / 2)
    errs = np.array(errs)
    out = []
    n = len(phis)
    for i in range(n):
        if (
            errs[i] <= errs[(i - 1) % n]
            and errs[i] <= errs[(i + 1) % n]
            and errs[i] <= errs.min() + 2.0
        ):
            e = np.cos(phis[i]) * e1 + np.sin(phis[i]) * e2
            out.append((np.cross(a, e), float(errs[i])))
    return out


def lift_contact(meta: dict, fused: dict, cams: dict, pidx: dict, joints: np.ndarray):
    side = 0 if meta["side"] == "near" else 1
    hand = meta.get("hand") or "right"
    fps = float(meta["fps"])
    c = round(meta["frame"])
    frames = meta["frames"]
    obs = {}
    for f in frames:
        det = fused.get(f)
        P = cams.get(f)
        i = pidx.get((meta["clip"], f, side))
        if det is None or P is None or i is None:
            continue
        W = joints[i, WRIST3D[hand]]
        if not np.isfinite(W).all():
            continue
        kp = np.array(det["kp"], float) if det.get("kp") else None
        head2d = np.array(det["head"], float)
        C, d = ray(P, head2d)
        roots, miss = sphere_roots(C, d, W, HEAD_FROM_WRIST)
        obs[f] = {
            "P": P,
            "W": W,
            "kp": kp,
            "head2d": head2d,
            "C": C,
            "d": d,
            "roots": roots,
            "miss": miss,
            "score": det["score"],
        }
    if not obs:
        return None
    # root choice: nearest the fitted contact at the frame closest to it, then continuity
    order = sorted(obs, key=lambda f: abs(f - meta["frame"]))
    start = order[0]
    X0 = np.array(meta["xyz"], float)
    chosen = {start: min(obs[start]["roots"], key=lambda X: np.linalg.norm(X - X0))}
    for direction in (1, -1):
        prev = start
        for f in sorted(
            (g for g in obs if (g - start) * direction > 0), key=lambda g: abs(g - start)
        ):
            chosen[f] = min(obs[f]["roots"], key=lambda X: np.linalg.norm(X - chosen[prev]))
            prev = f
    per_frame = {}
    for f, o in obs.items():
        H = chosen[f]
        a = (H - o["W"]) / max(np.linalg.norm(H - o["W"]), 1e-9)
        kp = o["kp"]
        faces = face_candidates(o["P"], H, a, kp[3], kp[4]) if kp is not None else []
        head_len_px = float(np.linalg.norm(kp[0] - kp[1])) if kp is not None else None
        per_frame[f] = {
            "H": H.tolist(),
            "W": o["W"].tolist(),
            "axis": a.tolist(),
            "miss_m": o["miss"],
            "two_roots": len(o["roots"]) == 2,
            "root_gap_m": float(np.linalg.norm(o["roots"][0] - o["roots"][-1])),
            "head_len_px": head_len_px,
            "faces": [[n.tolist(), e] for n, e in faces],
            "head2d": o["head2d"].tolist(),
        }
    # chord speeds between consecutive lifted frames at most MAX_STEP apart (bridges the 1-2
    # blurred frames at contact), keyed by the interval midpoint
    speeds, lower = {}, {}
    lifted = sorted(per_frame)
    for f0, f1 in zip(lifted, lifted[1:]):
        if f1 - f0 > MAX_STEP:
            continue
        dt = (f1 - f0) / fps
        key = (f0 + f1) / 2
        H0, H1 = np.array(per_frame[f0]["H"]), np.array(per_frame[f1]["H"])
        speeds[key] = float(np.linalg.norm(H1 - H0) / dt)
        depth = 0.5 * (np.linalg.norm(H0 - obs[f0]["C"]) + np.linalg.norm(H1 - obs[f1]["C"]))
        X0 = obs[f0]["C"] + depth * obs[f0]["d"]
        X1 = obs[f1]["C"] + depth * obs[f1]["d"]
        lower[key] = float(np.linalg.norm(X1 - X0) / dt)
    near = [f for f in speeds if abs(f - meta["frame"]) <= PEAK_S * fps + 0.5]
    return {
        "per_frame": {str(f): v for f, v in per_frame.items()},
        "speed": {str(f): v for f, v in speeds.items()},
        "speed_lower": {str(f): v for f, v in lower.items()},
        "peak_speed": max((speeds[f] for f in near), default=None),
        "peak_speed_lower": max((lower[f] for f in near), default=None),
        "frames_lifted": len(per_frame),
        "contact_frame": c,
    }


def compare_face(row: dict, solved: dict | None, rng: np.random.Generator) -> dict:
    if not solved or not solved.get("spin_n"):
        return {}
    # the RacketVision frame with face candidates nearest the contact, within 2 frames
    c = row["contact_frame"]
    near = sorted(
        (int(f) for f, v in row["per_frame"].items() if v["faces"] and abs(int(f) - c) <= 2),
        key=lambda f: abs(f - c),
    )
    if not near:
        return {}
    pf = row["per_frame"][str(near[0])]
    ref = np.array(solved["spin_n"], float)
    ref /= np.linalg.norm(ref)
    angs = [np.degrees(np.arccos(min(1.0, abs(float(np.dot(n, ref)))))) for n, _ in pf["faces"]]
    a = np.array(pf["axis"])
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(a, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    phi = rng.uniform(0, np.pi, 200)
    normals = np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
    rand_angs = np.degrees(np.arccos(np.clip(np.abs(normals @ ref), 0, 1)))
    axis_vs_face = float(np.degrees(np.arcsin(min(1.0, abs(float(a @ ref))))))
    return {
        "face_vs_spin_n_deg_best": float(min(angs)),
        "face_vs_spin_n_deg_all": [float(x) for x in angs],
        "random_perp_vs_spin_n_deg_p50": float(np.median(rand_angs)),
        "random_perp_vs_spin_n_deg_min_of_k": float(
            np.median([rand_angs[rng.choice(len(rand_angs), len(angs))].min() for _ in range(50)])
        ),
        "axis_out_of_spin_face_deg": axis_vs_face,
        "head_len_px": pf["head_len_px"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recut", required=True)
    parser.add_argument("--dets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--solved", default=str(ROUND_ONE / "solved_prod.jsonl"))
    args = parser.parse_args()
    recut = Path(args.recut)
    metas = [json.loads(line) for line in (recut / "meta.jsonl").open()]
    seg = index(Path(args.dets) / "yolo_yolo26x-seg_640.jsonl")
    rv = index(Path(args.dets) / "racketvision.jsonl")
    solved = {}
    for line in open(args.solved):
        s = json.loads(line)
        solved[(s["attempt"], round(s["frame"], 3))] = s
    by_match = defaultdict(list)
    for m in metas:
        by_match[m["match"]].append(m)
    rng = np.random.default_rng(1)
    with open(args.out, "w") as handle:
        for match, ms in sorted(by_match.items()):
            pidx, joints = pose_index(match)
            for m in ms:
                cam_path = recut / "cameras" / match / f"{m['attempt']}.json"
                if not cam_path.is_file():
                    continue
                fused = {}
                for f in m["frames"]:
                    x = racket_at(m, f, seg.get((m["contact_id"], f)), rv.get((m["contact_id"], f)))
                    if x is not None:
                        fused[f] = x
                row = lift_contact(m, fused, camera_table(cam_path), pidx, joints)
                out = {
                    k: m.get(k)
                    for k in (
                        "contact_id",
                        "match",
                        "attempt",
                        "frame",
                        "side",
                        "stroke",
                        "hand",
                        "fps",
                        "fps_class",
                        "ball_racket_speed",
                        "group",
                    )
                }
                if row is None:
                    out["lifted"] = False
                else:
                    s = solved.get((m["attempt"], round(m["frame"], 3)))
                    out |= {"lifted": True, **row}
                    if s:
                        out["ball_min_speed"] = s.get("minspeed_speed")
                        out["ball_spin_speed"] = s.get("spin_speed")
                        out["ball_speed_range"] = s.get("speed_range")
                    out["face"] = compare_face(row, s, rng)
                handle.write(json.dumps(out) + "\n")
            print(match, len(ms), flush=True)


if __name__ == "__main__":
    main()
