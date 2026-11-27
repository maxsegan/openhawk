"""Post-flight read: raw detector candidates after a last flight's last on-path sample.

When a point's last flight stops at its last visible sample, the raw ball candidates of both
upstream detectors (``ball_candidates_*``; the track selector chose from them, the fit never read
them) say whether the ball was still seen along the modelled path in the ``WINDOW_S`` after it.
The model is the fitted path up to its end, then a forward model from the fitted end state
(gravity, quadratic drag, simple ground rebounds), projected through the attempt's per-frame
cameras. Used by ``terminal_evidence``'s net arm (a ball that went on past the net is not a net
ending) and by the B2 second-bounce census (``cv/experiments/point_endings/post_flight.py``).
Nothing is fitted and no label is read. Calibration: ``cv/experiments/point_endings/REPORT.md``.

v3 (reopen 2, 2026-10-29): absence is only evidence where a detector looked. ``frames`` counts
in-picture frames with a camera; ``candidate_frames`` counts those a detector also covered (the
detectors emit rows for every frame they process, ranked down to near-zero scores, so a frame
with no row at all was not read: past the clip end, or outside a detector's run). Consumers
that read ABSENCE (the net arm) must use ``candidate_frames``.
"""

from __future__ import annotations

import math

import numpy as np

from cv.pipeline import flight_support as fs
from cv.pipeline import terminal_evidence as te

SCHEMA = "terminal_post_read_v3"
WINDOW_S = 0.5
DT = 1.0 / 240.0
#: Quadratic drag constant 0.5 rho Cd A / m (rho 1.21, Cd 0.55, r 33.5 mm, m 57.7 g).
DRAG = 0.0203
#: One ground rebound: vertical restitution, horizontal speed kept (hard-court-ish, no spin).
RESTITUTION = 0.75
FRICTION = 0.65
BALL_R = 0.0335
MIN_SCORE = 0.1
#: Search radius at 1080p: base, plus a share of the image distance travelled since the last
#: sample (the forward model drifts with time), capped.
RADIUS_PX = 16.0
RADIUS_GROWTH = 0.25
RADIUS_CAP_PX = 120.0
#: A candidate within this of the last sample's pixel is "still there" (stationary clutter or a
#: ball that stopped); counted apart from path hits.
STILL_PX = 12.0
BRACKET_S = 0.2
GROUND_SKIP_FRAMES = 3
#: Second-contact read: the window runs to the next modelled ground contact + ``BRACKET_S``.
SECOND_CONTACT_MAX_S = 1.5
#: A hit is on the continuation (not on a ball dropping or rebounding at the end point) when the
#: modelled ball is ``CONTINUATION_PAST_NET_M`` past the net from the reference and the hit is at
#: most ``CONTINUATION_RATIO`` times as far from the continuation as from the drop.
CONTINUATION_RATIO = 0.5
CONTINUATION_PAST_NET_M = 1.0


def _past_net(ref_y: float, y: float) -> bool:
    """``y`` lies ``CONTINUATION_PAST_NET_M`` past the net, seen from ``ref_y``'s side (a
    reference at the net plane counts as on the side it came from: either side qualifies)."""
    side = -1 if ref_y < te.NET_Y_M else 1
    if abs(ref_y - te.NET_Y_M) < 0.25:
        return abs(y - te.NET_Y_M) >= CONTINUATION_PAST_NET_M
    return side * (te.NET_Y_M - y) >= CONTINUATION_PAST_NET_M


def params() -> dict:
    return {
        "window_s": WINDOW_S,
        "drag": DRAG,
        "restitution": RESTITUTION,
        "friction": FRICTION,
        "min_score": MIN_SCORE,
        "radius_px": RADIUS_PX,
        "radius_growth": RADIUS_GROWTH,
        "radius_cap_px": RADIUS_CAP_PX,
        "still_px": STILL_PX,
        "bracket_s": BRACKET_S,
        "ground_skip_frames": GROUND_SKIP_FRAMES,
        "second_contact_max_s": SECOND_CONTACT_MAX_S,
        "continuation_ratio": CONTINUATION_RATIO,
        "continuation_past_net_m": CONTINUATION_PAST_NET_M,
    }


def simulate(xyz, velocity, seconds: float, bounce: bool = True):
    """(times, states, ground-contact times) of the forward model from one fitted state.

    ``bounce``: rebound at each ground contact; otherwise the ball stops at the ground."""
    p, v = np.array(xyz, float), np.array(velocity, float)
    times, states, contacts = [0.0], [p.copy()], []
    t = 0.0
    while t < seconds:
        speed = float(np.linalg.norm(v))
        v = v + (np.array([0.0, 0.0, -te.GRAVITY]) - DRAG * speed * v) * DT
        p = p + v * DT
        t += DT
        if p[2] < BALL_R and v[2] < 0:
            p[2] = BALL_R
            if bounce:
                contacts.append(t)
                v[2] = -RESTITUTION * v[2]
                v[:2] *= FRICTION
            else:
                v[:] = 0.0
        times.append(t)
        states.append(p.copy())
    return np.array(times), np.array(states), contacts


def end_state(view: dict) -> tuple[float, np.ndarray, np.ndarray] | None:
    """(frame, xyz, velocity) at the fitted end of the view's flight."""
    dense = view["dense"]
    if len(dense) < 3:
        return None
    fps = float(view["fps"])
    (f0, *p0), (f1, *p1) = dense[-2], dense[-1]
    dt = (f1 - f0) / fps
    if dt <= 0:
        return None
    v = (np.array(p1) - np.array(p0)) / dt - np.array([0.0, 0.0, 0.5 * te.GRAVITY * dt])
    return float(f1), np.array(p1, float), v


def _nearest(cands, px, radius):
    best = None
    for u, v, score, det in cands:
        if score < MIN_SCORE:
            continue
        d = math.hypot(u - px[0], v - px[1])
        if d <= radius and (best is None or d < best[0]):
            best = (d, u, v, score, det)
    return best


def _net_crossing(dense: np.ndarray) -> float | None:
    """Frame where the fitted path crosses the net plane (first crossing), or None."""
    side = np.sign(dense[:, 2] - te.NET_Y_M)
    for i in range(1, len(dense)):
        if side[i] != side[i - 1] and side[i] != 0:
            y0, y1 = dense[i - 1, 2], dense[i, 2]
            w = (te.NET_Y_M - y0) / (y1 - y0)
            return float(dense[i - 1, 0] + w * (dense[i, 0] - dense[i - 1, 0]))
    return None


def read_after(
    view: dict,
    camera,
    candidates: dict,
    scale: float,
    from_frame: float | None = None,
    window_s: float = WINDOW_S,
) -> dict:
    """Raw candidates near the modelled path in the ``WINDOW_S`` after the last on-path sample.

    The model is the fitted path itself up to its end (it may run past the last sample, e.g.
    through a fitted bounce), then the forward model from the fitted end state. Candidates on
    or before the reference frame were the fit's to read and are not counted.
    ``from_frame``: read from this frame instead (control: an interior flight cut at its net
    crossing, where the ball truly goes on along the fit)."""
    fps = float(view["fps"])
    on_path = [
        s for s in view["samples"] if s["error_px"] is not None and s["error_px"] <= te.ON_PATH_PX
    ]
    state = end_state(view)
    if not on_path or state is None:
        return {"status": "no_state"}
    dense = np.array(view["dense"], float)
    if from_frame is not None:
        before = [s for s in on_path if s["frame"] <= from_frame]
        if not before:
            return {"status": "no_state"}
        on_path = before
    last = on_path[-1]
    f_ref = float(from_frame) if from_frame is not None else float(last["frame"])
    f_end, xyz, vel = state
    times, states, contacts = simulate(xyz, vel, max(0.0, window_s - (f_end - f_ref) / fps) + 0.1)

    def model(frame: float) -> list[float]:
        if frame <= f_end:
            return [float(np.interp(frame, dense[:, 0], dense[:, k])) for k in (1, 2, 3)]
        t = (frame - f_end) / fps
        return [float(np.interp(t, times, states[:, a])) for a in range(3)]

    # Ground contacts after the reference frame: fitted bounces, then the forward model's.
    # (A contact within ``GROUND_SKIP_FRAMES`` of the reference is the bounce the track ended on.)
    grounds = [b["frame"] for b in view["bounces"] if f_ref < b["frame"] <= f_end]
    grounds += [f_end + c * fps for c in contacts]
    grounds = [g for g in grounds if g - f_ref > GROUND_SKIP_FRAMES]
    out = {
        "schema": SCHEMA,
        "status": "read",
        "window_s": window_s,
        "last_sample_frame": last["frame"],
        "ref_frame": f_ref,
        "fit_end_frame": f_end,
        "gap_s": round((f_end - last["frame"]) / fps, 4),
        "ref_y": round(model(f_ref)[1], 3),
        "end_xyz": [round(float(v), 3) for v in xyz],
        "next_ground_s": round((grounds[0] - f_ref) / fps, 3) if grounds else None,
    }
    if grounds:
        gx, gy, _ = model(grounds[0])
        out["next_ground_xy"] = [round(gx, 2), round(gy, 2)]
        out["next_ground_out_by_m"] = round(te.singles_out_by_m(gx, gy), 2)
    errs = []
    for s in on_path[-5:]:
        m = camera(int(round(s["frame"])))
        if m is None or s["predicted"] is None:
            continue
        px = fs.project(m, model(s["frame"]))
        if px is not None:
            errs.append(math.hypot(px[0] - s["predicted"][0], px[1] - s["predicted"][1]))
    out["camera_px"] = round(float(np.median(errs)), 2) if errs else None
    ref_m = camera(int(round(f_ref)))
    ref_px = fs.project(ref_m, model(f_ref)) if ref_m is not None else None
    ref_px = ref_px or last["owner"]
    # Drop anchor: the fitted end, or the reference frame when it lies inside the fit.
    drop_frame = min(f_end, f_ref) if from_frame is not None else f_end
    drop_xyz = model(drop_frame)
    hits, frames, covered_t, uncovered = [], 0, [], []
    for k in range(1, int(round(window_s * fps)) + 1):
        frame = int(math.floor(f_ref)) + k
        m = camera(frame)
        if m is None:
            continue
        p = model(frame)
        px = fs.project(m, p)
        if px is None or not (0 <= px[0] < 1920 * scale and 0 <= px[1] < 1080 * scale):
            continue
        frames += 1
        if frame not in candidates:
            uncovered.append(frame)
            continue
        covered_t.append((frame - f_ref) / fps)
        travelled = math.hypot(px[0] - ref_px[0], px[1] - ref_px[1])
        radius = min(RADIUS_CAP_PX * scale, RADIUS_PX * scale + RADIUS_GROWTH * travelled)
        hit = _nearest(candidates.get(frame, ()), px, radius)
        if hit is None:
            continue
        # The alternative at the end point: the ball drops there (a net ending). A hit counts
        # for the continuation only when it is nearer the continuation than the drop.
        t_drop = max(0.0, (frame - drop_frame) / fps)
        fall = max(BALL_R, drop_xyz[2] - 0.5 * te.GRAVITY * t_drop**2)
        drop = fs.project(m, [drop_xyz[0], drop_xyz[1], fall])
        d_drop = math.hypot(hit[1] - drop[0], hit[2] - drop[1]) if drop else math.inf
        hits.append(
            {
                "frame": frame,
                "t": round((frame - f_ref) / fps, 3),
                "d_px": round(hit[0], 1),
                "radius_px": round(radius, 1),
                "uv": [round(hit[1], 1), round(hit[2], 1)],
                "model_uv": [round(px[0], 1), round(px[1], 1)],
                "score": round(hit[3], 3),
                "detector": hit[4],
                "still": math.hypot(hit[1] - ref_px[0], hit[2] - ref_px[1]) <= STILL_PX * scale,
                "d_drop_px": round(d_drop, 1),
                "continuation": hit[0] <= CONTINUATION_RATIO * d_drop
                and _past_net(model(f_ref)[1], p[1]),
                "model_y": round(p[1], 2),
                "model_z": round(p[2], 2),
            }
        )
    moving = [h for h in hits if not h["still"]]
    out.update(
        {
            "frames": frames,
            "candidate_frames": len(covered_t),
            "uncovered_frames": uncovered,
            "hits": hits,
            "moving_hits": len(moving),
            "moving_frames_after_3": sum(h["t"] * fps > 3 for h in moving),
            "continuation_frames_after_3": sum(
                h["t"] * fps > 3 and h["continuation"] for h in moving
            ),
        }
    )
    if grounds:
        tb = (grounds[0] - f_ref) / fps
        before = sum(tb - BRACKET_S <= h["t"] < tb for h in moving)
        after = sum(tb < h["t"] <= tb + BRACKET_S for h in moving)
        out["bracket_hits"] = [before, after]
        # Detector-covered in-picture frames on each side of the modelled second contact.
        out["bracket_covered"] = [
            sum(tb - BRACKET_S <= t < tb for t in covered_t),
            sum(tb < t <= tb + BRACKET_S for t in covered_t),
        ]
        out["bracketed"] = bool(before and after)
    return out


def net_cut(view: dict, camera, candidates: dict, scale: float) -> dict | None:
    """Sensitivity control: cut a flight at its net crossing when the fit observes the ball
    going on (>= 3 on-path samples after it), and read as if the track had ended there."""
    crossing = _net_crossing(np.array(view["dense"], float))
    if crossing is None:
        return None
    after = [
        s
        for s in view["samples"]
        if s["frame"] > crossing and s["error_px"] is not None and s["error_px"] <= te.ON_PATH_PX
    ]
    if len(after) < 3:
        return None
    read = read_after(view, camera, candidates, scale, from_frame=crossing)
    # Compact hits (occlusion control: mask frames and recount the continuation).
    read["hit_times"] = [
        [h["t"], h["still"], h["continuation"]] for h in read.pop("hits", None) or []
    ]
    read["observed_after"] = len(after)
    return read


def second_contact_read(view: dict, camera, candidates: dict, scale: float) -> dict:
    """``read_after`` with the window stretched to the next modelled ground contact after the
    last sample + ``BRACKET_S`` (capped at ``SECOND_CONTACT_MAX_S``): is the ball seen on both
    sides of a second bounce?"""
    first = read_after(view, camera, candidates, scale, window_s=SECOND_CONTACT_MAX_S)
    if first.get("status") != "read" or first.get("next_ground_s") is None:
        return {**first, "hits": None}
    window = min(SECOND_CONTACT_MAX_S, first["next_ground_s"] + BRACKET_S)
    read = read_after(view, camera, candidates, scale, window_s=window)
    return read
