"""Ground contact for the batched 3D pose lift: let the body leave the court on serve jumps.

Why: ``pose_lift_batched`` solves joint offsets from a court root under a local linear camera
``J`` (2x3). One direction is invisible to ``J``: the camera ray ``n`` (``J n = 0``). Lifting the
whole body by ``h`` and moving it ``h / k`` metres toward the camera along the ground is the same
picture (``k`` = |n_z| / |n_xy|, the ray's slope). The root is the box foot point on the court,
so during a jump the root slides *away from the camera* instead of rising, and the
lowest-ankle prior (8 cm, sigma 12 cm) keeps the feet on the court. The serve-feet probe
(``cv/experiments/sam_body4d_probe/REPORT.md``, "Feet on serves") measured the loss: both feet
11-27 cm up at contact in 8/8 serves, the published pose -3..+8 cm.

Model (observed 2D only; per high contact of the player, i.e. an automatic fitted contact of
that side at >= ``MIN_CONTACT_Z_M``: serves and overheads):

1. *Grounded depth*: per row, the along-ray ground coordinate ``s`` at which the lower
   (closer-to-camera) observed ankle would sit if it were on the court at ``ANKLE_HEIGHT_M``.
   A foot in the air pushes ``s`` away from the camera by ``h / k``.
2. *Ground path*: the straight line in time fitted to ``s`` over the stance rows
   (``STANCE_S``, before the toss lifts the body) and the landing rows (``LANDING_S``), where
   the feet are on the court (the serve-feet probe's anchored measure; Astra saw a foot back
   down by +0.3..+0.5 s on 8/8 serves). A body in flight keeps its horizontal velocity, so the
   ground point moves linearly in between. Anchors that do not lie on one line (residual
   above ``MAX_ANCHOR_RMS_M`` in height units: the player was moving or not yet down) abstain.
3. *Airborne rows*: ``h = k (s - path)`` (3-row median) between the anchors; the contact row
   and the contiguous rows around it where ``h`` exceeds ``max(MIN_AIR_M, 3 x stance std)``
   (the probe's "off" rule), with both ankles confident on ``MIN_EVIDENCE`` of them and
   ``h <= MAX_PEAK_M``. If the contact row is not above the threshold the window stays
   grounded.
4. *Correction*: each airborne row of the fitted joints is translated rigidly along its own
   camera ray (pixel-invariant, so reprojection is unchanged) until its lower fitted ankle is
   ``h`` above the fit's own grounded ankle level (stance and landing medians, linear between;
   never down). Grounded rows are untouched (bit-identical to the
   always-grounded lift).

5. *Foot-contact cut* (phase 2, ``foot_cut=True``): an ankle that stays put in the image
   (camera-stabilised through the court plane, left/right agnostic) for ``STILL_S`` is on the
   court. The span ends before the first such run after the contact (touch-down) and starts
   after the last one before it (take-off). After the post-contact peak the added rise tapers
   to zero at the touch-down row, because the linear ground path lags the body late in the
   flight (phase 1 showed a foot floating at about +0.15 s on 5/10 fresh strips).

Why only around high contacts: in rally footwork the same signal moves 5-15 cm with every
staircase of planted feet and lunges, and nothing in its shape separated those from hops on
the tuning matches (``cv/experiments/pose_airborne/REPORT.md``). Jumping groundstrokes and
split-steps therefore stay grounded (abstention). Shoe/shadow separation is not used: the
re-lift runs on saved 2D keypoints after the native frames are compacted.

Switch: ``pose_lift_batched.lift(..., ground_contact="airborne", contact_rows=...)``; default
``"grounded"``.
"""

from __future__ import annotations

import numpy as np

ANKLE_HEIGHT_M = 0.08
#: Ankles below this 2D confidence are not evidence.
MIN_ANKLE_CONF = 0.3
#: High contacts: the player's own fitted contacts at or above this height (serve, overhead).
MIN_CONTACT_Z_M = 2.0
#: Grounded anchors relative to the contact (s).
STANCE_S = (-0.6, -0.45)
LANDING_S = (0.3, 0.5)
MIN_ANCHOR_ROWS = 2
MAX_ANCHOR_RMS_M = 0.06
MIN_AIR_M = 0.05
NOISE_FACTOR = 3.0
MAX_PEAK_M = 0.8
#: Share of airborne rows with both ankles confident.
MIN_EVIDENCE = 0.8
#: Foot-contact cut (phase 2, 2026-11-12): an ankle that stays within STILL_FRAC of the body's
#: pixel height for STILL_S is on the court from the run's first row. The airborne span ends
#: before the first such run after the contact (touch-down) and starts after the last one
#: before it (take-off); runs within CUT_GUARD_S of the contact are the jump's apex, not contact.
STILL_FRAC = 0.03
STILL_S = 0.16
CUT_GUARD_S = 0.06
#: After the post-contact peak of the rise, the added rise tapers linearly to zero at the
#: touch-down row (the linear ground path lags the body late in the flight, and the 2D ankle
#: keeps moving for 1-3 frames after the foot is down). Before the contact the rise is kept:
#: tapering there lowered columns where the video shows both feet already off (dev, phase 2).
TAPER = True

PARAMETERS = {
    "ankle_height_m": ANKLE_HEIGHT_M,
    "min_ankle_conf": MIN_ANKLE_CONF,
    "min_contact_z_m": MIN_CONTACT_Z_M,
    "stance_s": list(STANCE_S),
    "landing_s": list(LANDING_S),
    "min_anchor_rows": MIN_ANCHOR_ROWS,
    "max_anchor_rms_m": MAX_ANCHOR_RMS_M,
    "min_air_m": MIN_AIR_M,
    "noise_factor": NOISE_FACTOR,
    "max_peak_m": MAX_PEAK_M,
    "min_evidence": MIN_EVIDENCE,
    "still_frac": STILL_FRAC,
    "still_s": STILL_S,
    "cut_guard_s": CUT_GUARD_S,
    "taper": TAPER,
}
LEFT_ANKLE, RIGHT_ANKLE = 15, 16


def ray_geometry(jac: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: unit ground direction away from the camera (N,2) and ray slope k (N,).

    ``jac`` is the (vertically scaled) local camera (N,2,3). Its null vector is the camera ray;
    oriented downward (n_z < 0) its ground part points away from the camera. A ground shift of
    ``d`` metres along that direction looks like a lift of ``k d``.
    """
    n = np.cross(jac[:, 0, :], jac[:, 1, :])
    n = np.where((n[:, 2] > 0)[:, None], -n, n)
    horizontal = np.linalg.norm(n[:, :2], axis=1)
    safe = np.maximum(horizontal, 1e-12)
    away = n[:, :2] / safe[:, None]
    slope = np.abs(n[:, 2]) / safe
    return away, slope


def observed_ground_offsets(jac: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Court offset from the root (N,K,2) of each 2D point if it were at ANKLE_HEIGHT_M.

    ``offsets`` (N,K,2) are pixel offsets from the root pixel.
    """
    ground = jac[:, :, :2]
    rhs = offsets - (jac[:, :, 2] * ANKLE_HEIGHT_M)[:, None, :]
    det = ground[:, 0, 0] * ground[:, 1, 1] - ground[:, 0, 1] * ground[:, 1, 0]
    det = np.where(np.abs(det) < 1e-12, 1e-12, det)
    inv = (
        np.stack(
            [
                np.stack([ground[:, 1, 1], -ground[:, 0, 1]], 1),
                np.stack([-ground[:, 1, 0], ground[:, 0, 0]], 1),
            ],
            1,
        )
        / det[:, None, None]
    )
    return np.einsum("nij,nkj->nki", inv, rhs)


def _median3(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return x.copy()
    padded = np.pad(x, 1, mode="edge")
    return np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)


def runs_of(track: np.ndarray, frames: np.ndarray) -> list[np.ndarray]:
    """Index arrays of contiguous native-frame runs of one track (rows in track/frame order)."""
    n = len(frames)
    if n == 0:
        return []
    start = np.ones(n, dtype=bool)
    start[1:] = (track[1:] != track[:-1]) | (frames[1:] != frames[:-1] + 1)
    return np.split(np.arange(n), np.flatnonzero(start)[1:])


def still_starts(points: np.ndarray, jac: np.ndarray, tolerance_px: float, span: int) -> np.ndarray:
    """Rows (bool) where some ankle stays put on the court for the next ``span`` rows.

    ``points`` (n,2,2) court-plane ankle points of consecutive rows (NaN = unseen); ``jac`` (n,2,3)
    the rows' local cameras. Displacement is measured in camera-stabilised pixels
    (``|J_ground d|``) and is left/right-label agnostic (2D ankle labels swap at landings).
    """
    n = len(points)
    out = np.zeros(n, dtype=bool)
    for i in range(n - span):
        for p in points[i]:
            if not np.isfinite(p).all():
                continue
            ok = True
            for j in range(i + 1, i + span + 1):
                d = points[j] - p
                px = np.linalg.norm(
                    np.einsum("ij,kj->ki", jac[i][:, :2], np.nan_to_num(d, nan=1e3)), axis=1
                )
                if not (px <= tolerance_px).any():
                    ok = False
                    break
            if ok:
                out[i] = True
                break
    return out


def contact_rows(
    clips: np.ndarray, sides: np.ndarray, frames: np.ndarray, contacts: list[dict]
) -> np.ndarray:
    """Rows (bool N) at the nearest native frame of each high contact of that row's player.

    ``sides`` are ``"near"``/``"far"`` strings; ``contacts`` are
    :func:`cv.pipeline.racket_path.contacts_from_documents` records (automatic fitted contacts).
    """
    mark = np.zeros(len(frames), dtype=bool)
    index = {(str(c), str(s), int(f)): i for i, (c, s, f) in enumerate(zip(clips, sides, frames))}
    for c in contacts:
        z = (c.get("xyz") or [None] * 3)[2]
        if z is None or z < MIN_CONTACT_Z_M or c.get("side") not in ("near", "far"):
            continue
        i = index.get((str(c["clip"]), c["side"], int(round(float(c["frame"])))))
        if i is not None:
            mark[i] = True
    return mark


def detect(
    jac: np.ndarray,
    offsets: np.ndarray,
    confidences: np.ndarray,
    roots: np.ndarray,
    track: np.ndarray,
    frames: np.ndarray,
    fps: float,
    contacts: np.ndarray,
    foot_cut: bool = True,
) -> dict:
    """Airborne rows and their observed rise from 2D ankles around high contacts.

    jac (N,2,3) vertically scaled local camera, offsets (N,17,2) pixel offsets from the root
    pixel, confidences (N,17), roots (N,2) court metres, track/frames (N,), ``contacts`` (N,)
    bool rows at a high contact (:func:`contact_rows`). Rows must be ordered by track then frame.
    Returns per row ``airborne``, ``height_m`` (observed lower-ankle rise over the ground path
    inside examined windows, else NaN), ``away``, ``slope`` and per-contact ``segments``
    records (accepted or with the ``rejected`` reason).
    """
    n = len(frames)
    fps = fps if fps and fps > 0 else 25.0
    away, slope = ray_geometry(jac)
    ankle_idx = [LEFT_ANKLE, RIGHT_ANKLE]
    ground = observed_ground_offsets(jac, offsets[:, ankle_idx]) + roots[:, None, :]
    along = np.einsum("nkj,nj->nk", ground, away)
    conf = confidences[:, ankle_idx]
    usable = np.isfinite(offsets[:, ankle_idx]).all(axis=2) & (conf >= MIN_ANKLE_CONF)
    both = usable.all(axis=1)
    # The lower foot: the smaller along-ray value (a lifted foot only moves away).
    ground_points = np.where(usable[:, :, None], ground, np.nan)
    ys = np.where(confidences >= MIN_ANKLE_CONF, offsets[:, :, 1], np.nan)
    seen = np.isfinite(ys).any(axis=1)
    body_px = np.full(n, np.nan)
    body_px[seen] = np.nanmax(ys[seen], axis=1) - np.nanmin(ys[seen], axis=1)
    s = np.where(usable, along, np.inf).min(axis=1)
    s[~usable.any(axis=1)] = np.nan
    airborne = np.zeros(n, dtype=bool)
    height = np.full(n, np.nan)
    segments = []
    applied = []
    pre = int(round(-STANCE_S[0] * fps))
    post = int(round(LANDING_S[1] * fps))
    for run in runs_of(np.asarray(track), np.asarray(frames)):
        for c in np.flatnonzero(contacts[run]):
            lo, hi = max(0, c - pre), min(len(run), c + post + 1)
            rows = run[lo:hi]
            t = (np.asarray(frames)[rows] - frames[run[c]]) / fps
            record = {
                "contact_row": int(run[c]),
                "contact_frame": int(frames[run[c]]),
                "window_frames": [int(frames[rows[0]]), int(frames[rows[-1]])],
                "rejected": None,
            }
            segments.append(record)
            valid = np.isfinite(s[rows])
            local = c - lo
            stance = valid & (t >= STANCE_S[0] - 1e-6) & (t <= STANCE_S[1] + 1e-6)
            landing = valid & (t >= LANDING_S[0] - 1e-6) & (t <= LANDING_S[1] + 1e-6)
            record["anchor_rows"] = [int(stance.sum()), int(landing.sum())]
            if stance.sum() < MIN_ANCHOR_ROWS or landing.sum() < MIN_ANCHOR_ROWS:
                record["rejected"] = "no_anchors"
                continue
            if valid.sum() < 0.6 * len(rows) or not valid[local]:
                record["rejected"] = "no_ankles"
                continue
            k = slope[rows]
            anchors = stance | landing
            coef = np.polyfit(t[anchors], s[rows][anchors], 1)
            idx = np.arange(len(rows))
            filled = _median3(np.interp(idx, idx[valid], s[rows][valid]))
            h = k * (filled - np.polyval(coef, t))
            rms = float(np.sqrt(np.mean((k * (s[rows] - np.polyval(coef, t)))[anchors] ** 2)))
            spread = float(np.std(h[stance]))
            threshold = max(MIN_AIR_M, NOISE_FACTOR * spread)
            record.update(
                anchor_rms_m=round(rms, 3),
                threshold_m=round(threshold, 3),
                contact_m=round(float(h[local]), 3),
            )
            if rms > MAX_ANCHOR_RMS_M:
                record["rejected"] = "anchors_not_grounded"
                continue
            between = (t > STANCE_S[1]) & (t < LANDING_S[0])
            if h[local] <= threshold:
                record["rejected"] = "grounded_at_contact"
                continue
            a = local
            while a - 1 >= 0 and between[a - 1] and h[a - 1] > threshold:
                a -= 1
            b = local
            while b + 1 < len(rows) and between[b + 1] and h[b + 1] > threshold:
                b += 1
            cut = [None, None]
            if foot_cut:
                span = max(2, int(round(STILL_S * fps)))
                tol = STILL_FRAC * float(np.nanmedian(body_px[rows]))
                still = still_starts(ground_points[rows], jac[rows], tol, span)
                guard = CUT_GUARD_S - 1e-6
                after = np.flatnonzero(still & (t >= guard) & (idx > local))
                if len(after):
                    cut[1] = int(after[0])
                    b = min(b, cut[1] - 1)
                ends = np.flatnonzero(still) + span  # last still row of each run
                before = ends[(ends < len(rows)) & (t[np.minimum(ends, len(rows) - 1)] <= -guard)]
                before = before[before < local]
                if len(before):
                    cut[0] = int(before[-1])
                    a = max(a, cut[0] + 1)
                record["foot_cut_t"] = [
                    None if cut[0] is None else round(float(t[cut[0]]), 3),
                    None if cut[1] is None else round(float(t[cut[1]]), 3),
                ]
            part = slice(a, b + 1)
            peak = float(h[part].max())
            record.update(
                frames=[int(frames[rows[a]]), int(frames[rows[b]])],
                duration_s=round((b - a + 1) / fps, 3),
                peak_m=round(peak, 3),
                evidence=round(float(both[rows[part]].mean()), 3),
            )
            if peak > MAX_PEAK_M:
                record["rejected"] = "too_high"
            elif record["evidence"] < MIN_EVIDENCE:
                record["rejected"] = "one_ankle"
            height[rows] = np.where(valid, h, np.nan)
            if record["rejected"] is None:
                airborne[rows[part]] = True
                weight = np.ones(b - a + 1)
                if foot_cut and TAPER:
                    # full rise up to the post-contact peak, zero at the row after the span
                    tb = t[b] + 1.0 / fps
                    tt = t[part]
                    tp = t[local + int(np.argmax(h[local : b + 1]))]
                    weight = np.where(tt <= tp, 1.0, (tb - tt) / max(tb - tp, 1e-9)).clip(0.0, 1.0)
                applied.append(
                    {
                        "rows": rows[part],
                        "t": t[part],
                        "weight": weight,
                        "stance": (rows[stance], t[stance]),
                        "landing": (rows[landing], t[landing]),
                    }
                )
    return {
        "airborne": airborne,
        "height_m": height,
        "away": away,
        "slope": slope,
        "segments": segments,
        "windows": applied,
        "parameters": dict(PARAMETERS),
    }


def lift_airborne(
    local: np.ndarray, roots: np.ndarray, detection: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Translate airborne rows of fitted root-relative joints (N,17,3) along their camera ray.

    Each airborne row moves rigidly along ``-n`` (toward the camera and up), so every joint
    keeps its pixel, until its lower fitted ankle is ``height_m`` above the fit's own grounded
    level: the median lower fitted ankle over the window's stance rows and over its landing
    rows, linear in time between them (the always-grounded lift does not keep a standing
    ankle at exactly ``ANKLE_HEIGHT_M``). Never moves a row down. Returns the corrected
    root-relative joints and the per-row lift (m). ``roots`` is unused.
    """
    del roots
    out = local.copy()
    lift = np.zeros(len(local))
    ankle_z = local[:, [LEFT_ANKLE, RIGHT_ANKLE], 2]
    lower = np.where(np.isfinite(ankle_z), ankle_z, np.inf).min(axis=1)
    lower = np.where(np.isfinite(lower), lower, np.nan)
    for window in detection.get("windows", []):
        rows = window["rows"]
        levels = []
        for anchor_rows, anchor_t in (window["stance"], window["landing"]):
            z = lower[anchor_rows]
            ok = np.isfinite(z)
            levels.append(
                (float(np.median(anchor_t[ok])), float(np.median(z[ok]))) if ok.any() else None
            )
        if None in levels:
            continue
        (t0, z0), (t1, z1) = levels
        grounded = z0 + (z1 - z0) * (window["t"] - t0) / max(t1 - t0, 1e-9)
        target = grounded + detection["height_m"][rows] * window.get("weight", 1.0)
        rise = np.where(
            np.isfinite(lower[rows]) & np.isfinite(target),
            np.maximum(target - lower[rows], 0.0),
            0.0,
        )
        away, slope = detection["away"][rows], detection["slope"][rows]
        shift = rise / slope
        out[rows, :, 0] -= (shift * away[:, 0])[:, None]
        out[rows, :, 1] -= (shift * away[:, 1])[:, None]
        out[rows, :, 2] += rise[:, None]
        lift[rows] = rise
    return out, lift
