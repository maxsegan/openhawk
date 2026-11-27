"""Step 1: a smooth physical racket swing per contact, fitted to the racket detections.

Question: the racket is visible around most contacts but one frame's lift is noisy (two depth
solutions, smeared frames at the hit). Does a smooth swing fitted to every detection in the
window give a racket velocity at the contact that agrees with what the ball implies, with
published stroke kinematics, and across frame rates?

Model (native frame times, t = (frame - fitted contact) / fps, |t| <= ``HALF_S``):

    H(t) = W(t) + delta + L * s(t) / |s(t)|

* ``W(t)``: the hitter's published 3D wrist (hand nearest the ball), interpolated over frames;
* ``delta``: a constant correction of the wrist (prior 0.15 m per axis; the pose wrist is
  smoothed and often off by a decimetre);
* ``L``: wrist to head centre (prior 0.50 +- 0.04 m: a 0.685 m racket, hand ~0.08 m above the
  butt, head centre ~0.17 m below the tip);
* ``s(t)``: a cubic B-spline in 3D with knots every ``KNOT_S`` (the racket direction).

Residuals: the fused racket head (``racket_tracking.fuse.racket_at``) reprojected through the
fitter's per-frame camera (sigma max(2 px, 2.5% of the hitter's box height), soft-L1), |s| = 1,
the head within 1.2 m of the hitting shoulder, a weak second-difference penalty on the spline,
and a loose anchor of the head to the fitted contact point at the fitted contact time
(0.3 m per axis; it only picks the depth branch, see ``racket_tracking`` step 2). Two starts
(the two depth branches at the frame nearest the contact) are fitted and the cheaper kept;
both costs are recorded.

Uncertainty: Laplace (Gauss-Newton covariance, inflated by the reduced chi-square when > 1)
propagated to the head position and velocity, plus the wrist velocity's own error
(``WRIST_V_SIGMA`` per axis). No outgoing ball enters the swing.

    python -m cv.experiments.swing_spin.swing --out ART/swing.jsonl [--set dev he] [--workers 3]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares

from cv.experiments.racket_tracking.fuse import racket_at
from cv.experiments.racket_tracking.lift import camera_table, project, ray, sphere_roots
from cv.experiments.racket_tracking.sheets import index
from cv.experiments.swing_spin.common import (
    HIPS,
    PRODUCTION,
    SHOULDER,
    WRIST,
    code_identity,
    contact_sets,
    dominant_hands,
    ground_stroke,
    harvest_rows,
    he_strike_for,
    key,
    solved_rows,
)

HALF_S = 0.30
KNOT_S = 0.05
L0, L_SIGMA = 0.50, 0.04
DELTA_SIGMA = 0.15
SHOULDER_REACH = 1.2
ANCHOR_SIGMA = 0.30
SMOOTH_SIGMA = 4.0
SWITCH_S = 0.2
SCREEN_NFEV = 25
REFINE_TOP = 4
UNIT_SIGMA = 0.05
WRIST_V_SIGMA = 2.0
MIN_DETS = 4


def knots() -> np.ndarray:
    inner = np.arange(-HALF_S, HALF_S + 1e-9, KNOT_S)
    return np.r_[
        inner[0] - KNOT_S * np.arange(3, 0, -1), inner, inner[-1] + KNOT_S * np.arange(1, 4)
    ]


KNOTS = knots()
NB = len(KNOTS) - 4
_EYE = BSpline(KNOTS, np.eye(NB), 3, extrapolate=True)
_DEYE = _EYE.derivative()


def basis(t: np.ndarray) -> np.ndarray:
    return _EYE(np.atleast_1d(t))


def dbasis(t: np.ndarray) -> np.ndarray:
    return _DEYE(np.atleast_1d(t))


def pose_index(match: str):
    from cv.pipeline.player_pose_3d import load_pose

    pose = load_pose(PRODUCTION / match / "pose" / "player_pose_3d_v1.npz")
    idx = {}
    for i, (clip, frame, side) in enumerate(zip(pose["clip"], pose["frame"], pose["side"])):
        idx[(str(clip), int(frame), int(side))] = i
    return idx, pose["joints_3d"]


def joint_track(frames, clip, side, idx, joints, j) -> np.ndarray:
    """(F, 3) joint positions over ``frames`` with gaps linearly interpolated (NaN if none)."""
    out = np.full((len(frames), 3), np.nan)
    for k, f in enumerate(frames):
        i = idx.get((clip, int(f), side))
        if i is not None and np.isfinite(joints[i, j]).all():
            out[k] = joints[i, j]
    ok = np.isfinite(out[:, 0])
    if ok.sum() < 2:
        return out
    fr = np.asarray(frames, float)
    for a in range(3):
        out[:, a] = np.interp(fr, fr[ok], out[ok, a])
    return out


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Swing:
    """Fit state for one contact."""

    def __init__(self, t, W, S, obs, t_c, X_c):
        self.t = t  # (F,) times of every window frame
        self.W = W  # (F, 3) wrist
        self.S = S  # (F, 3) shoulder
        self.obs = obs  # list of (k, P, uv, sigma)
        self.t_c = t_c
        self.X_c = X_c
        self.B = basis(t)
        self.Bc = basis(np.array([t_c]))[0]
        self.dBc = dbasis(np.array([t_c]))[0]
        fine = np.linspace(-HALF_S, HALF_S, 25)
        self.Bfine = basis(fine)

    def unpack(self, x):
        C = x[: 3 * NB].reshape(NB, 3)
        delta = x[3 * NB : 3 * NB + 3]
        L = x[3 * NB + 3]
        return C, delta, L

    def heads(self, x, B=None, W=None):
        C, delta, L = self.unpack(x)
        s = (self.B if B is None else B) @ C
        return (self.W if W is None else W) + delta + L * unit(s)

    def wrist_at_contact(self):
        W_c = np.array([np.interp(self.t_c, self.t, self.W[:, a]) for a in range(3)])
        dt = np.gradient(self.W, self.t, axis=0)
        Wd_c = np.array([np.interp(self.t_c, self.t, dt[:, a]) for a in range(3)])
        return W_c, Wd_c

    def head_state(self, x):
        """Head position and velocity at the fitted contact time."""
        C, delta, L = self.unpack(x)
        s = self.Bc @ C
        ds = self.dBc @ C
        ns = np.linalg.norm(s)
        u = s / ns
        du = ds / ns - s * float(s @ ds) / ns**3
        W_c, Wd_c = self.wrist_at_contact()
        return W_c + delta + L * u, Wd_c + L * du, u

    def residuals(self, x):
        C, delta, L = self.unpack(x)
        H = self.heads(x)
        out = []
        for k, P, uv, sigma in self.obs:
            out.append((project(P, H[k]) - uv) / sigma)
        r_px = np.concatenate(out) if out else np.zeros(0)
        s_fine = self.Bfine @ C
        r_unit = (np.linalg.norm(s_fine, axis=1) - 1.0) / UNIT_SIGMA
        reach = np.linalg.norm(H - self.S, axis=1) - SHOULDER_REACH
        r_reach = np.where(np.isfinite(reach), np.maximum(reach, 0.0), 0.0) / 0.05
        r_smooth = (C[2:] - 2 * C[1:-1] + C[:-2]).ravel() / SMOOTH_SIGMA
        Hc, _, _ = self.head_state(x)
        r_anchor = (Hc - self.X_c) / ANCHOR_SIGMA
        return np.concatenate(
            [r_px, r_unit, r_reach, r_smooth, delta / DELTA_SIGMA, [(L - L0) / L_SIGMA], r_anchor]
        )

    def n_px(self):
        return 2 * len(self.obs)


def init_from_directions(sw: Swing, dirs: dict[int, np.ndarray]) -> np.ndarray:
    """Least-squares spline through per-frame unit directions (plus a smoothness ridge)."""
    ks = sorted(dirs)
    A = sw.B[ks]
    Y = np.stack([dirs[k] for k in ks])
    D2 = np.zeros((NB - 2, NB))
    for i in range(NB - 2):
        D2[i, i : i + 3] = [1, -2, 1]
    lam = 0.3
    M = np.vstack([A, lam * D2, 1e-3 * np.eye(NB)])
    C = np.linalg.lstsq(M, np.vstack([Y, np.zeros((NB - 2, 3)), np.zeros((NB, 3))]), rcond=None)[0]
    return np.r_[C.ravel(), np.zeros(3), L0]


def branch_inits(sw: Swing, rays: dict[int, tuple]) -> list[tuple[str, np.ndarray]]:
    """Starts over the depth branches of every detected frame.

    Each detected head lies on one of two points of its camera ray at racket length from the
    wrist (racket tipped toward or away from the camera). A swing through the contact usually
    crosses from one to the other (the forward swing runs largely along the line of sight of a
    baseline camera), so the starts are: all-near, all-far, and one switch (either way) between
    every pair of consecutive detections within ``SWITCH_S`` of the contact.
    """
    ks = sorted(rays)
    if not ks:
        return []
    C0 = None
    typed = {}
    for k in ks:
        roots = rays[k]
        if len(roots) == 1:
            typed[k] = (roots[0], roots[0])
            continue
        typed[k] = (roots[0], roots[1])  # t ascending: nearer the camera first
    del C0
    plans = [("near", lambda k: 0), ("far", lambda k: 1)]
    for a, b in zip(ks, ks[1:]):
        tm = 0.5 * (sw.t[a] + sw.t[b])
        if abs(tm) > SWITCH_S:
            continue
        plans.append((f"near>far@{tm:+.3f}", lambda k, b=b: 0 if k < b else 1))
        plans.append((f"far>near@{tm:+.3f}", lambda k, b=b: 1 if k < b else 0))
    inits = []
    for name, pick in plans:
        dirs = {k: unit(typed[k][pick(k)] - sw.W[k]) for k in ks}
        inits.append((name, init_from_directions(sw, dirs)))
    return inits


def fit_swing(sw: Swing, rays: dict[int, tuple]) -> dict | None:
    # screen every start briefly, then refine the most promising ones
    screened = []
    for name, x0 in branch_inits(sw, rays):
        sol = least_squares(
            sw.residuals, x0, loss="soft_l1", f_scale=2.0, max_nfev=SCREEN_NFEV, x_scale="jac"
        )
        screened.append((sol.cost, name, sol))
    screened.sort(key=lambda s: s[0])
    fits = []
    for cost, name, sol in screened:
        if len(fits) < REFINE_TOP:
            sol = least_squares(
                sw.residuals, sol.x, loss="soft_l1", f_scale=2.0, max_nfev=300, x_scale="jac"
            )
        fits.append((sol.cost, name, sol))
    if not fits:
        return None
    fits.sort(key=lambda s: s[0])
    best_cost, best_name, sol = fits[0]
    x = sol.x
    J = sol.jac
    m, n = J.shape
    r = sw.residuals(x)
    px = r[: sw.n_px()].reshape(-1, 2)
    px_px = np.array([np.linalg.norm(px[i]) * o[3] for i, o in enumerate(sw.obs)])
    chi2 = float(np.sum(r**2))
    red = max(1.0, chi2 / max(m - n, 1))
    JtJ = J.T @ J
    cov = np.linalg.pinv(JtJ) * red
    # numerical gradient of the contact head state
    H0, V0, u0 = sw.head_state(x)
    G = np.zeros((6, n))
    for j in range(n):
        dx = np.zeros(n)
        dx[j] = 1e-6 * max(1.0, abs(x[j]))
        Hp, Vp, _ = sw.head_state(x + dx)
        G[:, j] = np.r_[Hp - H0, Vp - V0] / dx[j]
    cov_hv = G @ cov @ G.T
    cov_hv[3:, 3:] += np.eye(3) * WRIST_V_SIGMA**2
    # sampled path (per frame) and speed profile
    H = sw.heads(x)
    tt = np.linspace(-HALF_S, HALF_S, 121)
    W_f = np.stack([np.interp(tt, sw.t, sw.W[:, a]) for a in range(3)], axis=1)
    Hf = sw.heads(x, B=basis(tt), W=W_f)
    speed = np.linalg.norm(np.gradient(Hf, tt, axis=0), axis=1)
    near = np.abs(tt - sw.t_c) <= 0.1
    # branch ambiguity: every start's contact velocity with its likelihood weight exp(-dcost)
    alts = []
    for cost, name, alt in fits:
        _, Va, _ = sw.head_state(alt.x)
        alts.append({"start": name, "cost": float(cost), "V_c": Va.round(3).tolist()})
    weights = np.exp(-(np.array([a["cost"] for a in alts]) - best_cost))
    Vs = np.array([a["V_c"] for a in alts])
    wn = weights / weights.sum()
    Vbar = wn @ Vs
    cov_mix = cov_hv[3:, 3:] + (wn[:, None] * (Vs - Vbar)).T @ (Vs - Vbar)
    _, delta, L = sw.unpack(x)
    return {
        "head_c": H0.tolist(),
        "V_c": V0.tolist(),
        "speed_c": float(np.linalg.norm(V0)),
        "axis_c": u0.tolist(),
        "cov_head_V": cov_hv.tolist(),
        "sigma_V": np.sqrt(np.diag(cov_hv[3:, 3:])).tolist(),
        "peak_speed": float(speed[near].max()),
        "path_t": tt[::4].round(4).tolist(),
        "path": Hf[::4].round(4).tolist(),
        "frame_heads": H.round(4).tolist(),
        "px_rms": float(np.sqrt(np.mean(px_px**2))) if len(px_px) else None,
        "px_median": float(np.median(px_px)) if len(px_px) else None,
        "n_dets": len(sw.obs),
        "cost": float(sol.cost),
        "start": best_name,
        "alternatives": sorted(alts, key=lambda a: a["cost"])[:6],
        "sigma_V_mixture": np.sqrt(np.diag(cov_mix)).tolist(),
        "cov_V_mixture": cov_mix.tolist(),
        "reduced_chi2": red,
        "delta": delta.tolist(),
        "L": float(L),
        "nfev": int(sol.nfev),
    }


def build(m: dict, fused: dict, cams: dict, pidx: dict, joints: np.ndarray) -> tuple | None:
    fps = float(m["fps"])
    side = 0 if m["side"] == "near" else 1
    hand = m.get("hand") or "right"
    frames = [f for f in m["frames"] if abs((f - m["frame"]) / fps) <= HALF_S + 1e-9]
    if len(frames) < 6:
        return None
    W = joint_track(frames, m["clip"], side, pidx, joints, WRIST[hand])
    S = joint_track(frames, m["clip"], side, pidx, joints, SHOULDER[hand])
    if not np.isfinite(W).all():
        return None
    t = (np.asarray(frames, float) - float(m["frame"])) / fps
    obs, rays = [], {}
    for k, f in enumerate(frames):
        det, P = fused.get(f), cams.get(f)
        if det is None or P is None:
            continue
        uv = np.asarray(det["head"], float)
        sigma = max(2.0, 0.025 * float(det["box_h"]))
        obs.append((k, P, uv, sigma))
        C, d = ray(P, uv)
        roots, _ = sphere_roots(C, d, W[k], L0)
        rays[k] = roots
    if len(obs) < MIN_DETS:
        return None
    sw = Swing(t, W, S, obs, 0.0, np.asarray(m["xyz"], float))
    return sw, rays, frames


def hips_at(m, pidx, joints):
    side = 0 if m["side"] == "near" else 1
    i = pidx.get((m["clip"], round(m["frame"]), side))
    if i is None:
        return None
    return np.nanmean(joints[i, list(HIPS)], axis=0)


def match_job(job) -> list[dict]:
    match, metas = job
    pidx, joints = pose_index(match)
    out = []
    seg_cache, rv_cache = {}, {}
    for m in metas:
        dets = m["dets"]
        if dets not in seg_cache:
            seg_cache[dets] = index(Path(dets) / "yolo_yolo26x-seg_640.jsonl")
            rv_cache[dets] = index(Path(dets) / "racketvision.jsonl")
        seg, rv = seg_cache[dets], rv_cache[dets]
        cam_path = Path(m["recut"]) / "cameras" / match / f"{m['attempt']}.json"
        row = {
            k: m.get(k)
            for k in (
                "contact_id",
                "set",
                "match",
                "attempt",
                "frame",
                "side",
                "stroke",
                "hand",
                "fps",
                "xyz",
                "v_in",
                "v_out",
                "he_hitter",
                "he_strike",
            )
        }
        row["fps_class"] = "25-30" if float(m["fps"]) < 40 else "50-60"
        h = hips_at(m, pidx, joints)
        row["hips"] = None if h is None or not np.isfinite(h).all() else h.tolist()
        if not cam_path.is_file():
            out.append({**row, "status": "no_camera"})
            continue
        fused = {}
        for f in m["frames"]:
            x = racket_at(m, f, seg.get((m["contact_id"], f)), rv.get((m["contact_id"], f)))
            if x is not None:
                fused[f] = x
        built = build(m, fused, camera_table(cam_path), pidx, joints)
        if built is None:
            out.append({**row, "status": "too_few"})
            continue
        sw, rays, frames = built
        try:
            fit = fit_swing(sw, rays)
        except (np.linalg.LinAlgError, ValueError) as exc:
            out.append({**row, "status": f"fit_error:{exc}"})
            continue
        if fit is None:
            out.append({**row, "status": "no_init"})
            continue
        # the camera ray at the head: the swing measures velocity across it, not along it
        f_c = min(frames, key=lambda f: abs(f - m["frame"]))
        cams = camera_table(cam_path)
        if f_c in cams:
            C = np.linalg.solve(cams[f_c][:, :3], -cams[f_c][:, 3])
            ray_d = np.asarray(fit["head_c"]) - C
            fit["ray_dir"] = (ray_d / np.linalg.norm(ray_d)).tolist()
        fit["frames"] = frames
        fit["det_frames"] = [frames[k] for k, *_ in sw.obs]
        fit["wrist"] = sw.W.round(4).tolist()
        out.append({**row, "status": "ok", **fit})
    return out


def prepare() -> list[dict]:
    """Every recut contact with hand, stroke and (Hawk-Eye set) the aligned strike attached."""
    sets = contact_sets()
    he_harvest = harvest_rows("contacts_hepose")
    he_keys = {key(m["attempt"], m["frame"]) for m in sets["he"]}
    solved = solved_rows("solved_hepose", he_keys)
    metas = []
    for m in sets["dev"]:
        metas.append(m)
    for m in sets["he"]:
        s = solved.get(key(m["attempt"], m["frame"])) or {}
        m["hand"] = s.get("hand")
        h = he_harvest.get(key(m["attempt"], m["frame"])) or {}
        m["serve"] = bool(h.get("serve"))
        strike = he_strike_for(m["match"], m["attempt"], m["frame"])
        m["he_strike"] = strike
        m["he_hitter"] = strike["hitter"] if strike else None
        m["stroke"] = (
            "serve"
            if m["serve"]
            else (s.get("kind") if s.get("kind") in ("volley", "overhead") else "groundstroke")
        )
        metas.append(m)
    return metas


def assign_ground_strokes(rows: list[dict]) -> None:
    """Hawk-Eye set: forehand/backhand from the hitter's dominant hand (serves) and the hips."""
    he = [r for r in rows if r["set"] == "he"]
    dom = dominant_hands(he)
    for r in he:
        if r["stroke"] == "groundstroke":
            hips = np.asarray(r["hips"], float) if r.get("hips") else None
            r["stroke"] = ground_stroke(r["xyz"], r["side"], hips, dom.get(r.get("he_hitter")))
            r["dominant"] = dom.get(r.get("he_hitter"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--set", nargs="+", default=["dev", "he"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    metas = [m for m in prepare() if m["set"] in args.set]
    if args.limit:
        metas = metas[: args.limit]
    by_match = defaultdict(list)
    for m in metas:
        by_match[m["match"]].append(m)
    identity = code_identity()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for got in pool.map(match_job, sorted(by_match.items())):
            rows.extend(got)
            print(
                got[0]["match"] if got else "-",
                len(got),
                sum(r["status"] == "ok" for r in got),
                flush=True,
            )
    assign_ground_strokes(rows)
    with open(args.out, "w") as handle:
        for r in rows:
            r["code"] = identity
            handle.write(json.dumps(r) + "\n")
    print(len(rows), "rows;", sum(r["status"] == "ok" for r in rows), "fitted")


if __name__ == "__main__":
    main()
