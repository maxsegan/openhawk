"""Step 3: one physical solution per contact from the swing, the inbound and the outbound ball.

Question: with the racket velocity at impact measured by the swing (step 1), the inbound ball
and the outbound ball through its bounce, how well are the racket face, the racket velocity
and the outgoing spin determined, and how much does each input narrow them?

Model (round one's Cross racket, ``racket_impact.racket_model``): for a fixed face normal n the
racket hit is LINEAR in the racket velocity V and the inbound velocity v_in,

    v_out = (I - a P_t + e n n^T) V + (a P_t - e n n^T) v_in + b q
    w_out = (w_in . n) n + n x (c q + d P_t (v_in - V)) / R,     q = R w_in x n, P_t = I - n n^T

so with Gaussian evidence the posterior over (V, v_in) given n is Gaussian and the evidence
p(data | n) is closed-form. The face posterior is that evidence over a Fibonacci grid of
normals (uniform prior, physical bounds of round one applied at each normal's posterior mean).
Spin top/side components are taken in the outgoing frame of the observed launch direction.

Evidence terms (each can be switched off; that is the ablation):

* ``swing``: the racket velocity across the camera ray ~ N(P V_swing, P Sigma_swing P + 3^2 P)
  from ``swing.py`` (P projects across the ray); along the ray, and without the swing, sd 30 m/s;
* ``inbound``: v_in ~ N(fitted, 1 m/s^2 I); without it N(fitted, 8^2 I). Serves: a toss at rest;
* ``out_v``: the outbound launch velocity (Laplace marginal of ``flights.py``);
* ``out_spin``: its top/side spin as well, from the flight before the bounce (``pre``) or
  through the bounce (``shipped`` law or ``cross``);
* ``aim``: no outgoing ball at all; instead the launch direction toward the middle of the other
  half (azimuth sd 8 deg) at the stroke's typical elevation (sd 6 deg), speed free. Used only
  for the swing-alone baseline (step 2).

    python -m cv.experiments.swing_spin.joint --swing ART/swing.jsonl --flights ART/flights.jsonl \\
        --out ART/joint.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from cv.experiments.racket_impact import racket_model as rm
from cv.experiments.racket_impact.harvest import spin_basis
from cv.experiments.swing_spin.common import code_identity, harvest_rows, jsonl, key

A_, B_, C_, D_ = rm.CROSS
E = rm.E_A
R = rm.R_BALL
NORMALS = 3000
SAMPLES = 4000
V_BROAD = 30.0
FLIGHT_INFLATE = float(
    __import__("os").environ.get("SWING_FLIGHT_INFLATE", "3.0")
)  # sd multiplier: pixel errors are correlated
SWING_FLOOR = 3.0  # m/s per across-ray axis: model error floor on the swing
VIN_SIGMA = 1.0
VIN_BROAD = 8.0
AIM_AZ_SD = math.radians(8.0)
AIM_EL_SD = math.radians(6.0)
NET_Y = 11.885
CENTRE_X = 5.485
AIM_EL = {"serve": -6.0, "rally": 8.0}  # typical launch elevation (deg), round one's medians

ARMS = {
    # name: (swing, inbound, outbound evidence)
    "family": (False, True, "v"),
    "out_pre": (False, True, "pre"),
    "out_bounce": (False, True, "shipped"),
    "out_bounce_cross": (False, True, "cross"),
    "swing_aim": (True, True, "aim"),
    "swing_out_v": (True, True, "v"),
    "joint_pre": (True, True, "pre"),
    "joint": (True, True, "shipped"),
    "joint_cross": (True, True, "cross"),
    "joint_no_inbound": (True, False, "shipped"),
}


def linear_map(n: np.ndarray, w_in: np.ndarray):
    """For each normal: M (N, 6, 6) and c (N, 6) with [v_out; w_out] = M [V; v_in] + c."""
    N = len(n)
    nn = np.einsum("ni,nj->nij", n, n)
    eye3 = np.broadcast_to(np.eye(3), (N, 3, 3))
    Pt = eye3 - nn
    q = R * np.cross(np.broadcast_to(w_in, (N, 3)), n)
    q = q - np.einsum("ni,ni->n", q, n)[:, None] * n
    M = np.zeros((N, 6, 6))
    M[:, :3, :3] = eye3 - A_ * Pt + E * nn
    M[:, :3, 3:] = A_ * Pt - E * nn
    # w_out = (w_in.n) n + n x (c q + d Pt v_in - d Pt V) / R
    cross_n = np.zeros((N, 3, 3))  # [n]_x
    cross_n[:, 0, 1], cross_n[:, 0, 2] = -n[:, 2], n[:, 1]
    cross_n[:, 1, 0], cross_n[:, 1, 2] = n[:, 2], -n[:, 0]
    cross_n[:, 2, 0], cross_n[:, 2, 1] = -n[:, 1], n[:, 0]
    K = cross_n @ Pt * (D_ / R)
    M[:, 3:, :3] = -K
    M[:, 3:, 3:] = K
    c = np.zeros((N, 6))
    c[:, :3] = B_ * q
    c[:, 3:] = (
        np.einsum("ni,ni->n", np.broadcast_to(w_in, (N, 3)), n)[:, None] * n
        + np.einsum("nij,nj->ni", cross_n, C_ * q) / R
    )
    return M, c


def aim_direction(xyz, kind: str) -> np.ndarray:
    """Unit launch direction toward the middle of the other half (serves: the diagonal box)."""
    near = xyz[1] < NET_Y
    if kind == "serve":
        tx = CENTRE_X - 2.06 if xyz[0] > CENTRE_X else CENTRE_X + 2.06
        ty = NET_Y + 3.2 if near else NET_Y - 3.2
    else:
        tx, ty = CENTRE_X, (NET_Y + 6.4 if near else NET_Y - 6.4)
    az = np.array([tx - xyz[0], ty - xyz[1], 0.0])
    az /= np.linalg.norm(az)
    el = math.radians(AIM_EL["serve" if kind == "serve" else "rally"])
    return math.cos(el) * az + math.sin(el) * np.array([0, 0, 1.0])


def observation(flight: dict | None, variant: str, v_out_ref: np.ndarray, kind: str, xyz):
    """Rows H (k, 6) over [v_out; w_out], value y (k,), covariance S (k, k)."""
    basis = spin_basis(v_out_ref)
    if variant == "aim":
        # direction only: two constraints perpendicular to the aimed direction
        want = aim_direction(xyz, kind)
        e1 = np.cross(want, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(e1, want)
        speed = float(np.linalg.norm(v_out_ref))
        H = np.zeros((2, 6))
        H[0, :3] = e1
        H[1, :3] = e2
        S = np.diag([(speed * AIM_AZ_SD) ** 2, (speed * AIM_EL_SD) ** 2])
        return H, np.zeros(2), S
    src = flight["pre"] if variant in ("v", "pre") else flight[variant]
    x = np.asarray(src["x"], float)
    cov = np.asarray(src["cov"], float) * FLIGHT_INFLATE**2
    if variant == "v":
        H = np.zeros((3, 6))
        H[:, :3] = np.eye(3)
        return H, x[:3], cov[:3, :3]
    H = np.zeros((5, 6))
    H[:3, :3] = np.eye(3)
    H[3, 3:] = basis[0]
    H[4, 3:] = basis[1]
    return H, x, cov


def posterior(
    row: dict,
    flight: dict | None,
    swing_on: bool,
    inbound_on: bool,
    variant: str,
    normals: np.ndarray,
    rng: np.random.Generator,
) -> dict:
    kind = "serve" if row["serve"] else "rally"
    v_in_hat = np.zeros(3) if row["serve"] else np.asarray(row["v_in"], float)
    w_in = np.zeros(3) if row["serve"] else np.asarray(row["w_in"], float)
    if variant == "aim":
        # no outgoing ball: the aimed direction at the swing's speed sets the frame
        v_ref = aim_direction(row["xyz"], kind) * max(float(np.linalg.norm(row["swing_V"])), 15.0)
        normals = rm.hemisphere(v_ref - v_in_hat, NORMALS)
    else:
        v_ref = np.asarray(flight["pre"]["x"][:3], float)
    # prior over z = [V; v_in]
    m0 = np.zeros(6)
    S0 = np.zeros((6, 6))
    if swing_on:
        # the swing measures the racket velocity ACROSS the camera ray (the picture plane); the
        # along-ray part (for a baseline camera, the forward drive) stays broad
        d = np.asarray(row["ray_dir"], float)
        Pp = np.eye(3) - np.outer(d, d)
        cov = Pp @ np.asarray(row["swing_cov"], float) @ Pp + Pp * SWING_FLOOR**2
        m0[:3] = Pp @ np.asarray(row["swing_V"], float)
        S0[:3, :3] = cov + np.outer(d, d) * V_BROAD**2
    else:
        S0[:3, :3] = np.eye(3) * V_BROAD**2
    m0[3:] = v_in_hat
    sd_in = 1e-3 if row["serve"] else (VIN_SIGMA if inbound_on else VIN_BROAD)
    S0[3:, 3:] = np.eye(3) * sd_in**2
    H, y, Sy = observation(flight, variant, v_ref, kind, row["xyz"])
    M, c = linear_map(normals, w_in)
    G = np.einsum("ki,nij->nkj", H, M)  # (N, k, 6)
    pred = np.einsum("nkj,j->nk", G, m0) + np.einsum("ki,ni->nk", H, c)
    Spred = np.einsum("nkj,jl,nml->nkm", G, S0, G) + Sy
    resid = y - pred
    Sinv = np.linalg.inv(Spred)
    maha = np.einsum("nk,nkm,nm->n", resid, Sinv, resid)
    _, logdet = np.linalg.slogdet(Spred)
    loglik = -0.5 * (maha + logdet)
    # posterior over z given n
    K = np.einsum("jl,nkl,nkm->njm", S0, G, Sinv)  # (N, 6, k)
    zmean = m0 + np.einsum("njm,nm->nj", K, resid)
    zcov = S0 - np.einsum("njk,nkl,lm->njm", K, G, S0)
    V = zmean[:, :3]
    v_in = zmean[:, 3:]
    # physical bounds at the posterior mean (round one)
    u = v_in - V
    un = np.einsum("ni,ni->n", u, normals)
    speed = np.linalg.norm(V, axis=1)
    incidence = rm.angle_deg(-u, normals)
    brush = np.where(speed > 3.0, rm.angle_deg(V, normals), 0.0)
    vn = np.einsum("ni,ni->n", V, normals)
    feasible = (
        (un < 0)
        & (incidence <= rm.MAX_INCIDENCE_DEG)
        & (speed <= rm.MAX_SPEED["serve" if kind == "serve" else "rally"])
        & (brush <= rm.MAX_BRUSH_DEG)
        & (vn >= rm.MIN_FORWARD_SPEED)
    )
    if not feasible.any():
        return {"status": "no_feasible_face"}
    logw = np.where(feasible, loglik, -np.inf)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    # samples: normal by weight, then z | n
    idx = rng.choice(len(normals), SAMPLES, p=w)
    out_spin = []
    out_basis = spin_basis(v_ref)
    draws_V = []
    for i in np.unique(idx):
        k = int((idx == i).sum())
        ev, evec = np.linalg.eigh(0.5 * (zcov[i] + zcov[i].T))
        L = evec * np.sqrt(np.clip(ev, 0.0, None))
        z = zmean[i] + rng.standard_normal((k, 6)) @ L.T
        out = z @ M[i].T + c[i]
        out_spin.append(
            np.c_[
                out[:, 3:] @ out_basis[0],
                out[:, 3:] @ out_basis[1],
                np.linalg.norm(out[:, 3:], axis=1),
                np.linalg.norm(out[:, :3], axis=1),
            ]
        )
        draws_V.append(z[:, :3])
    spin = np.vstack(out_spin)
    Vd = np.vstack(draws_V)
    imap = int(np.argmax(w))
    n_map = normals[imap]
    n_mean = (w[:, None] * normals).sum(0)
    n_mean /= np.linalg.norm(n_mean)
    ang = rm.angle_deg(normals, n_mean)
    order = np.argsort(ang)
    cone90 = float(ang[order][np.searchsorted(np.cumsum(w[order]), 0.9)])
    pitch = np.degrees(np.arcsin(np.clip(normals[:, 2], -1, 1)))
    q = lambda a, p: float(np.quantile(a, p))  # noqa: E731
    return {
        "status": "ok",
        "top_mean": float(spin[:, 0].mean()),
        "top_q": [q(spin[:, 0], p) for p in (0.05, 0.5, 0.95)],
        "side_mean": float(spin[:, 1].mean()),
        "side_q": [q(spin[:, 1], p) for p in (0.05, 0.5, 0.95)],
        "spin_mag_q": [q(spin[:, 2], p) for p in (0.05, 0.5, 0.95)],
        "p_topspin": float((spin[:, 0] > 0).mean()),
        "out_speed_q": [q(spin[:, 3], p) for p in (0.05, 0.5, 0.95)],
        "V_mean": Vd.mean(0).round(3).tolist(),
        "V_speed_q": [q(np.linalg.norm(Vd, axis=1), p) for p in (0.05, 0.5, 0.95)],
        "face_map": n_map.round(4).tolist(),
        "face_mean": n_mean.round(4).tolist(),
        "face_cone90_deg": cone90,
        "face_pitch_q": [
            float(np.interp(p, np.cumsum(w[np.argsort(pitch)]), np.sort(pitch)))
            for p in (0.05, 0.5, 0.95)
        ],
        "feasible_share": float(feasible.mean()),
        "evidence_max": float(loglik[feasible].max()),
    }


def ray_direction(s: dict) -> list[float]:
    """Camera ray at the swing's head at the contact (for swing rows written without it)."""
    from cv.experiments.racket_tracking.lift import camera_table, centre_of
    from cv.experiments.swing_spin.common import TRACKING

    recut = TRACKING / ("recut" if s["set"] == "dev" else "recut_timing")
    cams = camera_table(recut / "cameras" / s["match"] / f"{s['attempt']}.json")
    f = min(cams, key=lambda f: abs(f - s["frame"]))
    d = np.asarray(s["head_c"], float) - centre_of(cams[f])
    return (d / np.linalg.norm(d)).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--swing", help="swing.jsonl (omit with --he-v2: ball-side arms only)")
    parser.add_argument("--he-v2", help="contacts_he_v2.jsonl: Hawk-Eye-aligned contacts, no swing")
    parser.add_argument("--flights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    args = parser.parse_args()
    harvest = {
        **harvest_rows("contacts_prod"),
        **harvest_rows("contacts_hepose"),
        **harvest_rows("contacts_he_v2"),
    }
    if args.he_v2:
        from cv.experiments.swing_spin.common import he_strike_for

        sources = []
        for r in jsonl(Path(args.he_v2)):
            strike = he_strike_for(r["match"], r["attempt"], r["frame"])
            if strike is None:
                continue
            sources.append(
                {
                    "status": "ok",
                    "set": "he_v2",
                    "contact_id": f"v{len(sources):04d}",
                    "match": r["match"],
                    "attempt": r["attempt"],
                    "frame": r["frame"],
                    "side": r["side"],
                    "stroke": "serve" if r["serve"] else "groundstroke",
                    "fps": r["fps"],
                    "he_strike": strike,
                }
            )
        arms = [a for a in args.arms if not ARMS[a][0]]
    else:
        sources = jsonl(Path(args.swing))
        arms = args.arms
    flights = {
        key(f["attempt"], f["frame"]): f
        for f in jsonl(Path(args.flights))
        if f.get("status") == "ok"
    }
    rng = np.random.default_rng(20261012)
    identity = code_identity()
    n_out = 0
    with open(args.out, "w") as handle:
        for s in sources:
            if s["status"] != "ok":
                continue
            k = key(s["attempt"], s["frame"])
            h = harvest.get(k)
            f = flights.get(k)
            if h is None or f is None:
                continue
            if not h["serve"] and not (h.get("v_in") and h.get("fit_in")):
                continue
            row = {
                "serve": bool(h["serve"]),
                "v_in": h.get("v_in"),
                "w_in": (h.get("fit_in") or {}).get("w_end"),
                "v_out": h["v_out"],
                "xyz": h["xyz"],
                "swing_V": s.get("V_c"),
                "swing_cov": s.get("cov_V_mixture"),
                "ray_dir": s.get("ray_dir") or (ray_direction(s) if s.get("V_c") else None),
            }
            if not row["serve"] and (row["w_in"] is None or None in row["w_in"]):
                row["w_in"] = [0.0, 0.0, 0.0]
            v_out = np.asarray(f["pre"]["x"][:3], float)
            normals = rm.hemisphere(
                v_out - (np.zeros(3) if row["serve"] else np.asarray(row["v_in"])), NORMALS
            )
            rec = {
                k2: s.get(k2)
                for k2 in (
                    "contact_id",
                    "set",
                    "match",
                    "attempt",
                    "frame",
                    "side",
                    "stroke",
                    "fps",
                    "fps_class",
                    "he_strike",
                )
            }
            rec["arms"] = {}
            for arm in arms:
                swing_on, inbound_on, variant = ARMS[arm]
                if variant in ("shipped", "cross") and variant not in f:
                    continue
                rec["arms"][arm] = posterior(row, f, swing_on, inbound_on, variant, normals, rng)
            rec["s6_spin_tsr"] = (h.get("fit_out") or {}).get("spin_tsr")
            rec["code"] = identity
            handle.write(json.dumps(rec) + "\n")
            n_out += 1
    print(n_out, "contacts")


if __name__ == "__main__":
    main()
