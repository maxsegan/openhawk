"""Post-fit terminal evidence for a point's last flight (owner rule: 2nd bounce / out / exit / net).

The planner names a last flight's ending from the event stream before the fit
(``s6_contact_components._ball_track_terminal``). When it cannot read the first bounce's court
position, or the last visible sample is not inside its 20 px border band, the ending stays a
span limit (``last_visible_sample``, ``point_end``, ...) even when the accepted fit itself shows
how the point ended. This module re-reads the ACCEPTED fit, with the S6 gates unchanged, and
names terminal evidence only where the fit and the native observations both support it:

* ``fit_bounces`` (arm B): a fitted bounce of the last flight that is observed on both sides
  (two-sided image-reversal witness, or native samples before and after it on the fitted path).
  The first such bounce out of the singles court by more than ``OUT_MARGIN_M`` is an out bounce;
  a supported bounce after a first bounce that is not clearly out is a second bounce.
* ``picture_exit`` (arm A): the last native sample sits next to the image border, the fitted
  path through the last samples (projected) leaves the picture within ``EXIT_MAX_SECONDS``, and
  the ball is not a lob leaving through the top that would land back in play.
* ``net_plane`` (arm N): the fitted path stops at the net plane, below the tape, inside the net's
  span, approaching from the hitter's side, with the last samples on the path. v2 makes it
  ENDPOINT-LOCAL: the fitted end is within ``NET_MAX_GAP_S`` of the last on-path sample, that
  sample is within ``NET_NEAR_M`` of the net plane, and a read AFTER the end
  (``view["post_read"]``, ``terminal_post_read.read_after`` over the raw detector candidates)
  covers at least ``NET_READ_MIN_FRAMES`` in-picture, DETECTOR-COVERED frames (v3: a frame no
  detector read is not absence; reads without ``candidate_frames`` abstain) without seeing the
  ball go on along the continuation past the net (more than ``NET_PASS_MAX_SHARE`` of the
  covered frames with hits after the 3rd frame that are nearer the continuation than a ball
  dropping at the end point). Without a post read there is no net evidence.
* ``post_second_bounce`` (arm B2, reopen 2026-10-28): the last flight's first fitted bounce is
  past the net and supported (as in arm B) but not clearly out, the ball track stops there, and
  the raw detector candidates AFTER the last sample (``view["post_second"]``,
  ``terminal_post_read.second_contact_read``) sit on the modelled rebound on both sides of its
  next ground contact (within ``BRACKET_S``): a second bounce seen by the detectors the track
  selector did not follow. Without that read there is no B2 evidence.
* ``ledger`` (arm C, a guard, never evidence on its own): the score ledger's point winner must
  agree with the hypothesis (out / net: the last hitter lost; second bounce: the hitter won).
  An unknown winner leaves the physical reading alone.

Every arm requires the last flight to be a real shot: bounces and exits on the far side of the
net from the hitter (a "flight" going backwards from a baseline is a structure error, e.g. a
serve's bounce named a contact). Nothing here changes a fit, adds an event or reads a label.

Switch ``TENNIS_TERMINAL_EVIDENCE``: ``off`` (default) or a comma list of arms
(``fit_bounces,picture_exit,net_plane,post_second_bounce,ledger``; ``on`` = all five).
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence

SCHEMA = "terminal_evidence_v3"
SWITCH = "TENNIS_TERMINAL_EVIDENCE"
ARMS = ("fit_bounces", "picture_exit", "net_plane", "post_second_bounce", "ledger")
#: Receipts that are not terminal evidence; only these are re-read.
SPAN_KINDS = frozenset(
    {"last_visible_sample", "point_end", "dead_ball", "held_camera", "camera_cut", None}
)

COURT_WIDTH_M = 10.97
COURT_LENGTH_M = 23.77
NET_Y_M = 11.885
SINGLES_HALF_WIDTH_M = 4.115
NET_CENTRE_M = 0.914
NET_POST_M = 1.07
NET_POST_OUTSIDE_M = 0.914
#: Same margin as the planner's out call (``s6_contact_components.OUT_BOUNCE_MARGIN_M``).
OUT_MARGIN_M = 0.75
#: A bounce on the far side of the net from the hitter.
CROSS_MARGIN_M = 0.5
#: Native samples that make a bounce observed on one side, inside ``SUPPORT_WINDOW_S``.
SUPPORT_SAMPLES = 2
SUPPORT_WINDOW_S = 0.5
#: A sample is on the fitted path when its reprojection error is at most this.
ON_PATH_PX = 15.0
IMAGE = (1920.0, 1080.0)
EXIT_BORDER_PX = 60.0
EXIT_MAX_SECONDS = 0.10
EXIT_TAIL_SAMPLES = 5
NET_PLANE_M = 0.15
#: v2 endpoint locality (reopen 2026-10-28): see ``net_plane``.
NET_MAX_GAP_S = 0.05
NET_NEAR_M = 1.0
NET_READ_MIN_FRAMES = 8
#: v3: the ball "went on" when more than this SHARE of the detector-covered frames have hits on
#: the continuation (v2 used an absolute 5 frames, which at 25 fps tolerated ~2 occluded frames
#: of a 12-frame read; the share tolerates ~200-270 ms at 25-60 fps; occlusion control in REPORT).
NET_PASS_MAX_SHARE = 0.2
GRAVITY = 9.81


def params() -> dict:
    """Every threshold a receipt depends on (each receipt carries them, with ``SCHEMA``)."""
    return {
        "out_margin_m": OUT_MARGIN_M,
        "cross_margin_m": CROSS_MARGIN_M,
        "support_samples": SUPPORT_SAMPLES,
        "support_window_s": SUPPORT_WINDOW_S,
        "on_path_px": ON_PATH_PX,
        "image": list(IMAGE),
        "exit_border_px": EXIT_BORDER_PX,
        "exit_max_seconds": EXIT_MAX_SECONDS,
        "exit_tail_samples": EXIT_TAIL_SAMPLES,
        "net_plane_m": NET_PLANE_M,
        "net_max_gap_s": NET_MAX_GAP_S,
        "net_near_m": NET_NEAR_M,
        "net_read_min_frames": NET_READ_MIN_FRAMES,
        "net_pass_max_share": NET_PASS_MAX_SHARE,
    }


def arms(environ: Mapping[str, str] | None = None) -> frozenset[str]:
    raw = (environ if environ is not None else os.environ).get(SWITCH, "off").strip().lower()
    if raw in ("", "off", "0", "none"):
        return frozenset()
    if raw in ("on", "all"):
        return frozenset(ARMS)
    chosen = frozenset(a.strip() for a in raw.split(",") if a.strip())
    unknown = chosen - set(ARMS)
    if unknown:
        raise ValueError(f"{SWITCH}: unknown arms {sorted(unknown)}")
    return chosen


def singles_out_by_m(x: float, y: float) -> float:
    """Distance outside the singles court in metres; negative inside."""
    wide = abs(x - 0.5 * COURT_WIDTH_M) - SINGLES_HALF_WIDTH_M
    deep = max(-y, y - COURT_LENGTH_M)
    return max(wide, deep)


def net_height(x: float) -> float:
    """Tape height at court ``x`` (linear sag from the posts to the centre strap)."""
    half = 0.5 * COURT_WIDTH_M + NET_POST_OUTSIDE_M
    t = min(1.0, abs(x - 0.5 * COURT_WIDTH_M) / half)
    return NET_CENTRE_M + t * (NET_POST_M - NET_CENTRE_M)


def _side(y: float) -> int:
    return -1 if y < NET_Y_M else 1


def _far_side(start_y: float, y: float) -> bool:
    """``y`` is past the net, seen from the hitter at ``start_y``, by ``CROSS_MARGIN_M``."""
    return _side(start_y) * (NET_Y_M - y) >= CROSS_MARGIN_M


# ------------------------------------------------------------------------------- arm B


def _samples_near(view: Mapping, frame: float, after: bool) -> int:
    window = SUPPORT_WINDOW_S * float(view["fps"])
    count = 0
    for s in view["samples"]:
        d = (s["frame"] - frame) if after else (frame - s["frame"])
        if 0 < d <= window and s["error_px"] is not None and s["error_px"] <= ON_PATH_PX:
            count += 1
    return count


def bounce_support(view: Mapping, bounce: Mapping) -> str | None:
    """How a fitted bounce is observed: ``witness`` (two-sided reversal) or ``samples``."""
    for w in view.get("witnesses") or ():
        frame = w.get("modeled_frame", w.get("supplied_frame"))
        if frame is None or abs(float(frame) - float(bounce["frame"])) > 1.5:
            continue
        if w.get("agrees") and w.get("two_sided_reversal"):
            return "witness"
    before = _samples_near(view, float(bounce["frame"]), after=False)
    after = _samples_near(view, float(bounce["frame"]), after=True)
    if before >= SUPPORT_SAMPLES and after >= SUPPORT_SAMPLES:
        return "samples"
    return None


def fit_bounces(view: Mapping) -> dict | None:
    start_y = view["start_xyz"][1]
    bounces = sorted(view["bounces"], key=lambda b: float(b["frame"]))
    if not bounces:
        return None
    first = bounces[0]
    if not _far_side(start_y, first["xyz"][1]):
        return None
    support = bounce_support(view, first)
    if support is None:
        return None
    out_by = singles_out_by_m(first["xyz"][0], first["xyz"][1])
    rows = [{"frame": float(first["frame"]), "xyz": list(first["xyz"]), "support": support}]
    if out_by > OUT_MARGIN_M:
        return {
            "kind": "out_bounce",
            "frame": float(first["frame"]),
            "out_by_m": round(out_by, 3),
            "bounces": rows,
        }
    for second in bounces[1:]:
        support2 = bounce_support(view, second)
        if support2 is None:
            continue
        rows.append(
            {"frame": float(second["frame"]), "xyz": list(second["xyz"]), "support": support2}
        )
        return {
            "kind": "second_bounce",
            "frame": float(second["frame"]),
            "first_out_by_m": round(out_by, 3),
            "bounces": rows,
        }
    return None


def post_second_bounce(view: Mapping) -> dict | None:
    start_y = view["start_xyz"][1]
    bounces = sorted(view["bounces"], key=lambda b: float(b["frame"]))
    read = view.get("post_second")
    if not bounces or not read or read.get("status") != "read" or not read.get("bracketed"):
        return None
    first = bounces[0]
    if not _far_side(start_y, first["xyz"][1]) or bounce_support(view, first) is None:
        return None
    out_by = singles_out_by_m(first["xyz"][0], first["xyz"][1])
    if out_by > OUT_MARGIN_M:
        return None  # arm B's out bounce
    second = float(read["ref_frame"]) + float(read["next_ground_s"]) * float(view["fps"])
    if second <= float(first["frame"]):
        return None
    return {
        "kind": "second_bounce",
        "frame": second,
        "first_out_by_m": round(out_by, 3),
        "first_bounce_frame": float(first["frame"]),
        "post_read": {
            "schema": read.get("schema"),
            "bracket_hits": read.get("bracket_hits"),
            "bracket_covered": read.get("bracket_covered"),
            "frames": read.get("frames"),
            "candidate_frames": read.get("candidate_frames"),
            "next_ground_xy": read.get("next_ground_xy"),
            "window_s": read.get("window_s"),
        },
    }


# ------------------------------------------------------------------------------- arm A


def _polyfit2(ts: Sequence[float], vs: Sequence[float]) -> tuple[float, float, float]:
    """Least-squares ``a + b t + c t^2`` (pure Python, small n)."""
    n = len(ts)
    if n < 3:
        b = (vs[-1] - vs[0]) / (ts[-1] - ts[0]) if n == 2 and ts[-1] != ts[0] else 0.0
        return vs[-1] - b * ts[-1], b, 0.0
    s = [sum(t**k for t in ts) for k in range(5)]
    r = [sum(v * t**k for t, v in zip(ts, vs)) for k in range(3)]
    m = [[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]]

    def det(a):
        return (
            a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
        )

    d = det(m)
    if abs(d) < 1e-12:
        return _polyfit2(ts[-2:], vs[-2:])
    out = []
    for col in range(3):
        mc = [row[:] for row in m]
        for i in range(3):
            mc[i][col] = r[i]
        out.append(det(mc) / d)
    return out[0], out[1], out[2]


def _border(x: float, y: float) -> tuple[str, float]:
    w, h = IMAGE
    return min((("left", x), ("top", y), ("right", w - x), ("bottom", h - y)), key=lambda e: e[1])


def _landing_y(view: Mapping) -> float | None:
    """Ballistic (drag-free) ground landing ``y`` from the fitted end state."""
    dense = view["dense"]
    if len(dense) < 2:
        return None
    (f0, *p0), (f1, *p1) = dense[-2], dense[-1]
    dt = (f1 - f0) / float(view["fps"])
    if dt <= 0:
        return None
    vy, vz = (p1[1] - p0[1]) / dt, (p1[2] - p0[2]) / dt
    z = max(p1[2], 0.0)
    t = (vz + math.sqrt(vz * vz + 2 * GRAVITY * z)) / GRAVITY
    return p1[1] + vy * t


def picture_exit(view: Mapping) -> dict | None:
    tail = [s for s in view["samples"] if s["owner"] is not None and s["predicted"] is not None]
    tail = tail[-EXIT_TAIL_SAMPLES:]
    if len(tail) < 3 or any(s["error_px"] is None or s["error_px"] > ON_PATH_PX for s in tail):
        return None
    last = tail[-1]
    edge, distance = _border(*last["owner"])
    if distance > EXIT_BORDER_PX:
        return None
    t0 = last["frame"]
    ts = [s["frame"] - t0 for s in tail]
    cx = _polyfit2(ts, [s["predicted"][0] for s in tail])
    cy = _polyfit2(ts, [s["predicted"][1] for s in tail])
    horizon = EXIT_MAX_SECONDS * float(view["fps"])
    w, h = IMAGE
    exit_after = None
    steps = max(1, int(math.ceil(horizon / 0.25)))
    for i in range(steps + 1):
        s = min(horizon, 0.25 * i)
        x = cx[0] + cx[1] * s + cx[2] * s * s
        y = cy[0] + cy[1] * s + cy[2] * s * s
        if x < 0 or y < 0 or x > w or y > h:
            exit_after = s
            break
    if exit_after is None:
        return None
    end = view["dense"][-1]
    start_y = view["start_xyz"][1]
    if not (_far_side(start_y, end[2]) or edge in ("left", "right")):
        return None
    if edge == "top":
        # A lob leaving through the top comes down again; only a landing clearly out of the
        # singles court beyond the receiver's baseline is an ending.
        land = _landing_y(view)
        if land is None or singles_out_by_m(end[1], land) <= OUT_MARGIN_M:
            return None
        if not _far_side(start_y, land):
            return None
    return {
        "kind": "picture_exit",
        "frame": float(t0),
        "edge": edge,
        "border_px": round(distance, 1),
        "exit_after_frames": round(exit_after, 2),
    }


# ------------------------------------------------------------------------------- arm N


def net_plane(view: Mapping) -> dict | None:
    return net_plane_reason(view)[0]


def net_plane_reason(view: Mapping) -> tuple[dict | None, str]:
    """(net evidence or None, the first rule that failed)."""
    dense = view["dense"]
    if len(dense) < 3:
        return None, "net_short"
    start_y = view["start_xyz"][1]
    f, x, y, z = dense[-1]
    if abs(y - NET_Y_M) > NET_PLANE_M:
        return None, "net_not_at_plane"
    if not (-NET_POST_OUTSIDE_M <= x <= COURT_WIDTH_M + NET_POST_OUTSIDE_M):
        return None, "net_outside_span"
    # Approaching from the hitter's side: ``y`` moves toward the net over the last states.
    side = _side(start_y)
    if side * (dense[-3][2] - NET_Y_M) <= 0 or not (side * (y - dense[-3][2]) < 0):
        return None, "net_not_approaching"
    if z > net_height(x):
        return None, "net_above_tape"
    tail = [s for s in view["samples"] if s["error_px"] is not None][-3:]
    if len(tail) < 3 or any(s["error_px"] > ON_PATH_PX for s in tail):
        return None, "net_tail_off_path"
    if any(_far_side(start_y, b["xyz"][1]) for b in view["bounces"]):
        return None, "net_far_bounce"
    # v2 endpoint locality: the end is observed, next to the net, and nothing goes on after it.
    last = tail[-1]
    gap_s = (f - last["frame"]) / float(view["fps"])
    if gap_s > NET_MAX_GAP_S:
        return None, "net_end_unobserved"
    last_y = _dense_at(dense, last["frame"])[1]
    if abs(last_y - NET_Y_M) > NET_NEAR_M:
        return None, "net_last_sample_far"
    read = view.get("post_read")
    if not read or read.get("status") != "read":
        return None, "net_no_post_read"
    if int(read.get("frames") or 0) < NET_READ_MIN_FRAMES:
        return None, "net_post_read_short"
    if "candidate_frames" not in read:
        return None, "net_post_read_unversioned"
    if int(read["candidate_frames"]) < NET_READ_MIN_FRAMES:
        return None, "net_post_read_uncovered"
    passed = int(read.get("continuation_frames_after_3") or 0)
    if passed > NET_PASS_MAX_SHARE * int(read["candidate_frames"]):
        return None, "net_ball_went_on"
    return {
        "kind": "net",
        "frame": float(f),
        "net_xyz": [round(x, 3), round(y, 3), round(z, 3)],
        "tape_m": round(net_height(x), 3),
        "gap_s": round(gap_s, 4),
        "last_sample_y": round(last_y, 3),
        "post_read": {
            "schema": read.get("schema"),
            "frames": int(read.get("frames") or 0),
            "candidate_frames": int(read["candidate_frames"]),
            "continuation_frames_after_3": passed,
        },
    }, "net"


def _dense_at(dense: Sequence[Sequence[float]], frame: float) -> list[float]:
    """Fitted (x, y, z) at ``frame`` (linear between dense states, clamped at the ends)."""
    if frame <= dense[0][0]:
        return list(dense[0][1:])
    for (f0, *p0), (f1, *p1) in zip(dense, dense[1:]):
        if f0 <= frame <= f1:
            w = 0.0 if f1 == f0 else (frame - f0) / (f1 - f0)
            return [a + w * (b - a) for a, b in zip(p0, p1)]
    return list(dense[-1][1:])


# ------------------------------------------------------------------------------- arm C


def ledger_consistent(kind: str, hitter_side: str, winner_side: str | None) -> bool | None:
    """Score-ledger agreement: out / net mean the last hitter lost; a second bounce, he won."""
    if winner_side is None:
        return None
    if kind in ("out_bounce", "net"):
        return winner_side != hitter_side
    if kind == "second_bounce":
        return winner_side == hitter_side
    return True


def adjudicate(
    view: Mapping | None, chosen: frozenset[str], winner_side: str | None = None
) -> dict:
    """Terminal evidence of one last flight, or the reason there is none."""
    base = {"schema": SCHEMA, "params": params(), "arms": sorted(chosen)}
    if view is not None:
        reads = read_coverage(view)
        if reads:
            base["post_reads"] = reads
    if view is None:
        return {**base, "kind": None, "reason": "no_view"}
    if view.get("receipt_kind") not in SPAN_KINDS:
        return {**base, "kind": None, "reason": "receipt_already_terminal"}
    hitter = "near" if view["start_xyz"][1] < NET_Y_M else "far"
    hypotheses = []
    for arm, rule in (
        ("fit_bounces", fit_bounces),
        ("picture_exit", picture_exit),
        ("post_second_bounce", post_second_bounce),
    ):
        if arm in chosen:
            found = rule(view)
            if found is not None:
                hypotheses.append({**found, "arm": arm})
    net_reason = None
    if "net_plane" in chosen:
        found, net_reason = net_plane_reason(view)
        if found is not None:
            hypotheses.append({**found, "arm": "net_plane"})
    base["net_reason"] = net_reason
    # Earliest physical ending first (a bounce out before the ball leaves the picture).
    hypotheses.sort(key=lambda h: h["frame"])
    rejected = []
    for h in hypotheses:
        agree = ledger_consistent(h["kind"], hitter, winner_side)
        h["ledger_agrees"] = agree
        if "ledger" in chosen and agree is False:
            rejected.append(h)
            continue
        return {
            **base,
            **h,
            "hitter_side": hitter,
            "winner_side": winner_side,
            "rejected": rejected,
        }
    return {
        **base,
        "kind": None,
        "reason": "ledger_conflict" if rejected else "no_supported_ending",
        "hitter_side": hitter,
        "winner_side": winner_side,
        "rejected": rejected,
    }


# ------------------------------------------------------------------------------- post reads


def read_coverage(view: Mapping) -> dict:
    """Schema and coverage of the post-flight reads attached to a view (receipt summary).
    ``coverage_flag``: the read had at least ``NET_READ_MIN_FRAMES`` in-picture frames but
    fewer detector-covered ones (absence there is not evidence; B2 is flagged, net abstains)."""
    out = {}
    for name in ("post_read", "post_second"):
        read = view.get(name)
        if not read:
            continue
        frames, covered = read.get("frames"), read.get("candidate_frames")
        out[name] = {
            "schema": read.get("schema"),
            "status": read.get("status"),
            "frames": frames,
            "candidate_frames": covered,
            "coverage_flag": frames is not None
            and frames >= NET_READ_MIN_FRAMES
            and (covered is None or covered < NET_READ_MIN_FRAMES),
        }
    return out


def with_post_reads(view: dict | None, camera, candidates: Mapping, scale: float, chosen) -> dict:
    """``view`` with the post-flight reads the chosen net / B2 arms need, over the raw detector
    candidates (``terminal_post_read``). No camera: no reads (those arms then abstain)."""
    if view is None or camera is None:
        return view
    from cv.pipeline import terminal_post_read

    out = dict(view)
    if "net_plane" in chosen:
        out["post_read"] = terminal_post_read.read_after(view, camera, candidates, scale)
    if "post_second_bounce" in chosen:
        out["post_second"] = terminal_post_read.second_contact_read(view, camera, candidates, scale)
    return out


# ------------------------------------------------------------------------------- adapters


def _scope(holder: Mapping) -> Mapping:
    return ((holder.get("context") or {}).get("observation_scope")) or {}


def view_from_result(holder: Mapping, flight: Mapping, dense: Mapping | None) -> dict | None:
    """View of a raw S6 result's last flight.

    ``holder``: the result (or component result) that fitted the flight; ``flight``: its
    verdict row; ``dense``: ``post_fit_checks.point_inputs`` dense state of the flight.
    """
    if not dense or not dense.get("positions"):
        return None
    start, end = float(flight["start_frame"]), float(flight["end_frame"])
    samples = []
    for row in (holder.get("measurement") or {}).get("native_projection") or []:
        frame = float(row["frame"])
        if start < frame <= end + 0.5 and row.get("owner") is not None:
            samples.append(
                {
                    "frame": frame,
                    "owner": [float(v) for v in row["owner"]],
                    "predicted": [float(v) for v in row["predicted"]]
                    if row.get("predicted") is not None
                    else None,
                    "error_px": None if row.get("error_px") is None else float(row["error_px"]),
                }
            )
    samples.sort(key=lambda s: s["frame"])
    terminal = _scope(holder).get("terminal_track_endpoint") or {}
    return {
        "fps": float(dense.get("fps") or 25.0),
        "receipt_kind": terminal.get("kind"),
        "start_frame": start,
        "end_frame": end,
        "start_xyz": list(dense["positions"][0]),
        "dense": [[float(f), *map(float, p)] for f, p in zip(dense["frames"], dense["positions"])],
        "bounces": [
            {"frame": float(b["frame"]), "xyz": list(b["x"])} for b in dense.get("bounces") or []
        ],
        "witnesses": flight.get("bounce_witness") or [],
        "latent_frames": (flight.get("latent_terminal_grounds") or {}).get("latent_frames") or [],
        "samples": samples,
    }


def view_from_document(doc: Mapping, local: int) -> dict | None:
    """View of a portal 3D document's flight ``local`` (published product outputs)."""
    rows = (doc.get("per_flight") or {}).get("flights") or []
    flight = next((r for r in rows if int(r["flight_index"]) == local), None)
    if flight is None:
        return None
    segment = f"flight_{local:02d}"
    fr = doc.get("frames") or {}
    dense = [
        [float(f), float(x), float(y), float(z)]
        for f, x, y, z, seg in zip(
            fr.get("frame") or [],
            fr.get("x") or [],
            fr.get("y") or [],
            fr.get("z") or [],
            fr.get("segment") or [],
        )
        if seg == segment and x is not None
    ]
    if len(dense) < 2:
        return None
    start, end = float(flight["start_frame"]), float(flight["end_frame"])
    samples = []
    for row in (doc.get("video_overlay") or {}).get("frames") or []:
        frame = float(row["frame"])
        if not (start < frame <= end + 0.5) or row.get("labeled_status") != "visible":
            continue
        if row.get("labeled_front") is None:
            continue
        samples.append(
            {
                "frame": frame,
                "owner": [float(v) for v in row["labeled_front"]],
                "predicted": None
                if row.get("fitted_projection") is None
                else [float(v) for v in row["fitted_projection"]],
                "error_px": None if row.get("fit_error_px") is None else float(row["fit_error_px"]),
            }
        )
    scope = (doc.get("review_context") or {}).get("observation_scope") or {}
    terminal = scope.get("terminal_track_endpoint") or {}
    return {
        "fps": float(doc.get("fps") or 25.0),
        "receipt_kind": terminal.get("kind"),
        "start_frame": start,
        "end_frame": end,
        "start_xyz": dense[0][1:],
        "dense": dense,
        "bounces": [
            {"frame": float(b["frame"]), "xyz": [float(b["x"]), float(b["y"]), float(b["z"])]}
            for b in doc.get("bounces") or []
            if b.get("segment") == segment
        ],
        "witnesses": flight.get("bounce_witness") or [],
        "latent_frames": (flight.get("latent_terminal_grounds") or {}).get("latent_frames") or [],
        "samples": samples,
    }


# ------------------------------------------------------------------------------- ledger


_POINTS = {"0": 0, "15": 1, "30": 2, "40": 3, "AD": 4, "A": 4}


def _score(row: Mapping) -> tuple | None:
    try:
        g1, g2 = int(row["games_1"]), int(row["games_2"])
        s1, s2 = int(row.get("sets_won_1") or 0), int(row.get("sets_won_2") or 0)
    except (KeyError, TypeError, ValueError):
        return None
    p1, p2 = str(row.get("points_1", "")).upper(), str(row.get("points_2", "")).upper()
    if p1 in _POINTS and p2 in _POINTS:
        return s1, s2, g1, g2, _POINTS[p1], _POINTS[p2]
    try:  # tiebreak counts
        return s1, s2, g1, g2, int(p1), int(p2)
    except ValueError:
        return None


def point_winner(before: tuple | None, after: tuple | None) -> int | None:
    """Player (1 or 2) who won the point between two score states (``before`` -> ``after``)."""
    if before is None or after is None:
        return None
    s1, s2, g1, g2, p1, p2 = before
    t1, t2, h1, h2, q1, q2 = after
    if (t1, t2) != (s1, s2) or (h1, h2) != (g1, g2):
        # Game (or set) changed hands: the one whose games or sets went up.
        up1 = t1 > s1 or (t1 == s1 and h1 > g1)
        up2 = t2 > s2 or (t2 == s2 and h2 > g2)
        if up1 and not up2:
            return 1
        if up2 and not up1:
            return 2
        return None
    if q1 > p1 and q2 == p2:
        return 1
    if q2 > p2 and q1 == p1:
        return 2
    # Deuce from advantage: the player who held AD lost the point.
    if (p1, p2) == (4, 3) and (q1, q2) == (3, 3):
        return 2
    if (p1, p2) == (3, 4) and (q1, q2) == (3, 3):
        return 1
    return None


def winner_by_point(rows: Sequence[Mapping]) -> dict[str, int]:
    """``{point_index: winner}`` from ledger rows.

    A row's score columns are the score BEFORE its point (the board during play; checked on
    the fresh panel: 27 of 27 strict out-bounce points then have the last hitter losing). The
    winner of point ``i`` is the change from point ``i`` to point ``i + 1``. Only consecutive
    points that both carry a ``score_grammar`` score are read; anything else is unknown.
    """
    last: dict[int, Mapping] = {}
    for row in rows:
        try:
            index = int(row["point_index"])
        except (KeyError, TypeError, ValueError):
            continue
        last[index] = row
    out = {}
    for index in sorted(last):
        row, following = last[index], last.get(index + 1)
        if following is None:
            continue
        if not all(
            str(r.get("score_source", "")).startswith("score_grammar") for r in (row, following)
        ):
            continue
        winner = point_winner(_score(row), _score(following))
        if winner is not None:
            out[str(index)] = winner
    return out


def winner_side(winner: int | None, server: int | None, server_side: str | None) -> str | None:
    """Court side (near/far) of the point winner from the ledger server and the serve side."""
    if winner is None or server is None or server_side not in ("near", "far"):
        return None
    other = "far" if server_side == "near" else "near"
    return server_side if int(winner) == int(server) else other
