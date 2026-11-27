"""Racket path around every shot (``TENNIS_RACKET_PATH``, default off): a product step.

Owner 2026-10-12: "make sure we also store racket path around shots in addition to spin
information". Per fitted contact of a match's kept attempts (the portal documents' contacts):

1. **Detect** the racket in every native frame within ``WINDOW_S`` of the contact, on a crop
   around the hitter, with the racket-tracking lane's two arms: YOLO26x-seg (COCO "tennis
   racket" outline) and RacketVision (RTMDet racket box + RTMPose 5 keypoints, its own venv,
   ``racket_detect_rv.py``). GPU, batched, under the product GPU lease.
2. **Fuse** per frame (``cv/experiments/racket_tracking/fuse.py`` rules): a detection's head
   point is kept only within ``REACH_BOXH`` hitter heights of the hitter's 2D wrist and away
   from the nose; when both arms pass and agree RacketVision, else the outline.
3. **Swing**: the swing-spin lane's smooth swing (``cv/experiments/swing_spin/swing.py``):
   head = published 3D wrist + a constant correction + racket length along a cubic B-spline
   direction, fitted to every fused head through the fitter's per-frame camera. Its
   uncertainty is the Gauss-Newton covariance (inflated by the reduced chi-square) plus the
   wrist's velocity error, propagated to every path sample. **Caveat (recorded per contact):**
   from a baseline broadcast camera the racket's motion ALONG the line of sight is not observed;
   the across-view velocity and the vertical speed are measured (vertical speed matches motion
   capture), the full speed reads 2-3x low and the along-view position comes from the reach
   prior.
4. **Joint face and spin** (``cv/experiments/swing_spin/joint.py``): per contact, the posterior
   over the racket face and racket velocity of round one's Cross racket from the swing's
   across-view velocity, the incoming ball and the outgoing ball (velocity, plus its top/side
   spin when the fit published one, i.e. with the spin package on). The outgoing evidence is
   the S6 fitted state with a fixed covariance (``OUT_V_SD``, ``OUT_SPIN_SD``) rather than the
   lane's per-contact flight refit (an approximation recorded per contact).

Per contact the record holds: the 3D racket-head path at native frame times with its sd, the
vertical racket speed and the across-view speed with sd, the path class (topspin / flat /
slice from the elevation of the head velocity at the hit; low confidence on far-side and serve
contacts, where the swing is weakest), detection coverage, the per-frame fused detections and
the joint face, racket velocity and spin with their ranges. Records go to
``OUT/racket/racket_path_v1.json`` (+ receipt), into ``MATCH_RESULT.json``
(``attempts[].racket_paths``) and, as a side layer, into the 3D viewer
(``portal/3d/data/racket/<clip>.json.gz``, bound as ``racket_layer``).

The step runs after the pose step and before compaction (it needs the native frames, the
fitter's cameras and the published pose). Off: nothing is read or written.

    python -m cv.pipeline.racket_path run --out RUN_DIR [--device 0]
    python -m cv.pipeline.racket_path published --match PUBLISHED --work DIR [--attempts K ...]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cv.pipeline import racket_f3ed

ENV = "TENNIS_RACKET_PATH"
VERSION = "racket_path_v2"
SCHEMA = "racket_path_v1"
LAYER_SCHEMA = "racket_path_layer_v1"
WINDOW_S = 0.30
REFINE_TOP = None  # swing starts refined after screening (None: the lane's 4)
# Optimisation knobs (owner 2026-10-13: dense near the hit, sparse further out; rounds in
# cv/experiments/spin_integration/REPORT.md, "Racket path optimisation"). The module values are
# the full-rate reference; ``apply_settings`` sets a preset or JSON over it.
DENSE_S = None  # detect every native frame within this of the hit (None: the whole window)
SPARSE_STEP = 1  # beyond DENSE_S, every n-th native frame (counted from the hit)
SPARSE_DT = None  # if set, the step is round(SPARSE_DT * fps) frames (frame-rate aware)
DECODE = "pil"  # "pil" (CPU, per detector) or "nvjpeg" (GPU batch decode, per detector)
BATCH = 32
ACCEPTED_ONLY = False  # only contacts that start or end an accepted flight
RV_DENSE_S = None  # if set, RacketVision only within this of the hit (the outline model everywhere)
SCREEN_NFEV = None  # swing-start screening evaluations (None: the lane's 25)
REFINE_NFEV = 300
RV_TOP = 1  # RacketVision boxes per frame given a pose (the fuse takes the best that passes)
SETTINGS_ENV = "TENNIS_RACKET_PATH_SETTINGS"  # "production" (default), "reference" or JSON
_R10 = {
    "decode": "nvjpeg",
    "batch": 64,
    "dense_s": 0.1,
    "sparse_step": 3,
    "accepted_only": True,
    "rv_dense_s": 0.1,
    "screen_nfev": 15,
    "refine_nfev": 100,
}
# v2 (racket-path-v2 lane, 2026-10-15; cv/experiments/racket_path_v2/REPORT.md): the swing
# follows the hit (dense knots, speed/acceleration bounds, smoothed wrist), the hitter is checked,
# runaway fits are rejected, one confidence per contact, serves described by their own swing,
# RacketVision on every sampled frame for small (far) hitters, class from a +-0.1 s chord
_V2 = {
    "knot_dense_s": 0.02,
    "unit_fine": 61,
    "wrist_smooth_s": 0.08,
    "kin_prior": True,
    "hitter_check": True,
    "checks": True,
    "serve_v2": True,
    "dense_path_dt": 0.01,
    "rv_all_max_h": 200,
    "class_window_s": 0.1,
}
PRESETS = {
    "reference": {},
    # the shipped v1 production setting (round r10), for comparison
    "v1": dict(_R10),
    "reference_v2": dict(_V2),
    # round r10: ~5 GPU-min held (3.8 of network compute) and ~13 CPU-min per match on three
    # development matches; path class as the full-rate run on 81% (GPU decoding alone: 83-91%)
    "production": {**_R10, **_V2},
    # EDD round 5 (cv/experiments/racket_path_edd/REPORT.md): the proposed spin-type setting
    # (variant r5p2) with the image readers on the step's GPU; serves are not typed
    "edd_r5": {
        **_R10,
        **_V2,
        "class_commit": {"near": 3.0, "far": -5.0},
        "far_reader": True,
        "far_reader_noracket": True,
        "img_reader": True,
        "img_reader_override": 0.7,
        "img_reader_override_levels": ["low"],
        "img_conf_check": True,
        "near_fusion_conf": 0.95,
        "follow_through": {},
        "img_reader_device": "cuda",
    },  # fmt: skip
}
# EDD round 6: edd_r5 plus the two owner cue rules (near rising cut, far run cut)
PRESETS["edd_r6"] = {**PRESETS["edd_r5"], "rising_cut": {}, "run_cut": {}}
# EDD round 7 (cv/experiments/racket_path_r7/REPORT.md): the production setting, the owner's plan
# (edd_r5 + rising_cut, no run_cut; sealed final8: 0.965 right / 0.035 wrong / 1 high wrong) ...
PRESETS["edd_r7base"] = {**PRESETS["edd_r5"], "rising_cut": {}}
# ... and the round-7 candidate (+ steep-chop rule + near wrist check of image-reader types): kept
# on the climb and open data, one stroke worse on final8, so NOT the production setting
PRESETS["edd_r7_candidate"] = {
    **PRESETS["edd_r7base"], "steep_cut": {}, "img_wrist_check": {},
}  # fmt: skip
# EDD round 8 (cv/experiments/racket_path_r8/REPORT.md): the next production setting, edd_r7base +
# the near wrist check of image-reader types (owner 2026-10-21: ship it). The fitted boundaries
# (near_boundary, far_boundary) failed the sealed keep rule and stay off; steep_cut stays off
PRESETS["edd_r8"] = {**PRESETS["edd_r7base"], "img_wrist_check": {}}
IMG_READER_NEED_GB = 3.0  # the image readers' lease (one frozen ViT-S, batch of 11 crops)
GPU_NEED_GB = (
    12.0  # lease memory check for the two detectors (the lane's 12 GB cap on shared cards)
)
DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
YOLO_WEIGHTS = DATA / "models" / "racket" / "yolo26x-seg.pt"
RACKETVISION = DATA / "external" / "RacketVision"
RV_PYTHON = RACKETVISION / ".venv" / "bin" / "python"
RACKET_CLASS = 38
CROP_PAD_H = 0.6
CROP_MIN_SIDE = 320
# coverage pass (v2): a tight square around the hitter's 2D wrists near the hit, so a small far
# racket fills more of the detector's input
WRIST_CROP_BOXH = 1.4
WRIST_CROP_MIN = 128
SCORE = 0.25
REACH_BOXH = 0.6
HEAD_BOXH = 0.12
AGREE_BOXH = 0.15
# coverage v2: gate every candidate box (not only the best), and accept weaker boxes right at
# the wrist (a small or smeared racket scores low but sits where a racket must be)
FUSE_FALLBACK = False
SCORE_NEAR_WRIST = None
NEAR_WRIST_BOXH = 0.4
WRIST_PASS_S = None  # if set: the tight wrist crop (both arms) within this of the hit ...
WRIST_PASS_MAX_H = 200  # ... for hitters smaller than this (box height, px)
RV_ALL_MAX_H = None  # RacketVision on every sampled frame (not only near the hit) below this height
# hitter check (v2): the fitted hitter's wrist must be within reach of the ball at the contact
HITTER_CHECK = False
HITTER_REACH_BOXH = 1.0  # picture: ball to nearer wrist, in the player's box heights
HITTER_REACH_M = 5.0  # 3D: ball to nearer wrist; the pose lift is off by up to ~4.6 m in depth
# EDD round 2: the far player's lifted depth can be off by 10-40 m, so for a far hitter the picture
# test alone decides when the near player is out of reach in both tests
HITTER_FAR_PICTURE = False
# EDD round 2 (owner: "plain slice is fine, but if possible it's cool to differentiate"): a slice is
# "biting" when the ball leaves at <= the first launch angle, "floating" at >= the second, else
# plain "slice" (open sets: the judges' agreed sub-types split cleanly at 9 / 15 deg)
SLICE_SUBTYPE: tuple[float, float] | None = None
# swing v2 (None: the swing-spin lane's values)
WRIST_SMOOTH_S = None  # knot spacing (s) of the smoothing spline through the pose wrist
SWING_SMOOTH_SIGMA = None  # swing prior on the direction spline's second difference (lane: 4.0)
ANCHOR_SIGMA = None  # head at the fitted contact point, m per axis (lane: 0.3)
DELTA_SIGMA_ALONG = None  # wrist correction prior along the camera's line of sight, m
DELTA_SIGMA_ACROSS = None  # ... and across it (lane: 0.15 isotropic)
DENSE_PATH_DT = None  # also store the fitted path every this many seconds (smooth drawing)
PATH_SUPPORT_S = None  # EDD: draw the path only from the first to the last detection (+ this)
KNOT_DENSE_S = None  # direction-spline knot spacing near the hit (None: every 0.05 s throughout)
KNOT_SPARSE_S = 0.1  # ... and beyond KNOT_DENSE_HALF_S
KNOT_DENSE_HALF_S = 0.1
REACH2D_BOXH = None  # head within this many box heights of the 2D wrist in every frame (v2)
REACH2D_SIGMA_PX = 3.0
# physical swing prior (v2): racket-head speed and acceleration bounds on a dense time grid. The
# measured speed misses the along-view motion (reads 2-3x low), so a fitted 60-150 m/s spike is
# an artefact of inconsistent detections, never a real swing (pros: ~25-49 m/s at the head).
KIN_PRIOR = False
KIN_DT = 0.01
KIN_VMAX_MPS, KIN_V_SIGMA = 45.0, 2.0
KIN_AMAX_MPS2, KIN_A_SIGMA = 2500.0, 250.0
UNIT_FINE = None  # |s| = 1 checked at this many points (None: the lane's 25 over the window)
# fit sanity (v2); thresholds from the dev loop's visual verdicts
CHECKS = False
HEAD_BALL_WEAK_M, HEAD_BALL_REJECT_M = 0.5, 0.9
PX_WEAK_BOXH, PX_REJECT_BOXH = 0.03, 0.08
TURN_WEAK_DEG, TURN_REJECT_DEG = 900.0, 1400.0
PEAK_REJECT_MPS = 70.0
GAP_WEAK_S = 0.12
RACKET_BALL_WEAK_BOXH = 0.35
CONF_HIGH, CONF_MEDIUM = 0.7, 0.45
SERVE_V2 = False  # serves: swing plane / height / speed + spin-settled type, no path class
SERVE_PLANE_S = 0.15
SERVE_MIX_V3 = False  # EDD: serve top/side levels from the ball's launch spin
CLASS_V3 = False  # EDD: groundstroke type from swing + ball (topspin / slice-biting / -floating)
CLASS_V3_TOP_DEG = 10.0  # swing chord elevation: topspin at or above
CLASS_V3_SLICE_DEG = 0.0  # ... slice at or below; between: the ball decides
CLASS_V3_FLOAT_MPS = 22.0  # a slice floats below this ball speed ...
CLASS_V3_FLOAT_DEG = 18.0  # ... or at or above this launch angle
# EDD: a groundstroke whose path fit is rejected still states its type (status "type_only", no
# path drawn) when the swing elevation is clear: (topspin at or above, slice at or below), deg
TYPE_ON_REJECT: tuple[float, float] | str | None = None  # "commit": CLASS_COMMIT's thresholds
# EDD round 2 (owner 2026-10-16: "it's so rare you can't tell on groundstrokes"): always commit a
# groundstroke to topspin or plain "slice" at a per-side swing elevation threshold (no "flat")
CLASS_COMMIT: dict | None = None  # {"near": deg, "far": deg}
TYPE_CONF_DEG = (15.0, 6.0)  # |elevation - threshold| for a high / medium type confidence
# EDD round 2: far groundstrokes typed by a small logistic reader over the racket swing, the pose
# (finish height, wrist path) and the ball (speed, launch, bounce); frozen coefficients in
# racket_path_far_reader.json (fit: cv/experiments/racket_path_edd/far_reader_fit.py)
FAR_READER = False
# EDD round 2: serves state no type ("unresolved") until a serve rule is validated against
# Hawk-Eye or the owner (the judges cannot read serve spin; the S6-spin types are unvalidated)
SERVE_TYPE_OFF = False
# ... and far groundstrokes WITHOUT a usable racket fit (too few detections, rejected fit) typed by
# the reader's no-racket model (pose finish, wrist path, ball): status "type_only"
FAR_READER_NORACKET = False
FAR_NORACKET_MIN_Q = 0.95  # ... only when max(p, 1 - p) reaches this (open dev3: below it, 28/19)
FAR_READER_FILE = Path(__file__).with_name("racket_path_far_reader.json")
# EDD round 3 (owner 2026-10-16: "mostly racket face + overall arm trajectory"): groundstrokes the
# racket fit leaves untyped are typed by the image reader (``racket_path_img``: frozen DINOv3 over
# the hitter crops + a frozen logistic) when max(p, 1 - p) reaches IMG_READER_MIN_Q (status
# "type_only"); with IMG_READER_OVERRIDE set, a fitted type below high confidence that the
# reader contradicts at that q takes the reader's type
IMG_READER = False
IMG_READER_MIN_Q = 0.95  # v2 reader, open sets leave one match out: 339 of 458 typed, 5 wrong
IMG_READER_OVERRIDE: float | None = None
# ... only for fitted types at these confidence labels (new-pin open dev4, leave one match out:
# low far-reader types 8 fixed / 1 broken at q >= 0.95; medium ones 0 / 3)
IMG_READER_OVERRIDE_LEVELS = ("low", "medium")
# ... and sides (new-pin open dev5 near low types: 1 fixed / 2 broken)
IMG_READER_OVERRIDE_SIDES = ("near", "far")
IMG_READER_DEVICE = "cpu"
# EDD round 7 (owner: near high-ball chops the image reader types topspin): when the body reader
# would type a stroke on these ``sides`` AGAINST its swing label (a rejected fit's, or an
# overridden fitted type), the body + wrist mean must agree with it at max(p, 1 - p) >= ``q``;
# otherwise a rejected fit stays untyped and an override is stated at low confidence. Open near
# contradictions: 4 wrongs (all high) left untyped, 1 high wrong demoted, 0 rights lost
IMG_WRIST_CHECK: dict | None = None
IMG_WRIST_CHECK_DEFAULT = {"sides": ["near"], "q": 0.8}
# EDD round 4: the views the reader averages (p_topspin mean): "body" (the hitter crops, round 3)
# and/or "wrist" (crops centred on the swinging wrist, ``racket_path_img.wrist_crops``)
IMG_READER_VIEWS = ("body",)
# EDD round 4 (confidence honesty, near swing-fit errors): a HIGH-confidence racket-swing type on
# these sides that the mean of the body and wrist readers contradicts drops to medium (open near
# strokes, leave one match out: 4 of 5 high-confidence wrongs caught, 7 of 239 rights downgraded)
IMG_CONF_CHECK = False
IMG_CONF_CHECK_SIDES = ("near",)
# ... the type stays high only if the mean reader agrees with max(p, 1 - p) >= this (0.5: any
# agreement; open near pooled, 0.7: high-confidence wrongs 12 -> 8, downgrades 52 -> 87 of 785)
IMG_CONF_CHECK_MARGIN = 0.5
# EDD round 4 (near fusion, ``cv/experiments/racket_path_edd/near_fusion.py``): a near racket-swing
# type is overridden when a logistic stack of the swing's chord elevations (+-0.10 s and
# -0.10..+0.05 s) and the body and wrist readers contradicts it at max(p, 1 - p) >= NEAR_FUSION
NEAR_FUSION: float | None = None
NEAR_FUSION_FILE = Path(__file__).with_name("racket_path_near_fusion.json")
NEAR_FUSION_PRE_S = (-0.10, 0.05)
# ... and (confidence honesty) a HIGH near swing type stays high only if the fusion agrees with
# max(p, 1 - p) >= NEAR_FUSION_CONF (open near pooled, held out by match, 0.95: high-confidence
# wrongs 19 -> 2 of 761 highs, 67 downgraded to medium)
NEAR_FUSION_CONF: float | None = None
# EDD round 5 (owner 2026-10-17: "if it's a 'normal' follow-through, that usually is slight
# topspin"): a near swing committed to slice from a FLAT elevation (``zone_deg``) is light topspin
# when its follow-through is normal: the near fusion reads topspin at >= ``fusion_p``, or the
# hitting wrist finishes at or above the shoulder line (>= ``finish_boxh`` box heights within
# +0.1..+0.6 s) and the fusion is not a firm slice (>= ``finish_fusion_p``). Open near flat-zone
# slices, fusion held out by match: 12 fixed, 0 broken of 45 (needs the near fusion file loaded)
FOLLOW_THROUGH: dict | None = None
FOLLOW_THROUGH_DEFAULT = {
    "zone_deg": [-15.0, 3.0], "fusion_p": 0.7, "finish_boxh": 0.0, "finish_fusion_p": 0.3,
}  # fmt: skip
# EDD round 6 (owner question 2): a near swing committed to TOPSPIN from a slightly rising chord
# (``zone_deg``) is slice when the finish is low (the hitting wrist stays below ``finish_boxh`` box
# heights above the shoulder line within +0.1..+0.6 s) and the near fusion is not a firm topspin
# (< ``fusion_p``). Open near rising-zone topspin commits, fusion held out by match: 9 fixed,
# 3 broken of 159 (needs the near fusion file loaded)
RISING_CUT: dict | None = None
RISING_CUT_DEFAULT = {"zone_deg": [3.0, 18.0], "finish_boxh": 0.05, "fusion_p": 0.7}
# EDD round 7 (owner: steep near topspin swings the judges read slice): a near swing committed to
# TOPSPIN from a steep chord (>= ``min_deg``, above the rising-cut zone) is slice when the swing
# is a chop: the near fusion is not firm topspin (< ``fusion_p``), the hitting wrist finishes low
# (< ``finish_boxh`` box heights above the shoulder line within +0.1..+0.6 s), it does not rise
# from the take-back (-0.4..-0.1 s) to the hit (rise < ``rise_boxh``) and the fitted vertical
# racket speed at the hit is below ``vz_mps``. Open near steep topspin commits (>= 18 deg, 1,231
# with truth): dev sets 6 fixed / 1 broken, spent finals 3 / 0 (needs the near fusion file)
STEEP_CUT: dict | None = None
STEEP_CUT_DEFAULT = {
    "min_deg": 18.0, "fusion_p": 0.8, "finish_boxh": 0.05, "rise_boxh": 0.05, "vz_mps": 3.0,
}  # fmt: skip
# EDD round 6 (owner question 1): a far-reader TOPSPIN hit on the run (3D hip speed over the last
# 0.3 s >= ``run_mps``) with the wrist finishing low (< ``finish_boxh``) and the reader below
# ``max_p`` is slice. Open far data refutes it (best cut: 1 slice fixed, 7 topspin broken)
RUN_CUT: dict | None = None
RUN_CUT_DEFAULT = {"run_mps": 4.0, "finish_boxh": 0.0, "max_p": 0.9}
# EDD round 8 (owner 2026-10-21: "this should be done via a labelled golden set and fitting"): the
# near swing type comes from ONE fitted logistic over the cues the hand-set rules threshold
# (``boundary_features``: swing and pre-hit chord elevation, body and wrist readers, finish,
# wrist rise, vertical racket speed, joint face/spin, ball), in place of class_commit's near
# threshold, follow_through, rising_cut and steep_cut; confidence from its q (IMG_CONF_P). Fit on
# the golden set's fit matches (cv/experiments/racket_path_r8/fit.py); needs the fusion readers
NEAR_BOUNDARY = False
NEAR_BOUNDARY_FILE = Path(__file__).with_name("racket_path_near_boundary.json")
# ... and the far reader refit on the golden set (same inputs as FAR_READER_FILE plus the joint)
FAR_BOUNDARY = False
FAR_BOUNDARY_FILE = Path(__file__).with_name("racket_path_far_boundary.json")
IMG_CONF_P = (0.95, 0.8)  # max(p, 1 - p) for a high / medium type confidence
FAR_CONF_P = (0.95, 0.8)  # max(p, 1 - p) for a high / medium type confidence
SERVE_MIX_TOP_CUTS = (200.0, 225.0)  # rad/s: none / some / lots (Hawk-Eye-tuned, 2026-10-15)
SERVE_MIX_SIDE_CUTS = (150.0, 175.0)
SERVE_SLICE_SIDE = 150.0  # rad/s
SERVE_KICK_TOP = 250.0  # rad/s
SPIN_NARROW_RPM, SPIN_WIDE_RPM = 1000.0, 3000.0
CLASS_WINDOW_S = None  # v2: class from the chord velocity over +-this around the hit
CLASS_ABSTAIN = (
    False  # groundstroke class "uncertain" when its vertical speed +-1 sd crosses a threshold
)
# COCO-17 keypoints of the published pose
NOSE, WRIST, SHOULDER = 0, {"left": 9, "right": 10}, {"left": 5, "right": 6}
OUT_V_SD = 0.3  # m/s per axis before the joint fit's flight inflation (x3)
OUT_SPIN_SD = 20.0  # rad/s, top and side, before the inflation
TOPSPIN_DEG, SLICE_DEG = 10.0, -5.0  # swing-spin spin_class thresholds on the path elevation
CAVEAT = (
    "Broadcast racket path: the racket's motion along the camera's line of sight is not "
    "observed (from a baseline camera that is mostly the drive toward the net). The across-view "
    "velocity and the vertical racket speed are measured; the full speed reads 2-3x low and the "
    "position along the view comes from the wrist-reach prior. Far-side and serve contacts are "
    "low confidence."
)


def enabled() -> bool:
    value = os.environ.get(ENV, "off")
    if value not in ("on", "off"):
        raise ValueError(f"{ENV} must be on or off, got {value!r}")
    return value == "on"


# ----------------------------------------------------------------------------- inputs


def documents(data_dir: Path) -> list[Path]:
    return sorted(p for p in data_dir.glob("*.json") if p.is_file())


def contacts_from_documents(paths: list[Path]) -> list[dict]:
    """Fitted contacts of the portal documents, one per (clip, frame), with their attempt."""
    seen, out = set(), []
    for path in paths:
        doc = json.loads(path.read_text())
        clip = doc.get("source_clip") or doc.get("clip")
        binding = ((doc.get("provenance") or {}).get("input_bindings") or {}).get("cameras")
        frames = sorted(
            float(x["frame"]) for x in doc.get("contacts") or [] if x.get("frame") is not None
        )
        for c in doc.get("contacts") or []:
            if not c.get("fit") or c.get("status") != "fit" or c.get("frame") is None:
                continue
            key = (clip, round(float(c["frame"]), 1))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "match": doc["match"],
                    "clip": clip,
                    "document": path.name,
                    "attempt": f"{doc['match']}__{clip}",
                    "fps": float(doc["fps"]),
                    "frame": float(c["frame"]),
                    "side": c.get("side"),
                    "serve": (c.get("legacy_index_phase") or c.get("phase")) == "serve",
                    "xyz": [c.get("x"), c.get("y"), c.get("z")],
                    "v_in": c.get("v_in"),
                    "v_out": c.get("v_out"),
                    "frame_range": doc.get("frame_range"),
                    "cameras": binding,
                    "out_bounce": out_bounce(doc, float(c["frame"]), frames),
                    **(
                        {
                            "player_names": (doc.get("players") or {}).get("names") or {},
                            "player_handedness": (doc.get("players") or {}).get("handedness") or {},
                            "handedness": c.get("handedness"),
                        }
                        if racket_f3ed.enabled()
                        else {}
                    ),
                }
            )
    return out


def out_bounce(doc: dict, frame: float, contact_frames: list[float]) -> dict | None:
    """The fitted first bounce after a contact and before the next contact of the document."""
    nxt = min((f for f in contact_frames if f > frame + 1), default=None)
    best = None
    for b in doc.get("bounces") or []:
        f = b.get("frame")
        if f is None or f <= frame or (nxt is not None and f >= nxt):
            continue
        if b.get("v_in") is None or any(v is None for v in b["v_in"]):
            continue
        if best is None or f < best["frame"]:
            best = b
    if best is None:
        return None
    return {k: best.get(k) for k in ("frame", "x", "y", "z", "v_in", "v_out")}


class Pose:
    """The published pose (``player_pose_3d_v1.npz``) indexed by (clip, frame, side)."""

    def __init__(self, path: Path):
        from cv.pipeline.player_pose_3d import load_pose

        pose = load_pose(path)
        self.kp2 = pose["keypoints_2d"]
        self.joints = pose["joints_3d"]
        self.box = pose["box_native"]
        self.index = {
            (str(c), int(f), int(s)): i
            for i, (c, f, s) in enumerate(zip(pose["clip"], pose["frame"], pose["side"]))
        }

    def row(self, clip: str, frame: int, side: int) -> int | None:
        return self.index.get((clip, int(frame), side))

    def track(self, clip, frames, side, joint) -> np.ndarray:
        out = np.full((len(frames), 3), np.nan)
        for k, f in enumerate(frames):
            i = self.row(clip, f, side)
            if i is not None and np.isfinite(self.joints[i, joint]).all():
                out[k] = self.joints[i, joint]
        ok = np.isfinite(out[:, 0])
        if ok.sum() >= 2:
            fr = np.asarray(frames, float)
            for a in range(3):
                out[:, a] = np.interp(fr, fr[ok], out[ok, a])
        return out


def side_index(side: str | None) -> int | None:
    return {"near": 0, "far": 1}.get(side)


def window_frames(contact: dict) -> list[int]:
    fps = contact["fps"]
    half = math.ceil(WINDOW_S * fps)
    centre = round(contact["frame"])
    lo, hi = contact.get("frame_range") or (1, 10**9)
    return [f for f in range(centre - half, centre + half + 1) if lo <= f <= hi]


def sampled_frames(contact: dict, frames: list[int]) -> list[int]:
    """The frames the detectors run on: every frame within ``DENSE_S`` of the hit, then every
    ``SPARSE_STEP``-th frame (counted from the hit) out to the window's edge."""
    step = SPARSE_STEP if SPARSE_DT is None else max(1, round(SPARSE_DT * contact["fps"]))
    if DENSE_S is None and step == 1:
        return frames
    centre = round(contact["frame"])
    dense = math.inf if DENSE_S is None else DENSE_S * contact["fps"]
    return [f for f in frames if abs(f - centre) <= dense or (f - centre) % step == 0]


def load_crops(items, device) -> list[np.ndarray]:
    """BGR uint8 crops for ``[(path, crop)]``: PIL on the CPU, or one nvJPEG batch on the GPU."""
    if DECODE == "nvjpeg" and device != "cpu":
        import torch
        from torchvision.io import decode_jpeg, read_file

        data = [read_file(str(p)) for p, _ in items]
        images = decode_jpeg(data, device="cuda")
        out = []
        for img, (_, (x0, y0, x1, y1)) in zip(images, items):
            out.append(img[:, y0:y1, x0:x1].flip(0).permute(1, 2, 0).contiguous().cpu().numpy())
        del images
        torch.cuda.empty_cache()
        return out
    from PIL import Image

    return [
        np.asarray(Image.open(p).convert("RGB").crop(tuple(c)))[:, :, ::-1].copy() for p, c in items
    ]


def hitting_hand(contact: dict, pose: Pose) -> str | None:
    """The wrist nearer the ball at the contact (round one's rule)."""
    side = side_index(contact["side"])
    i = None if side is None else pose.row(contact["clip"], round(contact["frame"]), side)
    if i is None or any(v is None for v in contact["xyz"]):
        return None
    ball = np.asarray(contact["xyz"], float)
    best = None
    for hand, j in WRIST.items():
        w = pose.joints[i, j]
        if np.isfinite(w).all():
            d = float(np.linalg.norm(w - ball))
            if best is None or d < best[0]:
                best = (d, hand)
    return None if best is None else best[1]


def hitter_evidence(contact: dict, pose: Pose, cams: dict | None) -> dict:
    """Per player: how near the ball at the contact are its wrists, in 3D (published pose) and in
    the picture (the fitted ball projected through the contact frame's camera, in the player's
    box heights). The fitted contact point is where the racket met the ball, so the hitter's
    wrist must be within an arm-plus-racket reach of it."""
    out = {}
    if any(v is None for v in contact["xyz"]):
        return out
    ball = np.asarray(contact["xyz"], float)
    f = round(contact["frame"])
    P = None if not cams else cams.get(f)
    uv = None
    if P is not None:
        h = P @ np.append(ball, 1.0)
        uv = h[:2] / h[2] if h[2] > 0 else None
    for name, side in (("near", 0), ("far", 1)):
        i = pose.row(contact["clip"], f, side)
        if i is None:
            continue
        d3 = [
            float(np.linalg.norm(pose.joints[i, j] - ball))
            for j in WRIST.values()
            if np.isfinite(pose.joints[i, j]).all()
        ]
        box = pose.box[i]
        d2 = []
        if uv is not None and np.isfinite(box).all():
            bh = float(box[3] - box[1])
            d2 = [
                float(np.linalg.norm(pose.kp2[i, j, :2] - uv)) / bh
                for j in WRIST.values()
                if np.isfinite(pose.kp2[i, j, :2]).all()
            ]
        out[name] = {
            "wrist_ball_m": round(min(d3), 3) if d3 else None,
            "wrist_ball_boxh": round(min(d2), 3) if d2 else None,
        }
    return out


def within_reach(ev: dict | None) -> bool | None:
    """A player can have hit the ball: wrist within reach in the picture AND in 3D (when known)."""
    if not ev:
        return None
    tests = []
    if ev.get("wrist_ball_boxh") is not None:
        tests.append(ev["wrist_ball_boxh"] <= HITTER_REACH_BOXH)
    if ev.get("wrist_ball_m") is not None:
        tests.append(ev["wrist_ball_m"] <= HITTER_REACH_M)
    return None if not tests else all(tests)


def hitter_decision(contact: dict, evidence: dict) -> dict:
    """Keep the fitted hitter when its wrist is within reach; move the contact to the other
    player when only that player is within reach; otherwise abstain (``hitter_mismatch``)."""
    assigned = contact["side"]
    other = {"near": "far", "far": "near"}.get(assigned)
    mine, theirs = within_reach(evidence.get(assigned)), within_reach(evidence.get(other))
    if mine is None or mine:
        return {"side": assigned, "switched": False, "evidence": evidence}
    if theirs:
        return {"side": other, "switched": True, "fitted_side": assigned, "evidence": evidence}
    if HITTER_FAR_PICTURE and assigned == "far":
        pic = (evidence.get("far") or {}).get("wrist_ball_boxh")
        if pic is not None and pic <= HITTER_REACH_BOXH:
            return {
                "side": assigned,
                "switched": False,
                "evidence": evidence,
                "note": "far hitter by the picture test (lifted far depth unreliable)",
            }
    return {
        "side": None,
        "switched": False,
        "reason": "no player within reach",
        "evidence": evidence,
    }


def wrist_crop(pose: Pose, clip: str, frame: int, side: int) -> list[int] | None:
    """A tight square around the player's 2D wrists (``WRIST_CROP_BOXH`` box heights a side)."""
    i = pose.row(clip, frame, side)
    if i is None or not np.isfinite(pose.box[i]).all():
        return None
    kp = pose.kp2[i]
    pts = [kp[j, :2] for j in WRIST.values() if np.isfinite(kp[j, :2]).all()]
    if not pts:
        return None
    c = np.mean(pts, axis=0)
    h = float(pose.box[i][3] - pose.box[i][1])
    half = max(WRIST_CROP_BOXH * h, WRIST_CROP_MIN) / 2
    return [
        int(max(0, c[0] - half)),
        int(max(0, c[1] - half)),
        int(min(1920, c[0] + half)),
        int(min(1080, c[1] + half)),
    ]


def hitter_crop(contact: dict, frames: list[int], pose: Pose) -> list[int] | None:
    """Union of the hitter's boxes over the window, padded (racket_tracking.detect_yolo)."""
    side = side_index(contact["side"])
    boxes = []
    for f in frames:
        i = None if side is None else pose.row(contact["clip"], f, side)
        if i is not None and np.isfinite(pose.box[i]).all():
            boxes.append(pose.box[i])
    if not boxes:
        return None
    b = np.asarray(boxes, float)
    h = float(np.median(b[:, 3] - b[:, 1]))
    x0, y0 = b[:, 0].min() - CROP_PAD_H * h, b[:, 1].min() - CROP_PAD_H * h
    x1, y1 = b[:, 2].max() + CROP_PAD_H * h, b[:, 3].max() + 0.2 * h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, hh = max(x1 - x0, CROP_MIN_SIDE), max(y1 - y0, CROP_MIN_SIDE)
    crop = [
        int(max(0, cx - w / 2)),
        int(max(0, cy - hh / 2)),
        int(min(1920, cx + w / 2)),
        int(min(1080, cy + hh / 2)),
    ]
    # A hitter box off the picture clips to nothing: no crop (both detectors fail on it).
    return crop if crop[2] - crop[0] >= 2 and crop[3] - crop[1] >= 2 else None


# ----------------------------------------------------------------------------- detection


def detect(jobs: list[dict], work: Path, device: str = "0") -> dict:
    """Both arms on every (contact, frame) image crop; returns {(job, frame): {seg, rv}} and
    the timing. ``jobs``: ``{"id", "crop", "images": [[frame, path], ...]}``."""
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "detect_jobs.json"
    manifest.write_text(json.dumps(jobs))
    timing = {}
    t0 = time.time()
    rv_out = work / "racketvision.jsonl"
    cpu = device == "cpu"
    env = dict(os.environ)
    if not cpu and "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = device
    subprocess.run(
        [
            str(RV_PYTHON),
            str(Path(__file__).with_name("racket_detect_rv.py")),
            "--jobs",
            str(manifest),
            "--racketvision",
            str(RACKETVISION),
            "--out",
            str(rv_out),
            "--device",
            "cpu" if cpu else "cuda:0",
            "--batch",
            str(BATCH),
            "--decode",
            DECODE,
            "--top",
            str(RV_TOP),
        ],
        check=True,
        env=env,
    )
    timing["racketvision_s"] = round(time.time() - t0, 2)
    rv_timing = rv_out.with_suffix(".timing.json")
    if rv_timing.is_file():
        timing["racketvision_network_gpu_s"] = json.loads(rv_timing.read_text()).get(
            "network_gpu_seconds"
        )
    t1 = time.time()
    seg, seg_gpu_s = detect_seg(jobs, batch=BATCH, device="cpu" if cpu else 0)
    timing["yolo_seg_network_gpu_s"] = round(seg_gpu_s, 2)
    timing["yolo_seg_s"] = round(time.time() - t1, 2)
    found: dict = defaultdict(dict)
    for line in rv_out.read_text().splitlines():
        r = json.loads(line)
        found[(r["id"], int(r["frame"]))]["rv"] = r["dets"]
    for (job, frame), dets in seg.items():
        found[(job, frame)]["seg"] = dets
    timing["frames"] = sum(len(j["images"]) for j in jobs)
    return {"dets": found, "timing": timing}


def detect_seg(jobs: list[dict], batch: int = 32, device="cpu") -> dict:  # noqa: ARG001
    """YOLO26x-seg on each crop (COCO tennis racket, conf 0.05, 640): boxes and outline axes."""
    from ultralytics import YOLO

    model = YOLO(str(YOLO_WEIGHTS))
    out, inference_ms = {}, 0.0
    queue = [(j["id"], int(f), p, j["crop"]) for j in jobs for f, p in j["images"]]
    for start in range(0, len(queue), batch):
        part = queue[start : start + batch]
        images = load_crops([(p, crop) for _, _, p, crop in part], device)
        # A crop outside a smaller-than-1080p picture is empty: no detections for that frame.
        kept = [(x, im) for x, im in zip(part, images) if im.shape[0] and im.shape[1]]
        for job, frame, _, _ in part:
            out[(job, frame)] = []
        if not kept:
            continue
        part, images = [x for x, _ in kept], [im for _, im in kept]
        results = model.predict(
            images,
            imgsz=640,
            conf=0.05,
            classes=[RACKET_CLASS],
            verbose=False,
            batch=batch,
            device=device,
        )
        for (job, frame, _, crop), res in zip(part, results):
            inference_ms += float(res.speed.get("inference") or 0.0)
            dets = []
            polys = res.masks.xy if res.masks is not None else [None] * len(res.boxes)
            for b, s, poly in zip(
                res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), polys
            ):
                d = {
                    "box": [
                        float(b[0] + crop[0]),
                        float(b[1] + crop[1]),
                        float(b[2] + crop[0]),
                        float(b[3] + crop[1]),
                    ],
                    "score": float(s),
                }
                if poly is not None and len(poly) >= 3:
                    d["mask"] = mask_axis(np.asarray(poly, float) + np.array(crop[:2], float))
                dets.append(d)
            out[(job, frame)] = dets
    return out, inference_ms / 1000.0


def mask_axis(pts: np.ndarray) -> dict:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    proj = (pts - c) @ vt[0]
    return {
        "centroid": c.tolist(),
        "end_a": (c + vt[0] * proj.min()).tolist(),
        "end_b": (c + vt[0] * proj.max()).tolist(),
    }


# ----------------------------------------------------------------------------- fuse


def head_point(arm: str, det: dict, wrist: np.ndarray | None) -> np.ndarray:
    """``racket_tracking.survey.head_point``: RacketVision keypoint centre, else the outline's
    far half (from the wrist), else the box centre."""
    if arm == "rv":
        return np.array(det["kp"], float)[[0, 1, 3, 4]].mean(axis=0)
    if "mask" in det:
        m = det["mask"]
        a, b, c = np.array(m["end_a"]), np.array(m["end_b"]), np.array(m["centroid"])
        far = a if wrist is None or np.linalg.norm(a - wrist) > np.linalg.norm(b - wrist) else b
        return far + 0.5 * (c - far)
    b = det["box"]
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def fuse(dets: dict, kp2: np.ndarray | None, box, hand: str | None) -> dict | None:
    """``racket_tracking.fuse.racket_at`` on COCO-17 keypoints."""
    if kp2 is None or box is None or not np.isfinite(box).all():
        return None
    h = float(box[3] - box[1])
    nose = kp2[NOSE, :2] if np.isfinite(kp2[NOSE, :2]).all() else None
    wrists = [WRIST[hand]] if hand in WRIST else list(WRIST.values())
    wrists = [kp2[j, :2] for j in wrists if np.isfinite(kp2[j, :2]).all()]
    picks = {}
    low = SCORE if SCORE_NEAR_WRIST is None else min(SCORE, SCORE_NEAR_WRIST)
    for arm in ("seg", "rv"):
        cands = sorted(
            (d for d in dets.get(arm) or [] if d["score"] >= low), key=lambda d: -d["score"]
        )
        if not cands or not wrists:
            continue
        # v1: only the best box is gated; v2 (FUSE_FALLBACK): the best box that passes the gates
        for det in cands if FUSE_FALLBACK else cands[:1]:
            rough = head_point(arm, det, None)
            wrist = min(wrists, key=lambda w: np.linalg.norm(w - rough))
            point = head_point(arm, det, wrist)
            reach = np.linalg.norm(point - wrist)
            if reach > REACH_BOXH * h:
                continue
            if nose is not None and np.linalg.norm(point - nose) < HEAD_BOXH * h:
                continue
            if det["score"] < SCORE and reach > NEAR_WRIST_BOXH * h:
                continue  # a weak box is kept only right at the wrist
            picks[arm] = (point, det)
            break
    if not picks:
        return None
    if "rv" in picks and "seg" in picks:
        agree = np.linalg.norm(picks["rv"][0] - picks["seg"][0]) <= AGREE_BOXH * h
        arm = "rv" if agree else "seg"
    else:
        arm = next(iter(picks))
    point, det = picks[arm]
    return {
        "source": arm,
        "head": [round(float(x), 2) for x in point],
        "box_h": h,
        "score": round(det["score"], 3),
    }


# ----------------------------------------------------------------------------- swing


def camera_table(path: Path) -> dict[int, np.ndarray]:
    doc = json.loads(path.read_text())
    return {int(c["frame"]): np.array(c["P"], float) for c in doc["cameras"] if c.get("P")}


def smooth_track(t: np.ndarray, X: np.ndarray, knot_s: float, lam: float = 0.3):
    """A penalised cubic B-spline through a per-frame 3D track (the pose wrist jitters by a few
    centimetres frame to frame; the hand itself moves smoothly). Returns the smoothed track at
    ``t`` and a function for any time inside the window."""
    from scipy.interpolate import BSpline

    t0, t1 = float(t.min()), float(t.max())
    n_in = max(2, int(math.ceil((t1 - t0) / knot_s)) + 1)
    inner = np.linspace(t0, t1, n_in)
    step = inner[1] - inner[0]
    knots = np.r_[inner[0] - step * np.arange(3, 0, -1), inner, inner[-1] + step * np.arange(1, 4)]
    nb = len(knots) - 4
    B = BSpline(knots, np.eye(nb), 3, extrapolate=True)(t)
    D2 = np.zeros((nb - 2, nb))
    for i in range(nb - 2):
        D2[i, i : i + 3] = [1.0, -2.0, 1.0]
    M = np.vstack([B, lam * D2])
    C = np.linalg.lstsq(M, np.vstack([X, np.zeros((nb - 2, 3))]), rcond=None)[0]
    spline = BSpline(knots, C, 3, extrapolate=True)
    return spline(t), lambda tt: spline(np.atleast_1d(tt))


_SWING_V2 = None


def swing_v2_class():
    """The swing-spin swing with its priors set per racket-path settings (same residual layout):
    the swing smoothness, the contact anchor, and the wrist correction split along / across the
    camera's line of sight (the published 3D wrist is weakest in depth)."""
    global _SWING_V2
    if _SWING_V2 is None:
        from cv.experiments.racket_tracking.lift import project
        from cv.experiments.swing_spin import swing as sw

        class SwingV2(sw.Swing):
            smooth_sigma = sw.SMOOTH_SIGMA
            anchor_sigma = sw.ANCHOR_SIGMA
            delta_R = np.eye(3)
            delta_sig = np.full(3, sw.DELTA_SIGMA)
            reach2d: list = []
            kin = None

            def residuals(self, x):
                C, delta, L = self.unpack(x)
                H = self.heads(x)
                out = [(project(P, H[k]) - uv) / sigma for k, P, uv, sigma in self.obs]
                r_px = np.concatenate(out) if out else np.zeros(0)
                s_fine = self.Bfine @ C
                r_unit = (np.linalg.norm(s_fine, axis=1) - 1.0) / sw.UNIT_SIGMA
                reach = np.linalg.norm(H - self.S, axis=1) - sw.SHOULDER_REACH
                r_reach = np.where(np.isfinite(reach), np.maximum(reach, 0.0), 0.0) / 0.05
                r_smooth = (C[2:] - 2 * C[1:-1] + C[:-2]).ravel() / self.smooth_sigma
                Hc, _, _ = self.head_state(x)
                r_anchor = (Hc - self.X_c) / self.anchor_sigma
                r_delta = (self.delta_R @ delta) / self.delta_sig
                parts = [
                    r_px,
                    r_unit,
                    r_reach,
                    r_smooth,
                    r_delta,
                    [(L - L0_M) / sw.L_SIGMA],
                    r_anchor,
                ]
                if self.kin is not None:
                    # physical bounds on the head's speed and acceleration (dense time grid)
                    Hd = self.heads(x, B=self.kin["B"], W=self.kin["W"])
                    dt = self.kin["dt"]
                    v = np.linalg.norm(Hd[2:] - Hd[:-2], axis=1) / (2 * dt)
                    a = np.linalg.norm(Hd[2:] - 2 * Hd[1:-1] + Hd[:-2], axis=1) / dt**2
                    parts.append(np.maximum(v - KIN_VMAX_MPS, 0.0) / KIN_V_SIGMA)
                    parts.append(np.maximum(a - KIN_AMAX_MPS2, 0.0) / KIN_A_SIGMA)
                if self.reach2d:
                    # every window frame: the head stays within racket reach of the 2D wrist
                    gap = [
                        np.linalg.norm(project(P, H[k]) - w) - limit
                        for k, P, w, limit in self.reach2d
                    ]
                    parts.append(np.maximum(np.asarray(gap), 0.0) / REACH2D_SIGMA_PX)
                return np.concatenate(parts)

        _SWING_V2 = SwingV2
    return _SWING_V2


L0_M = 0.50  # swing_spin.swing.L0 (wrist to head centre)
_KNOTS_SET = None


def restore_knots() -> None:
    """Put the swing-spin lane's own knots back (other users of the module in this process)."""
    global KNOT_DENSE_S
    saved = KNOT_DENSE_S
    KNOT_DENSE_S = None
    try:
        set_knots()
    finally:
        KNOT_DENSE_S = saved


def set_knots() -> None:
    """The swing direction spline's knots (``swing_spin.swing`` module state, shared by every
    swing in this process). v1: every 0.05 s. v2 (``KNOT_DENSE_S``): denser within
    ``KNOT_DENSE_HALF_S`` of the hit, where the racket turns fastest (~50 rad/s), and sparser
    beyond, where a few detections otherwise let the path loop freely."""
    global _KNOTS_SET
    from scipy.interpolate import BSpline

    from cv.experiments.swing_spin import swing as sw

    key = (KNOT_DENSE_S, KNOT_SPARSE_S, KNOT_DENSE_HALF_S)
    if key == _KNOTS_SET:
        return
    if KNOT_DENSE_S is None:
        inner = np.arange(-sw.HALF_S, sw.HALF_S + 1e-9, sw.KNOT_S)
        step_lo = step_hi = sw.KNOT_S
    else:
        half = KNOT_DENSE_HALF_S
        dense = np.arange(-half, half + 1e-9, KNOT_DENSE_S)
        n_out = max(1, int(math.ceil((sw.HALF_S - half) / KNOT_SPARSE_S)))
        out = np.linspace(half, sw.HALF_S, n_out + 1)[1:]
        inner = np.r_[-out[::-1], dense, out]
        step_lo = step_hi = out[1] - out[0] if len(out) > 1 else KNOT_SPARSE_S
    knots = np.r_[
        inner[0] - step_lo * np.arange(3, 0, -1), inner, inner[-1] + step_hi * np.arange(1, 4)
    ]
    sw.KNOTS = knots
    sw.NB = len(knots) - 4
    sw._EYE = BSpline(knots, np.eye(sw.NB), 3, extrapolate=True)
    sw._DEYE = sw._EYE.derivative()
    _KNOTS_SET = key


def swing_model(t, W, S, obs, X_c, view_dir, reach2d=None, kin=None):
    from cv.experiments.swing_spin import swing as sw

    if all(
        v is None for v in (SWING_SMOOTH_SIGMA, ANCHOR_SIGMA, DELTA_SIGMA_ALONG, UNIT_FINE)
    ) and (not reach2d and kin is None):
        return sw.Swing(t, W, S, obs, 0.0, X_c)
    model = swing_v2_class()(t, W, S, obs, 0.0, X_c)
    if UNIT_FINE is not None:
        model.Bfine = sw.basis(np.linspace(-sw.HALF_S, sw.HALF_S, UNIT_FINE))
    model.reach2d = reach2d or []
    if kin is not None:
        model.kin = kin
    if SWING_SMOOTH_SIGMA is not None:
        model.smooth_sigma = SWING_SMOOTH_SIGMA
    if ANCHOR_SIGMA is not None:
        model.anchor_sigma = ANCHOR_SIGMA
    if DELTA_SIGMA_ALONG is not None and view_dir is not None:
        a = np.asarray(view_dir, float)
        a = a / np.linalg.norm(a)
        b = np.cross(a, [0.0, 0.0, 1.0])
        b = b / np.linalg.norm(b) if np.linalg.norm(b) > 1e-6 else np.array([1.0, 0.0, 0.0])
        model.delta_R = np.stack([a, b, np.cross(a, b)])
        model.delta_sig = np.array([DELTA_SIGMA_ALONG, DELTA_SIGMA_ACROSS, DELTA_SIGMA_ACROSS])
    return model


def clip_to_support(rec: dict, swing: dict, c: dict) -> None:
    """EDD: keep the drawn path only where racket detections support it, from the first to the
    last detection (plus ``PATH_SUPPORT_S``). Outside that span the head direction is free and
    the fit invents loops the racket never made (the judges' and the owner's main complaint).
    The fit itself is unchanged; ``path_support`` records the kept span."""
    det = sorted(swing.get("detected_frames") or [])
    if not det:
        return
    fps = c["fps"]
    t0 = (det[0] - c["frame"]) / fps - PATH_SUPPORT_S
    t1 = (det[-1] - c["frame"]) / fps + PATH_SUPPORT_S
    path = rec["path"]
    keep = [k for k, t in enumerate(path["t_s"]) if t0 - 1e-9 <= t <= t1 + 1e-9]
    for key in ("frames", "t_s", "xyz_m", "sd_m"):
        path[key] = [path[key][k] for k in keep]
    dense = rec.get("path_dense")
    if dense:
        keep = [k for k, t in enumerate(dense["t_s"]) if t0 - 1e-9 <= t <= t1 + 1e-9]
        rec["path_dense"] = {key: [dense[key][k] for k in keep] for key in ("t_s", "xyz_m")}
    rec["path_support"] = {"t0_s": round(t0, 4), "t1_s": round(t1, 4), "margin_s": PATH_SUPPORT_S}


def fit_swing(
    contact: dict, frames: list[int], fused: dict, cams: dict, pose: Pose, hand: str
) -> dict:
    """``swing_spin.swing`` on this contact, with the path's sd at every sample."""
    from cv.experiments.racket_tracking.lift import ray, sphere_roots
    from cv.experiments.swing_spin import swing as sw

    side = side_index(contact["side"])
    fps = contact["fps"]
    frames = [f for f in frames if abs((f - contact["frame"]) / fps) <= sw.HALF_S + 1e-9]
    if len(frames) < 6:
        return {"status": "short_window"}
    W = pose.track(contact["clip"], frames, side, WRIST[hand])
    S = pose.track(contact["clip"], frames, side, SHOULDER[hand])
    if not np.isfinite(W).all():
        return {"status": "no_wrist"}
    t = (np.asarray(frames, float) - contact["frame"]) / fps
    wrist_at = None
    if WRIST_SMOOTH_S is not None:
        W, wrist_at = smooth_track(t, W, WRIST_SMOOTH_S)
    obs, rays = [], {}
    for k, f in enumerate(frames):
        det, P = fused.get(f), cams.get(f)
        if det is None or P is None:
            continue
        uv = np.asarray(det["head"], float)
        obs.append((k, P, uv, max(2.0, 0.025 * float(det["box_h"]))))
        C, d = ray(P, uv)
        rays[k] = sphere_roots(C, d, W[k], sw.L0)[0]
    if len(obs) < sw.MIN_DETS:
        return {"status": "too_few_detections", "detections": len(obs)}
    reach2d = []
    if REACH2D_BOXH is not None:
        for k, f in enumerate(frames):
            i, P = pose.row(contact["clip"], f, side), cams.get(f)
            if i is None or P is None or not np.isfinite(pose.box[i]).all():
                continue
            w = pose.kp2[i, WRIST[hand], :2]
            if np.isfinite(w).all():
                limit = REACH2D_BOXH * float(pose.box[i][3] - pose.box[i][1])
                reach2d.append((k, P, np.asarray(w, float), limit))
    set_knots()
    try:
        return _fit_swing_model(
            contact, frames, fused, cams, pose, hand, t, W, S, obs, rays, wrist_at, reach2d, sw
        )
    finally:
        restore_knots()


def _fit_swing_model(
    contact, frames, fused, cams, pose, hand, t, W, S, obs, rays, wrist_at, reach2d, sw
):  # noqa: ARG001
    """``fit_swing`` once the knots are set: the model, its fit and the sampled path."""
    f_c = min(frames, key=lambda f: abs(f - contact["frame"]))
    X_c = np.asarray(contact["xyz"], float)
    view_dir = None
    if f_c in cams:
        P = cams[f_c]
        cam_c = -np.linalg.solve(P[:, :3], P[:, 3])
        view_dir = X_c - cam_c
    kin = None
    if KIN_PRIOR:
        tt = np.arange(t[0], t[-1] + 1e-9, KIN_DT)
        if wrist_at is not None:
            W_k = wrist_at(tt)
        else:
            W_k = np.stack([np.interp(tt, t, W[:, a]) for a in range(3)], axis=1)
        kin = {"B": sw.basis(tt), "W": W_k, "dt": KIN_DT}
    model = swing_model(t, W, S, obs, X_c, view_dir, reach2d, kin)
    solved = fit_swing_state(model, rays, REFINE_TOP)
    if solved is None:
        return {"status": "no_start"}
    fit, x, cov = solved
    Hs, sds = path_with_sd(model, x, cov, t)
    ray_dir = None
    if f_c in cams:
        P = cams[f_c]
        C = -np.linalg.solve(P[:, :3], P[:, 3])
        r = np.asarray(fit["head_c"]) - C
        ray_dir = (r / np.linalg.norm(r)).tolist()
    out = {
        "status": "ok",
        "fit": fit,
        "frames": frames,
        "path_xyz_m": Hs.round(4).tolist(),
        "path_sd_m": sds.round(4).tolist(),
        "ray_dir": ray_dir,
        "detected_frames": [frames[k] for k, *_ in obs],
    }
    if DENSE_PATH_DT is not None:
        tt = np.arange(t[0], t[-1] + 1e-9, DENSE_PATH_DT)
        if wrist_at is not None:
            W_d = wrist_at(tt)
        else:
            W_d = np.stack([np.interp(tt, t, W[:, a]) for a in range(3)], axis=1)
        H_d = model.heads(x, B=sw.basis(tt), W=W_d)
        out["dense"] = {"t_s": tt.round(4).tolist(), "xyz_m": H_d.round(4).tolist()}
    out["model"] = (model, x)
    return out


GROUPED_JACOBIAN = True  # False: scipy's dense 2-point Jacobian (the lane's original)


def structure(model, sw) -> np.ndarray:
    """Which parameters each swing residual row can depend on (``swing_spin.swing.Swing``
    layout: pixels per detection, unit length on the fine grid, shoulder reach per frame,
    second differences, wrist correction, length, contact anchor), from the B-spline supports."""
    nb = sw.NB
    n = 3 * nb + 4
    support = lambda B: np.abs(B) > 0  # noqa: E731

    def head_rows(B):
        rows = np.zeros((B.shape[0], n), bool)
        for a in range(3):
            rows[:, a : 3 * nb : 3] = support(B)
        rows[:, 3 * nb :] = True  # delta and L move every head
        return rows

    frames = head_rows(model.B)
    px = np.repeat(frames[[k for k, *_ in model.obs]], 2, axis=0)
    unit = head_rows(model.Bfine)
    unit[:, 3 * nb :] = False  # |s| ignores delta and L
    reach = frames
    smooth = np.zeros((3 * (nb - 2), n), bool)
    for i in range(nb - 2):
        for a in range(3):
            for d in range(3):
                smooth[3 * i + a, 3 * (i + d) + a] = True
    delta = np.zeros((3, n), bool)
    for a in range(3):
        delta[a, 3 * nb + a] = True
    if not np.allclose(getattr(model, "delta_R", np.eye(3)), np.eye(3)):
        delta[:, 3 * nb : 3 * nb + 3] = True  # the v2 prior is along / across the view
    length = np.zeros((1, n), bool)
    length[0, 3 * nb + 3] = True
    anchor = np.repeat(
        head_rows(model.Bc[None] + 0 * model.dBc[None]) | head_rows(model.dBc[None]), 3, axis=0
    )
    blocks = [px, unit, reach, smooth, delta, length, anchor]
    if getattr(model, "kin", None) is not None:
        kin = head_rows(model.kin["B"])
        three = kin[2:] | kin[1:-1] | kin[:-2]
        blocks += [three, three]
    if getattr(model, "reach2d", None):
        blocks.append(frames[[k for k, *_ in model.reach2d]])
    return np.vstack(blocks)


def grouped_jacobian(model, x_probe):
    """scipy's forward-difference Jacobian (same steps: sqrt(eps) * max(1, |x|), signed) with
    structurally independent columns perturbed together. The swing's B-spline coefficients
    touch only nearby frames, so ~16 residual evaluations replace ~60 per Jacobian; each row
    sees one perturbed column per group, so the entries equal the column-by-column ones."""
    from cv.experiments.swing_spin import swing as sw

    n = len(x_probe)
    pattern = structure(model, sw)
    if pattern.shape != (len(model.residuals(x_probe)), n):
        raise ValueError("swing residual layout changed")
    groups, used = [], np.zeros(n, bool)
    for j in range(n):
        if used[j]:
            continue
        rows, members = pattern[:, j].copy(), [j]
        used[j] = True
        for k in range(j + 1, n):
            if not used[k] and not (rows & pattern[:, k]).any():
                members.append(k)
                rows |= pattern[:, k]
                used[k] = True
        groups.append(np.array(members))
    eps = np.finfo(float).eps ** 0.5

    def jac(x, *args, **kwargs):
        f0 = model.residuals(x)
        J = np.zeros((len(f0), n))
        sign = np.where(x >= 0, 1.0, -1.0)
        h = eps * sign * np.maximum(1.0, np.abs(x))
        h = (x + h) - x
        for members in groups:
            xp = x.copy()
            xp[members] += h[members]
            df = model.residuals(xp) - f0
            for j in members:
                rows = pattern[:, j]
                J[rows, j] = df[rows] / h[j]
        return J

    jac.groups = len(groups)
    return jac


def fit_swing_state(model, rays, refine_top: int | None = None):
    """``swing_spin.swing.fit_swing`` (same starts, losses and outputs) that also returns the
    winning parameter vector and its covariance (for the path's sd)."""
    from scipy.optimize import least_squares

    from cv.experiments.swing_spin import swing as sw

    top = sw.REFINE_TOP if refine_top is None else refine_top
    starts = sw.branch_inits(model, rays)
    jac = grouped_jacobian(model, starts[0][1]) if starts and GROUPED_JACOBIAN else "2-point"
    screened = []
    for name, x0 in starts:
        sol = least_squares(
            model.residuals,
            x0,
            jac=jac,
            loss="soft_l1",
            f_scale=2.0,
            max_nfev=sw.SCREEN_NFEV if SCREEN_NFEV is None else SCREEN_NFEV,
            x_scale="jac",
        )
        screened.append((sol.cost, name, sol))
    screened.sort(key=lambda s: s[0])
    fits = []
    for cost, name, sol in screened:
        if len(fits) < top:
            sol = least_squares(
                model.residuals,
                sol.x,
                jac=jac,
                loss="soft_l1",
                f_scale=2.0,
                max_nfev=REFINE_NFEV,
                x_scale="jac",
            )
        fits.append((sol.cost, name, sol))
    if not fits:
        return None
    fits.sort(key=lambda s: s[0])
    best_cost, best_name, sol = fits[0]
    x, J = sol.x, sol.jac
    m, n = J.shape
    r = model.residuals(x)
    px = r[: model.n_px()].reshape(-1, 2)
    px_px = np.array([np.linalg.norm(px[i]) * o[3] for i, o in enumerate(model.obs)])
    red = max(1.0, float(r @ r) / max(m - n, 1))
    cov = np.linalg.pinv(J.T @ J) * red
    H0, V0, u0 = model.head_state(x)
    G = np.zeros((6, n))
    for j in range(n):
        dx = np.zeros(n)
        dx[j] = 1e-6 * max(1.0, abs(x[j]))
        Hp, Vp, _ = model.head_state(x + dx)
        G[:, j] = np.r_[Hp - H0, Vp - V0] / dx[j]
    cov_hv = G @ cov @ G.T
    cov_hv[3:, 3:] += np.eye(3) * sw.WRIST_V_SIGMA**2
    tt = np.linspace(-sw.HALF_S, sw.HALF_S, 121)
    W_f = np.stack([np.interp(tt, model.t, model.W[:, a]) for a in range(3)], axis=1)
    speed = np.linalg.norm(np.gradient(model.heads(x, B=sw.basis(tt), W=W_f), tt, axis=0), axis=1)
    near = np.abs(tt - model.t_c) <= 0.1
    Vs, costs = [], []
    for cost, _name, alt in fits:
        Vs.append(model.head_state(alt.x)[1])
        costs.append(cost)
    w = np.exp(-(np.array(costs) - best_cost))
    w /= w.sum()
    Vs = np.array(Vs)
    Vbar = w @ Vs
    cov_mix = cov_hv[3:, 3:] + (w[:, None] * (Vs - Vbar)).T @ (Vs - Vbar)
    _, _, L = model.unpack(x)
    fit = {
        "head_c": H0.tolist(),
        "V_c": V0.tolist(),
        "axis_c": u0.tolist(),
        "cov_V_mixture": cov_mix.tolist(),
        "sigma_V_mixture": np.sqrt(np.diag(cov_mix)).tolist(),
        "peak_speed": float(speed[near].max()),
        "px_rms": float(np.sqrt(np.mean(px_px**2))) if len(px_px) else None,
        "px_median": float(np.median(px_px)) if len(px_px) else None,
        "n_dets": len(model.obs),
        "reduced_chi2": red,
        "L": float(L),
        "start": best_name,
        "nfev": int(sol.nfev),
        "starts": len(fits),
    }
    return fit, x, cov


def path_with_sd(model, x, cov, t) -> tuple[np.ndarray, np.ndarray]:
    from cv.experiments.swing_spin import swing as sw

    B = sw.basis(t)
    H0 = model.heads(x, B=B, W=model.W)
    G = np.zeros((H0.size, len(x)))
    for j in range(len(x)):
        dx = np.zeros(len(x))
        dx[j] = 1e-6 * max(1.0, abs(x[j]))
        G[:, j] = (model.heads(x + dx, B=B, W=model.W) - H0).ravel() / dx[j]
    var = np.einsum("ij,jk,ik->i", G, cov, G).reshape(H0.shape)
    return H0, np.sqrt(np.maximum(var, 0.0))


def class_velocity(swing: dict, V: np.ndarray) -> np.ndarray:
    """The velocity the path class reads: v1 the instantaneous head velocity at the fitted
    contact; v2 (``CLASS_WINDOW_S``) the chord velocity of the fitted path over +-w around it,
    which averages out the frame-to-frame freedom the swing needs to follow a fast hit."""
    dense = swing.get("dense")
    if CLASS_WINDOW_S is None or not dense:
        return V
    t = np.asarray(dense["t_s"], float)
    X = np.asarray(dense["xyz_m"], float)
    w = CLASS_WINDOW_S
    if t[0] > -w or t[-1] < w:
        return V
    a = np.array([np.interp(-w, t, X[:, k]) for k in range(3)])
    b = np.array([np.interp(w, t, X[:, k]) for k in range(3)])
    return (b - a) / (2 * w)


def path_class(V: np.ndarray, sd: np.ndarray, contact: dict) -> dict:
    def label_of(v):
        e = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
        return "topspin" if e > TOPSPIN_DEG else ("slice" if e < SLICE_DEG else "flat")

    elevation = math.degrees(math.atan2(V[2], math.hypot(V[0], V[1])))
    label = label_of(V)
    if CLASS_ABSTAIN:
        lo, hi = V.copy(), V.copy()
        lo[2] -= sd[2]
        hi[2] += sd[2]
        if label_of(lo) != label_of(hi):
            label = f"uncertain ({label})"
    low = contact["side"] == "far" or contact["serve"]
    return {
        "label": label,
        "elevation_deg": round(elevation, 1),
        "vertical_speed_mps": round(float(V[2]), 2),
        "vertical_speed_sd_mps": round(float(sd[2]), 2),
        "confidence": "low" if low else "normal",
    }


def class_v3(pc: dict, c: dict, launch: dict | None) -> dict:
    """EDD (owner 2026-10-15): a groundstroke's spin type from the swing AND the ball.

    Topspin vs slice, swing first: the chord elevation decides outside a band
    (>= ``CLASS_V3_TOP_DEG`` topspin, <= ``CLASS_V3_SLICE_DEG`` slice); inside it the ball
    breaks the tie: the S6 launch top spin's sign when it is clear (|top| >= 50 rad/s and not at
    the fitter's +-600 bound, where it is meaningless), else a slow, low ball (< 24 m/s,
    launch < 30 deg) is a slice. Flat is not called (owner: very few groundstrokes are flat).
    A slice "floats" (the owner's bellied, slow arc) when the ball leaves slowly (< 22 m/s) or
    steeply (>= 18 deg), else it "bites" (fast and low, the more common one).
    Development fit: 148 blind hand labels, accuracy 0.95, slice precision 0.74 / recall 0.88;
    40 dev groundstrokes where both judges agree, 0.95 / 0.86 / 0.86
    (``cv/experiments/racket_path_edd/REPORT.md``)."""
    v = c.get("v_out")
    if pc is None or v is None or any(x is None for x in v):
        return pc
    v = np.asarray(v, float)
    speed = float(np.linalg.norm(v))
    launch_deg = math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))
    elev = pc.get("elevation_deg")
    top = None
    if launch and launch.get("top_side_rifle_rad_s"):
        top = float(launch["top_side_rifle_rad_s"][0])
    bound = bool((launch or {}).get("at_bound") and launch["at_bound"][0]) or (
        top is not None and abs(top) >= 550
    )
    if elev is not None and elev >= CLASS_V3_TOP_DEG:
        topspin, why = True, "swing rises"
    elif elev is not None and elev <= CLASS_V3_SLICE_DEG:
        topspin, why = False, "swing falls"
    elif top is not None and not bound and abs(top) >= 50:
        topspin, why = top > 0, "level swing; ball spin"
    else:
        topspin = not (speed < 24 and launch_deg < 30)
        why = "level swing; ball speed and launch"
    if topspin:
        label = "topspin"
    elif speed < CLASS_V3_FLOAT_MPS or launch_deg >= CLASS_V3_FLOAT_DEG:
        label = "slice-floating"
    else:
        label = "slice-biting"
    return {
        **pc,
        "label": label,
        "swing_label": pc.get("label"),
        "ball": {
            "speed_mps": round(speed, 1),
            "launch_deg": round(launch_deg, 1),
            "top_rad_s": None if top is None else round(top, 1),
            "top_at_bound": bound,
        },
        "evidence": why,
    }


def fit_checks(c: dict, swing: dict, fused: dict, cams: dict) -> dict:
    """Sanity numbers of one swing fit (v2): does the racket head reach the ball at the hit
    (3D, and in the picture from the detections alone), how well does the fit follow its
    detections, does the path loop, how fast is it."""
    fit = swing["fit"]
    out = {}
    ball = None if any(v is None for v in c["xyz"]) else np.asarray(c["xyz"], float)
    if ball is not None:
        e = np.asarray(fit["head_c"]) - ball
        out["head_ball_m"] = round(float(np.linalg.norm(e)), 3)
        if swing.get("ray_dir") is not None:
            # across the camera's line of sight: depth is the weakest axis of both the pose lift
            # and the fitted contact point, so only the across-view gap tests the racket fit
            d = np.asarray(swing["ray_dir"], float)
            out["head_ball_across_m"] = round(float(np.linalg.norm(e - (e @ d) * d)), 3)
            out["head_ball_along_m"] = round(float(e @ d), 3)
    boxes = [d["box_h"] for d in fused.values()]
    box_h = float(np.median(boxes)) if boxes else None
    if box_h and fit.get("px_rms") is not None:
        out["px_rms_boxh"] = round(fit["px_rms"] / box_h, 4)
    fc = round(c["frame"])
    P = cams.get(fc)
    if ball is not None and P is not None and box_h:
        h = P @ np.append(ball, 1.0)
        if h[2] > 0:
            uv = h[:2] / h[2]
            near = [
                np.linalg.norm(np.asarray(d["head"]) - uv)
                for f, d in fused.items()
                if abs(f - c["frame"]) <= 1.5
            ]
            if near:
                out["racket_ball_boxh"] = round(float(min(near)) / box_h, 3)
    path = swing.get("dense") or {"t_s": None, "xyz_m": swing["path_xyz_m"]}
    X = np.asarray(path["xyz_m"], float)
    t = (
        np.asarray(path["t_s"], float)
        if path["t_s"] is not None
        else (np.asarray(swing["frames"], float) - c["frame"]) / c["fps"]
    )
    if swing.get("dense"):
        X, t = X[::2], t[::2]  # 0.02 s steps: turning, not the smoothing's micro-wiggle
    keep = np.abs(t) <= 0.2
    if keep.sum() >= 4:
        seg = np.diff(X[keep], axis=0)
        n = np.linalg.norm(seg, axis=1)
        good = n > 1e-6
        u = seg[good] / n[good, None]
        turn = np.degrees(np.arccos(np.clip((u[1:] * u[:-1]).sum(axis=1), -1.0, 1.0)))
        out["turn_deg"] = round(float(turn.sum()), 1)
        out["path_len_m"] = round(float(n.sum()), 3)
    det_t = sorted((f - c["frame"]) / c["fps"] for f in fused)
    out["dets_near_hit"] = sum(1 for x in det_t if abs(x) <= 0.1)
    inner = [x for x in det_t if abs(x) <= 0.2]
    gaps = np.diff([-0.2, *inner, 0.2]) if inner else [0.4]
    out["max_gap_s"] = round(float(max(gaps)), 3)
    out["peak_speed_mps"] = round(fit["peak_speed"], 2)
    return out


def sanity(checks: dict, c: dict) -> dict:
    """Reject a runaway fit (it follows nothing, or loops); list what weakens the rest."""
    reject, weak = [], []
    hb = checks.get("head_ball_across_m", checks.get("head_ball_m"))
    if hb is not None and hb > HEAD_BALL_REJECT_M:
        reject.append(f"racket head {hb:.1f} m from the ball at the hit (across the view)")
    elif hb is not None and hb > HEAD_BALL_WEAK_M:
        weak.append(f"head {hb:.1f} m from the ball")
    px = checks.get("px_rms_boxh")
    if px is not None and px > PX_REJECT_BOXH:
        reject.append("fit misses its detections")
    elif px is not None and px > PX_WEAK_BOXH:
        weak.append("loose picture fit")
    turn = checks.get("turn_deg")
    if turn is not None and turn > TURN_REJECT_DEG:
        reject.append("path loops")
    elif turn is not None and turn > TURN_WEAK_DEG:
        weak.append("path bends sharply")
    if checks.get("peak_speed_mps", 0) > PEAK_REJECT_MPS:
        reject.append("implausible head speed")
    if checks.get("dets_near_hit", 0) < 2:
        weak.append("racket barely seen near the hit")
    if checks.get("max_gap_s", 0) > GAP_WEAK_S:
        weak.append("gap in the detections")
    rb = checks.get("racket_ball_boxh")
    if rb is not None and rb > RACKET_BALL_WEAK_BOXH:
        weak.append("seen racket not at the ball")
    return {"reject": reject, "weak": weak}


def confidence(c: dict, checks: dict, verdict: dict, record: dict) -> dict:
    """One per-contact confidence (v2), from 1 down: graded penalties for the head's across-view
    gap to the ball, the picture fit, how much of the hit the racket was seen, the speed, the
    far side, low frame rates and a moved hitter. Labels: high / medium / low; none = rejected."""
    if verdict["reject"]:
        return {"label": "none", "score": 0.0, "reasons": verdict["reject"]}
    score, reasons = 1.0, []

    def take(amount, reason):
        nonlocal score
        score -= amount
        reasons.append(reason)

    hb = checks.get("head_ball_across_m", checks.get("head_ball_m"))
    if hb is not None and hb > 0.6:
        take(0.4, f"head {hb:.1f} m from the ball")
    elif hb is not None and hb > 0.3:
        take(0.2, f"head {hb:.1f} m from the ball")
    px = checks.get("px_rms_boxh")
    if px is not None and px > 0.04:
        take(0.35, "loose picture fit")
    elif px is not None and px > 0.02:
        take(0.15, "loose picture fit")
    if checks.get("dets_near_hit", 0) < 3:
        take(0.2, "racket barely seen near the hit")
    if checks.get("max_gap_s", 0) > GAP_WEAK_S:
        take(0.1, "gap in the detections")
    if checks.get("peak_speed_mps", 0) > 45:
        take(0.15, "very fast head (likely a detection jump)")
    if c["side"] == "far":
        take(0.1, "far side")
    if c["fps"] < 40:
        take(0.1, f"{c['fps']:.0f} fps")
    if (record.get("hitter") or {}).get("switched"):
        take(0.1, "hitter moved to the other player")
    score = max(0.0, min(1.0, score))
    label = "high" if score >= CONF_HIGH else ("medium" if score >= CONF_MEDIUM else "low")
    return {"label": label, "score": round(score, 2), "reasons": reasons}


def serve_description(c: dict, swing: dict, joint: dict) -> dict:
    """Serves (v2): the groundstroke path classes do not apply (every serve is hit downward).
    Describe the swing instead: the plane the racket head moves in near the hit, its height and
    speed, and a serve type only where the ball's own spin settles it."""
    fit = swing["fit"]
    path = swing.get("dense") or {"t_s": None, "xyz_m": swing["path_xyz_m"]}
    X = np.asarray(path["xyz_m"], float)
    t = (
        np.asarray(path["t_s"], float)
        if path["t_s"] is not None
        else (np.asarray(swing["frames"], float) - c["frame"]) / c["fps"]
    )
    near = np.abs(t) <= SERVE_PLANE_S
    out = {
        "head_height_m": round(float(fit["head_c"][2]), 2),
        "head_peak_speed_mps": round(fit["peak_speed"], 1),
        "vertical_speed_mps": round(float(fit["V_c"][2]), 2),
    }
    if near.sum() >= 4:
        Y = X[near] - X[near].mean(axis=0)
        _, sv, vt = np.linalg.svd(Y, full_matrices=False)
        n = vt[2]
        out["plane_tilt_deg"] = round(float(np.degrees(np.arcsin(min(1.0, abs(n[2]))))), 1)
        h = np.cross(n, [0.0, 0.0, 1.0])
        if np.linalg.norm(h) > 1e-6:
            h = h / np.linalg.norm(h)
            # 0: the plane runs down the court (head travels toward the net); 90: across it
            out["plane_azimuth_deg"] = round(float(np.degrees(np.arctan2(abs(h[0]), abs(h[1])))), 1)
        out["plane_flatness"] = round(float(sv[2] / max(sv[0], 1e-9)), 3)
    out["type"], out["type_evidence"] = serve_type(joint)
    if SERVE_TYPE_OFF and out["type"] != "unresolved":
        out["type_unvalidated"] = out["type"]
        out["type"], out["type_evidence"] = "unresolved", "serve types not yet validated"
    return out


def serve_mix(launch: dict | None) -> dict | None:
    """EDD (owner 2026-10-15: serves mix top and side spin; read them from the BALL): the serve's
    top and side spin levels (none / some / lots) from the S6 launch spin, with a confidence from
    the distance to the cuts. Cuts from Hawk-Eye serve types on 22 matches (flat / slice recall
    ~0.75 on held-out matches, kick weak; ``cv/experiments/racket_path_edd/spin.py``). A serve
    whose fitted flight has no bounce (into the net) abstains."""
    if not launch or not launch.get("top_side_rifle_rad_s"):
        return None
    if launch.get("bounces") == 0 or launch.get("net_hits"):
        return {"top_level": None, "side_level": None, "abstain": "no bounce (net or out of view)"}
    top, side = (float(v) for v in launch["top_side_rifle_rad_s"][:2])
    lvl = lambda v, cuts: 0 if v < cuts[0] else 1 if v < cuts[1] else 2  # noqa: E731
    t, sd = lvl(top, SERVE_MIX_TOP_CUTS), lvl(abs(side), SERVE_MIX_SIDE_CUTS)
    margin = min(
        min(abs(top - c) for c in SERVE_MIX_TOP_CUTS),
        min(abs(abs(side) - c) for c in SERVE_MIX_SIDE_CUTS),
    )
    bound = launch.get("at_bound") or [False, False, False]
    conf = (
        "low" if any(bound[:2]) else "high" if margin >= 60 else "medium" if margin >= 25 else "low"
    )
    names = {
        (0, 0): "flat",
        (0, 1): "light slice",
        (0, 2): "slice",
        (1, 0): "light kick",
        (2, 0): "kick",
    }
    return {
        "top_rad_s": round(top, 1),
        "side_rad_s": round(side, 1),
        "top_level": t,
        "side_level": sd,
        "label": names.get((t, sd), "kick slice"),
        "confidence": conf,
        "evidence": "S6 ball launch spin (top, side)",
    }


def serve_type(joint: dict) -> tuple[str, str]:
    """Kick / slice / flat only when the joint fit's 5-95% spin range settles it (Hawk-Eye on 23
    matches: slice ~200-230 rad/s side spin, flat ~100-115; kick by top spin)."""
    if not joint or joint.get("status") not in (None, "ok") or not joint.get("side_q"):
        return "unresolved", "no joint spin fit"
    if "spin" not in ((joint.get("evidence") or {}).get("outgoing") or ""):
        # the ball's own spin (S6 launch spin, spin package on) is what separates serve types;
        # from velocities and the swing alone the spin range is too wide to call one
        return "unresolved", "ball spin not measured (spin package off)"
    s05, s95 = joint["side_q"][0], joint["side_q"][2]
    t05, t95 = joint["top_q"][0], joint["top_q"][2]
    side_low = 0.0 if s05 < 0 < s95 else min(abs(s05), abs(s95))
    side_high = max(abs(s05), abs(s95))
    if side_low >= SERVE_SLICE_SIDE:
        return "slice", f"side spin >= {side_low:.0f} rad/s (5-95%)"
    if t05 >= SERVE_KICK_TOP:
        return "kick", f"top spin >= {t05:.0f} rad/s (5-95%)"
    if side_high < SERVE_SLICE_SIDE and t95 < SERVE_KICK_TOP:
        return "flat", f"side < {side_high:.0f}, top < {t95:.0f} rad/s (5-95%)"
    return "unresolved", "spin range too wide"


def spin_note(joint: dict) -> dict | None:
    """How wide the joint fit's top-spin range is, said plainly (v2)."""
    if not joint or not joint.get("top_q"):
        return None
    rpm = 60 / (2 * math.pi)
    lo, hi = joint["top_q"][0] * rpm, joint["top_q"][2] * rpm
    width = hi - lo
    label = (
        "narrow" if width < SPIN_NARROW_RPM else ("wide" if width > SPIN_WIDE_RPM else "moderate")
    )
    text = {
        "narrow": "top spin {lo:+.0f} to {hi:+.0f} rpm (5-95%)",
        "moderate": "top spin only roughly known: {lo:+.0f} to {hi:+.0f} rpm (5-95%)",
        "wide": "top spin not pinned down: {lo:+.0f} to {hi:+.0f} rpm (5-95%), wider than the "
        "difference between a slice and a heavy topspin",
    }[label].format(lo=round(lo, -1), hi=round(hi, -1))
    if "spin" not in ((joint.get("evidence") or {}).get("outgoing") or ""):
        text += "; the ball's own spin was not measured (spin package off)"
    return {
        "top_range_rpm": round(width, -1),
        "top_q_rpm": [round(lo, -1), round(hi, -1)],
        "label": label,
        "text": text,
    }


# ----------------------------------------------------------------------------- joint


def joint_face_spin(contact: dict, swing: dict, launch_spin: dict | None, w_in) -> dict:
    """``swing_spin.joint.posterior`` (swing + inbound + outbound) for one contact."""
    from cv.experiments.racket_impact import racket_model as rm
    from cv.experiments.swing_spin import joint

    if contact["v_out"] is None or any(v is None for v in contact["v_out"]):
        return {"status": "no_outgoing"}
    v_out = np.asarray(contact["v_out"], float)
    serve = contact["serve"] or contact["v_in"] is None or any(v is None for v in contact["v_in"])
    fit = swing["fit"]
    row = {
        "serve": serve,
        "v_in": None if serve else contact["v_in"],
        "w_in": None if serve else (list(w_in) if w_in is not None else [0.0, 0.0, 0.0]),
        "xyz": contact["xyz"],
        "swing_V": fit["V_c"],
        "swing_cov": fit["cov_V_mixture"],
        "ray_dir": swing["ray_dir"],
    }
    if launch_spin is not None:
        top, side = launch_spin["top_side_rifle_rad_s"][:2]
        variant = "pre"
        flight = {
            "pre": {
                "x": [*v_out.tolist(), top, side],
                "cov": np.diag([OUT_V_SD**2] * 3 + [OUT_SPIN_SD**2] * 2).tolist(),
            }
        }
    else:
        variant = "v"
        flight = {
            "pre": {"x": [*v_out.tolist(), 0.0, 0.0], "cov": np.diag([OUT_V_SD**2] * 5).tolist()}
        }
    normals = rm.hemisphere(
        v_out - (np.zeros(3) if serve else np.asarray(row["v_in"], float)), joint.NORMALS
    )
    rng = np.random.default_rng(20261012)
    post = joint.posterior(row, flight, True, not serve, variant, normals, rng)
    post["evidence"] = {
        "outgoing": "S6 velocity and top/side spin" if variant == "pre" else "S6 velocity only",
        "incoming_spin": "S6 arriving spin"
        if w_in is not None
        else ("toss at rest" if serve else "assumed 0"),
        "approximation": "outgoing evidence = the S6 fitted state with a fixed covariance, not a per-contact flight refit",
    }
    return post


# ----------------------------------------------------------------------------- per match


def accepted_contacts(contacts: list[dict], match_result: Path) -> list[dict]:
    """Contacts that start or end an accepted flight (MATCH_RESULT, within 1.5 frames)."""
    if not match_result.is_file():
        return contacts
    ends = defaultdict(list)
    for a in json.loads(match_result.read_text()).get("attempts") or []:
        for f in a.get("accepted_flights") or []:
            for key in ("start_frame", "end_frame"):
                if f.get(key) is not None:
                    ends[a.get("key")].append(float(f[key]))
    return [c for c in contacts if any(abs(c["frame"] - e) <= 1.5 for e in ends[c["attempt"]])]


# v2 knobs: settings name -> (module global, value when the setting is absent = v1 behaviour)
V2_KNOBS = {
    "hitter_check": ("HITTER_CHECK", False),
    "checks": ("CHECKS", False),
    "serve_v2": ("SERVE_V2", False),
    "class_abstain": ("CLASS_ABSTAIN", False),
    "class_window_s": ("CLASS_WINDOW_S", None),
    "fuse_fallback": ("FUSE_FALLBACK", False),
    "score_near_wrist": ("SCORE_NEAR_WRIST", None),
    "wrist_pass_s": ("WRIST_PASS_S", None),
    "wrist_pass_max_h": ("WRIST_PASS_MAX_H", 200),
    "rv_all_max_h": ("RV_ALL_MAX_H", None),
    "wrist_smooth_s": ("WRIST_SMOOTH_S", None),
    "swing_smooth_sigma": ("SWING_SMOOTH_SIGMA", None),
    "anchor_sigma": ("ANCHOR_SIGMA", None),
    "delta_sigma_along": ("DELTA_SIGMA_ALONG", None),
    "delta_sigma_across": ("DELTA_SIGMA_ACROSS", None),
    "dense_path_dt": ("DENSE_PATH_DT", None),
    "path_support_s": ("PATH_SUPPORT_S", None),
    "serve_mix_v3": ("SERVE_MIX_V3", False),
    "class_v3": ("CLASS_V3", False),
    "class_v3_float_deg": ("CLASS_V3_FLOAT_DEG", 18.0),
    "type_on_reject": ("TYPE_ON_REJECT", None),
    "class_commit": ("CLASS_COMMIT", None),
    "far_reader": ("FAR_READER", False),
    "serve_type_off": ("SERVE_TYPE_OFF", False),
    "far_reader_noracket": ("FAR_READER_NORACKET", False),
    "hitter_far_picture": ("HITTER_FAR_PICTURE", False),
    "slice_subtype": ("SLICE_SUBTYPE", None),
    "far_noracket_min_q": ("FAR_NORACKET_MIN_Q", 0.95),
    "img_reader": ("IMG_READER", False),
    "img_reader_min_q": ("IMG_READER_MIN_Q", 0.95),
    "img_reader_override": ("IMG_READER_OVERRIDE", None),
    "img_reader_override_levels": ("IMG_READER_OVERRIDE_LEVELS", ("low", "medium")),
    "img_reader_override_sides": ("IMG_READER_OVERRIDE_SIDES", ("near", "far")),
    "img_reader_device": ("IMG_READER_DEVICE", "cpu"),
    "img_wrist_check": ("IMG_WRIST_CHECK", None),
    "img_reader_views": ("IMG_READER_VIEWS", ("body",)),
    "img_conf_check": ("IMG_CONF_CHECK", False),
    "img_conf_check_sides": ("IMG_CONF_CHECK_SIDES", ("near",)),
    "img_conf_check_margin": ("IMG_CONF_CHECK_MARGIN", 0.5),
    "near_fusion": ("NEAR_FUSION", None),
    "near_fusion_conf": ("NEAR_FUSION_CONF", None),
    "follow_through": ("FOLLOW_THROUGH", None),
    "rising_cut": ("RISING_CUT", None),
    "steep_cut": ("STEEP_CUT", None),
    "run_cut": ("RUN_CUT", None),
    "near_boundary": ("NEAR_BOUNDARY", False),
    "far_boundary": ("FAR_BOUNDARY", False),
    "type_conf_deg": ("TYPE_CONF_DEG", (15.0, 6.0)),
    "knot_dense_s": ("KNOT_DENSE_S", None),
    "knot_sparse_s": ("KNOT_SPARSE_S", 0.1),
    "knot_dense_half_s": ("KNOT_DENSE_HALF_S", 0.1),
    "unit_fine": ("UNIT_FINE", None),
    "reach2d_boxh": ("REACH2D_BOXH", None),
    "kin_prior": ("KIN_PRIOR", False),
    "kin_vmax_mps": ("KIN_VMAX_MPS", 45.0),
    "kin_amax_mps2": ("KIN_AMAX_MPS2", 2500.0),
}


def apply_settings(value: str) -> dict:
    """Set the knobs: a preset name (``PRESETS``) or a JSON of knobs over the reference."""
    global DENSE_S, SPARSE_STEP, SPARSE_DT, DECODE, BATCH, ACCEPTED_ONLY, RV_DENSE_S
    global SCREEN_NFEV, REFINE_NFEV, REFINE_TOP, YOLO_WEIGHTS, RV_TOP
    knobs = PRESETS[value] if value in PRESETS else json.loads(value)
    unknown = (
        set(knobs)
        - set(V2_KNOBS)
        - {
            "dense_s",
            "sparse_step",
            "sparse_dt",
            "decode",
            "batch",
            "accepted_only",
            "rv_dense_s",
            "screen_nfev",
            "refine_nfev",
            "refine_top",
            "yolo_weights",
            "rv_top",
        }
    )
    if unknown:
        raise ValueError(f"unknown racket path settings {sorted(unknown)}")
    DENSE_S = knobs.get("dense_s")
    SPARSE_STEP = knobs.get("sparse_step", 1)
    SPARSE_DT = knobs.get("sparse_dt")
    DECODE = knobs.get("decode", "pil")
    BATCH = knobs.get("batch", 32)
    ACCEPTED_ONLY = knobs.get("accepted_only", False)
    RV_DENSE_S = knobs.get("rv_dense_s")
    SCREEN_NFEV = knobs.get("screen_nfev")
    REFINE_NFEV = knobs.get("refine_nfev", 300)
    REFINE_TOP = knobs.get("refine_top", REFINE_TOP)
    YOLO_WEIGHTS = YOLO_WEIGHTS.with_name(knobs.get("yolo_weights", "yolo26x-seg.pt"))
    RV_TOP = knobs.get("rv_top", 1)
    for name, (attr, default) in V2_KNOBS.items():
        globals()[attr] = knobs.get(name, default)
    return settings()


def settings() -> dict:
    return {
        "window_s": WINDOW_S,
        "dense_s": DENSE_S,
        "sparse_step": SPARSE_STEP,
        "sparse_dt": SPARSE_DT,
        "rv_dense_s": RV_DENSE_S,
        "decode": DECODE,
        "batch": BATCH,
        "accepted_only": ACCEPTED_ONLY,
        "yolo_weights": YOLO_WEIGHTS.name,
        "refine_top": REFINE_TOP,
        "screen_nfev": SCREEN_NFEV,
        "refine_nfev": REFINE_NFEV,
        "rv_top": RV_TOP,
        **{name: globals()[attr] for name, (attr, _) in V2_KNOBS.items()},
    }


def run_contacts(
    contacts: list[dict],
    pose: Pose,
    frame_path,
    camera_path,
    work: Path,
    device: str = "0",
    extras=None,
    detector=None,
) -> dict:
    """Records for ``contacts``. ``frame_path(contact, frame)`` -> native JPEG,
    ``camera_path(contact)`` -> the attempt's ``cameras.json``, ``extras(contact)`` ->
    ``(launch_spin, w_in)`` from the published fit (or (None, None)). ``detector(jobs)`` replaces
    the leased GPU detection (the dev loop replays cached detections)."""
    jobs, prepared = [], []
    cam_cache: dict = {}
    for k, c in enumerate(contacts):
        hitter = None
        if HITTER_CHECK:
            cam_file = camera_path(c)
            key = str(cam_file)
            if key not in cam_cache:
                ok = cam_file is not None and Path(cam_file).is_file()
                cam_cache[key] = camera_table(Path(cam_file)) if ok else None
            hitter = hitter_decision(c, hitter_evidence(c, pose, cam_cache[key]))
            if hitter["switched"]:
                c = {**c, "side": hitter["side"], "fitted_side": c["side"]}
        side = side_index(c["side"])
        frames = window_frames(c)
        hand = hitting_hand(c, pose)
        crop = None if side is None else hitter_crop(c, frames, pose)
        images = [[f, str(frame_path(c, f))] for f in sampled_frames(c, frames)]
        images = [im for im in images if Path(im[1]).is_file()]
        prepared.append(
            {
                "contact": c,
                "frames": frames,
                "hand": hand,
                "crop": crop,
                "images": images,
                "hitter": hitter,
            }
        )
        if hitter is not None and hitter["side"] is None:
            continue  # abstain: no player within reach of the ball
        if crop is not None and images:
            job = {"id": k, "side": c["side"], "crop": crop, "images": images}
            if RV_DENSE_S is not None and not small_hitter(c, pose, RV_ALL_MAX_H):
                near = RV_DENSE_S * c["fps"]
                job["rv_images"] = [im for im in images if abs(im[0] - round(c["frame"])) <= near]
            jobs.append(job)
            jobs += wrist_jobs(k, c, images, pose)
    t_det = time.time()
    detections = {"dets": {}, "timing": {}}
    if jobs and detector is not None:
        detections = detector(jobs)
    elif jobs:
        # Only the detectors hold the card (the swing fits below are CPU): a product GPU
        # lease when the step runs under one (PRODUCT_GPU_LEASE), else the given device.
        from cv.pipeline import gpu_lease

        with gpu_lease.lease("racket_path", need_gb=GPU_NEED_GB) as override:
            saved = {key: os.environ.get(key) for key in override}
            os.environ.update(override)
            try:
                detections = detect(jobs, work / "detect", device)
                note_torch_mask()
                torch = sys.modules.get("torch")
                if torch is not None and torch.cuda.is_initialized():
                    # the swing fits below are CPU: give the cached detector memory back
                    torch.cuda.empty_cache()
            finally:
                for key, value in saved.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
    det_seconds = time.time() - t_det
    t_fit = time.time()
    records = []
    for k, p in enumerate(prepared):
        records.append(contact_record(k, p, detections["dets"], pose, camera_path, extras))
    t_img = time.time()
    if (
        IMG_READER
        or IMG_CONF_CHECK
        or NEAR_FUSION is not None
        or NEAR_FUSION_CONF is not None
        or FOLLOW_THROUGH is not None
        or RISING_CUT is not None
        or STEEP_CUT is not None
        or NEAR_BOUNDARY
    ):
        if IMG_READER_DEVICE.startswith("cuda"):
            # the readers run in this process: hold a lease of their own (round 7; before, they
            # ran on the default card after the detectors' lease was released)
            from cv.pipeline import gpu_lease

            with gpu_lease.lease("racket_img", need_gb=IMG_READER_NEED_GB) as override:
                img_types(records, prepared, pose, frame_path, lease_device(override))
        else:
            img_types(records, prepared, pose, frame_path)
    img_seconds = time.time() - t_img
    f3ed_timing = None
    if racket_f3ed.enabled():
        f3ed_timing = racket_f3ed.run(
            [p["contact"] for p in prepared], records, frame_path, work / "f3ed", device
        )
    timing = {
        **detections["timing"],
        "detect_s": round(det_seconds, 2),
        "fit_s": round(t_img - t_fit, 2),
        "img_reader_s": round(img_seconds, 2),
        **({"f3ed": f3ed_timing} if f3ed_timing is not None else {}),
        "contacts": len(contacts),
    }
    return {"records": records, "timing": timing}


def small_hitter(c: dict, pose: Pose, max_h: float | None) -> bool:
    """The hitter's box at the hit is shorter than ``max_h`` px (a far player)."""
    side = side_index(c["side"])
    if max_h is None or side is None:
        return False
    i = pose.row(c["clip"], round(c["frame"]), side)
    return (
        i is not None
        and bool(np.isfinite(pose.box[i]).all())
        and (float(pose.box[i][3] - pose.box[i][1]) < max_h)
    )


def wrist_jobs(k: int, c: dict, images: list, pose: Pose) -> list[dict]:
    """Coverage pass: per frame near the hit, both arms on a tight crop around a small hitter's
    wrists (the far player's racket is 20-40 px; the hitter crop shrinks it further)."""
    side = side_index(c["side"])
    if WRIST_PASS_S is None or side is None:
        return []
    if not small_hitter(c, pose, WRIST_PASS_MAX_H):
        return []
    out = []
    for f, path in images:
        if abs(f - c["frame"]) > WRIST_PASS_S * c["fps"]:
            continue
        crop = wrist_crop(pose, c["clip"], f, side)
        if crop is not None:
            out.append(
                {
                    "id": f"{k}w{f}",
                    "contact": k,
                    "side": c["side"],
                    "crop": crop,
                    "images": [[f, path]],
                }
            )
    return out


def frame_dets(dets: dict, k: int, f: int) -> dict:
    """The arms' detections at one frame: the hitter crop plus the wrist pass (if run)."""
    base = dets.get((k, f), {})
    extra = dets.get((f"{k}w{f}", f))
    if not extra:
        return base
    return {arm: (base.get(arm) or []) + (extra.get(arm) or []) for arm in ("seg", "rv")}


def contact_record(k: int, p: dict, dets: dict, pose: Pose, camera_path, extras) -> dict:
    c = p["contact"]
    side = side_index(c["side"])
    base = {
        "attempt": c["attempt"],
        "clip": c["clip"],
        "contact_frame": c["frame"],
        "side": c["side"],
        "serve": c["serve"],
        "hand": p["hand"],
        "window_frames": [p["frames"][0], p["frames"][-1]] if p["frames"] else None,
    }
    hitter = p.get("hitter")
    if hitter is not None:
        base["hitter"] = hitter
        if hitter["side"] is None:
            return {**base, "status": "hitter_mismatch", "reason": hitter.get("reason")}
    if side is None or p["crop"] is None or p["hand"] is None:
        return {**base, "status": "no_hitter_pose"}
    fused = {}
    per_frame = []
    for f, _ in p["images"]:
        i = pose.row(c["clip"], f, side)
        kp2 = None if i is None else pose.kp2[i]
        box = None if i is None else pose.box[i]
        x = fuse(frame_dets(dets, k, f), kp2, box, p["hand"])
        if x is not None:
            fused[f] = x
            per_frame.append({"frame": f, **{n: x[n] for n in ("source", "head", "score")}})
    near = [f for f in fused if abs(f - c["frame"]) <= 2]
    coverage = {
        "frames": len(p["frames"]),
        "frames_with_pictures": len(p["images"]),
        "detected": len(fused),
        "detected_within_2_frames": len(near),
        "share": round(len(fused) / max(len(p["frames"]), 1), 3),
    }
    out = {**base, "coverage": coverage, "detections": per_frame}
    cam_file = camera_path(c)
    if cam_file is None or not Path(cam_file).is_file():
        return {**out, "status": "no_cameras"}
    try:
        swing = fit_swing(c, p["frames"], fused, camera_table(Path(cam_file)), pose, p["hand"])
    except (np.linalg.LinAlgError, ValueError) as exc:
        return {**out, "status": f"swing_error:{type(exc).__name__}"}
    if swing["status"] != "ok":
        rec = {**out, "status": swing["status"]}
        if FAR_READER_NORACKET and not c["serve"] and c["side"] == "far":
            far_type_only(rec, c, pose)
        return rec
    swing.pop("model", None)
    fit = swing["fit"]
    V = np.asarray(fit["V_c"], float)
    sdV = np.asarray(fit["sigma_V_mixture"], float)
    across = None
    if swing["ray_dir"] is not None:
        d = np.asarray(swing["ray_dir"], float)
        Vp = V - d * float(V @ d)
        across = {
            "speed_mps": round(float(np.linalg.norm(Vp)), 2),
            "velocity_mps": Vp.round(3).tolist(),
        }
    launch_spin, w_in = extras(c) if extras is not None else (None, None)
    try:
        joint = joint_face_spin(c, swing, launch_spin, w_in)
    except (np.linalg.LinAlgError, ValueError) as exc:
        joint = {"status": f"joint_error:{type(exc).__name__}"}
    fps = c["fps"]
    rec = {
        **out,
        "status": "ok",
        "path": {
            "frames": swing["frames"],
            "t_s": [round((f - c["frame"]) / fps, 4) for f in swing["frames"]],
            "xyz_m": swing["path_xyz_m"],
            "sd_m": swing["path_sd_m"],
        },
        "head_at_contact_m": [round(x, 4) for x in fit["head_c"]],
        "velocity_at_contact_mps": V.round(3).tolist(),
        "velocity_sd_mps": sdV.round(3).tolist(),
        "across_view": across,
        "ray_dir": swing["ray_dir"],
        "peak_speed_mps": round(fit["peak_speed"], 2),
        "path_class": path_class(class_velocity(swing, V), sdV, c),
        "swing_fit": {
            k: fit[k]
            for k in ("px_rms", "px_median", "n_dets", "reduced_chi2", "L", "start", "nfev")
        },
        "joint": joint,
        "caveat": "along_view_unobserved",
    }
    if swing.get("dense"):
        rec["path_dense"] = swing["dense"]
    if CLASS_V3 and not c["serve"]:
        rec["path_class"] = class_v3(rec["path_class"], c, launch_spin)
    if CLASS_COMMIT and not c["serve"]:
        rec["path_class"] = class_commit(rec["path_class"], c)
    if PATH_SUPPORT_S is not None:
        clip_to_support(rec, swing, c)
    if SERVE_V2 and c["serve"]:
        rec["serve_swing"] = serve_description(c, swing, joint)
        if SERVE_MIX_V3:
            mix = serve_mix(launch_spin)
            if mix is not None:
                rec["serve_swing"]["mix"] = mix
        rec["path_class"] = {
            "label": "serve",
            "vertical_speed_mps": rec["path_class"]["vertical_speed_mps"],
            "vertical_speed_sd_mps": rec["path_class"]["vertical_speed_sd_mps"],
            "note": "groundstroke path classes do not apply to serves (all are hit downward)",
        }
    note = spin_note(joint)
    if note is not None:
        rec["spin_range"] = note
    if CHECKS:
        checks = fit_checks(c, swing, fused, camera_table(Path(cam_file)))
        verdict = sanity(checks, c)
        rec["checks"] = checks
        rec["confidence"] = confidence(c, checks, verdict, rec)
        if verdict["reject"]:
            rec["status"] = "rejected_fit"
            rec["reason"] = "; ".join(verdict["reject"])
            if TYPE_ON_REJECT is not None and not c["serve"]:
                type_only(rec)
    if CLASS_COMMIT and not c["serve"]:
        rec["type_confidence"] = type_confidence(rec, c)
    if FAR_READER and not c["serve"] and c["side"] == "far" and rec["status"] == "ok":
        far_reader(rec, c, pose)
    elif FAR_READER_NORACKET and not c["serve"] and c["side"] == "far":
        if rec["status"] == "rejected_fit":
            far_type_only(rec, c, pose)
    if RUN_CUT is not None and not c["serve"] and c["side"] == "far":
        if rec["status"] in ("ok", "type_only"):
            run_cut(rec, c, pose)
    if SLICE_SUBTYPE and not c["serve"]:
        slice_subtype(rec, c)
    return rec


def chord_elevation(dense: dict | None, a: float, b: float) -> float | None:
    """Elevation (deg) of the fitted dense path's chord from ``a`` to ``b`` s around the hit."""
    if not dense or not dense.get("t_s"):
        return None
    t = np.asarray(dense["t_s"], float)
    X = np.asarray(dense["xyz_m"], float)
    if t[0] > a or t[-1] < b:
        return None
    v = np.array([np.interp(b, t, X[:, k]) - np.interp(a, t, X[:, k]) for k in range(3)])
    return math.degrees(math.atan2(v[2], math.hypot(v[0], v[1])))


def near_fusion_features(rec: dict, p_body: float | None, p_wrist: float | None):
    """The near fusion's inputs (None if one is missing): the stated chord elevation, the
    pre-weighted one, and the two readers' logits."""
    e_sym = (rec.get("path_class") or {}).get("elevation_deg")
    e_pre = chord_elevation(rec.get("path_dense"), *NEAR_FUSION_PRE_S)
    if e_sym is None or e_pre is None or p_body is None or p_wrist is None:
        return None

    def logit(p):
        p = min(max(p, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))

    clip = lambda e: float(np.clip(e, -60, 60)) / 20  # noqa: E731
    return [clip(e_sym), clip(e_pre), logit(p_body), logit(p_wrist)]


# CUDA_VISIBLE_DEVICES as it was when torch first initialised CUDA in this process (False:
# not seen yet). Round 8: the in-process detectors initialise CUDA under the detector lease's
# mask, so torch sees only that card for the rest of the process
_TORCH_MASK: str | None | bool = False


def note_torch_mask() -> None:
    """Record the device mask torch initialised CUDA under (call while that mask is set)."""
    global _TORCH_MASK
    torch = sys.modules.get("torch")
    if _TORCH_MASK is False and torch is not None and torch.cuda.is_initialized():
        _TORCH_MASK = os.environ.get("CUDA_VISIBLE_DEVICES")


def lease_device(override: dict) -> str:
    """The in-process torch device of a GPU lease (``gpu_lease.lease`` overrides): the leased
    card's index among the devices torch sees (the mask CUDA was initialised under, else the
    current one); "cpu" when the leased card is not among them (never an unleased card);
    IMG_READER_DEVICE without a lease."""
    gpu = override.get("CUDA_VISIBLE_DEVICES")
    if gpu is None:
        return IMG_READER_DEVICE
    note_torch_mask()
    mask = _TORCH_MASK if _TORCH_MASK is not False else os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return f"cuda:{gpu}"
    ids = [x.strip() for x in mask.split(",")]
    return f"cuda:{ids.index(gpu)}" if gpu in ids else "cpu"


def img_types(
    records: list[dict], prepared: list[dict], pose: Pose, frame_path, device: str | None = None
) -> None:
    """EDD round 3: the image reader types the groundstrokes the racket fit left untyped (and,
    with IMG_READER_OVERRIDE, corrects fitted types below high confidence). Round 4: with
    IMG_CONF_CHECK, a high-confidence swing type the body + wrist readers contradict drops to
    medium."""
    from cv.pipeline import racket_path_img as ri

    readers: dict = {}
    fusion = (
        json.loads(NEAR_FUSION_FILE.read_text())
        if NEAR_FUSION is not None
        or NEAR_FUSION_CONF is not None
        or FOLLOW_THROUGH is not None
        or RISING_CUT is not None
        or STEEP_CUT is not None
        or NEAR_BOUNDARY
        else None
    )
    boundary = json.loads(NEAR_BOUNDARY_FILE.read_text()) if NEAR_BOUNDARY else None

    memo: dict = {}

    def p_topspin(c, p, views) -> float | None:
        """Mean p(topspin) over ``views`` (None if any view cannot read the stroke)."""
        side = side_index(c["side"])
        ps = []
        for v in views:
            key = (id(p), v)
            if key not in memo:
                if v not in readers:
                    emb = next(iter(readers.values())).embed if readers else None
                    path = ri.WRIST_MODEL_FILE if v == "wrist" else ri.MODEL_FILE
                    readers[v] = ri.Reader(device or IMG_READER_DEVICE, path, embed=emb)
                crop = ri.wrist_crops if v == "wrist" else ri.crops
                cs = crop(
                    pose, c["clip"], c["frame"], c["fps"], side, lambda f, c=c: frame_path(c, f),
                    p["frames"],
                )  # fmt: skip
                memo[key] = readers[v].p_topspin([cs])[0]
            if memo[key] is None:
                return None
            ps.append(memo[key])
        return float(np.mean(ps))

    for rec, p in zip(records, prepared):
        c = p["contact"]
        side = side_index(c["side"])
        if c["serve"] or side is None or rec["status"] == "hitter_mismatch":
            continue
        typed = rec["status"] in ("ok", "type_only")
        tc = rec.get("type_confidence") or {}
        stated = (rec.get("path_class") or {}).get("label") or ""
        if (
            fusion is not None
            and rec["status"] == "ok"
            and stated
            and not tc.get("source")
            and c["side"] == "near"
        ):
            pb, pw = p_topspin(c, p, ("body",)), p_topspin(c, p, ("wrist",))
            f = near_fusion_features(rec, pb, pw)
            if f is not None:
                z = float(np.dot(fusion["coef"], f) + fusion["intercept"])
                pf = _logistic(z)
                q, label = max(pf, 1 - pf), "topspin" if pf >= 0.5 else "slice"
                hand = rec.get("hand")
                rec["far_features"] = rounded(far_features(rec, c, pose))  # swing, pose, ball
                rec["near_fusion"] = {
                    "p_topspin": round(pf, 3), "p_body": round(pb, 4), "p_wrist": round(pw, 4),
                    **rounded({
                        "finish_boxh": follow_through_finish(c, pose, hand),
                        "rise_boxh": wrist_rise(c, pose, hand),
                    }),
                }  # fmt: skip
                if boundary is not None:
                    near_boundary(rec, c, boundary, pb, pw)
                    continue
                if FOLLOW_THROUGH is not None and stated.startswith("slice"):
                    if follow_through(rec, c, pose, pf):
                        continue
                if RISING_CUT is not None and stated.startswith("topspin"):
                    if rising_cut(rec, c, pose, pf):
                        continue
                if STEEP_CUT is not None and stated.startswith("topspin"):
                    if steep_cut(rec, c, pose, pf):
                        continue
                agrees = stated.startswith(label[:5])
                if NEAR_FUSION is not None and q >= NEAR_FUSION and not agrees:
                    rec["path_class"] = {
                        **rec["path_class"], "label": label, "swing_label": stated,
                        "evidence": "near fusion (swing + hitter frames)",
                    }  # fmt: skip
                    conf = "high" if q >= IMG_CONF_P[0] else "medium"
                    rec["type_confidence"] = {
                        "label": conf, "p_topspin": round(pf, 3), "source": "near_fusion",
                    }  # fmt: skip
                    continue
                agree = q if agrees else 1.0 - q
                if (
                    NEAR_FUSION_CONF is not None
                    and tc.get("label") == "high"
                    and agree < NEAR_FUSION_CONF
                ):
                    tc = rec["type_confidence"] = {
                        **tc, "label": "medium", "downgraded_by": "near fusion",
                    }  # fmt: skip
        if (
            IMG_CONF_CHECK
            and typed
            and stated
            and tc.get("label") == "high"
            and not tc.get("source")
            and c["side"] in IMG_CONF_CHECK_SIDES
        ):
            pm = p_topspin(c, p, ("body", "wrist"))
            if pm is not None:
                rec["img_conf_check"] = {"p_topspin": round(pm, 3)}
                agree = pm if stated.startswith("topspin") else 1.0 - pm
                if agree < IMG_CONF_CHECK_MARGIN:
                    rec["type_confidence"] = {
                        **tc, "label": "medium", "downgraded_by": "img_readers (body + wrist)",
                    }  # fmt: skip
            continue
        if not IMG_READER:
            continue
        if typed and (
            IMG_READER_OVERRIDE is None
            or tc.get("label") not in IMG_READER_OVERRIDE_LEVELS
            or c["side"] not in IMG_READER_OVERRIDE_SIDES
            or not stated
        ):
            continue
        pt = p_topspin(c, p, IMG_READER_VIEWS)
        if pt is None:
            continue
        q, label = max(pt, 1 - pt), "topspin" if pt >= 0.5 else "slice"
        rec["img_reader"] = {"p_topspin": round(pt, 3)}
        if typed:
            if q < IMG_READER_OVERRIDE or stated.startswith(label[:5]):
                continue
        elif q < IMG_READER_MIN_Q:
            continue
        demote = False
        if IMG_WRIST_CHECK is not None and stated and not stated.startswith(label[:5]):
            wc = {**IMG_WRIST_CHECK_DEFAULT, **IMG_WRIST_CHECK}
            if c["side"] in wc["sides"]:
                pm = p_topspin(c, p, ("body", "wrist"))
                rec["img_wrist_check"] = {"p_topspin": None if pm is None else round(pm, 3)}
                if pm is not None and (pm >= 0.5) == (pt >= 0.5) and max(pm, 1 - pm) >= wc["q"]:
                    q = min(q, max(pm, 1 - pm))
                elif not typed:
                    continue
                else:
                    demote = True
        if not typed:
            rec["status"] = "type_only"
        rec["path_class"] = {
            **(rec.get("path_class") or {}),
            "label": label,
            "swing_label": stated or None,
            "evidence": "hitter frames (image reader)",
            "reader": {"p_topspin": round(pt, 3), "model": "img", "views": list(IMG_READER_VIEWS)},
        }
        conf = "high" if q >= IMG_CONF_P[0] else "medium" if q >= IMG_CONF_P[1] else "low"
        if demote:
            conf = "low"
        rec["type_confidence"] = {"label": conf, "p_topspin": round(pt, 3), "source": "img_reader"}
    if readers and (device or IMG_READER_DEVICE).startswith("cuda"):
        import torch

        readers.clear()  # release the card before the lease ends
        torch.cuda.empty_cache()


def follow_through_finish(c: dict, pose: Pose, hand: str | None) -> float | None:
    """How high the hitting wrist finishes: its highest point above the shoulder line within
    +0.1..+0.6 s of the hit (2D pose, box heights; None with fewer than 3 samples)."""
    side, cf, fps = side_index(c["side"]), round(c["frame"]), c["fps"]
    w = WRIST[hand or "right"]
    ups = []
    for t in np.arange(0.1, 0.601, 0.05):
        i = pose.row(c["clip"], cf + round(t * fps), side)
        if i is None or not np.isfinite(pose.box[i]).all():
            continue
        kp, h = pose.kp2[i], pose.box[i][3] - pose.box[i][1]
        if h <= 0 or not np.isfinite(kp[[w, SHOULDER["left"], SHOULDER["right"]], 1]).all():
            continue
        sh = (kp[SHOULDER["left"], 1] + kp[SHOULDER["right"], 1]) / 2
        ups.append((sh - kp[w, 1]) / h)
    return float(max(ups)) if len(ups) >= 3 else None


def follow_through(rec: dict, c: dict, pose: Pose, pf: float) -> bool:
    """FOLLOW_THROUGH: retype a flat near slice commit as light topspin (True if retyped)."""
    ft = {**FOLLOW_THROUGH_DEFAULT, **FOLLOW_THROUGH}
    e = (rec.get("path_class") or {}).get("elevation_deg")
    lo, hi = ft["zone_deg"]
    if e is None or not lo <= e < hi:
        return False
    fin = follow_through_finish(c, pose, rec.get("hand"))
    high = fin is not None and fin >= ft["finish_boxh"] and pf >= ft["finish_fusion_p"]
    if pf < ft["fusion_p"] and not high:
        return False
    rec["path_class"] = {
        **rec["path_class"], "label": "topspin", "swing_label": rec["path_class"]["label"],
        "evidence": "flat swing with a normal follow-through (light topspin)",
    }  # fmt: skip
    rec["type_confidence"] = {
        "label": "medium", "p_topspin": round(pf, 3), "source": "follow_through",
        "finish_boxh": None if fin is None else round(fin, 3),
    }  # fmt: skip
    return True


def rising_cut(rec: dict, c: dict, pose: Pose, pf: float) -> bool:
    """RISING_CUT: retype a slightly rising near topspin commit with a low finish as slice."""
    rc = {**RISING_CUT_DEFAULT, **RISING_CUT}
    e = (rec.get("path_class") or {}).get("elevation_deg")
    lo, hi = rc["zone_deg"]
    if e is None or not lo <= e < hi or pf >= rc["fusion_p"]:
        return False
    fin = follow_through_finish(c, pose, rec.get("hand"))
    if fin is None or fin >= rc["finish_boxh"]:
        return False
    rec["path_class"] = {
        **rec["path_class"], "label": "slice", "swing_label": rec["path_class"]["label"],
        "evidence": "slightly rising swing with a low finish (slice)",
    }  # fmt: skip
    rec["type_confidence"] = {
        "label": "medium", "p_topspin": round(pf, 3), "source": "rising_cut",
        "finish_boxh": round(fin, 3),
    }  # fmt: skip
    return True


def wrist_rise(c: dict, pose: Pose, hand: str | None) -> float | None:
    """How much the hitting wrist rises from its highest take-back point (-0.4..-0.1 s) to the
    hit (mean over -0.05..+0.05 s), in box heights of the 2D pose (None without samples)."""
    side, cf, fps = side_index(c["side"]), round(c["frame"]), c["fps"]
    w = WRIST[hand or "right"]
    pre, hit = [], []
    for t in np.arange(-0.4, 0.051, 0.05):
        i = pose.row(c["clip"], cf + round(t * fps), side)
        if i is None or not np.isfinite(pose.box[i]).all():
            continue
        kp, h = pose.kp2[i], pose.box[i][3] - pose.box[i][1]
        if h <= 0 or not np.isfinite(kp[[w, SHOULDER["left"], SHOULDER["right"]], 1]).all():
            continue
        up = ((kp[SHOULDER["left"], 1] + kp[SHOULDER["right"], 1]) / 2 - kp[w, 1]) / h
        if t <= -0.1 + 1e-9:
            pre.append(up)
        elif t >= -0.05 - 1e-9:
            hit.append(up)
    if len(pre) < 2 or not hit:
        return None
    return float(np.mean(hit) - max(pre))


def steep_cut(rec: dict, c: dict, pose: Pose, pf: float) -> bool:
    """STEEP_CUT: retype a steep near topspin commit whose swing is a chop as slice."""
    sc = {**STEEP_CUT_DEFAULT, **STEEP_CUT}
    pc = rec.get("path_class") or {}
    e, vz = pc.get("elevation_deg"), pc.get("vertical_speed_mps")
    if e is None or vz is None or e < sc["min_deg"] or pf >= sc["fusion_p"] or vz >= sc["vz_mps"]:
        return False
    fin = follow_through_finish(c, pose, rec.get("hand"))
    rise = wrist_rise(c, pose, rec.get("hand"))
    if fin is None or rise is None or fin >= sc["finish_boxh"] or rise >= sc["rise_boxh"]:
        return False
    rec["path_class"] = {
        **pc, "label": "slice", "swing_label": pc["label"],
        "evidence": "steep swing that chops down with a low finish (slice)",
    }  # fmt: skip
    rec["type_confidence"] = {
        "label": "medium", "p_topspin": round(pf, 3), "source": "steep_cut",
        "finish_boxh": round(fin, 3), "rise_boxh": round(rise, 3),
    }  # fmt: skip
    return True


def run_speed(c: dict, pose: Pose) -> float | None:
    """The hitter's 3D hip-midpoint horizontal speed (m/s) over the 0.3 s before the hit."""
    side, cf = side_index(c["side"]), round(c["frame"])
    fr = list(range(cf - round(0.3 * c["fps"]), cf + 1))
    H = (pose.track(c["clip"], fr, side, 11) + pose.track(c["clip"], fr, side, 12)) / 2
    if not np.isfinite(H).all():
        return None
    return float(np.hypot(*(H[-1, :2] - H[0, :2]))) / 0.3


def run_cut(rec: dict, c: dict, pose: Pose) -> None:
    """RUN_CUT: a far-reader topspin hit on the run with a low finish becomes slice."""
    rc = {**RUN_CUT_DEFAULT, **RUN_CUT}
    tc = rec.get("type_confidence") or {}
    if not (rec.get("path_class") or {}).get("label", "").startswith("topspin"):
        return
    if (tc.get("p_topspin") or 1.0) >= rc["max_p"]:
        return
    run, fin = run_speed(c, pose), follow_through_finish(c, pose, rec.get("hand"))
    if run is None or fin is None or run < rc["run_mps"] or fin >= rc["finish_boxh"]:
        return
    rec["path_class"] = {
        **rec["path_class"], "label": "slice",
        "evidence": "hit on the run with a low finish (slice)",
    }  # fmt: skip
    rec["type_confidence"] = {
        **tc, "label": "low", "source": "run_cut", "run_mps": round(run, 2),
        "finish_boxh": round(fin, 3),
    }  # fmt: skip


def slice_subtype(rec: dict, c: dict) -> None:
    """Biting vs floating from the ball's launch angle (only clear cases; else plain slice)."""
    pc = rec.get("path_class") or {}
    vo = c.get("v_out")
    if pc.get("label") != "slice" or vo is None or any(v is None for v in vo):
        return
    launch = math.degrees(math.atan2(vo[2], math.hypot(vo[0], vo[1])))
    lo, hi = SLICE_SUBTYPE
    sub = "slice-biting" if launch <= lo else "slice-floating" if launch >= hi else None
    if sub:
        rec["path_class"] = {**pc, "label": sub, "launch_deg": round(launch, 1)}


def far_type_only(rec: dict, c: dict, pose: Pose) -> None:
    """EDD round 2: a far groundstroke with no usable racket fit still states its type, from the
    reader's no-racket model (status "type_only"; no path is drawn)."""
    feats = far_features({**rec, "path_class": None, "checks": None}, c, pose)
    rec["far_features"] = rounded(feats)
    p = far_probability(feats, "noracket")
    if max(p, 1 - p) < FAR_NORACKET_MIN_Q:
        rec["far_reader"] = {"p_topspin": round(p, 3), "model": "noracket", "typed": False}
        return
    rec["status"] = "type_only"
    rec["path_class"] = {
        "label": "topspin" if p >= 0.5 else "slice",
        "swing_label": (rec.get("path_class") or {}).get("label"),
        "evidence": "pose and ball (no usable racket fit)",
        "reader": {"p_topspin": round(p, 3), "model": "noracket"},
    }
    q = max(p, 1 - p)
    label = "high" if q >= FAR_CONF_P[0] else "medium" if q >= FAR_CONF_P[1] else "low"
    rec["type_confidence"] = {
        "label": label,
        "p_topspin": round(p, 3),
        "source": "far_reader_noracket",
    }


KP_OFFSETS_S = (-0.3, -0.2, -0.12, 0.0, 0.12, 0.2, 0.3)


def far_features(rec: dict, c: dict, pose: Pose) -> dict:
    """The far reader's inputs (None where missing): the swing chord's elevation and vertical
    speed, three fit-quality numbers, the 2D pose finish (wrists above the shoulder line, in box
    heights, after the hit vs before it), the 3D wrist path's elevation over +-0.1 s, and the
    ball's speed and launch at the hit, its incidence and rebound at the next bounce, how far
    it went and how much horizontal speed the bounce kept."""
    pc, ck = rec.get("path_class") or {}, rec.get("checks") or {}
    f = {
        "el": pc.get("elevation_deg"),
        "vz": pc.get("vertical_speed_mps"),
        "px": ck.get("px_rms_boxh"),
        "plen": ck.get("path_len_m"),
        "turn": ck.get("turn_deg"),
    }
    side = side_index(c["side"])
    cf, fps, hand = round(c["frame"]), c["fps"], rec.get("hand")
    rel = {}
    for o in KP_OFFSETS_S:
        i = pose.row(c["clip"], cf + round(o * fps), side)
        if i is None or not np.isfinite(pose.box[i]).all():
            rel = None
            break
        kp, h = pose.kp2[i], pose.box[i][3] - pose.box[i][1]
        sh = (kp[SHOULDER["left"], 1] + kp[SHOULDER["right"], 1]) / 2
        rel[o] = [(sh - kp[WRIST["left"], 1]) / h, (sh - kp[WRIST["right"], 1]) / h]
    if rel:
        hi = {"left": 0, "right": 1}.get(hand)

        def w(o):
            return max(rel[o]) if hi is None else rel[o][hi]

        post = max(max(rel[o]) for o in (0.12, 0.2, 0.3))
        f["kp_post2"] = float(max(rel[0.2]))
        f["kp_delta"] = float(post - max(w(-0.2), w(-0.12)))
    n = max(1, round(0.1 * fps))
    X = pose.track(c["clip"], list(range(cf - n, cf + n + 1)), side, WRIST[hand or "right"])
    if np.isfinite(X).all():
        V = X[-1] - X[0]
        f["wel"] = math.degrees(math.atan2(V[2], math.hypot(V[0], V[1])))
    vo = c.get("v_out")
    if vo is not None and all(v is not None for v in vo):
        f["bspd"] = math.hypot(*vo)
        f["launch"] = math.degrees(math.atan2(vo[2], math.hypot(vo[0], vo[1])))
        b = c.get("out_bounce")
        if b and b.get("v_in") and all(v is not None for v in b["v_in"]):
            vi = b["v_in"]
            f["inc"] = math.degrees(math.atan2(-vi[2], math.hypot(vi[0], vi[1])))
            if all(v is not None for v in c["xyz"]) and b.get("x") is not None:
                f["dist"] = math.hypot(b["x"] - c["xyz"][0], b["y"] - c["xyz"][1])
            vb = b.get("v_out")
            if vb and all(v is not None for v in vb):
                f["reb"] = math.degrees(math.atan2(vb[2], math.hypot(vb[0], vb[1])))
                f["hret"] = math.hypot(vb[0], vb[1]) / max(math.hypot(vi[0], vi[1]), 1e-6)
    return f


def rounded(features: dict) -> dict:
    """Reader inputs as stored on the record (studies refit readers from them)."""
    return {k: None if v is None else round(float(v), 4) for k, v in features.items()}


def boundary_features(x: dict, p_body: float | None, p_wrist: float | None) -> dict:
    """The round-8 boundary inputs (None where missing): the far reader's raw features (``ff``,
    ``far_features``) plus the near swing cues on bounded scales: chord elevation and its
    pre-hit part (deg / 20, clipped +-60), the readers' logits, finish and wrist rise (box
    heights), vertical racket speed (/ 5, clipped +-15 m/s), the joint fit's top spin (/ 500,
    clipped +-1500 rad/s) and face pitch (deg / 20), and the ball height at the hit (m)."""

    def clip(v, lo, hi, s):
        return None if v is None else float(np.clip(v, lo, hi)) / s

    def logit(p):
        if p is None:
            return None
        p = min(max(p, 1e-4), 1 - 1e-4)
        return math.log(p / (1 - p))

    return {
        **(x.get("ff") or {}),
        "el20": clip(x.get("e"), -60, 60, 20), "el_pre20": clip(x.get("e_pre"), -60, 60, 20),
        "lb": logit(p_body), "lw": logit(p_wrist), "fin": x.get("fin"), "rise": x.get("rise"),
        "vz5": clip(x.get("vz"), -15, 15, 5), "top": clip(x.get("top"), -1500, 1500, 500),
        "face": clip(x.get("face"), -90, 90, 20), "bz": x.get("bz"),
    }  # fmt: skip


def boundary_inputs(rec: dict, c: dict) -> dict:
    """``boundary_features``' record and contact inputs (the readers are passed apart)."""
    pc, nf, jt = rec.get("path_class") or {}, rec.get("near_fusion") or {}, rec.get("joint") or {}
    ok = jt.get("status") == "ok"
    return {
        "e": pc.get("elevation_deg"), "vz": pc.get("vertical_speed_mps"),
        "e_pre": chord_elevation(rec.get("path_dense"), *NEAR_FUSION_PRE_S),
        "fin": nf.get("finish_boxh"), "rise": nf.get("rise_boxh"),
        "top": jt.get("top_mean") if ok else None,
        "face": (jt.get("face_pitch_q") or [None] * 3)[1] if ok else None,
        "bz": (c.get("xyz") or [None] * 3)[2], "ff": rec.get("far_features"),
    }  # fmt: skip


def _logistic(z: float) -> float:
    """1 / (1 + e^-z), saturating instead of overflowing on an outlying feature value."""
    return 1.0 / (1.0 + math.exp(-min(max(z, -60.0), 60.0)))


def linear_probability(m: dict, features: dict) -> float:
    """P(topspin) of a standardised logistic model (missing inputs take the fit median)."""
    z = m["intercept"]
    for k, med, mu, sd, w in zip(m["keys"], m["median"], m["mean"], m["scale"], m["coef"]):
        v = features.get(k)
        v = med if v is None or not math.isfinite(v) else v
        z += w * (v - mu) / sd
    return _logistic(z)


def conf_label(p: float) -> str:
    q = max(p, 1 - p)
    return "high" if q >= IMG_CONF_P[0] else "medium" if q >= IMG_CONF_P[1] else "low"


def near_boundary(rec: dict, c: dict, model: dict, p_body: float, p_wrist: float) -> None:
    """NEAR_BOUNDARY: the fitted near type and its confidence (replaces the commit and cuts)."""
    p = linear_probability(model, boundary_features(boundary_inputs(rec, c), p_body, p_wrist))
    pc = rec["path_class"]
    rec["path_class"] = {
        **pc, "label": "topspin" if p >= 0.5 else "slice", "swing_label": pc["label"],
        "evidence": "fitted boundary (swing, finish, readers, face, ball)",
    }  # fmt: skip
    rec["type_confidence"] = {
        "label": conf_label(p), "p_topspin": round(p, 3), "source": "near_boundary",
        "version": model.get("version"),
    }  # fmt: skip


_FAR_MODEL: dict | None = None
_FAR_BOUNDARY: dict | None = None


def far_probability(features: dict, which: str | None = None) -> float:
    """P(topspin) from the frozen logistic reader (missing inputs take the training median);
    ``which="noracket"``: the model without the racket inputs."""
    global _FAR_MODEL
    if _FAR_MODEL is None:
        _FAR_MODEL = json.loads(FAR_READER_FILE.read_text())
    m = _FAR_MODEL if which is None else _FAR_MODEL[which]
    z = m["intercept"]
    for k, med, mu, sd, w in zip(m["keys"], m["median"], m["mean"], m["scale"], m["coef"]):
        v = features.get(k)
        v = med if v is None or not math.isfinite(v) else v
        z += w * (v - mu) / sd
    return _logistic(z)


def far_reader(rec: dict, c: dict, pose: Pose) -> None:
    """EDD round 2: a far groundstroke's type from the far reader (owner 2026-10-16: always
    commit topspin or plain slice); its probability is the type confidence."""
    global _FAR_BOUNDARY
    feats = far_features(rec, c, pose)
    rec["far_features"] = rounded(feats)
    if FAR_BOUNDARY:
        if _FAR_BOUNDARY is None:
            _FAR_BOUNDARY = json.loads(FAR_BOUNDARY_FILE.read_text())
        x = {**boundary_inputs(rec, c), "ff": feats}
        p = linear_probability(_FAR_BOUNDARY, boundary_features(x, None, None))
    else:
        p = far_probability(feats)
    pc = rec.get("path_class") or {}
    rec["path_class"] = {
        **pc,
        "label": "topspin" if p >= 0.5 else "slice",
        "swing_label": pc.get("swing_label", pc.get("label")),
        "reader": {
            "p_topspin": round(p, 3),
            "version": (_FAR_BOUNDARY if FAR_BOUNDARY else _FAR_MODEL).get("version"),
        },
    }
    q = max(p, 1 - p)
    label = "high" if q >= FAR_CONF_P[0] else "medium" if q >= FAR_CONF_P[1] else "low"
    rec["type_confidence"] = {"label": label, "p_topspin": round(p, 3), "source": "far_reader"}


def class_commit(pc: dict, c: dict) -> dict:
    """EDD round 2: topspin at or above the side's threshold, else plain "slice" (the owner rates a
    plain slice right on either slice sub-type). No flat: the owner calls flat groundstrokes rare
    and the old flat band was a soft abstention he does not want."""
    e = (pc or {}).get("elevation_deg")
    if e is None:
        return pc
    t = CLASS_COMMIT[c["side"]]
    return {**pc, "label": "topspin" if e >= t else "slice", "swing_label": pc.get("label")}


def type_confidence(rec: dict, c: dict) -> dict:
    """The stated TYPE's confidence (the product output), not the path fit's: the margin of the
    swing elevation from the side's threshold, capped by the path fit's own confidence."""
    e = (rec.get("path_class") or {}).get("elevation_deg")
    if e is None or rec.get("status") not in ("ok", "type_only"):
        return {"label": "none"}
    m = abs(e - CLASS_COMMIT[c["side"]])
    label = "high" if m >= TYPE_CONF_DEG[0] else "medium" if m >= TYPE_CONF_DEG[1] else "low"
    path = (rec.get("confidence") or {}).get("label")
    order = ["none", "low", "medium", "high"]
    if path in order and order.index(path) < order.index(label):
        label = path if path != "none" else "low"
    return {"label": label, "margin_deg": round(m, 1), "path_confidence": path}


def type_only(rec: dict) -> None:
    """EDD: the spin type survives a rejected path fit when the swing's chord elevation is far
    from the topspin/slice boundary. The swing direction near the hit is a coarse, robust
    quantity even where the fitted head misses the ball (the usual rejection); the path itself
    is not drawn. Open dev sets: 13 of 16 rejected groundstrokes clear (20, -15)."""
    pc = rec.get("path_class") or {}
    e = pc.get("elevation_deg")
    if e is None:
        return
    if TYPE_ON_REJECT == "commit" and CLASS_COMMIT:
        label = pc.get("label")  # class_commit already committed it (low type confidence)
    else:
        top, slc = TYPE_ON_REJECT
        label = "topspin" if e >= top else "slice" if e <= slc else None
    if label is None:
        return
    rec["status"] = "type_only"
    rec["path_class"] = {**pc, "label": label, "evidence": "swing direction; path fit rejected"}


# ----------------------------------------------------------------------------- outputs


def write_outputs(out: Path, records: list[dict], timing: dict, inputs: dict) -> dict:
    folder = out / "racket"
    folder.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": SCHEMA,
        "version": VERSION,
        "caveat": CAVEAT,
        "window_s": WINDOW_S,
        "settings": settings(),
        "records": records,
        "timing": timing,
        "inputs": inputs,
        "status_counts": dict(sorted(Counter_of(r["status"] for r in records).items())),
    }
    path = folder / "racket_path_v1.json"
    path.write_text(json.dumps(doc) + "\n")
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def Counter_of(values):
    from collections import Counter

    return Counter(values)


def attach_match_result(match_result: Path, records: list[dict]) -> int:
    """``attempts[].racket_paths``: the attempt's records (compact: path, class, joint face/spin)."""
    if not match_result.is_file():
        return 0
    mr = json.loads(match_result.read_text())
    by_attempt = defaultdict(list)
    for r in records:
        by_attempt[r["attempt"]].append(compact_record(r))
    n = 0
    for attempt in mr.get("attempts") or []:
        key = attempt.get("key")
        if key in by_attempt:
            attempt["racket_paths"] = sorted(by_attempt[key], key=lambda r: r["contact_frame"])
            n += len(by_attempt[key])
    mr["racket_path"] = {"version": VERSION, "caveat": CAVEAT, "records": n}
    match_result.write_text(json.dumps(mr, indent=1) + "\n")
    return n


def compact_record(r: dict) -> dict:
    keep = (
        "contact_frame",
        "side",
        "serve",
        "hand",
        "status",
        "coverage",
        "path",
        "head_at_contact_m",
        "velocity_at_contact_mps",
        "velocity_sd_mps",
        "across_view",
        "peak_speed_mps",
        "path_class",
        "caveat",
        "reason",
        "hitter",
        "checks",
        "confidence",
        "serve_swing",
        "spin_range",
        "f3ed",
        "stroke_type",
    )
    out = {k: r[k] for k in keep if k in r}
    if "f3ed" in r and "type_confidence" in r:
        out["type_confidence"] = r["type_confidence"]
    j = r.get("joint") or {}
    if j.get("status") in (None, "ok") and "face_mean" in j:
        out["joint"] = {
            k: j.get(k)
            for k in (
                "face_mean",
                "face_cone90_deg",
                "V_mean",
                "V_speed_q",
                "top_mean",
                "top_q",
                "side_mean",
                "side_q",
                "spin_mag_q",
                "p_topspin",
                "evidence",
            )
        }
    return out


def attach_viewer(data_dir: Path, records: list[dict]) -> int:
    """``data/racket/<clip>.json.gz`` per clip, bound as ``racket_layer`` into its documents."""
    by_clip = defaultdict(list)
    for r in records:
        if r.get("status") == "ok":
            by_clip[r["clip"]].append(
                {
                    "contact_frame": r["contact_frame"],
                    "side": r["side"],
                    "frames": r["path"]["frames"],
                    "xyz_m": r["path"]["xyz_m"],
                    "sd_m": r["path"]["sd_m"],
                    "path_class": r["path_class"],
                    "peak_speed_mps": r["peak_speed_mps"],
                    **{
                        k: r[k]
                        for k in (
                            "path_dense",
                            "confidence",
                            "serve_swing",
                            "spin_range",
                            "type_confidence",
                            "f3ed",
                            "stroke_type",
                        )
                        if r.get(k) is not None and (k != "type_confidence" or "f3ed" in r)
                    },
                }
            )
    folder = data_dir / "racket"
    folder.mkdir(parents=True, exist_ok=True)
    layers = {}
    for clip, paths in by_clip.items():
        blob = gzip.compress(
            json.dumps({"schema": LAYER_SCHEMA, "clip": clip, "paths": paths}).encode(), mtime=0
        )
        (folder / f"{clip}.json.gz").write_bytes(blob)
        layers[clip] = {
            "schema": LAYER_SCHEMA,
            "file": f"racket/{clip}.json.gz",
            "sha256": hashlib.sha256(blob).hexdigest(),
            "caveat": CAVEAT,
        }
    n = 0
    for path in documents(data_dir):
        doc = json.loads(path.read_text())
        clip = doc.get("source_clip") or doc.get("clip")
        if clip in layers:
            doc["racket_layer"] = layers[clip]
            path.write_text(json.dumps(doc))
            n += 1
    return n


# ----------------------------------------------------------------------------- live step


def run(out: Path, device: str = "0") -> dict:
    """The product step on a run folder (``product_runner.step_racket``): before compaction."""
    out = Path(out)
    data_dir = out / "portal" / "3d" / "data"
    pose_path = out / "pose" / "player_pose_3d_v1.npz"
    if not data_dir.is_dir() or not pose_path.is_file():
        return {"skipped": "no portal documents or pose"}
    contacts = contacts_from_documents(documents(data_dir))
    pose = Pose(pose_path)
    data_root = Path(os.environ.get("TENNIS_DATA_ROOT", str(DATA)))
    match = contacts[0]["match"] if contacts else None
    upstream = out / "upstream" / (match or "")

    def frame_path(c, f):
        return upstream / "audit_frames_native_1080" / c["clip"] / f"f_{f:04d}.jpg"

    def camera_path(c):
        b = c.get("cameras")
        return None if not b else data_root / b["path"]

    if ACCEPTED_ONLY:
        contacts = accepted_contacts(contacts, out / "MATCH_RESULT.json")
    extras = match_result_extras(out / "MATCH_RESULT.json")
    result = run_contacts(
        contacts, pose, frame_path, camera_path, out / "racket" / "work", device, extras
    )
    receipt = write_outputs(out, result["records"], result["timing"], {"pose": str(pose_path)})
    n_mr = attach_match_result(out / "MATCH_RESULT.json", result["records"])
    n_docs = attach_viewer(data_dir, result["records"])
    return {
        "receipt": receipt,
        "match_result_records": n_mr,
        "documents": n_docs,
        "timing": result["timing"],
    }


def count(value) -> int:
    """A list's length or a published count (the new pin's MATCH_RESULT gives ``net_hits`` as an
    int)."""
    if value is None:
        return 0
    return int(value) if isinstance(value, (int, float)) else len(value)


def match_result_extras(path: Path):
    """``(launch_spin, w_in)`` per contact from MATCH_RESULT's flights (spin package on)."""
    if not path.is_file():
        return lambda c: (None, None)
    mr = json.loads(path.read_text())
    flights = defaultdict(list)
    for a in mr.get("attempts") or []:
        for f in a.get("accepted_flights") or []:
            flights[a.get("key")].append(f)

    def extras(c):
        rows = sorted(flights.get(c["attempt"], []), key=lambda f: f.get("start_frame") or 0)
        out = next(
            (f for f in rows if abs((f.get("start_frame") or -99) - c["frame"]) <= 1.5), None
        )
        launch = None
        if out is not None and out.get("launch_spin"):
            launch = {
                **out["launch_spin"],
                "bounces": len(out.get("bounces_xyz_m") or []),
                "net_hits": count(out.get("net_hits")),
            }
        prev = [
            f
            for f in rows
            if (f.get("end_frame") or -99) <= c["frame"] + 1.5
            and abs(f["end_frame"] - c["frame"]) <= 1.5
        ]
        w_in = None
        if prev and prev[-1].get("bounces_spin"):
            last = prev[-1]["bounces_spin"][-1]
            if last and last.get("w_out_rad_s") is not None:
                w_in = last["w_out_rad_s"]
        return launch, w_in

    return extras


# ----------------------------------------------------------------------------- published (dev)


def published_source_video(match_dir: Path, original: str) -> str:
    """The video production cut its native frames from: the run's own ingest copy when it
    upscaled a 720p source (``SOURCE_RESOLUTION.json`` tier ``screened_720``), else the queue
    item's original. Pose boxes,
    crops and frame hashes all live in the ingest picture space."""
    res = match_dir / "SOURCE_RESOLUTION.json"
    if res.is_file() and json.loads(res.read_text()).get("tier") == "screened_720":
        vids = sorted(
            p
            for p in (match_dir / "source_ingest").glob("*")
            if p.suffix in (".mp4", ".mkv", ".webm")
        )
        if not vids:
            raise FileNotFoundError(
                f"{match_dir.name}: upscaled source but no ingest copy"
            )
        return str(vids[0])
    return original


def published(match_dir: Path, work: Path, attempts: list[str] | None, device: str = "0") -> dict:
    """Development/cost mode on a published match: its portal documents and pose, the native
    frames re-cut from the source video with the pinned ffmpeg (sha256-checked against the
    stored listing), the attempts' cameras from ``archive/s6_stages.tar.zst``."""
    from cv.experiments.event_physics_labels.common import FFMPEG_BIN
    from cv.experiments.event_physics_labels.crops import _extract_clip
    from cv.experiments.fit_only_bounce_audit.render import case_video, gather

    os.environ["PATH"] = f"{FFMPEG_BIN}:{os.environ.get('PATH', '')}"
    match = match_dir.name
    paths = documents(match_dir / "portal" / "3d" / "data")
    contacts = contacts_from_documents(paths)
    if attempts:
        contacts = [c for c in contacts if c["attempt"] in set(attempts)]
    if ACCEPTED_ONLY:
        contacts = accepted_contacts(contacts, match_dir / "MATCH_RESULT.json")
    clips = sorted({c["clip"] for c in contacts})
    cases = [{"clip": cl, "attempt": f"{match}__{cl}", "case_id": cl} for cl in clips]
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    extra = gather(match, cases, work)
    frames_root = work / "frames"
    source = published_source_video(match_dir, case_video(match))
    recut: dict[str, dict] = {}
    for cl in clips:
        receipt = extra["receipts"].get(cl)
        if receipt is None:
            continue
        wanted = sorted(
            {
                f
                for c in contacts
                if c["clip"] == cl
                for f in (
                    range(
                        round(c["frame"]) - math.ceil(racket_f3ed.HALF_S * c["fps"]),
                        round(c["frame"]) + math.ceil(racket_f3ed.HALF_S * c["fps"]) + 1,
                    )
                    if racket_f3ed.enabled()
                    else window_frames(c)
                )
            }
        )
        total = len(receipt["frames"])
        wanted = [f for f in wanted if 1 <= f <= total]
        check = _extract_clip(source, receipt, wanted, extra["fps"], frames_root / cl)
        if check["different"] or check["produced"] != check["requested"]:
            raise RuntimeError(
                f"{match} {cl}: re-cut frames differ from the published listing {check}"
            )
        recut[cl] = check
    recut_s = time.time() - t0
    cams = {cl: extra["cameras"].get(cl, {}).get("path") for cl in clips}
    pose = Pose(match_dir / "pose" / "player_pose_3d_v1.npz")
    result = run_contacts(
        contacts,
        pose,
        lambda c, f: frames_root / c["clip"] / f"f_{f:04d}.jpg",
        lambda c: cams.get(c["clip"]),
        work,
        device,
        match_result_extras(match_dir / "MATCH_RESULT.json"),
    )
    result["timing"]["recut_s"] = round(recut_s, 2)
    receipt = write_outputs(
        work,
        result["records"],
        result["timing"],
        {"published": str(match_dir), "source_video": source, "recut_checks": recut},
    )
    return {"receipt": receipt, "timing": result["timing"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("run")
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--device", default="0")
    one.add_argument("--settings", help="preset (production, reference) or JSON")
    two = sub.add_parser("published")
    two.add_argument("--match", type=Path, required=True)
    two.add_argument("--work", type=Path, required=True)
    two.add_argument("--attempts", nargs="*")
    two.add_argument("--device", default="0")
    two.add_argument("--window-s", type=float, help="cost experiment: detection window")
    two.add_argument("--refine-top", type=int, help="cost experiment: swing starts refined")
    two.add_argument("--settings", help="optimisation knobs as JSON (see settings())")
    args = parser.parse_args()
    global WINDOW_S, REFINE_TOP
    if getattr(args, "window_s", None):
        WINDOW_S = args.window_s
    if getattr(args, "refine_top", None):
        REFINE_TOP = args.refine_top
    apply_settings(getattr(args, "settings", None) or os.environ.get(SETTINGS_ENV, "production"))
    if args.command == "run":
        report = run(args.out, args.device)
    else:
        report = published(args.match, args.work, args.attempts, args.device)
    print(json.dumps(report, indent=1))
    sys.exit(0)


if __name__ == "__main__":
    main()
