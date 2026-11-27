"""Optional fit-geometry risk annotations; no labels or sklearn at inference.

TENNIS_WRONG_ACCEPT_SCORER=on enables scores during assembly; off (default) is rollback.
The v1 model failed held-out precision: scores rank a historical audit mixture, not production
probability. It NEVER changes confirmation, geometry or complete-point status. Retraining and
threshold selection live in cv.experiments.post_process.wrong_accept, outside inference.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from cv.pipeline import paths

SCHEMA = "wrong_accept_geometry_logistic_v1"
MODEL_MANIFEST_FILE = Path(__file__).with_name("wrong_accept_model_v1.manifest.json")
FEATURES = (
    "serve",
    "final",
    "unknown_origin",
    "duration_frames",
    "path_length_m",
    "start_height_m",
    "end_height_m",
    "apex_height_m",
    "apex_share",
    "start_behind_baseline_m",
    "end_behind_baseline_m",
    "max_wide_m",
    "longitudinal_retreat_m",
    "longitudinal_distance_m",
    "bounces",
    "net_hits",
    "first_bounce_own_side_m",
    "first_bounce_out_m",
    "min_crossing_height_m",
    "start_to_end_distance_m",
)


def features(f: dict) -> list[float] | None:
    """Pure detector inputs: published geometry only, with no fabricated timestamps/speed."""
    p = np.asarray(f.get("positions_m") or [], dtype=float)
    if p.ndim != 2 or p.shape[0] < 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        return None
    start, end = p[0], p[-1]
    duration = float(f["end_frame"]) - float(f["start_frame"])
    if not np.isfinite(duration) or duration <= 0:
        return None
    side = -1 if start[1] < 11.885 else 1
    progress = (p[:, 1] - start[1]) * -side
    retreat = float(np.max(np.maximum.accumulate(progress) - progress))
    b = f.get("bounces_xyz_m") or []
    crossings = []
    for a, z in zip(p[:-1], p[1:], strict=True):
        if (a[1] - 11.885) * (z[1] - 11.885) <= 0 and abs(z[1] - a[1]) > 1e-9:
            crossings.append(float(a[2] + (z[2] - a[2]) * (11.885 - a[1]) / (z[1] - a[1])))

    def behind(y):
        return max(-float(y), float(y) - 23.77, 0.0)

    return [
        float(f.get("role") == "serve"),
        float(f.get("role") == "final"),
        float(f.get("role") == "unknown_origin_flight"),
        duration,
        float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()),
        float(start[2]),
        float(end[2]),
        float(p[:, 2].max()),
        float(p[:, 2].argmax() / (len(p) - 1)),
        behind(start[1]),
        behind(end[1]),
        float(np.maximum(np.abs(p[:, 0] - 5.485) - 4.115, 0).max()),
        retreat,
        float(abs(end[1] - start[1])),
        float(len(b)),
        float(f.get("net_hits") or 0),
        float((b[0][1] - 11.885) * side) if b else float("nan"),
        max(abs(float(b[0][0]) - 5.485) - 4.115, -float(b[0][1]), float(b[0][1]) - 23.77)
        if b
        else float("nan"),
        min(crossings) if crossings else float("nan"),
        float(np.linalg.norm(end - start)),
    ]


def predict(model, x):
    x = np.where(np.isfinite(x), x, model["median"])
    logits = ((x - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(
        model["coef"]
    ) + model["intercept"]
    calibrated = logits * model["calibration_coef"] + model["calibration_intercept"]
    return 1 / (1 + np.exp(-np.clip(calibrated, -50, 50)))


def enabled() -> bool:
    value = os.environ.get("TENNIS_WRONG_ACCEPT_SCORER", "off")
    if value not in {"off", "on"}:
        raise ValueError("TENNIS_WRONG_ACCEPT_SCORER must be off or on")
    return value == "on"


@lru_cache(maxsize=1)
def load_model() -> dict:
    reference = json.loads(MODEL_MANIFEST_FILE.read_text())
    if reference.get("schema") != "wrong_accept_model_reference_v1":
        raise ValueError("incompatible wrong-accept model reference")
    model_path = paths.resolve_data_path(reference["path"])
    paths.require_paths({"wrong_accept_model": model_path})
    raw = model_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("wrong-accept model artifact hash changed")
    model = json.loads(raw)
    if model.get("schema") != SCHEMA or model.get("features") != list(FEATURES):
        raise ValueError("incompatible wrong-accept model schema/features")
    for name in ("median", "mean", "scale", "coef"):
        values = np.asarray(model[name], float)
        if values.shape != (len(FEATURES),) or not np.isfinite(values).all():
            raise ValueError(f"invalid wrong-accept model {name}")
    if any(v <= 0 for v in model["scale"]):
        raise ValueError("invalid wrong-accept model scale")
    for name in ("intercept", "calibration_coef", "calibration_intercept", "threshold"):
        if not np.isfinite(float(model[name])):
            raise ValueError(f"invalid wrong-accept model {name}")
    if not 0 <= model["threshold"] <= 1 or model.get("annotation_only") is not True:
        raise ValueError("wrong-accept model must be annotation only with a valid threshold")
    return {**model, "sha256": hashlib.sha256(raw).hexdigest()}


def score_flight(flight: dict, model: dict) -> dict:
    common = {"schema": SCHEMA, "model_sha256": model["sha256"], "annotation_only": True}
    try:
        x = features(flight)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        x = None
    if x is None:
        return {**common, "status": "abstain", "reason": "missing_or_invalid_geometry"}
    probability = float(predict(model, np.asarray([x], float))[0])
    return {
        **common,
        "status": "scored",
        "audit_mixture_score": probability,
        "threshold": model["threshold"],
        "flagged": probability >= model["threshold"],
    }


def annotate(document: dict) -> None:
    """Opt-in annotations only. OFF is byte-compatible and never opens the model file."""
    if not enabled():
        return
    model = load_model()
    tally = {"scored": 0, "abstain": 0, "flagged": 0, "confirmed_flagged": 0}
    for attempt in document.get("attempts") or []:
        for flight in attempt.get("accepted_flights") or []:
            decision = score_flight(flight, model)
            flight["wrong_accept_risk"] = decision
            tally[decision["status"]] += 1
            if decision.get("flagged"):
                tally["flagged"] += 1
                tally["confirmed_flagged"] += bool(flight.get("confirmed"))
    document["wrong_accept_risk"] = {
        "schema": SCHEMA,
        "switch": "on",
        "model_sha256": model["sha256"],
        "annotation_only": True,
        "demotion_validated": False,
        "threshold": model["threshold"],
        "tally": tally,
        "limitation": model["limitation"],
    }
