"""Development-only bypass of the cadence gates, at native timestamps.

``TENNIS_CADENCE_GATE_BYPASS=dev`` (default ``off``; production never sets it) answers one
question: what would a source yield if the cadence gates did not refuse it? It never rewrites,
re-stamps, restores or decimates timestamps, and it never deletes or renumbers pictures:

* ``run_contacts_pipeline``: a reel whose every point is timing-held proceeds (the per-point
  rows stay ``timing_hold`` in ``frame_cadence_v1.json``).
* ``point_validity``: a point held *only* for ``systematic_repeated_visual_frames`` is not a
  hard timing failure. Holds for a source timestamp gap or a native epoch cut stay.
* ``event_native_pictures``: such a point may be measured; a repeated picture in the
  three-exposure window still abstains, as before.
* S6 observations (``repeated_picture_rows``): a ball row on a repeated picture (a duplicate
  frame of the point's cadence audit) is kept on its native timestamp but marked
  ``unsupported`` (``native_image_support = repeated_picture``), so the fit sees each exposure
  once, at its first native timestamp.
* ``broadcast_source``: a full-source timebase audit that NVDEC produced and that fails is
  re-measured from the container clock on the CPU (FFprobe frame PTS); a source still refused
  for ``widespread_timebase_defects`` is processed point-gated, so its per-point clock checks
  hold only the points a defect reaches.

Every use is recorded (``record``) in the stage's own receipt or document.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

SWITCH = "TENNIS_CADENCE_GATE_BYPASS"
SCHEMA = "cadence_gate_bypass_v1"
REPEATED = "systematic_repeated_visual_frames"
REPEATED_PICTURE = "repeated_picture"
CADENCE_NAME = "frame_cadence_v1.json"
#: ``dev_keep_repeats``: the same bypass, but ball rows on repeated pictures stay observations
#: (an ablation of the one-observation-per-exposure rule).
KEEP_REPEATS = "dev_keep_repeats"
_VALUES = ("off", "dev", KEEP_REPEATS)


def mode() -> str:
    value = os.environ.get(SWITCH, "off").strip().lower() or "off"
    if value not in _VALUES:
        raise ValueError(f"{SWITCH} must be one of {_VALUES}, not {value!r}")
    return value


def enabled() -> bool:
    return mode() in {"dev", KEEP_REPEATS}


def record(scope: str, **details) -> dict:
    return {
        "schema": SCHEMA,
        "switch": SWITCH,
        "value": mode(),
        "development_only": True,
        "scope": scope,
        "timestamps": "native_unchanged",
        **details,
    }


def repeated_only(cadence: dict) -> bool:
    """A timing hold whose only reason is repeated pictures (no clock gap or epoch cut)."""

    reasons = list(cadence.get("reasons") or [])
    return cadence.get("decision") == "timing_hold" and reasons == [REPEATED]


def repeated_picture_rows(rows: list[dict], cadence: dict | None) -> tuple[list[dict], dict | None]:
    """Mark ball rows on repeated pictures unsupported; frames and timestamps unchanged.

    ``cadence`` is the point's ``frame_cadence_v1`` row (whole extracted clip). Only a held
    (bypassed) point is touched. Returns the rows and a receipt, or the rows unchanged and None
    when the bypass is off, no audit is given or the point is timing-usable.
    """

    if not enabled() or not isinstance(cadence, dict) or cadence.get("decision") != "timing_hold":
        return rows, None
    duplicates = {int(frame) for frame in cadence.get("duplicate_frames") or []}
    if mode() == KEEP_REPEATS:
        return rows, record(
            "s6_ball_observations",
            policy="repeated_picture_rows_kept_v1",
            cadence_decision=cadence.get("decision"),
            duplicate_frames=len(duplicates),
            marked_rows=0,
            marked_frames=[],
        )
    out = []
    marked = []
    for row in rows:
        if int(row["frame"]) in duplicates and row.get("status") in {"visible", "derived_estimate"}:
            marked.append(int(row["frame"]))
            row = {
                **row,
                "status": "unsupported",
                "native_image_support": REPEATED_PICTURE,
                "original_tracker_status": row["status"],
            }
        out.append(row)
    return out, record(
        "s6_ball_observations",
        policy="repeated_picture_rows_unsupported_v1",
        cadence_decision=cadence.get("decision"),
        duplicate_frames=len(duplicates),
        marked_rows=len(marked),
        marked_frames=marked,
    )


def repeated_picture_rows_for_clip(
    rows: list[dict], match_root: Path, clip: str
) -> tuple[list[dict], dict | None]:
    """``repeated_picture_rows`` with the clip's row of ``<match_root>/frame_cadence_v1.json``."""

    if not enabled():
        return rows, None
    path = Path(match_root) / CADENCE_NAME
    if not path.is_file():
        raise ValueError(f"{SWITCH}=dev needs the native cadence audit {path}")
    document = json.loads(path.read_text())
    found = [row for row in document.get("rows", []) if row.get("clip") == clip]
    if len(found) != 1:
        raise ValueError(f"{path}: one cadence row for {clip} required, found {len(found)}")
    rows, receipt = repeated_picture_rows(rows, found[0])
    if receipt is not None:
        from cv.pipeline import provenance

        receipt["cadence_audit"] = provenance.file_record(path, role="native_frame_cadence_audit")
    return rows, receipt
