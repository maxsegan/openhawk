"""Whole-match camera-fallback hold: publish no validated flight from a match whose camera fell back.

When the per-point camera solve fails, upstream substitutes a fallback camera (shared net,
shared intrinsic or intrinsic-only; ``camera_artifacts.FALLBACK_POINT_CAMERA_PREFIXES``). One
fallback point is ordinary; a match where nearly every point fell back has no directly solved
camera at all, and its 3D flights are bent (next5-fresh 2026-11-03: Kopriva-Marozsan, 99-100%
fallback in both pins, 6 of the 9 catastrophic or unjudgeable judged next5 flights, and 4 of 4
judged reference controls catastrophic). This is a hold, not a correction: nothing is refitted.

Switch ``TENNIS_CAMERA_FALLBACK_HOLD``: ``off`` (default, rollback) or a share in (0, 1]. When
the share of the match's camera points (``camera_P_per_point.npz``) whose source is a fallback
is strictly above it, every flight leaves the validated tier the way the post-fit checks demote
(``confirmed`` false, validation reason ``camera_fallback_hold``, a ``camera_fallback_hold``
block with ``demote`` true); every attempt's ``complete_point`` becomes false. The flights stay
listed in MATCH_RESULT (accepted-flight counts unchanged, so exports stay consistent). The
match-level record (share, threshold, sources, held) is written to MATCH_RESULT either way while
the switch is on. Threshold choice and replay: ``cv/experiments/next5_audit/REPORT.md``.
"""

from __future__ import annotations

import io
import math
import os
import subprocess
import tarfile
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from cv.pipeline.camera_artifacts import fallback_point_camera_source

SCHEMA = "camera_fallback_hold_v1"
SWITCH = "TENNIS_CAMERA_FALLBACK_HOLD"
REASON = "camera_fallback_hold"
POINT_CAMERA_FILE = "camera_P_per_point.npz"


def threshold(environ: Mapping[str, str] | None = None) -> float | None:
    """The hold share, or None when the switch is off. Refuses values outside (0, 1]."""
    value = str((os.environ if environ is None else environ).get(SWITCH, "off")).strip()
    if value.lower() in ("", "off"):
        return None
    try:
        share = float(value)
    except ValueError as error:
        raise ValueError(f"{SWITCH}={value!r}: expected off or a share in (0, 1]") from error
    if not (math.isfinite(share) and 0.0 < share <= 1.0):
        raise ValueError(f"{SWITCH}={value!r}: expected off or a share in (0, 1]")
    return share


def share_record(sources: Iterable[str]) -> dict:
    """Points, fallback points, fallback share and source counts of one match's point cameras."""
    sources = [str(s) for s in sources]
    fallback = sum(fallback_point_camera_source(s) for s in sources)
    return {
        "points": len(sources),
        "fallback_points": fallback,
        "share": round(fallback / len(sources), 6) if sources else None,
        "sources": dict(sorted(Counter(sources).items())),
    }


def point_sources(path: Path) -> list[str]:
    with np.load(path, allow_pickle=True) as data:
        return [str(s) for s in data["source"]]


def upstream_record(match_upstream: Path) -> dict:
    """``share_record`` of ``<upstream>/<match>/camera_P_per_point.npz`` (assemble time)."""
    path = Path(match_upstream) / POINT_CAMERA_FILE
    if not path.is_file():
        return {"points": 0, "fallback_points": 0, "share": None, "sources": {}, "missing": True}
    return share_record(point_sources(path))


def archived_record(archive: Path) -> dict:
    """``share_record`` read from a published ``archive/upstream.tar.zst`` (streamed, nothing written)."""
    proc = subprocess.Popen(
        ["zstd", "-dc", "--long=31", str(archive)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                if member.name.endswith("/" + POINT_CAMERA_FILE):
                    raw = tar.extractfile(member).read()
                    with np.load(io.BytesIO(raw), allow_pickle=True) as data:
                        return share_record(str(s) for s in data["source"])
    finally:
        proc.kill()
        proc.wait()
    return {"points": 0, "fallback_points": 0, "share": None, "sources": {}, "missing": True}


def decide(record: Mapping, hold_share: float | None) -> dict:
    """The match decision. No point cameras (share None) never holds: there is nothing to judge."""
    share = record.get("share")
    held = hold_share is not None and share is not None and float(share) > hold_share
    return {
        "schema": SCHEMA,
        "switch": "off" if hold_share is None else hold_share,
        "threshold": hold_share,
        "rule": "hold when fallback_points / points > threshold",
        "camera": dict(record),
        "held": bool(held),
    }


def hold_flights(flights: list[dict], decision: Mapping) -> dict[str, int]:
    """Demote every confirmed flight in place when the match is held; returns a tally."""
    tally = {"flights": len(flights), "demoted": 0}
    if not decision.get("held"):
        return tally
    for flight in flights:
        was_confirmed = bool(flight.get("confirmed", True))
        flight["camera_fallback_hold"] = {
            "demote": True,
            "reasons": [REASON],
            "share": (decision.get("camera") or {}).get("share"),
            "threshold": decision.get("threshold"),
            "was_confirmed": was_confirmed,
        }
        if was_confirmed:
            tally["demoted"] += 1
        flight["confirmed"] = False
        validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
        validation["ok"] = False
        reasons = list(validation.get("reasons") or [])
        if REASON not in reasons:
            reasons.append(REASON)
        validation["reasons"] = reasons
    return tally
