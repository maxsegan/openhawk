"""Paths and readers shared by the fit-only bounce audit.

Inputs are read-only: the event-physics label files, the published production matches
(portal point documents, archives) and the source videos. Small outputs go under ``ARTIFACTS``.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
from pathlib import Path

from cv.experiments.event_physics_labels.common import DATASET as LABELS_DATASET
from cv.experiments.event_physics_labels.common import PRODUCTION

DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
ARTIFACTS = DATA / "processed" / "fit-only-bounce-audit-20261009"
AUDIT_STORE = DATA / "audits" / "fit-only-bounce-audit"
LABELS = LABELS_DATASET / "labels"
#: The pre-registration seed (the brief's date).
SEED = 20261009
NET_Y = 11.885

__all__ = [
    "ARTIFACTS",
    "LABELS",
    "AUDIT_STORE",
    "NET_Y",
    "PRODUCTION",
    "SEED",
    "code_identity",
    "load_labels",
    "portal_documents",
    "provider",
]


def code_identity() -> dict:
    root = Path(__file__).resolve().parents[3]
    git = ["git", "-C", str(root)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(
        [*git, "status", "--porcelain", "--", "cv/experiments/fit_only_bounce_audit"],
        capture_output=True,
        text=True,
    )
    return {"commit": commit.stdout.strip(), "dirty": bool(status.stdout.strip())}


def load_labels(match_id: str) -> dict:
    with gzip.open(LABELS / f"{match_id}.json.gz", "rt") as handle:
        return json.load(handle)


def provider(video: str | None) -> str:
    stem = Path(video or "").name.split(".", 1)[0]
    return stem.split("_", 1)[0] if "_" in stem else "other"


def portal_documents(match_id: str, attempt: str) -> list[Path]:
    """The attempt's published point document and its piece documents (components, stitches)."""
    data = PRODUCTION / match_id / "portal" / "3d" / "data"
    main = data / f"automatic_s6_{attempt}.json"
    return (
        ([main] if main.is_file() else [])
        + sorted(data.glob(f"automatic_s6_{attempt}__component_*.json"))
        + sorted(data.glob(f"automatic_s6_{attempt}__stitch_*.json"))
    )
