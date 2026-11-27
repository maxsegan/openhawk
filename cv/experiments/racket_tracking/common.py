"""Shared paths for the racket-tracking lane (development data only).

Inputs are read-only: published production matches (``PRODUCTION``), round one's harvest
(``ROUND_ONE``) and the racket-impact-v2 lane's per-contact pose table (``V2``). Outputs go to
``ARTIFACTS``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
PRODUCTION = Path("data/runs/production")
ARTIFACTS = DATA / "processed" / "racket-tracking-20261012"
ROUND_ONE = DATA / "processed" / "racket-impact-20261012"
V2 = DATA / "processed" / "racket-impact-v2-20261012"
REPO = Path(__file__).resolve().parents[3]


def panel_matches() -> set[str]:
    """Every match drawn into a registered panel (``PANEL_DRAW*.json`` under processed/)."""
    out: set[str] = set()
    for path in (DATA / "processed").glob("*/PANEL_DRAW*.json"):
        try:
            doc = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for panel in (doc.get("panels") or {}).values():
            rows = panel.get("panel", []) if isinstance(panel, dict) else panel
            for row in rows or []:
                out.add(row["match_id"] if isinstance(row, dict) else str(row))
    return out


def code_identity() -> dict:
    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPO), "status", "--porcelain", "--", "cv/experiments/racket_tracking"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"commit": head, "dirty": bool(dirty)}
