"""Board-bracketed start rescue (s1-capture-r2 lane, default off: ``TENNIS_PC_SCORE_GAP_RESCUE``).

Every scoreboard change marks a point that was played before it. When two consecutive board
changes (``c0 < c1``) bracket no attempt start, the point the second change records was never
given a window, though its serve lies between them. This rescue adds one attempt there: at the
strongest start-head peak inside ``[c0, c1 - lead)`` when that peak reaches ``threshold`` (a
lower bar than the heads' own, because the board already says a point happened), ending at
the next board change or the next attempt, whichever is first, and at most
``maximum_seconds`` long.

The start scores are the per-step maximum of the heads the caller passes (production start
head and the point-capture second/context head), with replays already vetoed by the caller.
Rescued starts keep ``minimum_gap`` seconds from every other start. Rows carry
``start_score`` = the peak and ``end_score`` 0.

Measured on point-capture r3's development truth (cv/experiments/s1_capture_r2/REPORT.md).
"""

from __future__ import annotations

import numpy as np

SWITCH = "TENNIS_PC_SCORE_GAP_RESCUE"
MINIMUM_INTERVAL_SECONDS = 8.0
LEAD_SECONDS = 2.0
MINIMUM_GAP_SECONDS = 5.5
MAXIMUM_SECONDS = 45.0


def rescue(
    attempts: list[dict],
    times: np.ndarray,
    start_scores: np.ndarray,
    score_changes: np.ndarray,
    *,
    threshold: float,
    minimum_interval: float = MINIMUM_INTERVAL_SECONDS,
    lead: float = LEAD_SECONDS,
    minimum_gap: float = MINIMUM_GAP_SECONDS,
    maximum_seconds: float = MAXIMUM_SECONDS,
) -> tuple[list[dict], list[dict]]:
    """``(attempts + rescued, rescued)``, sorted by start."""
    times = np.asarray(times, dtype=float)
    scores = np.asarray(start_scores, dtype=float)
    changes = np.sort(np.asarray(score_changes, dtype=float))
    starts = np.sort([float(a["rally_t_start"]) for a in attempts])
    rescued: list[dict] = []
    for c0, c1 in zip(changes, changes[1:]):
        if c1 - c0 < minimum_interval:
            continue
        if np.any((starts >= c0) & (starts < c1)):
            continue
        inside = (times >= c0) & (times < c1 - lead)
        taken = np.concatenate([starts, [float(r["rally_t_start"]) for r in rescued]])
        if len(taken):
            near = np.min(np.abs(times[:, None] - taken[None, :]), axis=1) < minimum_gap
            inside &= ~near
        if not inside.any():
            continue
        k = int(np.flatnonzero(inside)[np.argmax(scores[inside])])
        if scores[k] < threshold:
            continue
        t0 = float(times[k])
        later = starts[starts > t0]
        t1 = min(float(c1), float(later[0]) if len(later) else np.inf, t0 + maximum_seconds)
        rescued.append(
            {
                "rally_t_start": round(t0, 3),
                "rally_t_end": round(t1, 3),
                "start_score": round(float(scores[k]), 4),
                "end_score": 0.0,
            }
        )
    merged = sorted([*attempts, *rescued], key=lambda row: float(row["rally_t_start"]))
    return merged, rescued
