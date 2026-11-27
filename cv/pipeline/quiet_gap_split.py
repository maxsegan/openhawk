"""Quiet-gap split: cut an attempt that holds a fault and the next serve into two attempts.

The serve detector ends an attempt at the strongest end-head step before its ceiling, so when
a first-serve fault is followed by a second serve whose start peak stays under the start
threshold, the fault's attempt runs on through the second point and the fault gets no window of
its own (point-capture lane, 2026-10-21).  Live play produces an audio impact at least every
couple of seconds; a fault and the next serve are separated by 6-15 s of silence.  With the
switch on, an attempt is split at a gap of at least ``gap`` seconds between consecutive audio
onsets (z >= 5) inside it, when the end head peaks (>= ``end_min``) inside the gap and the start
head reaches ``start_min`` within ``lead`` seconds before the onset that closes the gap.  The
first part ends at its last onset before the gap plus the detector's last-impact buffer; the
second starts ``serve_lead`` seconds before that closing onset (the serve contact), never before
the gap opens.

Default off (``TENNIS_PC_QUIET_SPLIT`` unset; ``serve_detector predict --quiet-split 0``).
"""

from __future__ import annotations

import numpy as np

SWITCH = "TENNIS_PC_QUIET_SPLIT"
END_MIN, START_MIN, START_LEAD, SERVE_LEAD = 0.3, 0.1, 3.0, 2.0


def split_quiet_gaps(
    attempts: list[dict],
    times: np.ndarray,
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    onsets: np.ndarray,
    *,
    gap: float,
    last_impact_buffer: float,
    end_min: float = END_MIN,
    start_min: float = START_MIN,
    lead: float = START_LEAD,
    serve_lead: float = SERVE_LEAD,
) -> list[dict]:
    """Attempts with quiet-gap splits applied; split parts carry ``quiet_split`` = 1."""
    if gap <= 0:
        return attempts
    onsets = np.sort(np.asarray(onsets, dtype=float))
    out = []
    for attempt in attempts:
        begin, end = float(attempt["rally_t_start"]), float(attempt["rally_t_end"])
        inside = onsets[(onsets > begin) & (onsets <= end)]
        cuts = []
        for a, b in zip(inside[:-1], inside[1:]):
            if b - a < gap or a < begin + 1.0:
                continue
            in_gap = (times > a) & (times < b)
            before = (times >= b - lead) & (times <= b)
            if (
                in_gap.any()
                and float(end_scores[in_gap].max()) >= end_min
                and before.any()
                and float(start_scores[before].max()) >= start_min
            ):
                cuts.append((float(a), float(b)))
        if not cuts:
            out.append(attempt)
            continue
        piece_start = begin
        for a, b in cuts:
            out.append(
                dict(attempt, rally_t_start=round(piece_start, 3),
                     rally_t_end=round(min(a + last_impact_buffer, b), 3), quiet_split=1)
            )  # fmt: skip
            piece_start = max(a + last_impact_buffer, b - serve_lead)
        out.append(dict(attempt, rally_t_start=round(piece_start, 3), quiet_split=1))
    return out
