"""Toss lead-in: start an attempt before the cut when the serve's toss is shown in a close-up.

Broadcasts often show the server's toss from a close-up or behind-the-server camera and cut to
the wide court camera only around the racket contact.  The serve detector only starts attempts
on play-view steps, so such an attempt starts at the cut, after the toss (point-capture lane,
2026-10-21: 18 of 18 late starts on the first two truth matches).  With the switch on, an
attempt whose start lies within ``max_cut_offset`` of the start of its (play-view) shot starts
up to ``lead_in`` seconds earlier, never before the previous shot's start or the previous
attempt's end.  Ends are unchanged.  The previous shot's view class is not required: on the
dev truth the toss close-up was classed close-up, crowd, replay or graphic, and some broadcasts
cut between two play-classed shots at the serve.

Default off (``TENNIS_PC_TOSS_LEADIN`` unset; ``serve_detector predict --toss-lead-in 0``).
"""

from __future__ import annotations

import csv
from pathlib import Path

SWITCH = "TENNIS_PC_TOSS_LEADIN"
PLAY_MIN = 0.35  # the serve detector's play-view gate
MAX_CUT_OFFSET_SECONDS = 0.6


def read_shots(path: Path) -> list[dict]:
    with path.open() as handle:
        return [
            dict(
                t_start=float(r["t_start"]),
                t_end=float(r["t_end"]),
                view=r["view"],
                play=float(r["play"]),
            )
            for r in csv.DictReader(handle)
        ]


def extend_toss_starts(
    attempts: list[dict],
    shots: list[dict],
    lead_in: float,
    *,
    max_cut_offset: float = MAX_CUT_OFFSET_SECONDS,
) -> list[dict]:
    """Attempts (sorted by start) with starts moved back into a preceding close-up shot.

    Moved attempts carry ``toss_lead_in_seconds``; others are returned unchanged."""
    if lead_in <= 0:
        return attempts
    shots = sorted(shots, key=lambda s: s["t_start"])
    out, previous_end = [], float("-inf")
    for attempt in sorted(attempts, key=lambda a: float(a["rally_t_start"])):
        begin = float(attempt["rally_t_start"])
        row = dict(attempt)
        k = next((i for i, s in enumerate(shots) if s["t_start"] <= begin < s["t_end"]), None)
        if k is not None and k > 0:
            shot, before = shots[k], shots[k - 1]
            if (
                shot["play"] >= PLAY_MIN
                and begin - shot["t_start"] <= max_cut_offset
                and abs(before["t_end"] - shot["t_start"]) < 1e-3 + 0.05
            ):
                new = max(before["t_start"], shot["t_start"] - lead_in, previous_end)
                if new < begin:
                    row["rally_t_start"] = round(new, 3)
                    row["toss_lead_in_seconds"] = round(begin - new, 3)
        out.append(row)
        previous_end = max(previous_end, float(row["rally_t_end"]))
    return out
