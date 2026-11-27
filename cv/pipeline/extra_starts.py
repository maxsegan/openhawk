"""Extra serve starts the detector's play-view gate or threshold drops (point-capture lane).

Two default-off rules, each adding start indices to ``serve_detector.assemble_attempts`` only
where no accepted start lies within the detector's 5.5 s minimum gap:

- ``rescue`` (``TENNIS_PC_MASKED_START_RESCUE=on``): the start head peaks at or above its
  threshold on a non-play step (a close-up or behind-the-server camera showing the toss) and a
  play-view step follows within ``rescue_lead`` seconds (the cut to the wide camera).  The
  start is that first play step; the toss lead-in can then move it back into the close-up.
  On the first six dev truth matches the play-view mask zeroed peaks of 0.75-0.97 before
  several missed serves.
- ``onset`` (``TENNIS_PC_ONSET_START=<threshold>``): a play-view start peak at or above the
  given (lower) threshold with an audio onset (serve impact) within ``onset_lead`` seconds after
  it.

- ``second`` (``TENNIS_PC_SECOND_START=<threshold>``, round 2): peaks of a second start head
  (retrained on the point-capture timeline truth, ``cv/experiments/point_capture/
  start_retrain.py``) on play-view steps, at or above its own threshold.  That head peaks at the
  toss, so the start is moved ``second_lead`` seconds earlier, staying on contiguous play-view
  steps.

- ``fault`` (``TENNIS_PC_FAULT_SPLIT=<threshold>``, round 2): a second serve 6-12 s after a
  fault scores low on both heads (the fault rally fills its feature windows), so one window
  covers both serves.  A second-head peak at or above this lower threshold is a start when an
  accepted start lies 5.5-``FAULT_MAX_AFTER`` s before it and no audio onset falls in the
  ``FAULT_QUIET`` s before it (the fault's dead time).

All return sorted indices into the detector's time grid.
"""

from __future__ import annotations

import numpy as np

RESCUE_SWITCH = "TENNIS_PC_MASKED_START_RESCUE"
ONSET_SWITCH = "TENNIS_PC_ONSET_START"
RESCUE_LEAD_SECONDS = 2.5
ONSET_LEAD_SECONDS = 1.5
SECOND_SWITCH = "TENNIS_PC_SECOND_START"
SECOND_LEAD_SECONDS = 1.0
FAULT_SWITCH = "TENNIS_PC_FAULT_SPLIT"
FAULT_MAX_AFTER = 15.0
FAULT_QUIET = 2.0


def _free(t: float, times: np.ndarray, taken: list[int], gap: float) -> bool:
    return all(abs(t - float(times[i])) >= gap for i in taken)


def masked_rescue_starts(
    start_scores: np.ndarray,
    times: np.ndarray,
    play_mask: np.ndarray,
    starts: list[int],
    *,
    threshold: float,
    minimum_gap: float,
    lead: float = RESCUE_LEAD_SECONDS,
) -> list[int]:
    from cv.pipeline.serve_detector import peaks

    hidden = np.where(play_mask, 0.0, start_scores)
    taken, added = list(starts), []
    for index in peaks(hidden, times, threshold=threshold, minimum_gap=minimum_gap):
        t = float(times[index])
        ahead = np.where((times > t) & (times <= t + lead) & play_mask)[0]
        if not len(ahead):
            continue
        begin = int(ahead[0])
        if _free(float(times[begin]), times, taken, minimum_gap):
            taken.append(begin)
            added.append(begin)
    return sorted(added)


def onset_backed_starts(
    start_scores: np.ndarray,
    times: np.ndarray,
    play_mask: np.ndarray,
    starts: list[int],
    onsets: np.ndarray,
    *,
    threshold: float,
    minimum_gap: float,
    lead: float = ONSET_LEAD_SECONDS,
) -> list[int]:
    from cv.pipeline.serve_detector import peaks

    masked = np.where(play_mask, start_scores, 0.0)
    onsets = np.sort(np.asarray(onsets, dtype=float))
    taken, added = list(starts), []
    for index in peaks(masked, times, threshold=threshold, minimum_gap=minimum_gap):
        t = float(times[index])
        k = np.searchsorted(onsets, t)
        if k >= len(onsets) or onsets[k] > t + lead:
            continue
        if _free(t, times, taken, minimum_gap):
            taken.append(int(index))
            added.append(int(index))
    return sorted(added)


def second_head_starts(
    second_scores: np.ndarray,
    times: np.ndarray,
    play_mask: np.ndarray,
    starts: list[int],
    *,
    threshold: float,
    minimum_gap: float,
    lead: float = SECOND_LEAD_SECONDS,
    gate_mask: np.ndarray | None = None,
    off_gate_threshold: float | None = None,
    shot_starts: np.ndarray | None = None,
) -> list[int]:
    """``gate_mask`` + ``off_gate_threshold``: steps outside ``gate_mask`` (the play gate) need
    the higher ``off_gate_threshold``; ``play_mask`` then bounds where starts may lie at all.

    ``shot_starts`` (point-capture r3, ``TENNIS_PC_SECOND_LEAD_IN_SHOT``, default off): the
    ``lead`` stays inside the camera shot holding the peak.  Without it a peak in the first
    second after a cut is moved back into the previous shot, whose end is then less than
    ``MINIMUM_ATTEMPT_SECONDS`` away, and the attempt is dropped (round-3 development: serves
    whose toss opens a new shot, often in a camera the view head calls crowd)."""
    from cv.pipeline.serve_detector import peaks

    masked = np.where(play_mask, second_scores, 0.0)
    if gate_mask is not None and off_gate_threshold is not None:
        masked = np.where(gate_mask | (masked >= off_gate_threshold), masked, 0.0)
    taken, added = list(starts), []
    for index in peaks(masked, times, threshold=threshold, minimum_gap=minimum_gap):
        if not _free(float(times[index]), times, taken, minimum_gap):
            continue
        begin = int(index)
        floor = -np.inf
        if shot_starts is not None and len(shot_starts):
            k = np.searchsorted(shot_starts, times[index], side="right") - 1
            floor = float(shot_starts[k]) if k >= 0 else -np.inf
        while (
            begin > 0
            and play_mask[begin - 1]
            and times[index] - times[begin - 1] <= lead + 1e-6
            and times[begin - 1] >= floor
        ):
            begin -= 1
        taken.append(int(index))
        added.append(begin)
    return sorted(added)


def fault_split_starts(
    second_scores: np.ndarray,
    times: np.ndarray,
    play_mask: np.ndarray,
    starts: list[int],
    onsets: np.ndarray,
    *,
    threshold: float,
    minimum_gap: float,
    lead: float = SECOND_LEAD_SECONDS,
    max_after: float = FAULT_MAX_AFTER,
    quiet: float = FAULT_QUIET,
) -> list[int]:
    from cv.pipeline.serve_detector import peaks

    masked = np.where(play_mask, second_scores, 0.0)
    onsets = np.sort(np.asarray(onsets, dtype=float))
    taken, added = list(starts), []
    for index in peaks(masked, times, threshold=threshold, minimum_gap=minimum_gap):
        t = float(times[index])
        if not _free(t, times, taken, minimum_gap):
            continue
        before = [
            float(times[i]) for i in starts if minimum_gap <= t - float(times[i]) <= max_after
        ]
        if not before:
            continue
        k0, k1 = np.searchsorted(onsets, t - quiet), np.searchsorted(onsets, t - 0.3)
        if k1 > k0:
            continue
        begin = int(index)
        while begin > 0 and play_mask[begin - 1] and t - times[begin - 1] <= lead + 1e-6:
            begin -= 1
        taken.append(int(index))
        added.append(begin)
    return sorted(added)


TOSS_ANCHOR_SECONDS = 6.0


def anchor_toss_starts(
    attempts: list[dict],
    times: np.ndarray,
    second_scores: np.ndarray,
    *,
    threshold: float,
    seconds: float = 0.0,
    lead: float = SECOND_LEAD_SECONDS,
) -> list[dict]:
    """Attempts with starts moved back to a strong gate-free start peak shortly before them.

    Point-capture r3 (``TENNIS_PC_TOSS_ANCHOR``, default off).  A serve whose toss is shown in
    one camera and whose strike follows a cut gets its start at the cut (or later); the true
    start peak of the second (all-view) head, 3-5 s earlier, was suppressed by the minimum start
    gap.  An attempt whose start has a second-head score of at least ``threshold`` within the
    preceding ``seconds`` (default ``TOSS_ANCHOR_SECONDS``) starts ``lead`` seconds before the
    earliest such peak, never before the previous attempt's end.  Ends are unchanged."""
    seconds = seconds or TOSS_ANCHOR_SECONDS
    out, previous_end = [], -np.inf
    for attempt in sorted(attempts, key=lambda a: float(a["rally_t_start"])):
        begin = float(attempt["rally_t_start"])
        row = dict(attempt)
        floor = max(begin - seconds, previous_end)
        sel = np.where((times >= floor) & (times < begin - 0.5) & (second_scores >= threshold))[0]
        if len(sel):
            new = max(float(times[sel[0]]) - lead, previous_end)
            if new < begin:
                row["rally_t_start"] = round(new, 3)
        out.append(row)
        previous_end = max(previous_end, float(row["rally_t_end"]))
    return out
