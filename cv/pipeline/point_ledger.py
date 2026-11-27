"""Build the automatic live-ball attempt ledger, one row per physical attempt.

Two assemblers live here.

``serve`` (the default) takes the serve-anchored attempts from ``serve_detector`` and the
decoded score path from ``score_grammar`` and writes one ledger row per attempt, carrying the
per-point score - server, set, games and points - as first-class columns.  Because the
attempt boundary is a detected serve rather than a gap in racket-impact audio, a first-serve
fault and the second serve that follows it are separate rows.

``legacy`` is the previous assembler: play-camera segments split at quiet gaps between audio
impact peaks, corroborated by a score or camera boundary.  It is kept behind ``--mode legacy``
so the old default remains reproducible.

``attempts`` splits an already-written *point* - a clip that the older segmentation cut once per
scored point, so that a fault or let and its replay live in the same clip - into one attempt per
serve.  It is behind ``--split-attempts``; with the flag off every point yields exactly one
attempt that keeps the point's own id, so the default output is unchanged.  See
``split_point_attempts`` for the rule and ``docs/wk1/solve_failures.md`` section 2.4 for why the
split is needed: a clip holding a fault plus its replay can never have one terminal flight, so
``reconstruction.complete_point_gate`` can never accept it.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
from pathlib import Path

from cv.pipeline.attempt_observation_scope import SCOPE_FIELDS as OBSERVATION_SCOPE_FIELDS


# SEG-001 measured this 3 s arm at 211 -> 103 splits with coverage held at 806/824;
# see cv/experiments/seg001_fix on lane-s1 (commit 3ae1f30).
QUIET_GAP_CORROBORATION_SECONDS = 3.0


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def score_transitions(rows: list[dict]) -> list[float]:
    fields = ("g1", "g2", "p1", "p2", "sets1", "sets2")
    output = []
    previous = None
    for row in rows:
        state = tuple(row.get(field, "") for field in fields)
        if previous is not None and state != previous:
            output.append(float(row["t_start"]))
        previous = state
    return output


def build_ledger(
    segments: list[dict],
    score_rows: list[dict],
    peaks: list[dict],
    *,
    peak_z: float,
    quiet_gap_seconds: float,
) -> tuple[list[dict], list[dict]]:
    transition_times = score_transitions(score_rows)
    peak_times = sorted(float(row["t"]) for row in peaks if float(row["z"]) >= peak_z)
    camera_boundary_times = sorted(
        {float(segment[field]) for segment in segments for field in ("t_start", "t_end")}
    )
    attempts = []
    held = []
    for segment_index, segment in enumerate(segments):
        start, end = float(segment["t_start"]), float(segment["t_end"])
        local_peaks = [time for time in peak_times if start <= time <= end]
        boundaries = [start]
        boundaries.extend(time for time in transition_times if start + 2.0 < time < end - 1.0)
        for left, right in zip(local_peaks, local_peaks[1:]):
            if right - left < quiet_gap_seconds:
                continue
            candidate = (left + right) / 2.0
            score_witness = any(
                abs(candidate - time) <= QUIET_GAP_CORROBORATION_SECONDS
                for time in transition_times
            )
            camera_witness = any(
                abs(candidate - time) <= QUIET_GAP_CORROBORATION_SECONDS
                for time in camera_boundary_times
            )
            if score_witness or camera_witness:
                boundaries.append(candidate)
        boundaries.append(end)
        ordered_boundaries = sorted(set(boundaries))
        boundaries = [ordered_boundaries[0]]
        for boundary in ordered_boundaries[1:]:
            if boundary - boundaries[-1] < 2.0 and boundary != end:
                boundaries[-1] = boundary
            else:
                boundaries.append(boundary)
        for part, (left, right) in enumerate(zip(boundaries, boundaries[1:])):
            evidence = [time for time in local_peaks if left <= time <= right]
            if right - left < 2.0 or not evidence:
                held.append(
                    {
                        "segment": segment_index,
                        "part": part,
                        "t_start": left,
                        "t_end": right,
                        "reason": "no_impact_evidence" if not evidence else "too_short",
                    }
                )
                continue
            nearby_transition = next(
                (time for time in transition_times if left < time <= right + 5.0),
                None,
            )
            attempts.append(
                {
                    "rally_t_start": max(left, evidence[0] - 0.75),
                    "rally_t_end": right,
                    "segment_index": segment_index,
                    "segment_part": part,
                    "first_impact_t": evidence[0],
                    "impact_count": len(evidence),
                    "score_transition_t": nearby_transition,
                    "confidence": "high" if nearby_transition is not None else "provisional",
                    "reasons": "play_camera|impact_audio"
                    + ("|score_transition" if nearby_transition is not None else ""),
                }
            )
    attempts.sort(key=lambda row: row["rally_t_start"])
    for point, row in enumerate(attempts, start=1):
        row["pt"] = point
    return attempts, held


SCORE_COLUMNS = (
    "server",
    "sets_won_1",
    "sets_won_2",
    "set_number",
    "games_1",
    "games_2",
    "points_1",
    "points_2",
    "completed_sets",
)
LEDGER_FIELDS = [
    "pt",
    "rally_t_start",
    "rally_t_end",
    "segment_index",
    "segment_part",
    "first_impact_t",
    "impact_count",
    "score_transition_t",
    "confidence",
    "reasons",
    *SCORE_COLUMNS,
    "point_server",
    "score_confidence",
    "score_source",
    "outcome_hint",
    "point_index",
    "attempt_role",
    "attempts_in_point",
]
POINT_FIELDS = [field for field in LEDGER_FIELDS if field != "attempt_role"]
# ``server`` is the score grammar's game server (``state_from_columns`` reads it back as such),
# so inside a tiebreak it stays the tiebreak's first server for every point.  ``point_server``
# is the board row actually serving the point: equal to ``server`` outside tiebreaks, rotated
# after the first tiebreak point and then every two (``score_grammar.point_server``; 167/167
# Hawk-Eye tiebreak serves on 43 matches, against about half with ``server``).  Derived from the
# row's own score columns at write time.  ``off`` omits the column (the earlier ledger).
ENV_POINT_SERVER = "TENNIS_LEDGER_POINT_SERVER"


def point_server_enabled(environ=None) -> bool:
    value = (environ if environ is not None else os.environ).get(ENV_POINT_SERVER, "on")
    if value not in ("on", "off"):
        raise SystemExit(f"{ENV_POINT_SERVER}={value!r}: expected on or off")
    return value == "on"


def row_point_server(row: dict) -> str:
    """``point_server`` for a ledger row from its score columns, ``""`` without a state."""
    from cv.pipeline import score_grammar as sg

    state = sg.state_from_columns(row) if row.get("games_1") not in (None, "") else None
    return str(sg.point_server(state)) if state is not None else ""


SCORE_FOLLOW_SECONDS = 6.0
DEFAULT_MIN_SCORE_CONFIDENCE = 0.0
# Measured on the three finals: the decoded state is right 0.945 of the time when the crop
# behind it is under 15 s old and 0.2 of the time when it is over a minute old, so a state
# resting on a stale read is withheld rather than attached.
DEFAULT_MAX_READ_AGE_SECONDS = 15.0
# The board is redrawn a second or two after a point ends and the reader only samples once a
# second, so the state standing at the exact second of the serve can still be the previous
# point's.  The board cannot yet show *this* attempt's outcome while the rally is still being
# played, so reading the state a little way into the rally is safe and catches the update.
DEFAULT_ATTACH_LOOKAHEAD_SECONDS = 5.0
# Stale-score bridge (point-capture lane, default off; ``--stale-score-bridge``): the board is
# often hidden for a whole point and shown again only after it, so the first point of a game
# rests on a read older than the 15 s limit although nothing could have changed the score: the
# score only moves through a played point, and no other attempt lies between that read and this
# attempt.  Such a row attaches the state with ``score_source`` ``score_grammar_v1_bridged``.
# A missed point in between would make it wrong, so the bridge is bounded in time.
STALE_BRIDGE_SOURCE = "score_grammar_v1_bridged"
DEFAULT_STALE_BRIDGE_MAX_AGE_SECONDS = 120.0
# Catch-up attach (score-reading lane, default off; ``--score-catch-up``): the reader sends a
# crop only when the board changes while the picture is stable, or on a 20 s heartbeat, so the
# update after a point often reaches the decoder only some seconds into the next attempt - after
# serve + lookahead - and the attempt is attached the previous point's score.  The board cannot
# show an attempt's own result before the attempt is over and the board redrawn, so a decoded
# change between the attach moment and the attempt's end less ``margin`` is the board catching
# up: the attempt takes the state after it.  Attempt windows can run well past the dead ball
# (end - dead ball reached 40 s on the point-capture dev set, and the board then shows this
# attempt's own result inside the window), so the bound is the attempt's last impact peak
# (the ball is still in play there) when ``catch_up_bound`` is ``impact``.
DEFAULT_CATCH_UP_MARGIN_SECONDS = 0.0
CATCH_UP_SOURCE = "score_grammar_v1_catch_up"


def score_state_at(score_rows: list[dict], moment: float) -> dict | None:
    """The decoded score in force at ``moment`` (the score the attempt is played on)."""
    chosen = None
    for row in score_rows:
        if float(row["t"]) <= moment:
            chosen = row
        else:
            break
    return chosen or (score_rows[0] if score_rows else None)


def score_advance_times(score_rows: list[dict]) -> list[float]:
    """Times at which the decoded score changed by a point."""
    times = []
    previous = None
    for row in score_rows:
        state = tuple(row[column] for column in SCORE_COLUMNS)
        if previous is not None and state != previous:
            times.append(float(row["t"]))
        previous = state
    return times


def score_row_confidence(row: dict | None) -> float:
    """The decoder's confidence in the state it attached, 1.0 for a v1 decode with none."""
    if row is None:
        return 0.0
    value = row.get("score_confidence")
    if value in (None, ""):
        return 1.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def score_row_age(row: dict | None) -> float:
    """How old the scoreboard read behind the attached state is, in seconds."""
    if row is None:
        return float("inf")
    value = row.get("read_age_seconds")
    if value in (None, ""):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return float("inf")


def build_scored_ledger(
    attempts: list[dict],
    peaks: list[dict],
    score_rows: list[dict],
    *,
    peak_z: float,
    min_confidence: float = DEFAULT_MIN_SCORE_CONFIDENCE,
    max_read_age_seconds: float = DEFAULT_MAX_READ_AGE_SECONDS,
    attach_lookahead_seconds: float = DEFAULT_ATTACH_LOOKAHEAD_SECONDS,
    stale_bridge_max_age: float = 0.0,
    catch_up_margin: float | None = None,
    catch_up_bound: str = "impact",
) -> list[dict]:
    """One ledger row per detected attempt, with the score it was played on attached.

    The owner's rule is that a wrong score is worse than no score, so an attempt whose
    decoded state the ensemble does not agree on, or whose nearest scoreboard read is too
    far away in time, carries empty score columns and ``score_source`` ``abstained``
    rather than the decoder's best guess.
    """
    peak_times = sorted(float(row["t"]) for row in peaks if float(row["z"]) >= peak_z)
    advances = score_advance_times(score_rows)
    rows = []
    ordered = sorted(attempts, key=lambda row: float(row["rally_t_start"]))
    for index, attempt in enumerate(ordered):
        start = float(attempt["rally_t_start"])
        end = float(attempt["rally_t_end"])
        inside = [time for time in peak_times if start - 0.5 <= time <= end + 0.5]
        moment = max(start, min(start + attach_lookahead_seconds, end))
        state = score_state_at(score_rows, moment)
        caught_up = False
        if catch_up_margin is not None:
            bound = end if catch_up_bound == "end" else (inside[-1] if inside else moment)
            change = next((t for t in advances if moment < t <= bound - catch_up_margin), None)
            if change is not None:
                state, caught_up = score_state_at(score_rows, change), True
        confidence = score_row_confidence(state)
        age = score_row_age(state)
        abstained = state is not None and (
            confidence < min_confidence or age > max_read_age_seconds
        )
        bridged = (
            abstained
            and confidence >= min_confidence
            and age <= stale_bridge_max_age
            and (index == 0 or float(ordered[index - 1]["rally_t_end"]) <= moment - age)
        )
        if bridged:
            abstained = False
        if abstained:
            state = None
        following = next(
            (time for time in advances if start < time <= end + SCORE_FOLLOW_SECONDS), None
        )
        reasons = ["serve_model", "play_view"]
        if inside:
            reasons.append("impact_audio")
        if state is not None:
            reasons.append("score_grammar")
        rows.append(
            {
                **{key: attempt[key] for key in OBSERVATION_SCOPE_FIELDS if key in attempt},
                "pt": index + 1,
                "rally_t_start": round(start, 3),
                "rally_t_end": round(end, 3),
                "segment_index": index,
                "segment_part": 0,
                "first_impact_t": round(inside[0], 3) if inside else round(start, 3),
                "impact_count": len(inside),
                "score_transition_t": round(following, 3) if following is not None else "",
                "confidence": "high" if following is not None else "provisional",
                "reasons": "|".join(reasons),
                **{
                    column: (state[column] if state is not None else "") for column in SCORE_COLUMNS
                },
                "score_confidence": round(confidence, 4) if state is not None else "",
                "score_source": (
                    (
                        STALE_BRIDGE_SOURCE
                        if bridged
                        else (CATCH_UP_SOURCE if caught_up else "score_grammar_v1")
                    )
                    if state is not None
                    else ("abstained" if abstained else "none")
                ),
                "outcome_hint": "point" if following is not None else "fault_let_or_unscored",
            }
        )
    return rows


# --- serve witnesses: which attempts are the same score point -----------------------------
# A serve-anchored ledger emits one row per serve, so a first-serve fault and the second serve
# that follows it are two rows of one score point.  The reviewed 385-point Roland Garros
# ledger counts one window per score point, which is why 126 of 589 attempts there had no
# reviewed point to correspond to and 83 reviewed points held more than one attempt: both
# counts are dominated by second serves, not by wrong attempts.  Two witnesses that exist
# before any label is opened say whether an attempt opens a new point or continues the one
# before it:
#
# * the score decoder's state - a point award is the only legal transition between two
#   attempts of different points, so two attempts carrying the same decoded state (server,
#   sets, games, points) are the same point being served twice;
# * the clock - the second serve follows its fault inside the time the server needs to be
#   given a new ball, never a whole changeover later.
#
# Chosen on the twelve development windows, whose owner truth marks every attempt `point`,
# `serve_fault` or `let`: 15 s is the joint maximum of point precision (0.792) and point
# recall (0.785) over 6-45 s and unbounded, and it puts 75 of the 107 owner fault/let pairs
# in one point against a ceiling of 77.  See `cv.validation.s1_attempt_precision dev`.
POINT_CONTINUATION_MAX_GAP_SECONDS = 15.0


def _attempt_state(row: dict) -> tuple | None:
    """The decoded score a ledger row carries, or None when it abstained."""
    if not row.get("games_1") or not row.get("server"):
        return None
    return tuple(str(row.get(column, "")) for column in SCORE_COLUMNS)


def group_attempts_into_points(
    rows: list[dict],
    *,
    max_gap_seconds: float = POINT_CONTINUATION_MAX_GAP_SECONDS,
) -> list[list[int]]:
    """Index the ledger rows by the score point each attempt belongs to.

    Returns one list of row indices per point, in time order.  An attempt continues the
    point before it when the decoded score has not moved and the gap to the previous
    attempt's end is short enough to be a second serve; an attempt that abstains inherits
    the state standing over it, so a stretch with no readable board is not cut up.
    """
    ordered = sorted(range(len(rows)), key=lambda index: float(rows[index]["rally_t_start"]))
    points: list[list[int]] = []
    standing: tuple | None = None
    previous: dict | None = None
    for index in ordered:
        row = rows[index]
        state = _attempt_state(row)
        start = float(row["rally_t_start"])
        continues = previous is not None
        if continues and state is not None and standing is not None and state != standing:
            continues = False
        if continues and start - float(previous["rally_t_end"]) > max_gap_seconds:
            continues = False
        if continues:
            points[-1].append(index)
        else:
            points.append([index])
        if state is not None:
            standing = state
        previous = row
    return points


def annotate_points(
    rows: list[dict], *, max_gap_seconds: float = POINT_CONTINUATION_MAX_GAP_SECONDS
) -> list[dict]:
    """Add ``point_index``, ``attempt_role`` and ``attempts_in_point`` to every ledger row."""
    for number, members in enumerate(
        group_attempts_into_points(rows, max_gap_seconds=max_gap_seconds), start=1
    ):
        for position, index in enumerate(members):
            rows[index]["point_index"] = number
            rows[index]["attempt_role"] = "first_serve" if position == 0 else "continuation"
            rows[index]["attempts_in_point"] = len(members)
    return rows


def collapse_to_points(
    rows: list[dict], *, max_gap_seconds: float = POINT_CONTINUATION_MAX_GAP_SECONDS
) -> list[dict]:
    """One row per score point: the first serve's row, run on to the last attempt's end.

    The score, the server and the first impact are the first serve's, because that is when
    the point was played; the impact count and the confidence are the point's.
    """
    collapsed = []
    for number, members in enumerate(
        group_attempts_into_points(rows, max_gap_seconds=max_gap_seconds), start=1
    ):
        first, last = rows[members[0]], rows[members[-1]]
        row = dict(first)
        row["pt"] = number
        row["point_index"] = number
        row["attempts_in_point"] = len(members)
        row["rally_t_end"] = last["rally_t_end"]
        row["impact_count"] = sum(int(rows[index]["impact_count"] or 0) for index in members)
        transitions = [
            rows[index]["score_transition_t"]
            for index in members
            if rows[index].get("score_transition_t") not in (None, "")
        ]
        row["score_transition_t"] = transitions[-1] if transitions else ""
        row["confidence"] = "high" if transitions else "provisional"
        row["outcome_hint"] = "point" if transitions else "fault_let_or_unscored"
        row.pop("attempt_role", None)
        collapsed.append(row)
    return collapsed


# Bracketed gap fill (score-reading round 3, default off; ``--score-gap-fill``): an attempt the
# ledger abstained on (its newest read is over the age limit) sits in a stretch where the board
# was not seen.  The reads on both sides of that stretch still constrain it, together with the
# attempts the pipeline saw inside it: the score moves only through played points.
#
# * Both sides show the same state: no point ended in the stretch, so the attempt was played
#   on that state.
# * The sides differ by k points along exactly one legal path (one player won all of them) and
#   the attempts in the stretch form exactly k points (clock witness): the attempt was played on
#   the state after the points that ended before it.
#
# Anything else keeps the abstention.  Rows filled this way carry ``score_source``
# ``score_grammar_v1_gap``.
GAP_FILL_SOURCE = "score_grammar_v1_gap"
GAP_FILL_MAX_POINTS = 6


def _observed(score_rows: list[dict]) -> list[dict]:
    """Decoded seconds that rest on a read (age 0): the board was seen there.

    With ``score_grammar.READ_AGE_FROM_SENDS_SWITCH`` on (default off), a row without an age is
    not an observation (off: a missing age counts as 0)."""
    import os

    from cv.pipeline.score_grammar import READ_AGE_FROM_SENDS_SWITCH

    if os.environ.get(READ_AGE_FROM_SENDS_SWITCH, "off") == "on":
        return [
            row
            for row in score_rows
            if row.get("read_age_seconds") not in (None, "")
            and float(row["read_age_seconds"]) == 0.0
        ]
    return [row for row in score_rows if float(row.get("read_age_seconds") or 0.0) == 0.0]


def _deuce_or_advantage(columns: dict) -> bool:
    points = {str(columns.get("points_1", "")).upper(), str(columns.get("points_2", "")).upper()}
    return points == {"40"} or bool(points & {"AD", "A", "ADV"})


def _unique_path(before, after, rules, limit: int = GAP_FILL_MAX_POINTS) -> list | None:
    """The states from ``before`` to ``after`` when exactly one sequence of point winners links
    them within ``limit`` points; None when there is none or several."""
    from cv.pipeline import score_grammar as sg

    found: list[list] = []
    frontier = [[before]]
    for _ in range(limit):
        grown = []
        for path in frontier:
            for winner in (0, 1):
                if path[-1].is_finished(rules):
                    continue
                state = sg.award_point(path[-1], winner, rules)
                if state == after:
                    found.append(path + [state])
                else:
                    grown.append(path + [state])
        if found:
            return found[0] if len(found) == 1 else None
        frontier = grown
    return None


def fill_bracketed_gaps(
    rows: list[dict],
    score_rows: list[dict],
    rules=None,
    *,
    attach_lookahead_seconds: float = DEFAULT_ATTACH_LOOKAHEAD_SECONDS,
    max_gap_seconds: float = POINT_CONTINUATION_MAX_GAP_SECONDS,
) -> int:
    """Attach a score to abstained rows the bracketing reads and attempts determine (in place).

    Returns the number of rows filled."""
    from cv.pipeline import score_grammar as sg

    rules = rules or sg.DEFAULT_RULES
    seen = _observed(score_rows)
    times = [float(row["t"]) for row in seen]
    ordered = sorted(rows, key=lambda row: float(row["rally_t_start"]))
    # clock-witness points over all attempts: (first start, last end)
    groups: list[list[float]] = []
    for row in ordered:
        start, end = float(row["rally_t_start"]), float(row["rally_t_end"])
        if groups and start - groups[-1][1] <= max_gap_seconds:
            groups[-1][1] = max(groups[-1][1], end)
        else:
            groups.append([start, end])
    filled = 0
    for row in ordered:
        if row.get("score_source") != "abstained":
            continue
        start, end = float(row["rally_t_start"]), float(row["rally_t_end"])
        moment = max(start, min(start + attach_lookahead_seconds, end))
        k_before = bisect.bisect_right(times, moment) - 1
        k_after = bisect.bisect_right(times, max(moment, end))
        if k_before < 0 or k_after >= len(seen):
            continue
        before, after = seen[k_before], seen[k_after]
        s_before, s_after = sg.state_from_columns(before), sg.state_from_columns(after)
        if s_before is None or s_after is None:
            continue
        t0, t1 = float(before["t"]), float(after["t"])
        ended = [g for g in groups if t0 < g[1] <= t1]
        if s_before == s_after:
            # Inside a game the score only repeats through deuce/advantage cycles (40-40 -> Ad ->
            # 40-40), so identical reads around a deuce/advantage state with an attempt ending in
            # between are ambiguous (two points or a fault); a fault elsewhere leaves the score as is.
            if ended and _deuce_or_advantage(before):
                continue
            state = before
        else:
            path = _unique_path(s_before, s_after, rules)
            if path is None or len(ended) != len(path) - 1:
                continue
            j = sum(1 for g in ended if g[1] < start)
            state = path[j].as_columns()
        for column in SCORE_COLUMNS:
            row[column] = state[column]
        row["score_confidence"] = before.get("score_confidence", "")
        row["score_source"] = GAP_FILL_SOURCE
        row["reasons"] = row["reasons"] + "|score_gap_fill"
        filled += 1
    return filled


# --- attempt split ------------------------------------------------------------------------
# ``reconstruction.MAX_SHOT_SECONDS``.  Two contacts further apart than this are never joined
# into one flight, and two contacts in different active-play spans are never joined either, so
# a point holding such a pair cannot be one attempt.  Kept as a literal rather than imported so
# that this module stays free of the reconstruction stack; the split test pins the two together.
DEFAULT_ATTEMPT_GAP_SECONDS = 3.5
ATTEMPT_FIELDS = [
    "attempt_id",
    "parent_point",
    "match_id",
    "attempt_index",
    "attempt_count",
    "fps",
    "start_frame",
    "end_frame",
    "active_spans",
    "contact_frames",
    "contacts",
    "split_reasons",
]


def _contacts_in(frames: list[float], start: float, end: float) -> list[float]:
    return [frame for frame in frames if start <= frame <= end]


def split_point_attempts(
    point_id: str,
    active_spans: list[list[float]],
    contact_frames: list[float],
    *,
    fps: float,
    gap_seconds: float = DEFAULT_ATTEMPT_GAP_SECONDS,
    enabled: bool = False,
) -> list[dict]:
    """Split one point clip into attempts: a serve and the rally it starts, until the ball is dead.

    Label-free.  The only evidence used is the point's active-play spans and its automatic
    contact emissions, both of which exist before any truth is opened.

    Two cuts are made:

    * between active-play spans, because the fitter never joins contacts across a span; and
    * inside a span, midway between two consecutive contacts more than ``gap_seconds`` apart,
      because no flight can span that gap either.

    A fragment carrying no contact is dead time and is dropped rather than emitted as an
    attempt.  With ``enabled`` false, or when the rule finds no cut, the point yields exactly
    one attempt that keeps the point's own id, so nothing downstream changes.
    """
    spans = [[float(start), float(end)] for start, end in active_spans]
    frames = sorted(float(frame) for frame in contact_frames)
    whole = [
        {
            "attempt_id": point_id,
            "parent_point": point_id,
            "attempt_index": 1,
            "active_spans": spans,
            "contact_frames": list(frames),
            "split_reasons": [],
        }
    ]
    if not enabled or not spans or not frames:
        return _finalize_attempts(whole, fps=fps)
    limit = gap_seconds * float(fps)
    fragments: list[dict] = []
    for span_index, (start, end) in enumerate(spans):
        inside = _contacts_in(frames, start, end)
        if not inside:
            continue
        cuts = [start]
        reasons = ["span_boundary"] if span_index else []
        for left, right in zip(inside, inside[1:]):
            if right - left > limit:
                cuts.append((left + right) / 2.0)
        cuts.append(end)
        for part, (left, right) in enumerate(zip(cuts, cuts[1:])):
            piece = _contacts_in(frames, left, right)
            if not piece:
                continue
            fragment_reasons = list(reasons) if part == 0 else ["contact_gap"]
            fragments.append(
                {
                    "active_spans": [[left, right]],
                    "contact_frames": piece,
                    "split_reasons": fragment_reasons,
                }
            )
    if len(fragments) <= 1:
        return _finalize_attempts(whole, fps=fps)
    attempts = []
    for index, fragment in enumerate(fragments, start=1):
        attempts.append(
            {
                "attempt_id": f"{point_id}__a{index:02d}",
                "parent_point": point_id,
                "attempt_index": index,
                **fragment,
            }
        )
    return _finalize_attempts(attempts, fps=fps)


def _finalize_attempts(attempts: list[dict], *, fps: float) -> list[dict]:
    for attempt in attempts:
        spans = attempt["active_spans"]
        attempt["attempt_count"] = len(attempts)
        attempt["fps"] = float(fps)
        attempt["match_id"] = attempt["parent_point"].split("__")[0]
        attempt["start_frame"] = min((span[0] for span in spans), default=0.0)
        attempt["end_frame"] = max((span[1] for span in spans), default=0.0)
        attempt["contacts"] = len(attempt["contact_frames"])
    return attempts


def build_attempt_ledger(
    active_play: dict,
    emissions: list[dict],
    *,
    split_attempts: bool,
    gap_seconds: float = DEFAULT_ATTEMPT_GAP_SECONDS,
) -> list[dict]:
    """One row per attempt over a whole cohort of point clips.

    ``active_play`` is an ``active_play_v*.json`` payload keyed ``match_id/clip``; ``emissions``
    are the automatic event rows the runner hands Stage 6.
    """
    contacts: dict[str, list[float]] = {}
    for row in emissions:
        if row.get("event_type") != "contact" or row.get("abstain") is True:
            continue
        contacts.setdefault(str(row["clip"]), []).append(float(row["frame"]))
    rows = []
    for key in sorted(active_play):
        match_id, _, clip = key.partition("/")
        point_id = f"{match_id}__{clip}"
        entry = active_play[key]
        rows.extend(
            split_point_attempts(
                point_id,
                entry.get("active_spans", []),
                contacts.get(point_id, []),
                fps=float(entry["fps"]),
                gap_seconds=gap_seconds,
                enabled=split_attempts,
            )
        )
    return rows


def write_attempt_ledger(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ATTEMPT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "active_spans": ";".join(
                        f"{span[0]:g}:{span[1]:g}" for span in row["active_spans"]
                    ),
                    "contact_frames": ";".join(f"{frame:g}" for frame in row["contact_frames"]),
                    "split_reasons": "|".join(row["split_reasons"]),
                }
            )


def write_ledger(output: Path, rows: list[dict], *, fields: list[str] | None = None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields or LEDGER_FIELDS)
    if not point_server_enabled():
        fields = [field for field in fields if field != "point_server"]
    elif "point_server" in fields:
        rows = [{**row, "point_server": row_point_server(row)} for row in rows]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields
            + [
                key
                for key in OBSERVATION_SCOPE_FIELDS
                if any(key in row for row in rows) and key not in fields
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("serve", "legacy", "attempts"), default="serve")
    parser.add_argument("--attempts", type=Path, help="serve_detector attempts (serve mode)")
    parser.add_argument("--score-state", type=Path, help="score_grammar decode (serve mode)")
    parser.add_argument("--segments", type=Path, help="play-camera segments (legacy mode)")
    parser.add_argument("--score-runs", type=Path, help="raw score runs (legacy mode)")
    parser.add_argument("--active-play", type=Path, help="active_play_v*.json (attempts mode)")
    parser.add_argument("--emissions", type=Path, help="automatic event rows (attempts mode)")
    parser.add_argument(
        "--split-attempts",
        action="store_true",
        help="split a point that holds more than one serve into one attempt each",
    )
    parser.add_argument(
        "--attempt-gap-seconds",
        type=float,
        default=DEFAULT_ATTEMPT_GAP_SECONDS,
        help="contacts further apart than this start a new attempt (attempts mode)",
    )
    parser.add_argument(
        "--rows",
        choices=("attempts", "points"),
        default="attempts",
        help="one row per detected serve, or one row per score point (serve mode)",
    )
    parser.add_argument(
        "--point-continuation-gap",
        type=float,
        default=POINT_CONTINUATION_MAX_GAP_SECONDS,
        help="a serve this long after the previous attempt opens a new point (serve mode)",
    )
    parser.add_argument("--serve-peaks", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--score-gap-fill",
        action="store_true",
        help="attach abstained attempts the bracketing reads and attempt count determine "
        "(score-reading round 3; default off)",
    )
    parser.add_argument("--peak-z", type=float, default=5.0)
    parser.add_argument("--quiet-gap-seconds", type=float, default=6.0)
    parser.add_argument(
        "--min-score-confidence",
        type=float,
        default=DEFAULT_MIN_SCORE_CONFIDENCE,
        help="attach no score below this decoder confidence (serve mode)",
    )
    parser.add_argument(
        "--score-attach-lookahead",
        type=float,
        default=DEFAULT_ATTACH_LOOKAHEAD_SECONDS,
        help="read the score this many seconds into the rally, clipped to its end",
    )
    parser.add_argument(
        "--max-score-read-age",
        type=float,
        default=DEFAULT_MAX_READ_AGE_SECONDS,
        help="attach no score when the nearest scoreboard read is older (serve mode)",
    )
    parser.add_argument(
        "--stale-score-bridge",
        action="store_true",
        help="attach a stale state when no other attempt lies since its read (default off)",
    )
    args = parser.parse_args()
    held: list[dict] = []
    if args.mode == "attempts":
        if args.active_play is None or args.emissions is None:
            parser.error("--active-play and --emissions are required in attempts mode")
        rows = build_attempt_ledger(
            json.loads(args.active_play.read_text()),
            json.loads(args.emissions.read_text()),
            split_attempts=args.split_attempts,
            gap_seconds=args.attempt_gap_seconds,
        )
        write_attempt_ledger(args.output, rows)
        parents = {row["parent_point"] for row in rows}
        args.report.write_text(
            json.dumps(
                {
                    "schema": "automatic_attempt_ledger_v1",
                    "mode": args.mode,
                    "labels_loaded": False,
                    "split_attempts": bool(args.split_attempts),
                    "attempt_gap_seconds": args.attempt_gap_seconds,
                    "points": len(parents),
                    "attempts": len(rows),
                    "split_points": len(parents)
                    - sum(1 for row in rows if row["attempt_count"] == 1),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        return
    if args.serve_peaks is None:
        parser.error("--serve-peaks is required in serve and legacy modes")
    if args.mode == "serve":
        if args.attempts is None:
            parser.error("--attempts is required in serve mode")
        score_rows = read_rows(args.score_state) if args.score_state else []
        attempts = build_scored_ledger(
            read_rows(args.attempts),
            read_rows(args.serve_peaks),
            score_rows,
            peak_z=args.peak_z,
            min_confidence=args.min_score_confidence,
            max_read_age_seconds=args.max_score_read_age,
            attach_lookahead_seconds=args.score_attach_lookahead,
            stale_bridge_max_age=(
                DEFAULT_STALE_BRIDGE_MAX_AGE_SECONDS if args.stale_score_bridge else 0.0
            ),
        )
        if args.score_gap_fill:
            from cv.pipeline import score_grammar

            summary = args.score_state.with_suffix(".json")
            rules = (
                json.loads(summary.read_text()).get("match_rules") if summary.is_file() else None
            )
            fill_bracketed_gaps(
                attempts,
                score_rows,
                score_grammar.MatchRules(**rules) if rules else None,
                attach_lookahead_seconds=args.score_attach_lookahead,
                max_gap_seconds=args.point_continuation_gap,
            )
        annotate_points(attempts, max_gap_seconds=args.point_continuation_gap)
        if args.rows == "points":
            attempts = collapse_to_points(attempts, max_gap_seconds=args.point_continuation_gap)
    else:
        if args.segments is None or args.score_runs is None:
            parser.error("--segments and --score-runs are required in legacy mode")
        attempts, held = build_ledger(
            read_rows(args.segments),
            read_rows(args.score_runs),
            read_rows(args.serve_peaks),
            peak_z=args.peak_z,
            quiet_gap_seconds=args.quiet_gap_seconds,
        )
    write_ledger(
        args.output,
        attempts,
        fields=POINT_FIELDS if args.mode == "serve" and args.rows == "points" else LEDGER_FIELDS,
    )
    args.report.write_text(
        json.dumps(
            {
                "schema": "automatic_point_ledger_v1",
                "mode": args.mode,
                "rows": args.rows,
                "point_continuation_gap_seconds": args.point_continuation_gap,
                "labels_loaded": False,
                "attempts": len(attempts),
                "score_points": len(
                    {row["point_index"] for row in attempts if row.get("point_index")}
                )
                or None,
                # A serve-anchored stage emits one row per serve, so the ledger's own count of
                # score points is what a score-keeping consumer needs; the attempt row stays the
                # unit every downstream clip is cut for.
                "continuation_attempts": sum(
                    row.get("attempt_role") == "continuation" for row in attempts
                ),
                "multi_attempt_points": len(
                    {
                        row.get("point_index")
                        for row in attempts
                        if int(row.get("attempts_in_point") or 1) > 1
                    }
                ),
                "high_confidence": sum(row["confidence"] == "high" for row in attempts),
                "provisional": sum(row["confidence"] == "provisional" for row in attempts),
                "with_score_columns": sum(
                    bool(row.get("score_source", "none") not in ("none", "abstained"))
                    for row in attempts
                ),
                "score_abstentions": sum(
                    row.get("score_source") == "abstained" for row in attempts
                ),
                "held_intervals": held,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
