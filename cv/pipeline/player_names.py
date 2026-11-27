"""Who is near, who is far, who serves and who hits each shot, per attempt (owner 2026-10-05).

Identity is required to use the data, so it is written into the match outputs
(``PLAYER_IDENTITY.json``, ``MATCH_RESULT.json`` attempts and flights, ``OUTCOMES.json``), the
portal documents and the pose layers, each claim with its evidence and a confidence. Usage on a
finished match directory, or read-only over published matches::

    python -m cv.pipeline.player_names --out OUT --match-id MATCH [--portal OUT/portal/3d]
    python -m cv.pipeline.player_names --pool ARCHIVE_RUN_DIR ... --report pooled.json

The decision is one match-level assignment from automatic or public witnesses:

1. SCOREBOARD ROW -> NAME. The match metadata gives winner, loser and final score (winner
   first). The decoded board scores in the point ledger are row 1 first, so the completed sets,
   and the games reached inside each set, fit only one row order. The metadata is public match
   metadata, not an evaluation label.
2. CHANGEOVER RULES. Ends change after game 1 and then after every odd game total in a set,
   at a set end when that set's game count is odd, and every 6 points in a tiebreak
   (``player_identity.changeovers_before``). From each scored attempt's decoded score this gives
   the absolute number of end changes, so which row is near is fixed for the whole match up to
   one bit: which row started near.
3. SERVE SIDES. Each attempt whose fit saw the serve on a side, with its decoded server row,
   votes that bit. Rule-vs-evidence disagreements are counted; they expose score or side errors.

Per attempt the identity is then ``direct`` (its own serve side and server row agree with the
match assignment), ``propagated`` (no own serve observation: the changeover rules place it from
its own score, its point's score, or scored neighbours with the same end-change count; an
attempt whose own serve side contradicts the rules is also named by the rules, flagged as a
disagreement at half confidence), or ``unresolved`` (null: no score places it, or its whole
set's serve sides contradict the rules).

``TENNIS_PORTAL_PLAYER_NAMES=off`` skips the pass (rollback); the viewer then shows near/far.
``TENNIS_PLAYER_IDENTITY_TIEBREAK_SERVER=off`` restores the published tiebreak server (the
game server for every tiebreak point). ``TENNIS_PLAYER_IDENTITY_V2`` picks the policy: ``v3``
(default) is v2's fallbacks with the guards in ``resolve`` (players-pose-20261024); ``on`` is
the rejected v2; ``off`` restores the published rules (rollback).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

from cv.pipeline.player_identity import (
    ASSUMED_TIEBREAK_POINTS,
    ENV_TIEBREAK_SERVER,
    PARTICLES,
    TIEBREAK_GAMES,
    changeovers_before,
    roster_from_match_id,
)

SCHEMA = "player_names_v1"
FILE = "PLAYER_IDENTITY.json"
ENV = "TENNIS_PORTAL_PLAYER_NAMES"
ENV_V2 = "TENNIS_PLAYER_IDENTITY_V2"
# The ledger's ``server`` column is the score grammar's game server; inside a tiebreak the
# point's server changes after the first point and then every two (``score_grammar``
# ``_tiebreak_server``). ``on`` (default since 2026-10-24: Hawk-Eye server 96.2% -> 98.3% on 21
# matches, point-capture board truth 11/26 -> 26/26 tiebreak serves) reads the point's
# server there; ``off`` restores the published (game-server) reading. ``ENV_TIEBREAK_SERVER``
# (defined in ``player_identity``) also switches player_identity's scoreboard anchor.
METADATA = Path("match_metadata/matches.csv")
LEDGER = "automatic_point_ledger_v1.csv"
NET_Y_M = 23.77 / 2
LABEL_MAX_LETTERS = 8
# The start bit is a whole-match vote; a handful of agreeing serves is a measurement, and wide
# disagreement means the score decode or the serve sides cannot be trusted together.
MIN_SIDE_VOTES = 3
MIN_SIDE_AGREEMENT = 0.8
# Each set is checked against the match bit on its own: a set whose serves mostly disagree
# means an end-change count is off inside the match (a misread set or tiebreak), and naming
# that set by the rules would swap every name in it.
MIN_SET_VOTES = 3
MIN_SET_AGREEMENT = 0.75
# Board games that exceed the metadata's set score under one row order rule that order out.
# A few decoder misreads are tolerated, but the losing order must be clearly worse.
MIN_ROW_MARGIN = 3
MAX_ROW_VIOLATION_SHARE = 0.05
SOURCES = ("direct", "propagated", "unresolved")
# Identity v3 guards (``TENNIS_PLAYER_IDENTITY_V2=v3``) on names that only v2's fallbacks reach:
# the ledger server must match the board's serving dot on most compared attempts.
SERVER_READ_WINDOW_S = (-1.0, 3.0)
MIN_SERVER_READS = 20
MIN_SERVER_AGREEMENT = 0.9


def enabled(environ=None) -> bool:
    return (environ or os.environ).get(ENV, "on") != "off"


# --------------------------------------------------------------------------- labels


def _letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def _cap(word: str) -> str:
    return word[:1].upper() + word[1:]


def surname(full_name: str) -> str:
    """The family name of a metadata full name ("Alex de Minaur" -> "de Minaur").

    Metadata names put the given name first; everything after the first token is the family
    name, so double surnames ("Davidovich Fokina") and particles stay together.
    """
    tokens = full_name.split()
    if len(tokens) <= 1:
        return full_name.strip()
    return " ".join(tokens[1:])


def display_label(full_name: str | None) -> str | None:
    """Short viewer label: the family name, abbreviated when it is longer than 8 letters.

    "Sabalenka" -> "Sab."; "de Minaur" stays (8 letters); a long hyphenated name keeps both
    parts ("Auger-Aliassime" -> "Aug-Ali."); a long double surname uses its first word when
    that fits ("Mpetshi Perricard" -> "Mpetshi"), else the first 3 letters of it ("Dav.").
    """
    if not full_name or not full_name.strip():
        return None
    family = surname(full_name)
    if _letters(family) <= LABEL_MAX_LETTERS:
        return _cap(family)
    words = family.split()
    while len(words) > 1 and words[0].lower() in PARTICLES:
        words = words[1:]
    head = words[0]
    if "-" in head and len(words) == 1:
        parts = [p for p in head.split("-") if p]
        return "-".join(_cap(p[:3]) for p in parts) + "."
    if _letters(head) <= LABEL_MAX_LETTERS:
        return _cap(head)
    return _cap(head[:3]) + "."


def display_labels(names: tuple[str, str]) -> tuple[str, str]:
    """Labels for both players, with the given-name initial added when they would collide."""
    first, second = (display_label(n) or "" for n in names)
    if first.lower() == second.lower():
        first, second = (
            f"{n.split()[0][:1].upper()}. {lab}" for n, lab in zip(names, (first, second))
        )
    return first, second


# --------------------------------------------------------------------------- metadata -> rows


def metadata_row(match_id: str, metadata: Path) -> dict | None:
    if not metadata.is_file():
        return None
    with metadata.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("match_key") == match_id:
                return row
    return None


def parse_sets(score: str) -> list[tuple[int, int]]:
    """Metadata score "6-3 6-7(5) 6-4" -> [(6, 3), (6, 7), (6, 4)] (winner first)."""
    sets = []
    for part in str(score or "").split():
        match = re.fullmatch(r"(\d+)-(\d+)(?:\(\d+\))?", part)
        if match:
            sets.append((int(match.group(1)), int(match.group(2))))
    return sets


def _scored(row: dict, allow_unknown_server: bool = False) -> bool:
    if allow_unknown_server:
        return (
            row.get("score_source") != "abstained"
            and str(row.get("set_number", "")).isdigit()
            and int(row["set_number"]) > 0
            and all(str(row.get(k, "")).isdigit() for k in ("games_1", "games_2"))
            and len(_completed(row)) == int(row["set_number"]) - 1
        )
    return str(row.get("server", "")).strip() in ("1", "2") and bool(row.get("games_1"))


def identity_policy(environ=None) -> str:
    """``v3`` (default since 2026-10-24, players-pose-20261024 held-back check), ``on`` (the
    rejected v2) or ``off`` (the published 2026-10-05 rules)."""
    value = (environ or os.environ).get(ENV_V2, "v3") or "v3"
    if value not in ("off", "on", "v3"):
        raise SystemExit(f"{ENV_V2}={value!r}: expected off, on or v3")
    return value


def tiebreak_server_enabled(environ=None) -> bool:
    return (environ or os.environ).get(ENV_TIEBREAK_SERVER, "on") != "off"


def point_server_row(row: dict, tiebreak_server: bool = False) -> int | None:
    """The board row serving this attempt's point (``None`` when the ledger has no server).

    With ``tiebreak_server`` a 6-6 row's game server is turned into the point's server: the
    first tiebreak point keeps it, then the serve changes every two points (the ledger's own
    ``point_server`` column, written by the same rule, is used when present).
    """
    if str(row.get("server", "")).strip() not in ("1", "2"):
        return None
    if tiebreak_server and str(row.get("point_server", "")).strip() in ("1", "2"):
        return int(row["point_server"])
    server = int(row["server"])
    if tiebreak_server and (str(row.get("games_1")), str(row.get("games_2"))) == ("6", "6"):
        if ((_tiebreak_points(row) + 1) // 2) % 2:
            server = 3 - server
    return server


def _completed(row: dict) -> list[tuple[int, int]]:
    return [
        tuple(int(v) for v in entry.split("-"))
        for entry in str(row.get("completed_sets") or "").split(";")
        if re.fullmatch(r"\d+-\d+", entry)
    ]


def row_violates(row: dict, final_sets: list[tuple[int, int]], order: str) -> bool:
    """True when this decoded board score cannot occur in the metadata match under ``order``."""
    set_index = int(row.get("set_number") or 0) - 1
    target = [(b, a) if order == "row1_loser" else (a, b) for a, b in final_sets]
    if not 0 <= set_index < len(target):
        return True
    completed = _completed(row)
    games = (int(row["games_1"]), int(row["games_2"]))
    bad = any(i >= len(target) or tuple(s) != target[i] for i, s in enumerate(completed))
    return bad or games[0] > target[set_index][0] or games[1] > target[set_index][1]


def server_indicator_agreement(
    ledger: list[dict],
    records: list[dict],
    *,
    tiebreak_server: bool = True,
    points_only_boards: bool = False,
) -> dict:
    """How often the ledger's point server is the row the board itself marks as serving.

    The board's serving dot is read at about one picture per second; each scored attempt
    takes the majority dot from ``SERVER_READ_WINDOW_S`` around its start. A decode whose
    games are a game off, or whose server is stale, disagrees here on a whole run of points,
    and every serve vote built on that server then points the wrong way.
    """
    from cv.pipeline.score_grammar import board_reads_from_raw

    reads = board_reads_from_raw(records, points_only_boards=points_only_boards)
    marks = sorted(
        (r.t, r.serving_row)
        for r in reads
        if r.rows is not None and getattr(r, "serving_row", None) in (1, 2)
    )
    low, high = SERVER_READ_WINDOW_S
    total = agree = 0
    by_set: dict[str, list[int]] = {}
    per_attempt: dict[int, bool] = {}
    for row in ledger:
        server = point_server_row(row, tiebreak_server)
        if server is None or not _scored(row):
            continue
        try:
            start = float(row["rally_t_start"])
        except (KeyError, TypeError, ValueError):
            continue
        near = Counter(mark for t, mark in marks if start + low <= t <= start + high)
        if not near:
            continue
        hit = near.most_common(1)[0][0] == server
        per_attempt[int(row["pt"])] = hit
        total += 1
        agree += hit
        by_set.setdefault(str(row.get("set_number")), [0, 0])
        by_set[str(row.get("set_number"))][0] += 1
        by_set[str(row.get("set_number"))][1] += hit
    return {
        "compared": total,
        "agree": agree,
        "agreement": round(agree / total, 4) if total else None,
        "sets": {k: {"compared": n, "agree": a} for k, (n, a) in sorted(by_set.items())},
        "attempts": per_attempt,
    }


def row_order(
    ledger: list[dict], final_sets: list[tuple[int, int]], *, policy_v2: bool = False
) -> dict:
    """Which board row is the metadata winner, from the board scores the ledger decoded.

    Under the order "row 1 = winner" every completed set on the board must equal the metadata
    set, and the games inside a set can never exceed the metadata's final games for it. The
    reverse order is checked the same way; violations are counted per scored attempt.
    """
    violations = {"row1_winner": 0, "row1_loser": 0}
    checked = 0
    for row in ledger:
        if not _scored(row, policy_v2):
            continue
        set_index = int(row.get("set_number") or 0) - 1
        if not 0 <= set_index < len(final_sets):
            continue
        checked += 1
        for order in ("row1_winner", "row1_loser"):
            violations[order] += int(row_violates(row, final_sets, order))
    best = min(violations, key=violations.get)
    other = "row1_loser" if best == "row1_winner" else "row1_winner"
    margin = violations[other] - violations[best]
    decided = (
        checked > 0
        and margin >= MIN_ROW_MARGIN
        and violations[best] <= MAX_ROW_VIOLATION_SHARE * checked
    )
    return {
        "order": best if decided else None,
        "attempts_checked": checked,
        "violations": violations,
        "confidence": round(1 - violations[best] / checked, 4) if decided else 0.0,
    }


# --------------------------------------------------------------------------- changeovers


def _tiebreak_points(row: dict) -> int:
    return sum(int(v) for v in (row.get("points_1"), row.get("points_2")) if str(v).isdigit())


def tiebreak_lengths(score: str | None) -> dict[int, int]:
    """set number -> points in its tiebreak, from a metadata score ("7-6(5)" -> 7-5 = 12)."""
    out = {}
    for number, part in enumerate(str(score or "").split(), 1):
        match = re.fullmatch(r"\d+-\d+\((\d+)\)", part)
        if match:
            loser = int(match.group(1))
            out[number] = loser + max(7, loser + 2)
    return out


def changeover_counts(
    ledger: list[dict], tiebreaks: dict[int, int] | None = None, *, policy_v2: bool = False
) -> dict[int, int]:
    """attempt -> end changes before it since the start of the match (ITF rule 10).

    A finished tiebreak's length comes from the metadata score when given (``tiebreaks``);
    the board resets before its last points are read, so the longest one seen in the set is
    only a fallback (as in ``player_identity.parity_from_scores``) and can miss a change. This
    keeps absolute counts, not parity, so two attempts can be compared ("no end change
    between them") rather than only matched mod 2.
    """
    scored = [r for r in ledger if _scored(r, policy_v2)]
    # ``changeovers_before`` takes each finished tiebreak's TOTAL points and counts only the
    # changes strictly inside it (the change after its last point is the set-end change). The
    # board never shows a tiebreak's final score, so the longest score seen is the points
    # before the last point: the total is at least that plus one.
    longest: dict[int, int] = dict(tiebreaks or {})
    for row in scored:
        if (row["games_1"], row["games_2"]) == ("6", "6"):
            number = int(row.get("set_number") or 0)
            if number not in (tiebreaks or {}):
                longest[number] = max(longest.get(number, 0), _tiebreak_points(row) + 1)
    counts = {}
    for row in scored:
        completed = [a + b for a, b in _completed(row)]
        games = int(row["games_1"]) + int(row["games_2"])
        counts[int(row["pt"])] = changeovers_before(
            completed,
            games,
            tiebreak_points=(
                _tiebreak_points(row)
                if (
                    (row["games_1"], row["games_2"]) == ("6", "6")
                    if policy_v2
                    else games == TIEBREAK_GAMES - 1
                )
                else 0
            ),
            completed_tiebreak_points=[
                longest.get(index + 1, ASSUMED_TIEBREAK_POINTS) for index in range(len(completed))
            ],
        )
    return counts


def placements(
    ledger: list[dict],
    tiebreaks: dict[int, int] | None = None,
    *,
    policy_v2: bool = False,
    tiebreak_server: bool = False,
) -> dict[int, dict]:
    """attempt -> how the changeover rules place it: end-change count, server row, source.

    An abstained attempt takes its point's score (same ends, same server); else the count of
    its scored neighbours when both have the same count (no end change can fall between them),
    or the count 0 when it precedes a first scored attempt that is still before any change.
    """
    rows = sorted(ledger, key=lambda r: int(r["pt"]))
    counts = changeover_counts(rows, tiebreaks, policy_v2=policy_v2)
    out: dict[int, dict] = {}
    by_point: dict[str, dict] = {}
    for row in rows:
        if _scored(row, policy_v2):
            pt = int(row["pt"])
            out[pt] = {
                "changeovers": counts[pt],
                "server_row": point_server_row(row, tiebreak_server),
                "placed_by": "own_score",
                "set_number": row.get("set_number"),
                "score_row": pt,
                "score_confidence": _float(row.get("score_confidence")),
            }
            if row.get("point_index"):
                by_point.setdefault(row["point_index"], out[pt])
    for index, row in enumerate(rows):
        pt = int(row["pt"])
        if pt in out:
            continue
        sibling = by_point.get(row.get("point_index") or "")
        if sibling is not None:
            out[pt] = {**sibling, "placed_by": "same_point"}
            continue
        before = next((r for r in reversed(rows[:index]) if _scored(r, policy_v2)), None)
        after = next((r for r in rows[index + 1 :] if _scored(r, policy_v2)), None)
        if after is None:
            continue
        a = out[int(after["pt"])]
        if before is not None:
            b = out[int(before["pt"])]
            if b["changeovers"] != a["changeovers"]:
                continue
            same_game = (
                before["set_number"] == after["set_number"]
                and (before["games_1"], before["games_2"]) == (after["games_1"], after["games_2"])
                and (before["games_1"], before["games_2"]) != ("6", "6")
            )
            out[pt] = {
                "changeovers": a["changeovers"],
                "server_row": a["server_row"] if same_game else None,
                "placed_by": "scored_neighbours",
                "set_number": after.get("set_number"),
                "score_row": [int(before["pt"]), int(after["pt"])],
                "score_confidence": min(b["score_confidence"], a["score_confidence"]),
            }
        elif a["changeovers"] == 0:
            out[pt] = {
                "changeovers": 0,
                "server_row": None,
                "placed_by": "before_first_change",
                "set_number": after.get("set_number"),
                "score_row": int(after["pt"]),
                "score_confidence": a["score_confidence"],
            }
    return out


def _float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- evidence


def attempt_number(key: str) -> int | None:
    match = re.search(r"__pt(\d+)", key or "")
    return int(match.group(1)) if match else None


def side_of_y(y: float | None) -> str | None:
    if y is None:
        return None
    return "near" if float(y) < NET_Y_M else "far"


def serve_sides_from_result(result: dict) -> dict[int, str]:
    """attempt -> side of the accepted serve flight's start (``MATCH_RESULT`` attempts)."""
    sides: dict[int, str] = {}
    for attempt in result.get("attempts") or []:
        pt = attempt_number(attempt.get("key", ""))
        for flight in attempt.get("accepted_flights") or []:
            if flight.get("role") == "serve" and flight.get("start_xyz_m") and pt is not None:
                sides.setdefault(pt, side_of_y(flight["start_xyz_m"][1]))
                break
    return sides


def serve_sides_from_documents(documents: list[Path]) -> dict[int, str]:
    """attempt -> side of the fitted serve contact in the exported portal document."""
    sides: dict[int, str] = {}
    for path in documents:
        if "__component_" in path.name:
            continue
        pt = attempt_number(path.name)
        for contact in json.loads(path.read_text()).get("contacts") or []:
            if contact.get("phase") == "serve" and contact.get("side") in ("near", "far"):
                if pt is not None:
                    sides.setdefault(pt, contact["side"])
                break
    return sides


def merge_serve_sides(*sources: dict[int, str]) -> tuple[dict[int, str], list[int]]:
    """One side per attempt; attempts whose sources disagree are dropped and listed."""
    merged: dict[int, str] = {}
    conflicts: set[int] = set()
    for source in sources:
        for pt, side in source.items():
            if side not in ("near", "far"):
                continue
            if pt in merged and merged[pt] != side:
                conflicts.add(pt)
            merged.setdefault(pt, side)
    return {k: v for k, v in merged.items() if k not in conflicts}, sorted(conflicts)


# --------------------------------------------------------------------------- resolution


def _name_key(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", value.casefold()) if c.isalpha())


def scoreboard_row_anchor(
    records: list[dict], players: tuple[str, str], *, points_only_boards: bool = False
) -> dict:
    """Reuse raw automatic reads, accepting only unambiguous paired roster names.

    The score grammar orients transposed reads by each row's majority name. Count the same
    dominant order here, rather than treating each OCR read as a distinct player identity.
    No approximate spelling match or match-id token split can attach a name to a row.
    """
    from cv.pipeline.score_grammar import board_reads_from_raw, board_row_names

    aliases = []
    for name in players:
        parts = name.split()
        family = surname(name)
        aliases.append({_name_key(s) for s in (name, family, parts[-1], parts[0][:1] + family)})
    votes = Counter()
    seen = 0
    reads = board_reads_from_raw(records, points_only_boards=points_only_boards)

    def player_index(printed):
        key = _name_key(printed)
        matches = [i for i, choices in enumerate(aliases) if key and key in choices]
        return matches[0] if len(matches) == 1 else None

    canonical = board_row_names(reads)
    canonical_players = [player_index(canonical.get(i, "")) for i in (1, 2)]
    canonical_order = (
        ("row1_winner" if canonical_players[0] == 0 else "row1_loser")
        if set(canonical_players) == {0, 1}
        else None
    )
    for read in reads:
        if read.rows is None:
            continue
        seen += 1
        mapped = []
        for row in read.rows:
            mapped.append(player_index(row.name))
        if set(mapped) == {0, 1}:
            votes["row1_winner" if mapped[0] == 0 else "row1_loser"] += 1
    total = sum(votes.values())
    best, count = votes.most_common(1)[0] if votes else (None, 0)
    confidence = count / total if total else 0.0
    decided = total >= 10 and total >= 0.8 * seen and confidence >= 0.9 and best == canonical_order
    return {
        "order": best if decided else None,
        "paired_reads": total,
        "present_reads": seen,
        "votes": dict(votes),
        "confidence": round(confidence, 4) if decided else 0.0,
    }


def resolve(
    match_id: str,
    ledger: list[dict],
    serve_sides: dict[int, str],
    metadata: dict | None,
    *,
    policy_v2: bool | None = None,
    board_records: list[dict] | None = None,
    points_only_boards: bool = False,
    tiebreak_server: bool | None = None,
    guards: bool | None = None,
) -> dict:
    """Match-level assignment plus per-attempt identity with evidence and source.

    ``guards`` (policy v3) keeps v2's fallbacks but checks what they propagate: score rows
    that cannot occur in the metadata match are not used under a name-read row order, the
    decoded server must agree with the board's serving dot, and an attempt named only by a
    fallback whose own serve side contradicts the rules is withheld instead of overridden.
    """
    policy = identity_policy()
    if guards is None:
        # An explicit ``policy_v2`` without ``guards`` asks for that rule set as such.
        guards = policy == "v3" and policy_v2 is None
    if policy_v2 is None:
        policy_v2 = policy in ("on", "v3")
    if tiebreak_server is None:
        tiebreak_server = guards or tiebreak_server_enabled()
    report: dict = {"schema": SCHEMA, "match_id": match_id}
    if policy_v2:
        report["policy"] = "player_identity_v3" if guards else "player_identity_v2"
    if tiebreak_server:
        report["tiebreak_point_server"] = True
    roster = roster_from_match_id(match_id)
    names = (metadata["winner_name"], metadata["loser_name"]) if metadata else None
    report["metadata"] = (
        {"winner": names[0], "loser": names[1], "score": metadata.get("score")} if names else None
    )
    report["roster_from_match_id"] = list(roster.names) if roster.names else None
    order = (
        row_order(ledger, parse_sets(metadata["score"]), policy_v2=policy_v2)
        if metadata
        else {"order": None}
    )
    # v3 loads the reads for every match (server check) but, like v2, only reads names
    # where the score abstained.
    if policy_v2 and names and board_records and not (guards and order.get("order")):
        observed_order = scoreboard_row_anchor(
            board_records, names, points_only_boards=points_only_boards
        )
        report["scoreboard_name_anchor"] = observed_order
        if not order.get("order") and observed_order["order"]:
            order = {
                **order,
                "order": observed_order["order"],
                "confidence": observed_order["confidence"],
                "source": "scoreboard_names",
            }
        elif observed_order["order"] and order.get("order") != observed_order["order"]:
            # Two strong automatic witnesses disagree: never silently pick the names.
            order = {
                **order,
                "order": None,
                "confidence": 0.0,
                "source": "scoreboard_name_score_conflict",
            }
    report["row_anchor"] = order
    fallback_order = order.get("source") == "scoreboard_names"
    if guards and fallback_order:
        # The names fixed the rows, not the games: a board score that cannot occur in the
        # metadata match under that order would place its attempt at the wrong ends.
        final_sets = parse_sets(metadata["score"])
        kept = []
        for row in ledger:
            if _scored(row, True) and row_violates(row, final_sets, order["order"]):
                row = {**row, "server": "", "games_1": "", "games_2": "", "set_number": ""}
                row["score_source"] = "abstained"
            kept.append(row)
        report["score_rows_withheld"] = sum(a is not b for a, b in zip(ledger, kept))
        ledger = kept
    indicator_ok = True
    indicator_by_pt: dict[int, bool] = {}
    if guards:
        indicator = (
            server_indicator_agreement(
                ledger,
                board_records,
                tiebreak_server=tiebreak_server,
                points_only_boards=points_only_boards,
            )
            if board_records
            else {"compared": 0, "agreement": None}
        )
        indicator_ok = (
            indicator["compared"] >= MIN_SERVER_READS
            and indicator["agreement"] >= MIN_SERVER_AGREEMENT
        )
        indicator_by_pt = indicator.pop("attempts", {})
        report["server_indicator"] = {**indicator, "trusted": indicator_ok}
    row_names: dict[int, str] = {}
    if names and order.get("order"):
        winner_row = 1 if order["order"] == "row1_winner" else 2
        row_names = {winner_row: names[0], 3 - winner_row: names[1]}
    labels: dict[int, str] = {}
    if row_names:
        pair = display_labels((row_names[1], row_names[2]))
        labels = {1: pair[0], 2: pair[1]}
    report["row_names"] = {str(k): v for k, v in row_names.items()} or None
    report["row_labels"] = {str(k): v for k, v in labels.items()} or None

    placed = placements(
        ledger,
        tiebreak_lengths(metadata.get("score")) if metadata else None,
        policy_v2=policy_v2,
        tiebreak_server=tiebreak_server,
    )
    # One bit for the match: did row 1 start the match at the near end?
    votes = Counter()
    set_votes: dict[str, Counter] = {}
    set_games: dict[str, set] = {}
    by_pt = {int(r["pt"]): r for r in ledger}
    near_seen = 0
    for pt, side in serve_sides.items():
        place = placed.get(pt)
        if place is None or place["placed_by"] != "own_score" or not place.get("server_row"):
            continue
        row1_near_now = (place["server_row"] == 1) == (side == "near")
        bit = bool(row1_near_now) ^ bool(place["changeovers"] % 2)
        votes[bit] += 1
        set_votes.setdefault(str(place.get("set_number")), Counter())[bit] += 1
        row = by_pt[pt]
        set_games.setdefault(str(place.get("set_number")), set()).add(
            (row["games_1"], row["games_2"])
        )
        near_seen += side == "near"
    total = votes[True] + votes[False]
    start = votes[True] >= votes[False]
    agreement = round(max(votes[True], votes[False]) / total, 4) if total else 0.0
    side_decided = total >= MIN_SIDE_VOTES and agreement >= MIN_SIDE_AGREEMENT
    local_anchors = {}
    if policy_v2 and not side_decided:
        for number, counter in set_votes.items() if indicator_ok else ():
            count = sum(counter.values())
            bit, majority = counter.most_common(1)[0]
            if count >= 6 and majority / count >= 0.9 and len(set_games[number]) >= 2:
                local_anchors[number] = {
                    "start": bit,
                    "agreement": majority / count,
                    "votes": count,
                }
        report["set_side_anchors"] = local_anchors
    sets = {}
    conflicting_sets = set()
    for number, counter in sorted(set_votes.items()):
        count = counter[True] + counter[False]
        share = round(counter[start] / count, 4) if count else None
        conflict = count >= MIN_SET_VOTES and share < MIN_SET_AGREEMENT
        sets[number] = {"votes": count, "agreement_with_match": share, "conflict": conflict}
        if conflict:
            conflicting_sets.add(number)
    report["side_anchor"] = {
        "row1_near_at_match_start": start if side_decided else None,
        "serve_votes": total,
        "votes_for": max(votes[True], votes[False]),
        "votes_against": min(votes[True], votes[False]),
        "agreement": agreement,
        # Diagnostic only: far from 0.5 when the serve detector or the fits favour one end
        # (selection), which the vote tolerates; stuck side evidence shows as low agreement.
        "observed_near_share": round(near_seen / total, 4) if total else None,
        "sets": sets,
    }
    failures = []
    untrusted_rows = guards and fallback_order and not indicator_ok
    if untrusted_rows:
        failures.append("decoded server disagrees with the board's serving indicator")
    if not names:
        failures.append("match not in metadata")
    elif not order.get("order"):
        failures.append("board scores do not settle which row is the metadata winner")
    if not side_decided and not local_anchors:
        failures.append(
            f"serve sides do not settle the ends ({total} votes, agreement {agreement})"
        )
    report["status"] = "named" if not failures else "unresolved"
    report["failures"] = failures
    match_confidence = round(order.get("confidence", 0.0) * agreement, 4) if not failures else 0.0
    report["confidence"] = match_confidence

    attempts = {}
    for row in sorted(ledger, key=lambda r: int(r["pt"])):
        pt = int(row["pt"])
        observed = serve_sides.get(pt)
        place = placed.get(pt)
        entry: dict = {
            "source": "unresolved",
            "near": None,
            "far": None,
            "near_label": None,
            "far_label": None,
            "server": None,
            "server_side": None,
            "confidence": 0.0,
            "serve_side_observed": observed,
            "placed_by": place["placed_by"] if place else None,
            "disagreement": False,
        }
        if place and row_names and place.get("server_row") and not untrusted_rows:
            entry["server"] = row_names[place["server_row"]]
        if failures:
            entry["reason"] = "; ".join(failures)
        elif place is None:
            entry["reason"] = "no decoded score places this attempt between end changes"
        elif str(place.get("set_number")) in conflicting_sets:
            # A local anchor is allowed only when the match anchor abstained. Existing
            # accepted match assignments retain their per-set conflict veto unchanged.
            if str(place.get("set_number")) not in local_anchors:
                entry["set_conflict"] = True
                entry["reason"] = (
                    "this set's serve sides contradict the match end-change assignment"
                )
        if not failures and place is not None and not entry.get("set_conflict"):
            local = local_anchors.get(str(place.get("set_number")))
            if not side_decided and local is None:
                entry["reason"] = "no strong serve-side anchor for this set"
                attempts[str(pt)] = entry
                continue
            chosen_start = local["start"] if local else start
            row1_near = chosen_start ^ bool(place["changeovers"] % 2)
            near_row = 1 if row1_near else 2
            expected = None
            if place.get("server_row"):
                expected = "near" if place["server_row"] == near_row else "far"
            entry.update(
                changeovers=place["changeovers"],
                score_row=place["score_row"],
                server_row=place.get("server_row"),
                serve_side_expected=expected,
            )
            disagree = observed is not None and expected is not None and observed != expected
            # The attempt's own board dot names the other server: its score is stale or a game
            # off, so the fallback would place it at the wrong ends.
            stale = (
                indicator_by_pt.get(int(place["score_row"])) is False
                if isinstance(place["score_row"], int)
                else False
            )
            if guards and (local or fallback_order) and stale:
                entry["reason"] = "the board's serving dot contradicts this attempt's server"
                entry["server"] = None
                attempts[str(pt)] = entry
                continue
            if guards and disagree and (local or fallback_order):
                entry["reason"] = (
                    "observed serve side contradicts a fallback-only placement; withheld"
                )
                entry["disagreement"] = True
                entry["server"] = None
                attempts[str(pt)] = entry
                continue
            direct = (
                observed is not None
                and expected is not None
                and place["placed_by"] == "own_score"
                and not disagree
            )
            factor = 1.0 if direct else max(place["score_confidence"], 0.5)
            if place["placed_by"] in ("scored_neighbours", "before_first_change"):
                factor *= 0.9
            if disagree:
                # The rules win an isolated disagreement: in the eye audit the fitted serve
                # side was the wrong witness on nearly every one (a rally shot taken for the
                # serve). A set where serves disagree wholesale is withheld above instead.
                factor *= 0.5
                entry["disagreement"] = True
                entry["reason"] = "observed serve side contradicts the rules; rules kept"
            entry.update(
                source="direct" if direct else "propagated",
                near=row_names[near_row],
                far=row_names[3 - near_row],
                near_label=labels[near_row],
                far_label=labels[3 - near_row],
                server_side=expected,
                confidence=round(
                    (
                        order.get("confidence", 0.0) * local["agreement"]
                        if local
                        else match_confidence
                    )
                    * factor,
                    4,
                ),
            )
            if local:
                entry["side_anchor_scope"] = "set"
        attempts[str(pt)] = entry
    report["attempts"] = attempts
    report["counts"] = summary_counts(attempts)
    return report


def summary_counts(attempts: dict) -> dict:
    counts = Counter(e["source"] for e in attempts.values())
    total = len(attempts)
    return {
        "attempts": total,
        **{source: counts.get(source, 0) for source in SOURCES},
        **{
            f"{source}_share": round(counts.get(source, 0) / total, 4) if total else None
            for source in SOURCES
        },
        "evidence_rule_disagreements": sum(e["disagreement"] for e in attempts.values()),
        "set_conflict_attempts": sum(bool(e.get("set_conflict")) for e in attempts.values()),
        "server_named": sum(bool(e["server"]) for e in attempts.values()),
    }


def summary(report: dict) -> dict:
    """The compact match view OUTCOMES and the receipt carry."""
    return {
        **{
            k: report[k]
            for k in ("policy", "set_side_anchors", "scoreboard_name_anchor")
            if k in report
        },
        "file": FILE,
        "schema": SCHEMA,
        "status": report["status"],
        "failures": report["failures"],
        "confidence": report["confidence"],
        "row_names": report["row_names"],
        "row_anchor": {k: report["row_anchor"].get(k) for k in ("order", "violations")},
        "side_anchor": report["side_anchor"],
        "serve_side_conflicts": len(report.get("serve_side_conflicts") or []),
        "counts": report["counts"],
    }


# --------------------------------------------------------------------------- outputs


def identity_record(entry: dict | None) -> dict:
    """Per-attempt identity for data rows (MATCH_RESULT, OUTCOMES)."""
    if not entry:
        return {"source": "unresolved", "near": None, "far": None, "server": None}
    keep = (
        "source",
        "near",
        "far",
        "server",
        "server_side",
        "confidence",
        "placed_by",
        "changeovers",
        "serve_side_observed",
        "serve_side_expected",
        "disagreement",
        "set_conflict",
        "reason",
        "side_anchor_scope",
    )
    return {k: entry[k] for k in keep if k in entry}


def players_block(entry: dict | None) -> dict:
    """The ``players`` fields a portal document carries: names (or nulls), labels, evidence."""
    named = bool(entry and entry.get("near"))
    return {
        "names": {"near": entry["near"] if named else None, "far": entry["far"] if named else None},
        "labels": {
            "near": entry["near_label"] if named else None,
            "far": entry["far_label"] if named else None,
        },
        "name_evidence": {"schema": SCHEMA, **(entry or {"source": "unresolved"})},
    }


def _player_on(entry: dict | None, side: str | None) -> str | None:
    if not entry or side not in ("near", "far"):
        return None
    return entry.get(side)


def stamp_documents(documents: list[Path], report: dict) -> int:
    for path in documents:
        document = json.loads(path.read_text())
        entry = report["attempts"].get(str(attempt_number(path.name)))
        document.setdefault("players", {}).update(players_block(entry))
        for contact in document.get("contacts") or []:
            contact["player"] = _player_on(entry, contact.get("side"))
        path.write_text(json.dumps(document, separators=(",", ":"), allow_nan=False))
    return len(documents)


def stamp_result(result: dict, report: dict) -> dict:
    """``MATCH_RESULT`` attempts get ``player_identity``; accepted flights get their hitter."""
    result["player_identity"] = summary(report)
    for attempt in result.get("attempts") or []:
        entry = report["attempts"].get(str(attempt_number(attempt.get("key", ""))))
        attempt["player_identity"] = identity_record(entry)
        for flight in attempt.get("accepted_flights") or []:
            side = side_of_y((flight.get("start_xyz_m") or [None, None])[1])
            flight["hitter_side"] = side
            flight["hitter"] = _player_on(entry, side)
    return result


def match_documents(portal: Path | None, match_id: str) -> list[Path]:
    if portal is None or not (portal / "data").is_dir():
        return []
    return sorted(
        p for p in (portal / "data").glob("*.json") if match_id in p.name and attempt_number(p.name)
    )


def read_ledger(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def decide(
    match_id: str, ledger_path: Path, metadata_path: Path, result: dict, documents: list[Path]
) -> dict:
    sides, conflicts = merge_serve_sides(
        serve_sides_from_documents(documents), serve_sides_from_result(result)
    )
    ledger = read_ledger(ledger_path)
    metadata = metadata_row(match_id, metadata_path)
    policy = identity_policy()
    policy_v2 = policy in ("on", "v3")
    reads_path = ledger_path.parent / "vlm_reads.jsonl"
    records = None
    points_only_boards = False
    # v3 compares the decoded server with the board's dot whenever a fallback may name.
    if (
        policy_v2
        and metadata
        and (
            policy == "v3"
            or not row_order(ledger, parse_sets(metadata["score"]), policy_v2=True)["order"]
        )
        and reads_path.is_file()
    ):
        records = [json.loads(line) for line in reads_path.read_text().splitlines() if line.strip()]
        state_path = ledger_path.parent / "score_state_v1.json"
        if state_path.is_file():
            points_only_boards = bool(json.loads(state_path.read_text()).get("points_only_boards"))
    report = resolve(
        match_id,
        ledger,
        sides,
        metadata,
        policy_v2=policy_v2,
        board_records=records,
        points_only_boards=points_only_boards,
        guards=policy == "v3",
    )
    report["serve_side_conflicts"] = conflicts
    report["inputs"] = {
        "ledger": str(ledger_path),
        "metadata": str(metadata_path),
        "serve_sides": "portal document serve contacts + MATCH_RESULT accepted serve flights",
        "portal_documents": len(documents),
        **({"scoreboard_name_reads": str(reads_path)} if records is not None else {}),
    }
    report["built"] = time.time()
    return report


def run(out: Path, match_id: str, metadata_path: Path, portal: Path | None = None) -> dict:
    """Decide, then write PLAYER_IDENTITY.json, MATCH_RESULT, portal documents and summary."""
    result_path = out / "MATCH_RESULT.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    documents = match_documents(portal, match_id)
    report = decide(match_id, out / "upstream" / match_id / LEDGER, metadata_path, result, documents)
    (out / FILE).write_text(json.dumps(report, indent=1) + "\n")
    if result:
        result_path.write_text(json.dumps(stamp_result(result, report), indent=1) + "\n")
    stamped = stamp_documents(documents, report)
    if portal is not None and (portal / "data").is_dir():
        (portal / "data" / "player_names.json").write_text(json.dumps(report, indent=1) + "\n")
    return {**summary(report), "documents_stamped": stamped}


# --------------------------------------------------------------------------- pooled report


def pool(run_dirs: list[Path], metadata_path: Path) -> dict:
    """Read-only identity over published matches (``ARCHIVE_RUN/MATCH`` trees)."""
    matches = []
    for run_dir in run_dirs:
        for match in sorted(p for p in run_dir.iterdir() if p.is_dir()):
            ledger = match / "upstream" / match.name / LEDGER
            result_path = match / "MATCH_RESULT.json"
            if not ledger.is_file() or not result_path.is_file():
                continue
            documents = match_documents(match / "portal" / "3d", match.name)
            report = decide(
                match.name, ledger, metadata_path, json.loads(result_path.read_text()), documents
            )
            matches.append({"run": run_dir.name, "match_id": match.name, **summary(report)})
    pooled = Counter()
    for match in matches:
        for key in (
            "attempts",
            *SOURCES,
            "evidence_rule_disagreements",
            "set_conflict_attempts",
            "server_named",
        ):
            pooled[key] += match["counts"][key]
    total = pooled["attempts"]
    return {
        "schema": f"{SCHEMA}_pool",
        "runs": [str(r) for r in run_dirs],
        "matches": matches,
        "matches_named": sum(m["status"] == "named" for m in matches),
        "pooled": {
            **dict(pooled),
            **{f"{s}_share": round(pooled[s] / total, 4) if total else None for s in SOURCES},
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, help="match output directory (writes outputs)")
    parser.add_argument("--match-id")
    parser.add_argument(
        "--portal", type=Path, help="staged portal to stamp (default OUT/portal/3d)"
    )
    parser.add_argument("--pool", type=Path, nargs="+", help="published run dirs (read-only)")
    parser.add_argument("--report", type=Path, help="pooled report path")
    parser.add_argument("--metadata", type=Path, help="matches.csv (default: shared metadata)")
    args = parser.parse_args(argv)
    from scripts.shared_data import repository_root, resolve_shared_root

    metadata = args.metadata or resolve_shared_root(repository_root(), None) / METADATA
    if args.pool:
        report = pool(args.pool, metadata)
        text = json.dumps(report, indent=1) + "\n"
        if args.report:
            args.report.write_text(text)
        print(json.dumps({"matches": len(report["matches"]), **report["pooled"]}, indent=1))
        return 0
    if not args.out or not args.match_id:
        parser.error("--out and --match-id are required unless --pool is given")
    portal = args.portal or args.out / "portal" / "3d"
    print(json.dumps(run(args.out, args.match_id, metadata, portal), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
