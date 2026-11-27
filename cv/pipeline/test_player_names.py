import csv
import json

from cv.pipeline import player_names as names

MATCH = "wta_2023_580_f_226_aryna_sabalenka_elena_rybakina"
METADATA = {
    "match_key": MATCH,
    "winner_name": "Aryna Sabalenka",
    "loser_name": "Elena Rybakina",
    "score": "4-6 6-3 6-4",
}
# Second set after a 6-4 first set (10 games: 5 end changes), so play starts swapped.
SET2 = {"set_number": "2", "completed_sets": "6-4"}


def ledger_rows():
    """Row 1 (Rybakina) serves game 1 of set 2, row 2 game 2, and so on; four points each."""
    rows = []
    pt = 0
    for games_1, games_2, server in ((0, 0, 1), (1, 0, 2), (1, 1, 1), (2, 1, 2)):
        for points in ("0", "15", "30", "40"):
            pt += 1
            rows.append(
                {
                    "pt": str(pt),
                    "server": str(server),
                    **SET2,
                    "games_1": str(games_1),
                    "games_2": str(games_2),
                    "points_1": points,
                    "points_2": "0",
                    "score_confidence": "1.0",
                    "point_index": str(pt),
                }
            )
    return rows


def serve_sides(rows, row1_near_at_start=True):
    """Who served from which side, under the real end changes of the match."""
    counts = names.changeover_counts(rows)
    sides = {}
    for row in rows:
        row1_near = row1_near_at_start != bool(counts[int(row["pt"])] % 2)
        sides[int(row["pt"])] = "near" if (row["server"] == "1") == row1_near else "far"
    return sides


def test_display_labels():
    assert names.display_label("Aryna Sabalenka") == "Sab."
    assert names.display_label("Elena Rybakina") == "Rybakina"
    assert names.display_label("Alex de Minaur") == "De Minaur"
    assert names.display_label("Felix Auger-Aliassime") == "Aug-Ali."
    assert names.display_label("Giovanni Mpetshi Perricard") == "Mpetshi"
    assert names.display_label("Alejandro Davidovich Fokina") == "Dav."
    assert names.display_label(None) is None
    assert names.display_labels(("Serena Williams", "Venus Williams")) == (
        "S. Williams",
        "V. Williams",
    )


def test_changeover_counts_follow_itf_rule():
    rows = ledger_rows()
    counts = names.changeover_counts(rows)
    # 6-4 first set = 5 changes; then after game 1 of set 2, then after game 3.
    assert [counts[p] for p in (1, 5, 9, 13)] == [5, 6, 6, 7]
    tiebreak = {
        "pt": "99",
        "server": "1",
        "set_number": "1",
        "games_1": "6",
        "games_2": "6",
        "points_1": "4",
        "points_2": "3",
        "completed_sets": "",
    }
    # Twelve games (6 changes) plus one change after the first six tiebreak points.
    assert names.changeover_counts([tiebreak])[99] == 7


def test_row_order_from_metadata_score():
    rows = [dict(r, set_number="1", completed_sets="") for r in ledger_rows()]
    # Row 1 reaching 2 games and row 2 one game fits either order in set 1 (4-6 / 6-4)...
    assert names.row_order(rows, names.parse_sets("4-6 6-3 6-4"))["order"] is None
    # ...but a completed first set read 6-4 on the board says row 1 lost the match.
    report = names.row_order(ledger_rows(), names.parse_sets("4-6 6-3 6-4"))
    assert report["order"] == "row1_loser"
    assert names.parse_sets("6-3 6-7(5) 6-4") == [(6, 3), (6, 7), (6, 4)]


def test_resolve_names_follow_ends_changes():
    rows = ledger_rows()
    sides = serve_sides(rows)
    del sides[3]
    report = names.resolve(MATCH, rows, sides, METADATA)
    assert report["status"] == "named"
    assert report["row_names"] == {"1": "Elena Rybakina", "2": "Aryna Sabalenka"}
    first, after_change = report["attempts"]["1"], report["attempts"]["5"]
    # Five changes before set 2: Rybakina (row 1, near at the start) is far in game 1.
    assert (first["near"], first["far"], first["server"]) == (
        "Aryna Sabalenka",
        "Elena Rybakina",
        "Elena Rybakina",
    )
    assert (after_change["near"], after_change["far"]) == ("Elena Rybakina", "Aryna Sabalenka")
    assert first["source"] == "direct" and first["near_label"] == "Sab."
    assert report["attempts"]["3"]["source"] == "propagated"
    assert report["counts"]["direct"] == 15 and report["counts"]["propagated"] == 1


def test_disagreement_and_abstentions():
    rows = ledger_rows()
    sides = serve_sides(rows)
    sides[2] = "far" if sides[2] == "near" else "near"
    rows[9] = {**rows[9], "server": "", "games_1": "", "point_index": "x"}
    rows[4] = {**rows[4], "server": "", "games_1": "", "point_index": "y"}
    report = names.resolve(MATCH, rows, sides, METADATA)
    assert report["status"] == "named"
    two = report["attempts"]["2"]
    assert (two["source"], two["disagreement"]) == ("propagated", True)
    assert two["near"] == report["attempts"]["1"]["near"]
    assert two["confidence"] == report["attempts"]["1"]["confidence"] / 2
    assert report["counts"]["evidence_rule_disagreements"] == 1
    # Attempt 10 sits between two scored attempts of one game: rules and server carry over.
    ten = report["attempts"]["10"]
    assert (ten["placed_by"], ten["source"], ten["server"]) == (
        "scored_neighbours",
        "propagated",
        "Elena Rybakina",
    )
    # Attempt 5 opens game 2 after a change: its neighbours' counts differ, so it stays null.
    assert report["attempts"]["5"]["source"] == "unresolved"


def test_unresolved_without_metadata_or_side_votes():
    rows = ledger_rows()
    report = names.resolve(MATCH, rows, serve_sides(rows), None)
    assert report["status"] == "unresolved"
    assert report["counts"]["unresolved"] == len(rows)
    report = names.resolve(MATCH, rows, {}, METADATA)
    assert report["status"] == "unresolved"
    assert "serve sides" in report["failures"][0]


def test_run_writes_identity_into_outputs(tmp_path):
    rows = ledger_rows()
    out = tmp_path / "out"
    ledger = out / "upstream" / MATCH / names.LEDGER
    ledger.parent.mkdir(parents=True)
    with ledger.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = tmp_path / "matches.csv"
    with metadata.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(METADATA))
        writer.writeheader()
        writer.writerow(METADATA)
    sides = serve_sides(rows)
    data = out / "portal" / "3d" / "data"
    data.mkdir(parents=True)
    for pt in range(1, 17):
        doc = {
            "players": {"names": {"near": None, "far": None}},
            "contacts": [{"phase": "serve", "side": sides[pt]}, {"phase": "rally", "side": "far"}],
        }
        (data / f"automatic_s6_{MATCH}__pt{pt:04d}.json").write_text(json.dumps(doc))
    (data / f"automatic_s6_{MATCH}__pt0001__component_0.json").write_text(
        json.dumps({"players": {"names": {"near": None, "far": None}}})
    )
    flight = {"role": "return", "start_xyz_m": [4.0, 23.0, 1.0]}
    (out / "MATCH_RESULT.json").write_text(
        json.dumps({"attempts": [{"key": f"{MATCH}__pt0001", "accepted_flights": [flight]}]})
    )
    summary = names.run(out, MATCH, metadata, out / "portal" / "3d")
    assert summary["status"] == "named"
    assert summary["documents_stamped"] == 17
    assert summary["counts"]["direct"] == 16
    component = json.loads((data / f"automatic_s6_{MATCH}__pt0001__component_0.json").read_text())
    assert component["players"]["names"] == {"near": "Aryna Sabalenka", "far": "Elena Rybakina"}
    assert component["players"]["labels"] == {"near": "Sab.", "far": "Rybakina"}
    document = json.loads((data / f"automatic_s6_{MATCH}__pt0001.json").read_text())
    assert [c["player"] for c in document["contacts"]] == ["Elena Rybakina", "Elena Rybakina"]
    result = json.loads((out / "MATCH_RESULT.json").read_text())
    attempt = result["attempts"][0]
    assert attempt["player_identity"]["server"] == "Elena Rybakina"
    assert attempt["accepted_flights"][0]["hitter"] == "Elena Rybakina"
    assert result["player_identity"]["counts"]["direct"] == 16
    assert (out / names.FILE).is_file() and (data / "player_names.json").is_file()


def test_metadata_tiebreak_length_sets_the_following_set():
    assert names.tiebreak_lengths("7-6(5) 3-6 7-6(10)") == {1: 12, 3: 22}
    row = {
        "pt": "1",
        "server": "1",
        "set_number": "2",
        "games_1": "0",
        "games_2": "0",
        "points_1": "0",
        "points_2": "0",
        "completed_sets": "7-6",
    }
    seen = {
        **row,
        "pt": "0",
        "set_number": "1",
        "games_1": "6",
        "games_2": "6",
        "points_1": "4",
        "points_2": "5",
        "completed_sets": "",
    }
    # Seen up to 4-5 (9 points: one change inside). The metadata says 7-5: 12 points, still one
    # change inside, because the change after point 12 is the set-end change. A 7-6(10) tiebreak
    # is 22 points: three changes inside.
    assert names.changeover_counts([seen, row])[1] == 7 + 1
    assert names.changeover_counts([seen, row], {1: 12})[1] == 7 + 1
    assert names.changeover_counts([seen, row], {1: 22})[1] == 7 + 3


def test_v2_serverless_score_still_places_ends(monkeypatch):
    rows = ledger_rows()
    sides = serve_sides(rows)
    rows[4]["server"] = ""
    legacy = names.resolve(MATCH, rows, sides, METADATA, policy_v2=False)
    result = names.resolve(MATCH, rows, sides, METADATA, policy_v2=True)
    e = result["attempts"]["5"]
    assert legacy["attempts"]["5"]["near"] is None
    assert e["near"] == "Elena Rybakina"
    assert e["server"] is None and e["server_side"] is None
    assert e["source"] == "propagated"
    monkeypatch.setenv(names.ENV_V2, "off")
    assert names.resolve(MATCH, rows, sides, METADATA) == legacy
    monkeypatch.delenv(names.ENV_V2, raising=False)
    assert names.resolve(MATCH, rows, sides, METADATA)["policy"] == "player_identity_v3"


def test_v2_regular_score_is_not_a_tiebreak():
    row = dict(ledger_rows()[0], games_1="7", games_2="5", points_1="30", points_2="0")
    assert names.changeover_counts([row], policy_v2=True)[1] == 11
    assert names.changeover_counts([row], policy_v2=False)[1] == 16


def board_reads(first="SABALENKA", second="RYBAKINA", n=12):
    return [
        {
            "raw": {
                "present": True,
                "rows": [{"name": first, "values": ["0"]}, {"name": second, "values": ["0"]}],
            }
        }
        for _ in range(n)
    ]


def test_v2_board_names_anchor_unsettled_score_order():
    rows = [dict(r, set_number="1", completed_sets="") for r in ledger_rows()]
    sides = serve_sides(rows)
    assert names.resolve(MATCH, rows, sides, METADATA, policy_v2=False)["status"] == "unresolved"
    result = names.resolve(
        MATCH,
        rows,
        sides,
        METADATA,
        policy_v2=True,
        board_records=board_reads("RYBAKINA", "SABALENKA"),
    )
    assert result["row_anchor"]["source"] == "scoreboard_names"
    assert result["attempts"]["1"]["near"] == "Elena Rybakina"
    assert result["row_names"] == {"1": "Elena Rybakina", "2": "Aryna Sabalenka"}


def test_v2_name_anchor_abstains_on_sparse_ambiguous_and_conflicting_reads():
    assert (
        names.scoreboard_row_anchor(board_reads(n=9), ("Aryna Sabalenka", "Elena Rybakina"))[
            "order"
        ]
        is None
    )
    assert (
        names.scoreboard_row_anchor(
            board_reads("WILLIAMS", "WILLIAMS"), ("Serena Williams", "Venus Williams")
        )["order"]
        is None
    )
    ambiguous = board_reads() + board_reads("RYBAKINA", "SABALENKA", 3)
    assert (
        names.scoreboard_row_anchor(ambiguous, ("Aryna Sabalenka", "Elena Rybakina"))["order"]
        is None
    )
    conflicting = names.resolve(
        MATCH,
        ledger_rows(),
        serve_sides(ledger_rows()),
        METADATA,
        policy_v2=True,
        board_records=board_reads(),
    )
    assert conflicting["row_names"] is None
    assert conflicting["row_anchor"]["source"] == "scoreboard_name_score_conflict"
    assert (
        names.scoreboard_row_anchor(
            board_reads("I. SWIATEK", "GARCIA"), ("Iga Świątek", "Caroline Garcia")
        )["order"]
        == "row1_winner"
    )


def test_v2_set_anchor_recovers_only_supported_sets():
    rows1 = ledger_rows()
    rows2 = [
        dict(
            r,
            pt=str(int(r["pt"]) + 16),
            set_number="3",
            completed_sets="6-4;3-6",
            point_index=str(int(r["pt"]) + 16),
        )
        for r in ledger_rows()
    ]
    rows = rows1 + rows2
    sides = serve_sides(rows)
    for row in rows2:
        pt = int(row["pt"])
        sides[pt] = "far" if sides[pt] == "near" else "near"
    old = names.resolve(MATCH, rows, sides, METADATA, policy_v2=False)
    assert old["status"] == "unresolved"
    result = names.resolve(MATCH, rows, sides, METADATA, policy_v2=True)
    assert result["status"] == "named"
    assert result["attempts"]["1"]["side_anchor_scope"] == "set"
    assert result["counts"]["direct"] == 32
    assert result["set_side_anchors"]["2"]["start"] != result["set_side_anchors"]["3"]["start"]
    # Six repeated attempts from one game cannot establish a local set anchor.
    same_game = [dict(r, games_1="0", games_2="0") for r in rows]
    weak = names.resolve(MATCH, same_game, sides, METADATA, policy_v2=True)
    assert not weak["set_side_anchors"]


def test_v2_name_anchor_uses_decoder_eligible_rows():
    invalid = board_reads(n=90)
    for record in invalid:
        for row in record["raw"]["rows"]:
            row["values"] = []
    valid = board_reads("RYBAKINA", "SABALENKA", 10)
    anchor = names.scoreboard_row_anchor(invalid + valid, ("Aryna Sabalenka", "Elena Rybakina"))
    assert anchor["order"] == "row1_loser"
    assert anchor["paired_reads"] == 10
    rows = ledger_rows()
    rows[0]["server"] = " 1 "
    assert names.placements(rows)[1]["server_row"] == 1


def test_point_server_row_turns_tiebreak_game_server_into_point_server():
    row = {"server": "1", "games_1": "6", "games_2": "6", "points_1": "0", "points_2": "0"}
    servers = []
    for played in range(6):
        row = {**row, "points_1": str(played), "points_2": "0"}
        servers.append(names.point_server_row(row, tiebreak_server=True))
    assert servers == [1, 2, 2, 1, 1, 2]
    assert names.point_server_row({**row, "points_1": "1"}) == 1  # published reading
    assert names.point_server_row({**row, "games_1": "5", "points_1": "1"}, True) == 1
    assert names.point_server_row({"server": ""}, True) is None


def test_row_violates_rejects_scores_outside_the_metadata_match():
    final = names.parse_sets(METADATA["score"])  # winner first: 4-6 6-3 6-4
    row = {**SET2, "games_1": "3", "games_2": "2"}  # row 1 (Rybakina) won the first set 6-4
    assert not names.row_violates(row, final, "row1_loser")
    assert names.row_violates(row, final, "row1_winner")
    assert names.row_violates({**row, "games_1": "7"}, final, "row1_loser")
    assert names.row_violates({**row, "set_number": "4"}, final, "row1_loser")


def _reads(marks):
    """One board picture per second, with the serving dot on ``marks[t]``."""
    return [
        {
            "i": t,
            "raw": {
                "present": True,
                "rows": [
                    {"name": "RYBAKINA", "values": ["4", "0"], "points": "0"},
                    {"name": "SABALENKA", "values": ["6", "0"], "points": "0"},
                ],
                "serving_row": mark,
            },
        }
        for t, mark in enumerate(marks)
    ]


def test_server_indicator_agreement_compares_ledger_server_with_board_dot():
    rows = ledger_rows()
    for index, row in enumerate(rows):
        row["rally_t_start"] = str(10 * index + 1)
    marks = [int(rows[min(t // 10, len(rows) - 1)]["server"]) for t in range(10 * len(rows))]
    agreement = names.server_indicator_agreement(rows, _reads(marks))
    assert agreement["compared"] == len(rows) and agreement["agreement"] == 1.0
    stale = [3 - m for m in marks]
    flipped = names.server_indicator_agreement(rows, _reads(stale))
    assert flipped["agreement"] == 0.0
    assert flipped["attempts"][1] is False


def test_v3_withholds_set_anchors_when_board_dot_contradicts_the_server():
    set2 = ledger_rows()
    set3 = [
        {**row, "pt": str(int(row["pt"]) + 16), "point_index": str(int(row["pt"]) + 16),
         "set_number": "3", "completed_sets": "6-4;3-6"}
        for row in set2
    ]  # fmt: skip
    rows = set2 + set3
    for index, row in enumerate(rows):
        row["rally_t_start"] = str(10 * index + 1)
    # The two sets' serves disagree on the start bit, so only set-local anchors can name.
    sides = {**serve_sides(rows[:16]), **serve_sides(rows[16:], row1_near_at_start=False)}
    sides = {pt: side for pt, side in sides.items() if pt <= 16 or pt > 16}
    good = [int(rows[min(t // 10, len(rows) - 1)]["server"]) for t in range(10 * len(rows))]
    v2 = names.resolve(MATCH, rows, sides, METADATA, policy_v2=True, board_records=_reads(good))
    assert v2["side_anchor"]["row1_near_at_match_start"] is None and v2["set_side_anchors"]
    trusted = names.resolve(
        MATCH, rows, sides, METADATA, policy_v2=True, guards=True, board_records=_reads(good)
    )
    assert trusted["server_indicator"]["trusted"] and trusted["set_side_anchors"]
    stale = [3 - mark for mark in good]
    report = names.resolve(
        MATCH, rows, sides, METADATA, policy_v2=True, guards=True, board_records=_reads(stale)
    )
    assert report["server_indicator"]["trusted"] is False
    assert report["set_side_anchors"] == {}
    assert all(entry["near"] is None for entry in report["attempts"].values())
