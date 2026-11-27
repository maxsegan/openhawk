import pytest

from cv.pipeline import complete_point_strict as strict


def _flight(index, role="mid_rally", start=None, end=None, fit="whole", accepted=True):
    start_xyz = start or [5.0, 2.0 + index, 1.0]
    return {
        "index": index,
        "role": role,
        "accepted": accepted,
        "start_frame": 10.0 * index,
        "end_frame": 10.0 * (index + 1),
        "fit": fit,
        "start_xyz": start_xyz,
        "end_xyz": end or [5.0, 3.0 + index, 1.0],
    }


def _chain(**overrides):
    flights = [_flight(0, "serve", start=[6.0, 24.3, 2.8]), _flight(1), _flight(2, "final")]
    return {
        "flights": flights,
        "terminal": "out_bounce",
        "complete_original_source": True,
        **overrides,
    }


def test_serve_to_out_bounce_in_one_fit_is_complete():
    verdict = strict.strict_complete_point(_chain())
    assert verdict["complete"] and verdict["reasons"] == []
    assert all(g["metres"] == 0.0 and g["same_fit"] for g in verdict["gaps"])


def test_groundstroke_named_serve_is_missing_serve():
    chain = _chain()
    chain["flights"][0]["start_xyz"] = [6.0, -0.5, 0.96]
    assert strict.strict_complete_point(chain)["primary"] == "missing_serve"
    chain["flights"][0]["start_xyz"] = [6.0, 17.0, 2.9]  # high, but mid-court
    assert strict.strict_complete_point(chain)["primary"] == "missing_serve"


def test_frame_joined_pieces_are_not_one_fit():
    chain = _chain()
    chain["flights"][2]["fit"] = "component_1"
    verdict = strict.strict_complete_point(chain)
    assert verdict["primary"] == "separate_pieces" and "chain_gap" not in verdict["reasons"]
    assert verdict["separate_pieces_class"] == "joint_frame_joined"


def test_separate_pieces_classes():
    def classify(edit) -> str | None:
        chain = _chain()
        chain["flights"][2]["fit"] = "component_1"
        edit(chain["flights"])
        return strict.strict_complete_point(chain)["separate_pieces_class"]

    last = len(_chain()["flights"]) - 1

    def unaccept(*indices):
        return lambda flights: [flights[i].update(accepted=False) for i in indices]

    def gap(flights):
        flights[2]["start_frame"] = float(flights[1]["end_frame"]) + 3

    assert classify(unaccept(0)) == "member_unaccepted_serve"
    assert classify(unaccept(last)) == "member_unaccepted_terminal_only"
    assert classify(unaccept(1, last)) == "member_unaccepted_interior"
    assert classify(gap) == "joint_real_gap"
    assert strict.strict_complete_point(_chain())["separate_pieces_class"] is None


def test_frame_adjacent_but_spatially_apart_is_a_chain_gap():
    chain = _chain()
    chain["flights"][1]["end_xyz"] = [5.0, 4.0, 1.5]  # 0.5 m from the next start
    assert strict.strict_complete_point(chain)["reasons"] == ["chain_gap"]


def test_each_remaining_reason():
    chain = _chain()
    chain["flights"][1]["accepted"] = False
    assert strict.strict_complete_point(chain)["reasons"] == ["unaccepted_interior_flight"]
    assert strict.strict_complete_point(_chain(ends_at_contact=True))["reasons"] == [
        "contact_ending"
    ]
    assert strict.strict_complete_point(_chain(complete_original_source=False))["reasons"] == [
        "incomplete_source"
    ]
    # Undeclared is never complete (a stitch or adapter that forgets to declare fails).
    assert strict.strict_complete_point(_chain(complete_original_source=None))["reasons"] == [
        "undeclared_source"
    ]
    assert strict.strict_complete_point(_chain(terminal=None))["reasons"] == [
        "no_terminal_evidence"
    ]
    assert strict.strict_complete_point({"flights": []})["primary"] == "no_fit"


def _doc(ending, bounces, end_y, start_y=0.5):
    return {
        "per_flight": {
            "labeled_ending_kind": ending,
            "flights": [{"flight_index": 0, "accepted": True}],
        },
        "contacts": [{"frame": 10.0, "x": 6.0, "y": start_y, "z": 2.9, "status": "fit"}],
        "bounces": [{"segment": "flight_00", "in_court": i} for i in bounces],
        "frames": {
            "frame": [10, 20],
            "x": [6.0, 6.0],
            "y": [start_y, end_y],
            "z": [2.9, 0.1],
            "segment": ["flight_00", "flight_00"],
        },
    }


def test_terminal_evidence_must_agree_with_the_fit():
    assert strict.fitted_terminal(_doc("first_bounce_out", [False], 26.0), 0, 0.5) == "out_bounce"
    assert strict.fitted_terminal(_doc("first_bounce_out", [True], 26.0), 0, 0.5) is None
    assert strict.fitted_terminal(_doc("second_bounce", [True, True], 20.0), 0, 0.5) == (
        "second_bounce"
    )
    # Into the net: the ball stays on the hitter's side (or rests on the net plane).
    assert strict.fitted_terminal(_doc("net_hit", [True], 11.0), 0, 0.5) == "net"
    assert strict.fitted_terminal(_doc("net_hit", [], 11.885), 0, 0.5) == "net"
    # A let: over the cord and on into the box is not a point end.
    assert strict.fitted_terminal(_doc("ground_after_net_hit", [True], 17.0), 0, 0.5) is None


def test_chain_from_documents_reads_one_fit_attempt():
    attempt = {
        "key": "m__pt0001",
        "complete_point": True,
        "accepted_flights": 1,
        "flights": [
            {"index": 0, "role": "serve", "start_frame": 10.0, "end_frame": 20.0, "accepted": True}
        ],
    }
    doc = _doc("first_bounce_out", [True, False], 30.0)
    doc["contacts"][0]["y"] = -0.5
    doc["bounces"] = [{"segment": "flight_00", "in_court": False}]
    chain = strict.chain_from_documents(attempt, {"whole": doc})
    verdict = strict.strict_complete_point(chain)
    assert verdict["complete"], verdict
    assert chain["complete_original_source"] is True
    assert chain["source_basis"] == "whole_source_fit"
    # A fit over fewer flights than the attempt's slots does not declare the source.
    chain = strict.chain_from_documents({**attempt, "slots": 2}, {"whole": doc})
    assert chain["complete_original_source"] is None
    assert strict.strict_complete_point(chain)["primary"] == "undeclared_source"
    # Assembly demoting the flight takes it out of the chain.
    chain = strict.chain_from_documents({**attempt, "accepted_flights": 0}, {"whole": doc})
    assert strict.strict_complete_point(chain)["primary"] == "no_fit"


def test_assembly_demotion_is_booked_on_the_published_flight_not_the_last():
    flights = [
        {"index": i, "role": r, "start_frame": a, "end_frame": b, "accepted": True}
        for i, (r, a, b) in enumerate(
            (("serve", 10.0, 20.0), ("return", 20.0, 30.0), ("final", 30.0, 40.0))
        )
    ]
    attempt = {"key": "m__pt0002", "accepted_flights": 2, "flights": flights}
    doc = {
        "per_flight": {"flights": [{"flight_index": i, "accepted": True} for i in range(3)]},
        "frames": {"frame": [], "x": [], "y": [], "z": [], "segment": []},
    }
    # Count fallback: one flight demoted, booked from the end.
    chain = strict.chain_from_documents(attempt, {"whole": doc})
    assert [f["accepted"] for f in chain["flights"]] == [True, True, False]
    # MATCH_RESULT rows name the interior flight the assembly demoted (by slot, else by start frame).
    published = [
        {"original_flight_index": 0, "start_frame": 10.0, "confirmed": True},
        {"original_flight_index": 1, "start_frame": 20.0, "confirmed": False},
        {"original_flight_index": 2, "start_frame": 30.0, "confirmed": True},
    ]
    chain = strict.chain_from_documents(attempt, {"whole": doc}, published=published)
    assert [f["accepted"] for f in chain["flights"]] == [True, False, True]
    by_start = [dict(r, original_flight_index=None) for r in published]
    chain = strict.chain_from_documents(attempt, {"whole": doc}, published=by_start)
    assert [f["accepted"] for f in chain["flights"]] == [True, False, True]


def _component_result(stitched, declared, retained=(0, 1), slots=2, unresolved=()):
    contract = {
        "original_slot_count": slots,
        "retained_flight_indices": list(retained),
        "unresolved_original_slots": list(unresolved),
        **({"component_stitch": {"member_component_indices": [0, 1]}} if stitched else {}),
        "complete_original_source": declared,
    }
    reconstruction = {"scope": contract, "complete_original_source": declared}
    return {"verdict": {"contact_component_reconstruction": reconstruction}}


def test_raw_results_declare_the_source():
    whole = {"verdict": {"flights": [{}, {}]}}
    assert strict.source_declaration(whole, 2, 2, 0) == (True, "whole_source_fit")
    assert strict.source_declaration(whole, 2, 3, 0)[0] is False
    stitched = _component_result(True, True)
    assert strict.source_declaration(stitched, 2, 2, 0) == (True, "stitched_whole_source")
    # A component, a partial stitch, or a stitch that did not declare: never the source.
    for result in (
        _component_result(False, False),
        _component_result(True, False),
        _component_result(True, True, retained=(0,)),
        _component_result(True, True, unresolved=({"index": 1},)),
    ):
        assert strict.source_declaration(result, 2, 2, 0)[0] is False
    prefix = {"verdict": {"contact_prefix_reconstruction": {"complete_original_source": False}}}
    assert strict.source_declaration(prefix, 1, 1, 0) == (False, "declared_false")


def test_match_counts_separates_attempts_from_scoring_points(tmp_path, monkeypatch):
    """Point 1: a complete fault then a complete rally (complete scoring point); point 2: an
    incomplete deciding attempt; point 3: a double fault (deciding fault, complete point). The
    orphan document of pt0002 (a replaced first fit, unindexed) is never read."""
    import json

    data = tmp_path / "portal" / "3d" / "data"
    data.mkdir(parents=True)
    keys = ["m__pt0001", "m__pt0002", "m__pt0003", "m__pt0004", "m__pt0005"]
    points = [1, 1, 2, 3, 3]
    for key in keys:
        (data / f"automatic_s6_{key}.json").write_text(json.dumps({"key": key}))
    (data / "automatic_s6_m__pt0003__component_0.json").write_text(json.dumps({"orphan": True}))
    entries = [{"key": k, "file": f"automatic_s6_{k}.json"} for k in keys]
    (data / "index.json").write_text(json.dumps({"points": entries}))
    verdicts = {
        "m__pt0001": (True, 1, "net"),
        "m__pt0002": (True, 3, "second_bounce"),
        "m__pt0003": (False, 2, None),
        "m__pt0004": (True, 1, "out_bounce"),
        "m__pt0005": (True, 1, "net"),
    }
    seen = []

    def chain(attempt, documents, **_):
        seen.append(sorted(documents))
        assert all("orphan" not in d for d in documents.values())
        ok, n, terminal = verdicts[attempt["key"]]
        return {"ok": ok, "flights": [{}] * n, "terminal": terminal}

    def verdict(chain):
        return {"complete": chain["ok"], "primary": None if chain["ok"] else "chain_gap",
                "terminal": chain["terminal"]}  # fmt: skip

    monkeypatch.setattr(strict, "chain_from_documents", chain)
    monkeypatch.setattr(strict, "strict_complete_point", verdict)
    outcomes = {
        "attempts": [{"key": k, "clip": k[-6:], "point_index": p} for k, p in zip(keys, points)]
        + [{"key": "m__pt0006", "clip": "pt0006"}]
    }
    verdicts["m__pt0006"] = (False, 0, None)
    counts = strict.match_counts(tmp_path, outcomes, terminal_arms=())
    assert seen[2] == ["whole"]  # the unindexed component document is not read
    assert seen[5] == []  # not in the index: no documents
    assert counts["attempts"] == 6 and counts["complete_attempts"] == 4
    assert counts["single_serve_faults"] == 3
    assert counts["scoring_points"] == 3 and counts["complete_scoring_points"] == 2
    assert counts["complete_scoring_points_decided_by_fault"] == 1
    assert counts["attempts_without_point_index"] == 1


def test_scoring_points_reports_fault_then_rally():
    rows = {
        "a": {"complete": True, "terminal": "net", "flights": [{}]},  # first-serve fault
        "b": {"complete": False, "terminal": None, "flights": [{}] * 4},  # deciding rally
        "c": {"complete": True, "terminal": "second_bounce", "flights": [{}] * 3},
    }
    attempts = [
        {"key": "a", "clip": "pt0001", "point_index": 1},
        {"key": "b", "clip": "pt0002", "point_index": 1},
        {"key": "c", "clip": "pt0003", "point_index": 2},
    ]
    counts = strict.scoring_points(attempts, rows)
    assert counts["complete_scoring_points"] == 1
    assert counts["scoring_points_with_any_complete_attempt"] == 2
    first = counts["points"][0]
    assert first["deciding"] == "b" and first["any_complete"] and not first["complete"]


def test_is_fault_counts_returned_serve_faults():
    """A serve called long by the point-end tag and returned by the receiver is a fault, not a
    point, although its chain has two flights; a two-flight rally without the call is not."""
    from cv.pipeline import point_end_tag

    assert strict.SERVE_FAULT_CALLS == point_end_tag.SERVE_CALLS
    returned = {"complete": True, "flights": [{}, {}], "terminal": "second_bounce"}
    assert strict.is_fault({**returned, "point_end": "serve_long"})
    assert not strict.is_fault(returned)
    assert not strict.is_fault({**returned, "point_end": "serve_long", "complete": False})
    assert strict.is_fault({"complete": True, "flights": [{}], "terminal": "net"})


def test_run_receipt_supplies_post_read_endings_only_when_asked():
    attempt = {
        "key": "m__pt0003",
        "accepted_flights": 1,
        "flights": [
            {"index": 0, "role": "serve", "start_frame": 10.0, "end_frame": 20.0, "accepted": True}
        ],
        "terminal_evidence": {
            "terminal": "second_bounce",
            "receipt": {"arms": ["fit_bounces", "post_second_bounce"], "kind": "second_bounce"},
        },
    }
    doc = _doc("unresolved", [], 20.0)
    doc["contacts"][0]["y"] = -0.5
    doc["per_flight"]["flights"][0].update(start_frame=10.0, end_frame=20.0)
    arms = ("fit_bounces", "picture_exit", "net_plane")
    assert (
        strict.chain_from_documents(attempt, {"whole": doc}, terminal_arms=arms)["terminal"] is None
    )
    # Asked for, but the receipt used an arm (B2) outside the requested set: not taken.
    chain = strict.chain_from_documents(
        attempt, {"whole": doc}, terminal_arms=arms, run_receipt=True
    )
    assert chain["terminal"] is None
    chain = strict.chain_from_documents(
        attempt, {"whole": doc}, terminal_arms=arms + ("post_second_bounce",), run_receipt=True
    )
    assert chain["terminal"] == "second_bounce"
    assert chain["terminal_evidence"]["source"] == "run_receipt"


def test_match_counts_gives_the_ledger_guard_the_receipt_winner(tmp_path, monkeypatch):
    """The ledger guard reads the winner side assemble recorded with its receipt, only when
    the ``ledger`` arm is asked for."""
    import json

    data = tmp_path / "portal" / "3d" / "data"
    data.mkdir(parents=True)
    (data / "index.json").write_text(json.dumps({"points": []}))
    seen = []

    def chain(attempt, documents, *, winner_side=None, **_):
        seen.append(winner_side)
        return {"flights": []}

    monkeypatch.setattr(strict, "chain_from_documents", chain)
    monkeypatch.setattr(
        strict, "strict_complete_point", lambda c: {"complete": False, "primary": "chain_gap"}
    )
    outcomes = {
        "attempts": [
            {"key": "m__pt0001", "clip": "pt0001", "point_index": 1,
             "terminal_evidence": {"winner_side": "far"}},
        ]
    }  # fmt: skip
    strict.match_counts(tmp_path, outcomes, terminal_arms=("fit_bounces", "ledger"))
    strict.match_counts(tmp_path, outcomes, terminal_arms=("fit_bounces",))
    assert seen == ["far", None]


def test_run_receipt_saved_without_ledger_is_guarded_when_ledger_is_asked():
    """A receipt minted without the ``ledger`` guard must not slip an unguarded ending past a
    recount that adds ``ledger``: the guard is applied to the saved ending."""
    attempt = {
        "key": "m__pt0004",
        "accepted_flights": 1,
        "flights": [
            {"index": 0, "role": "serve", "start_frame": 10.0, "end_frame": 20.0, "accepted": True}
        ],
        "terminal_evidence": {
            "terminal": "second_bounce",
            "receipt": {
                "arms": ["fit_bounces", "post_second_bounce"],
                "kind": "second_bounce",
                "hitter_side": "near",
            },
        },
    }
    doc = _doc("unresolved", [], 20.0)
    doc["contacts"][0]["y"] = -0.5
    doc["per_flight"]["flights"][0].update(start_frame=10.0, end_frame=20.0)
    arms = ("fit_bounces", "post_second_bounce", "ledger")

    def run(winner):
        return strict.chain_from_documents(
            attempt, {"whole": doc}, terminal_arms=arms, winner_side=winner, run_receipt=True
        )["terminal"]

    assert run("far") is None  # second bounce by the near hitter, but far won: vetoed
    assert run("near") == "second_bounce"
    assert run(None) == "second_bounce"  # no ledger read: the guard abstains, as in adjudicate
    del attempt["terminal_evidence"]["receipt"]["hitter_side"]
    assert run("far") is None  # hitter from the fitted start (near side)


def test_terminal_arms_string_is_refused(tmp_path):
    # A comma-joined string would become a set of characters and silently turn every arm off.
    with pytest.raises(TypeError):
        strict._evidence_arms("fit_bounces,ledger")
