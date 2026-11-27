from cv.experiments.connected_shooting import ending_witnesses
from cv.pipeline import point_context
from copy import deepcopy


def _context(*, winner="server", ending=None, serve=None):
    winner_likelihoods = {"server": 0.9, "receiver": 0.025, "unknown": 0.075}
    if winner == "receiver":
        winner_likelihoods = {"server": 0.025, "receiver": 0.9, "unknown": 0.075}
    if winner == "unknown":
        winner_likelihoods = {"server": 0.0, "receiver": 0.0, "unknown": 1.0}
    return {
        "schema": point_context.SCHEMA,
        "automatic": True,
        "match_id": "match",
        "point_id": "pt0001",
        "serve_ordinal": serve or {"first": 0.25, "second": 0.25, "fault": 0.25, "let": 0.25},
        "ending_kind": ending
        or {"out": 0.25, "second_bounce": 0.25, "net": 0.25, "fov_exit": 0.25},
        "winner": winner,
        "winner_likelihoods": winner_likelihoods,
        "evidence_receipts": {
            "scoreboard": {},
            "segment_adjacency": {},
            "audio_call": {},
            "shipped_ending": {},
        },
        "abstentions": ["audio_call"],
        "provenance": {"human_derived_inputs": []},
    }


def _events(count):
    return [{"event_type": "contact", "frame": 10.0 + index * 20} for index in range(count)]


def test_score_winner_favors_in_unreturned_when_last_hitter_won():
    witness = ending_witnesses.build(_context(winner="server"), _events(3))
    assert witness["last_hitter_role"] == "server"
    assert witness["last_ball_in_likelihoods"]["in"] > 0.8
    assert (
        witness["ending_likelihoods"]["second_bounce"]
        > witness["ending_likelihoods"]["first_bounce_out"]
    )


def test_score_winner_favors_out_or_net_when_last_hitter_lost():
    witness = ending_witnesses.build(_context(winner="receiver"), _events(3))
    assert witness["last_ball_in_likelihoods"]["out_or_net"] > 0.8
    assert (
        witness["ending_likelihoods"]["first_bounce_out"]
        > witness["ending_likelihoods"]["second_bounce"]
    )


def test_same_side_restart_softly_favors_terminal_serve_error():
    context = _context(
        winner="unknown",
        serve={"first": 0.05, "second": 0.05, "fault": 0.72, "let": 0.18},
    )
    witness = ending_witnesses.build(context, _events(1))
    assert witness["same_side_serve_restart_used"] is True
    assert (
        witness["ending_likelihoods"]["first_bounce_out"]
        > witness["ending_likelihoods"]["second_bounce"]
    )


def test_invalid_or_human_context_abstains_and_never_gates():
    context = _context()
    context["evidence_receipts"]["scoreboard"]["human_derived"] = True
    receipt = ending_witnesses.score(context, _events(1), "terminal_bounce")
    assert receipt["penalty"] == 0.0
    assert receipt["hard_gate"] is False
    assert receipt["witness"]["available"] is False


def test_penalty_is_bounded_and_fit_score_can_override_context():
    context = _context(ending={"out": 0.97, "second_bounce": 0.01, "net": 0.01, "fov_exit": 0.01})
    receipt = ending_witnesses.score(context, _events(3), "second_bounce")
    assert 0.0 < receipt["penalty"] <= ending_witnesses.MAXIMUM_LOG_PENALTY


def _original_events(count=2):
    events = [row | {"status": "confirmed"} for row in _events(count)]
    events[0]["phase"] = "serve"
    return events


def test_full_source_hitter_does_not_change_with_component_or_branch_contacts():
    original = _original_events()
    bound = ending_witnesses.bind_full_source(_context(winner="receiver"), original)
    # A local one-contact component would incorrectly call its hitter the server.
    witness = ending_witnesses.build(bound, [original[-1]])
    assert witness["last_hitter_role"] == "receiver"
    assert witness["last_ball_in_likelihoods"]["in"] > 0.8
    assert original == _original_events()
    penalty = ending_witnesses.score(bound, [original[-1]], "second_bounce")["penalty"]
    assert penalty == 0.0


def test_full_source_context_does_not_trust_mutated_inventory_or_precomputed_witness():
    bound = ending_witnesses.bind_full_source(_context(), _original_events())
    for field in ("original_events", "prior", "witness"):
        changed = deepcopy(bound)
        if field == "original_events":
            changed[field].pop()
        elif field == "prior":
            changed[field]["winner_likelihoods"] = {"server": 0, "receiver": 1, "unknown": 0}
        else:
            changed[field]["last_hitter_role"] = "server"
        scored = ending_witnesses.score(changed, _events(1), "second_bounce")
        assert scored["penalty"] == 0.0
        assert scored["witness"]["available"] is False


def test_changed_final_contact_cannot_borrow_original_last_hitter_identity():
    original = _original_events()
    bound = ending_witnesses.bind_full_source(_context(), original)
    scored = ending_witnesses.score(bound, original[:1], "second_bounce")
    assert scored["penalty"] == 0.0
    assert scored["witness"]["abstention_reason"] == "hypothesis_changes_original_final_contact"


def test_unresolved_contact_or_undeclared_serve_cannot_supply_full_source_parity():
    for events in (_events(2), _original_events()):
        if "status" in events[-1]:
            events[-1]["occurrence_status"] = "uncertain"
        bound = ending_witnesses.bind_full_source(_context(), events)
        assert ending_witnesses.build(bound, _events(1))["available"] is False
