from copy import deepcopy

import numpy as np
import pytest

from cv.pipeline import fit_only_bounce_rules as rules
from cv.pipeline import product_runner, terminal_net_prefix as prefix


def fixture():
    contact = dict(
        event_type="contact", frame=10.0, status="confirmed", annotation_origin="automatic"
    )
    net = dict(event_type="net_hit", frame=30.0, clip="pt1")
    positions = [[5.0, 2 + 9.885 * min(i, 20) / 20 - max(i - 20, 0) * 0.05, 1.0] for i in range(41)]
    dense = dict(
        start_frame=10.0,
        end_frame=50.0,
        start_xyz=positions[0],
        end_xyz=positions[-1],
        positions=positions,
        net_hits=[dict(frame=30.0, x=[5, 11.885, 0.8], v_out=[0, -1, -1], tape_height_m=0.914)],
        bounces=[dict(frame=45.0, x=[5, 10, 0.0325])],
    )
    flight = dict(confirmed=True, role="final", start_frame=10.0, end_frame=50.0)
    decision = dict(
        demote=True,
        reasons=[rules.UNWITNESSED],
        bounces=[dict(fitted_frame=45.0, reason=rules.UNWITNESSED)],
    )
    detector = rules.DetectorRecord(
        [net], {"clips": [], "frames": [], "probabilities": np.empty((0, 4))}
    )
    score = dict(
        measured=True,
        ending="net",
        implied_winner_row=2,
        score_winner_row=2,
        score_confidence=1.0,
        next_confidence=1.0,
    )
    return (
        flight,
        dense,
        decision,
        dict(
            events=[contact],
            detector=detector,
            clip="pt1",
            score_measures=score,
            observed_frames={11, 12, 13},
        ),
    )


def test_default_off_and_reject_invalid_switch():
    assert not prefix.enabled({})
    assert prefix.enabled({prefix.SWITCH: "on"})
    with pytest.raises(ValueError):
        prefix.enabled({prefix.SWITCH: "yes"})


def test_only_supported_prefix_is_proposed_without_modifying_inputs():
    f, d, decision, kwargs = fixture()
    before = deepcopy((f, d, decision))
    out = prefix.propose(f, d, decision, **kwargs)
    assert out["eligible"] and out["end_frame"] == 30.0
    assert out["removed_bounce_frames"] == [45.0]
    assert (f, d, decision) == before


@pytest.mark.parametrize(
    "change,reason",
    [
        ("score_unknown", "scoreboard_does_not_corroborate_terminal_net"),
        ("score_disagrees", "scoreboard_does_not_corroborate_terminal_net"),
        ("score_uncertain", "scoreboard_does_not_corroborate_terminal_net"),
        ("later_contact", "original_final_contact_unresolved_or_different"),
        ("human_contact", "contact_not_declared_automatic"),
        ("no_observations", "insufficient_pre_net_observations"),
        ("no_net_record", "net_hit_unwitnessed_or_competing_type"),
        ("net_cord", "net_cord_continues_to_opponent"),
        ("bounce_at_net", "bad_bounce_not_strictly_after_net"),
        ("another_reject", "not_otherwise_confirmed_fit_only_demotion"),
    ],
)
def test_absent_or_conflicting_evidence_abstains(change, reason):
    f, d, decision, kwargs = fixture()
    if change == "score_unknown":
        kwargs["score_measures"] = {}
    if change == "score_disagrees":
        kwargs["score_measures"]["score_winner_row"] = 1
    if change == "score_uncertain":
        kwargs["score_measures"]["next_confidence"] = 0.4
    if change == "later_contact":
        kwargs["events"].append(
            dict(event_type="contact", frame=40, status="ambiguous", annotation_origin="automatic")
        )
    if change == "human_contact":
        kwargs["events"][0]["annotation_origin"] = "human"
    if change == "no_observations":
        kwargs["observed_frames"] = {11, 12}
    if change == "no_net_record":
        kwargs["detector"].by_clip.clear()
    if change == "net_cord":
        d["positions"][-1][1] = 15.0
    if change == "bounce_at_net":
        decision["bounces"][0]["fitted_frame"] = 30.0
    if change == "another_reject":
        f["confirmed"] = False
    out = prefix.propose(f, d, decision, **kwargs)
    assert not out["eligible"] and out["abstention_reason"] == reason


def test_native_rules_off_parity_and_on_retains_no_post_net_bounce(monkeypatch):
    _, dense, _, kw = fixture()
    result = dict(
        verdict=dict(
            flights=[
                dict(
                    role="final",
                    start_frame=10.0,
                    end_frame=50.0,
                    accepted=True,
                    flight_index=0,
                    bounce_witness=[],
                )
            ]
        ),
        measurement=dict(
            dense_flights=[dense], native_projection=[dict(frame=i) for i in [11, 12, 13]]
        ),
        source_plan=dict(original_events=kw["events"]),
    )
    score = dict(
        state=dict(confidence=1.0),
        next_state=dict(confidence=1.0),
        last_attempt_of_point=True,
        winner_row=2,
        server_side="near",
        server_row=1,
    )

    def run():
        flights = product_runner.attempt_flights(result)
        flights[0]["confirmed"] = True
        tally = product_runner.apply_fit_only_bounce_rules(
            result, flights, kw["detector"], "pt1", None, score_context=score
        )
        return flights[0], tally

    monkeypatch.delenv(prefix.SWITCH, raising=False)
    off, _ = run()
    assert not off["confirmed"] and "terminal_net_prefix" not in off
    monkeypatch.setenv(prefix.SWITCH, "on")
    on, tally = run()
    assert on["confirmed"] and on["end_frame"] == 30.0
    assert on["bounces_xyz_m"] == [] and on["net_hits"] == 1
    assert on["trim"]["end_frame_before"] == 50.0
    assert not on["fit_only_bounce_rules"]["demote"]
    assert tally["terminal_net_prefix_retained"] == 1
    # A prior trim must not change the identity read by subsequent gates.
    again = product_runner.attempt_flights(result)
    again[0]["confirmed"] = True
    product_runner._trim_record(again[0], dict(end_frame=46.0, reason="earlier_trim"), dense)
    product_runner.apply_fit_only_bounce_rules(
        result, again, kw["detector"], "pt1", None, score_context=score
    )
    assert again[0]["trim"]["end_frame_before"] == 50.0
    dense["velocities"] = [[100.0, 0.0, 0.0]] * len(dense["positions"])
    product_runner.apply_post_fit_checks(result, again, None, score)
    assert not again[0]["confirmed"]
    assert "post_fit_physics:too_fast" in again[0]["validation"]["reasons"]
