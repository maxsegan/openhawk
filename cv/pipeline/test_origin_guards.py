import numpy as np
import pytest

from cv.pipeline import origin_guards as og
from cv.pipeline.fit_only_bounce_rules import DetectorRecord

GATES = {"bounce_rays_agree": True, "flight_reprojection_supported": True}


def split_result(child_checks=None, child_accepted=True, child_start=(4.0, 0.5, 2.8)):
    """One component-split attempt whose slot 0 is a split-fallback child."""
    child = {"start_frame": 10.0, "end_frame": 30.0, "start_xyz": list(child_start)}
    parent = {"start_frame": 10.0, "end_frame": 30.0, "start_xyz": [4.0, 3.0, 1.0]}
    return {
        "verdict": {
            "flights": [
                {
                    "start_frame": 10.0,
                    "end_frame": 30.0,
                    "accepted": True,
                    "split_fallback": True,
                    "component_index": 0,
                    "local_flight_index": 0,
                    "original_flight_index": 0,
                }
            ]
        },
        "component_results": [
            {"component_index": 0, "result": {"measurement": {"dense_flights": [parent]}}}
        ],
        "split_fallback": {
            "records": [
                {
                    "component_index": 0,
                    "local_flight_index": 0,
                    "original_flight_index": 0,
                    "result": {
                        "verdict": {
                            "flights": [
                                {
                                    "accepted": child_accepted,
                                    "checks": GATES if child_checks is None else child_checks,
                                    "reprojection_rms_px": 3.0,
                                }
                            ]
                        },
                        "measurement": {"dense_flights": [child]},
                    },
                }
            ]
        },
    }


def published(start_xyz=(4.0, 0.5, 2.8), **extra):
    return {
        "role": "serve",
        "start_frame": 10.0,
        "end_frame": 30.0,
        "start_xyz_m": list(start_xyz),
        "split_fallback": True,
        "confirmed": True,
        "validation": {"ok": True, "reasons": [], "tags": []},
        **extra,
    }


def test_split_child_with_own_gates_and_state_passes():
    decision = og.split_fallback_decision(split_result(), published())
    assert decision["fail"] is False
    assert decision["measures"]["published_is_child_state"] is True


@pytest.mark.parametrize(
    "result, flight",
    [
        (split_result(child_checks={**GATES, "flight_reprojection_supported": False}), published()),
        (split_result(child_checks={**GATES, "bounce_rays_agree": False}), published()),
        (split_result(child_accepted=False), published()),
        # the component's rejected joint fit published under the child's verdict
        (split_result(), published(start_xyz=(4.0, 3.0, 1.0))),
    ],
)
def test_split_child_failing_its_own_check_or_state_fails(result, flight):
    decision = og.split_fallback_decision(result, flight)
    assert decision["fail"] is True
    assert decision["reasons"] == [og.SPLIT_REASON]


def test_split_slot_without_child_record_fails_and_non_split_is_skipped():
    result = split_result()
    result["split_fallback"]["records"] = []
    assert og.split_fallback_decision(result, published())["fail"] is True
    assert og.split_fallback_decision(result, published(split_fallback=False)) is None


def detector(p_contact, p_bounce, records=()):
    """One clip ``pt0001`` with class probabilities at frames 99-101 and contact records."""
    probs = np.zeros((3, 4))
    probs[:, 1], probs[:, 2] = p_contact, p_bounce
    probs[:, 0] = 1 - probs[:, 1] - probs[:, 2]
    emissions = [
        {
            "clip": "m__pt0001",
            "event_type": "contact",
            "frame": f,
            "abstain": status != "emitted",
            "model_abstain": status == "model_abstain",
        }
        for f, status in records
    ]
    predictions = {
        "clips": np.array(["pt0001"] * 3),
        "frames": np.array([99, 100, 101]),
        "probabilities": probs,
    }
    return DetectorRecord(emissions, predictions)


def low(reach_reasons=(), role="mid_rally", tags=("low_launch",)):
    return {
        "role": role,
        "start_frame": 100.0,
        "end_frame": 130.0,
        "start_xyz_m": [3.0, 2.0, 0.03],
        "confirmed": True,
        "validation": {"ok": True, "reasons": [], "tags": list(tags)},
        "post_fit_checks": {
            "checks": {
                "hitter_reach": {
                    "status": "fail" if reach_reasons else "pass",
                    "reasons": list(reach_reasons),
                }
            }
        },
    }


def test_low_start_with_contact_record_and_player_in_reach_is_kept():
    d = detector(0.9, 0.01, records=[(100.0, "model_abstain")])
    assert og.ground_start_decision(low(), d, "pt0001")["fail"] is False


def test_low_start_bounce_typed_fails_even_with_a_contact_record():
    d = detector(0.1, 0.85, records=[(100.0, "model_abstain")])
    assert og.ground_start_decision(low(), d, "pt0001")["reasons"] == ["start_bounce_typed"]


def test_low_start_without_detector_contact_fails():
    # e.g. a beam contact witnessed only by an audio onset
    assert og.ground_start_decision(low(), detector(0.05, 0.01), "pt0001")["reasons"] == [
        "start_no_detector_contact"
    ]
    # a contact probability at the witness level counts as evidence
    assert og.ground_start_decision(low(), detector(0.3, 0.01), "pt0001")["fail"] is False


def test_low_start_out_of_reach_fails():
    d = detector(0.95, 0.0, records=[(100.0, "emitted")])
    decision = og.ground_start_decision(low(reach_reasons=["out_of_reach"]), d, "pt0001")
    assert decision["reasons"] == ["start_out_of_reach"]


def test_serves_and_untagged_starts_are_not_checked():
    d = detector(0.0, 0.9)
    assert og.ground_start_decision(low(role="serve"), d, "pt0001") is None
    assert og.ground_start_decision(low(tags=()), d, "pt0001") is None


def test_apply_annotate_records_and_demote_moves_to_best_effort():
    d = detector(0.05, 0.01)
    flights = [low()]
    tally = og.apply({}, flights, ground="annotate", detector=d, clip="pt0001")
    assert flights[0]["confirmed"] is True and flights[0]["origin_guards"]["demote"] is False
    assert tally == {"ground_start:fail": 1}
    flights = [low()]
    tally = og.apply({}, flights, ground="demote", detector=d, clip="pt0001")
    assert flights[0]["confirmed"] is False
    assert flights[0]["validation"]["reasons"] == ["start_no_detector_contact"]
    assert tally == {"ground_start:fail": 1, "demoted": 1}


def test_switches_default_off_and_reject_unknown_values():
    assert og.split_mode({}) == "off" and og.ground_mode({}) == "off"
    assert og.split_mode({og.SPLIT_SWITCH: "demote"}) == "demote"
    with pytest.raises(ValueError):
        og.ground_mode({og.GROUND_SWITCH: "on"})


def latent_result(end=251.0, window=(1, 251), latent=(246.6,)):
    receipt = {"version": "terminal_latent_grounds_v1", "latent_frames": list(latent)}
    return {
        "source_plan": {"original_native_window": list(window)},
        "verdict": {
            "flights": [
                {"start_frame": 180.0, "end_frame": 221.0, "accepted": True},
                {
                    "start_frame": 221.0,
                    "end_frame": end,
                    "accepted": True,
                    "latent_terminal_grounds": receipt,
                },
            ]
        },
    }


def test_latent_window_end_guard_demotes_only_window_end_latent_terminals():
    # Ends within one frame of the window end with a latent ground: fails (the dead-ball shape).
    for end in (251.0, 250.0):
        flights = [
            {"start_frame": 180.0, "end_frame": 221.0, "confirmed": True},
            {"start_frame": 221.0, "end_frame": end, "confirmed": True},
        ]
        tally = og.apply(latent_result(end=end), flights, latent="demote")
        assert flights[0]["confirmed"] is True and "origin_guards" not in flights[0]
        assert flights[1]["confirmed"] is False
        assert flights[1]["validation"]["reasons"] == ["latent_terminal_at_window_end"]
        assert tally == {"latent_window_end:fail": 1, "demoted": 1}
    # Earlier end, no latent ground, or no window: kept.
    flight = {"start_frame": 221.0, "end_frame": 249.5, "confirmed": True}
    og.apply(latent_result(end=249.5), [flight], latent="demote")
    assert flight["confirmed"] is True and flight["origin_guards"]["demote"] is False
    for result in (latent_result(latent=()), {**latent_result(), "source_plan": {}}):
        flight = {"start_frame": 221.0, "end_frame": 251.0, "confirmed": True}
        assert og.apply(result, [flight], latent="demote") == {}
        assert flight["confirmed"] is True
    # A trimmed record is matched to its verdict row by the end before the trim.
    flight = {"start_frame": 221.0, "end_frame": 240.0, "confirmed": True}
    flight["trim"] = {"end_frame_before": 251.0}
    og.apply(latent_result(), [flight], latent="annotate")
    assert flight["confirmed"] is True and flight["origin_guards"]["reasons"] == [
        "latent_terminal_at_window_end"
    ]
    assert og.latent_mode({}) == "off"
