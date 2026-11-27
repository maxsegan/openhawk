"""A failed-component split-fallback slot publishes the split child's fit, not the parent's."""

from cv.pipeline import (
    best_effort_tier,
    catastrophic_catcher,
    flight_validation,
    post_fit_checks,
    product_runner,
    s6_emitted_states,
)


def _dense(start, end, end_y, bounces):
    return {
        "start_frame": start,
        "end_frame": end,
        "start_xyz": [1.0, -2.0, 1.9],
        "end_xyz": [3.0, end_y, 0.5],
        "positions": [[1.0, -2.0, 1.9], [2.0, 10.0, 1.0], [3.0, end_y, 0.5]],
        "velocities": [[1.0, 20.0, 1.0], [1.0, 20.0, -1.0], [1.0, 18.0, 0.0]],
        "bounces": [{"frame": f, "x": [1.5, y, 0.0325]} for f, y in bounces],
        "net_hits": [],
    }


def _result():
    parent_first = _dense(256.0, 324.9, 17.4, [])
    # The component scene's rejected joint fit: an extra bounce behind the far baseline.
    parent_rejected = _dense(324.9, 430.0, 26.8, [(380.0, 2.6), (429.8, 26.8)])
    child = _dense(324.9, 430.0, 24.7, [(380.0, 2.3)])
    child_row = {
        "flight_index": 0,
        "start_frame": 324.9,
        "end_frame": 430.0,
        "accepted": True,
        "failures": [],
        "role": "interior_contact_flight",
    }
    return {
        "component_results": [
            {
                "component_index": 2,
                "result": {
                    "verdict": {
                        "flights": [
                            {
                                "flight_index": 0,
                                "start_frame": 256.0,
                                "end_frame": 324.9,
                                "accepted": True,
                                "failures": [],
                            },
                            {
                                "flight_index": 1,
                                "start_frame": 324.9,
                                "end_frame": 430.0,
                                "accepted": False,
                                "failures": [
                                    "bounce_count_timing",
                                    "directional_windows_supported",
                                ],
                            },
                        ]
                    },
                    "measurement": {"dense_flights": [parent_first, parent_rejected]},
                },
            }
        ],
        "split_fallback": {
            "records": [
                {
                    "component_index": 2,
                    "local_flight_index": 1,
                    "original_flight_index": 3,
                    "result": {
                        "verdict": {"flights": [child_row]},
                        "measurement": {"dense_flights": [child]},
                    },
                }
            ]
        },
        "verdict": {
            "flights": [
                {
                    "flight_index": 0,
                    "start_frame": 256.0,
                    "end_frame": 324.9,
                    "accepted": True,
                    "failures": [],
                    "component_index": 2,
                    "local_flight_index": 0,
                    "original_flight_index": 2,
                    "emitted": True,
                },
                child_row
                | {
                    "component_index": 2,
                    "local_flight_index": 1,
                    "original_flight_index": 3,
                    "split_fallback": True,
                    "emitted": True,
                },
            ]
        },
    }


def test_split_slot_resolves_child_state():
    result = _result()
    states = s6_emitted_states.dense_states(result)
    first, split = result["verdict"]["flights"]
    assert s6_emitted_states.emitted_state(first, states)["end_xyz"][1] == 17.4
    assert s6_emitted_states.emitted_state(split, states)["end_xyz"][1] == 24.7
    assert s6_emitted_states.emitted_by_start(result)[325]["end_xyz"][1] == 24.7


def test_published_flight_carries_child_geometry():
    flights = product_runner.attempt_flights(_result())
    assert [f["end_xyz_m"][1] for f in flights] == [17.4, 24.7]
    assert flights[1]["bounces_xyz_m"] == [[1.5, 2.3, 0.0325]]
    assert flights[1]["split_fallback"] is True and "split_fallback" not in flights[0]


def test_consumers_read_child_geometry():
    result = _result()
    assert flight_validation._dense(result)[325]["end_xyz"][1] == 24.7
    assert best_effort_tier.dense_by_slot(result)[3]["end_xyz"][1] == 24.7
    point = post_fit_checks.point_inputs(result)
    split = next(f for f in point["flights"] if abs(f["start_frame"] - 324.9) < 0.5)
    assert len(split["dense"]["bounces"]) == 1


def test_catcher_reads_published_verdict_and_bounces():
    document = catastrophic_catcher.result_document(_result())
    row = next(f for f in document["per_flight"]["flights"] if abs(f["start_frame"] - 324.9) < 0.5)
    assert row["accepted"] and row["failures"] == []
    assert all(abs(b["frame"] - 429.8) > 0.5 for b in document["bounces"])
