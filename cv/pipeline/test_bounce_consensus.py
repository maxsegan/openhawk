import math

import pytest

from cv.pipeline import bounce_consensus as bc


def _result(witness_xy, sigma=0.2, supplied=100.0, bounce_xy=(4.0, 20.0), components=False):
    verdict = {
        "flights": [
            {
                "start_frame": 50.0,
                "accepted": True,
                "bounce_witness": [
                    {
                        "supplied_frame": supplied,
                        "witness_xyz_m": [*witness_xy, 0.0325],
                        "uncertainty_sigma_m": sigma,
                    }
                ],
            }
        ]
    }
    measurement = {
        "dense_flights": [
            {"start_frame": 50.0, "bounces": [{"frame": 99.5, "x": [*bounce_xy, 0.0325]}]}
        ]
    }
    if components:
        return {
            "component_results": [
                {"component_index": 0, "result": {"verdict": verdict, "measurement": measurement}}
            ]
        }
    return {"verdict": verdict, "measurement": measurement}


def _flight(bounce_xy=(4.0, 20.0)):
    return {"start_frame": 50.0, "end_frame": 140.0, "bounces_xyz_m": [[*bounce_xy, 0.0325]]}


def test_mode_default_off_and_rejects_unknown():
    assert bc.mode({}) == "off"
    assert bc.mode({bc.SWITCH: "Publish"}) == "publish"
    with pytest.raises(ValueError):
        bc.mode({bc.SWITCH: "on"})


@pytest.mark.parametrize("components", [False, True])
def test_publish_moves_bounce_to_consensus_and_keeps_fit(components):
    flight = _flight()
    assert bc.pair_result(_result((4.0, 21.0), components=components), [flight]) == 1
    tally = bc.apply([flight], publish=True)
    assert tally == {"flights": 1, "bounces": 1, "published": 1}
    # one paired first bounce on the far half: the self-calibration removes the whole
    # witness-minus-fit offset (+1 m deeper), so the consensus is the fit itself
    assert flight["bounce_consensus"]["selfcal_offset_m"] == [1.0]
    assert flight["bounces_xyz_m"][0] == pytest.approx([4.0, 20.0, 0.0325])
    assert flight["bounces_fit_xyz_m"] == [[4.0, 20.0, 0.0325]]
    assert "_bounce_witness" not in flight


def test_consensus_weights_witness_by_sigma_after_offset():
    # two flights on the far half: offsets +0.2 and +0.6 -> median 0.4
    a, b = _flight((4.0, 20.0)), _flight((6.0, 18.0))
    bc.pair_result(_result((4.0, 20.2)), [a])
    bc.pair_result(_result((6.5, 18.6), sigma=0.3, bounce_xy=(6.0, 18.0)), [b])
    bc.apply([a, b], publish=False)
    offset = 0.4
    w = bc.S_FIT_M**2 / (bc.S_FIT_M**2 + 0.3**2)
    expect = [w * 6.5 + (1 - w) * 6.0, w * (18.6 - offset) + (1 - w) * 18.0]
    assert b["bounce_consensus"]["bounces_xy_m"][0] == pytest.approx(expect, abs=1e-4)
    assert b["bounce_consensus"]["witness_weight"][0] == pytest.approx(w, abs=1e-4)
    # annotate leaves the published bounce alone
    assert b["bounces_xyz_m"] == [[6.0, 18.0, 0.0325]] and "bounces_fit_xyz_m" not in b


def test_near_half_offset_is_signed_towards_the_net():
    flight = _flight((4.0, 3.0))
    # the witness is 0.3 m nearer the net on the near half: away from the net is -y here
    bc.pair_result(_result((4.0, 3.3), bounce_xy=(4.0, 3.0)), [flight])
    bc.apply([flight], publish=True)
    assert flight["bounce_consensus"]["selfcal_offset_m"] == [pytest.approx(-0.3)]
    assert flight["bounces_xyz_m"][0][1] == pytest.approx(3.0)


def test_unpaired_bounce_is_untouched():
    flight = _flight()
    # witness 10 frames away from the fitted bounce: no pair
    assert bc.pair_result(_result((4.0, 21.0), supplied=110.0), [flight]) == 0
    assert bc.apply([flight], publish=True) == {"flights": 0, "bounces": 0, "published": 0}
    assert flight["bounces_xyz_m"] == [[4.0, 20.0, 0.0325]]
    assert "bounce_consensus" not in flight


def test_after_point_end_flights_do_not_set_the_offset():
    good, late = _flight((4.0, 20.0)), _flight((4.0, 20.0))
    late["after_point_end"] = True
    bc.pair_result(_result((4.0, 20.2)), [good])
    bc.pair_result(_result((4.0, 25.0)), [late])
    bc.apply([good, late], publish=False)
    assert late["bounce_consensus"]["selfcal_offset_m"] == [pytest.approx(0.2)]
    assert math.isfinite(late["bounce_consensus"]["bounces_xy_m"][0][1])


def test_split_child_pairs_its_own_witness_and_state():
    # the component rejected its joint fit (witness and bounce elsewhere); the split child that
    # refit the slot is the emitted row and carries the published bounce
    rejected = _result((7.0, 24.0), bounce_xy=(6.0, 23.0), components=True)
    child = _result((4.0, 21.0))
    rejected["verdict"] = {
        "flights": [
            {**child["verdict"]["flights"][0], "split_fallback": True, "component_index": 0}
        ]
    }
    rejected["split_fallback"] = {
        "records": [
            {
                "component_index": 0,
                "local_flight_index": 0,
                "result": {"verdict": child["verdict"], "measurement": child["measurement"]},
            }
        ]
    }
    flight = _flight()
    assert bc.pair_result(rejected, [flight]) == 1
    assert flight["_bounce_witness"][0]["witness_xy_m"] == [4.0, 21.0]
    # without the child (no emitted split row) the published bounce has no fitted match
    rejected.pop("split_fallback")
    rejected["verdict"] = {"flights": []}
    assert bc.pair_result(rejected, [_flight()]) == 0
