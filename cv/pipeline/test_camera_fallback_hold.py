"""camera_fallback_hold: switch parsing, the share rule and the in-place demotion."""

import numpy as np
import pytest

from cv.pipeline import camera_fallback_hold as hold


def test_threshold_parsing():
    assert hold.threshold({}) is None
    assert hold.threshold({hold.SWITCH: "off"}) is None
    assert hold.threshold({hold.SWITCH: "0.5"}) == 0.5
    for bad in ("0", "1.5", "nan", "yes"):
        with pytest.raises(ValueError):
            hold.threshold({hold.SWITCH: bad})


def test_share_counts_fallback_prefixes_only(tmp_path):
    sources = ["direct"] * 3 + ["shared_net_fallback", "intrinsic_fallback+anchor_static_fallback"]
    path = tmp_path / hold.POINT_CAMERA_FILE
    np.savez(path, source=np.asarray(sources))
    record = hold.upstream_record(tmp_path)
    assert (record["points"], record["fallback_points"], record["share"]) == (5, 2, 0.4)
    assert hold.upstream_record(tmp_path / "missing")["share"] is None


def test_decide_is_strictly_above_and_never_holds_without_cameras():
    record = {"points": 10, "fallback_points": 5, "share": 0.5}
    assert not hold.decide(record, 0.5)["held"]
    assert hold.decide(record, 0.49)["held"]
    assert not hold.decide(record, None)["held"]
    assert not hold.decide({"share": None}, 0.1)["held"]


def test_hold_flights_demotes_in_place_and_keeps_rows():
    flights = [
        {"confirmed": True},
        {"confirmed": False, "validation": {"ok": False, "reasons": ["x"]}},
    ]
    off = hold.hold_flights(flights, {"held": False})
    assert (
        off["demoted"] == 0 and flights[0]["confirmed"] and "camera_fallback_hold" not in flights[0]
    )
    decision = hold.decide({"points": 2, "fallback_points": 2, "share": 1.0}, 0.5)
    tally = hold.hold_flights(flights, decision)
    assert tally == {"flights": 2, "demoted": 1}
    assert len(flights) == 2 and not any(f["confirmed"] for f in flights)
    assert all(f["camera_fallback_hold"]["demote"] for f in flights)
    assert flights[0]["validation"]["reasons"] == [hold.REASON]
    assert flights[1]["validation"]["reasons"] == ["x", hold.REASON]
    assert flights[1]["camera_fallback_hold"]["was_confirmed"] is False


def test_product_runner_counts_hold_as_demotion():
    from cv.pipeline import product_runner

    flight = {"camera_fallback_hold": {"demote": True, "reasons": [hold.REASON]}}
    assert product_runner._demoted(flight)
    assert product_runner._demotion_reasons(flight) == [hold.REASON]
