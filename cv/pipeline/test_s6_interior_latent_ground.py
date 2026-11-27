from cv.pipeline import s6_interior_latent_ground as ilg


def _impact(frame, x, y):
    return {"frame": frame, "x": [x, y]}


def test_one_modelled_ground_across_the_net_is_latent():
    # Struck from the near baseline (y ~ 1), lands deep on the far side.
    assert ilg.latent_frames([], [_impact(20.0, 5.5, 20.0)], 10.0, 40.0, 1.0) == [20.0]


def test_refuses_supplied_bounce_extra_grounds_and_own_side():
    assert ilg.latent_frames([21.0], [_impact(20.0, 5.5, 20.0)], 10.0, 40.0, 1.0) == []
    two = [_impact(20.0, 5.5, 20.0), _impact(30.0, 5.5, 22.0)]
    assert ilg.latent_frames([], two, 10.0, 40.0, 1.0) == []
    # Same side as the hitter, outside the court, or at the span edge.
    assert ilg.latent_frames([], [_impact(20.0, 5.5, 5.0)], 10.0, 40.0, 1.0) == []
    assert ilg.latent_frames([], [_impact(20.0, 5.5, 26.0)], 10.0, 40.0, 1.0) == []
    assert ilg.latent_frames([], [_impact(20.0, 0.0, 20.0)], 10.0, 40.0, 1.0) == []
    assert ilg.latent_frames([], [_impact(40.0, 5.5, 20.0)], 10.0, 40.0, 1.0) == []
    assert ilg.latent_frames([], [_impact(20.0, 5.5, 20.0)], 10.0, 40.0, None) == []


def test_track_witness_needs_both_sides():
    row = {
        "start_frame": 10.0,
        "end_frame": 40.0,
        ilg.RECEIPT_FIELD: {"version": ilg.VERSION, "latent_frames": [20.0]},
    }
    both = [{"frame": f, "error_px": 4.0} for f in (12, 14, 16, 24, 26, 28)]
    assert ilg.track_witness(row, both, 20.2)["pictures_after"] == 3
    after_only = [{"frame": f, "error_px": 4.0} for f in (24, 26, 28, 30)]
    assert ilg.track_witness(row, after_only, 20.0) is None
    noisy = [{"frame": f, "error_px": 30.0 if f < 20 else 4.0} for f in (12, 14, 16, 24, 26, 28)]
    assert ilg.track_witness(row, noisy, 20.0) is None
    assert ilg.track_witness({**row, ilg.RECEIPT_FIELD: None}, both, 20.0) is None
    assert ilg.track_witness(row, both, 30.0) is None


def test_switch_default_off():
    assert ilg.mode({}) == "off" and not ilg.enabled({})
    assert ilg.enabled({ilg.SWITCH: "on"})
