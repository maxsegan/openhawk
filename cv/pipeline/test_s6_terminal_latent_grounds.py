import pytest

from cv.pipeline import s6_terminal_latent_grounds as tlg


def test_latent_frames_take_grounds_after_the_last_supplied_up_to_the_second():
    assert tlg.latent_frames([], [40.0]) == [40.0]
    assert tlg.latent_frames([], [40.0, 60.0]) == [40.0, 60.0]
    assert tlg.latent_frames([20.0], [20.4, 41.0]) == [41.0]


def test_latent_frames_refuse_dead_ball_continuation_and_early_or_missing_impacts():
    # a third ground is past the point's terminal (second bounce)
    assert tlg.latent_frames([20.0], [20.4, 41.0, 55.0]) == []
    assert tlg.latent_frames([20.0, 41.0], [20.1, 41.2, 55.0]) == []
    # an extra impact that is not after the last supplied bounce
    assert tlg.latent_frames([30.0], [30.0, 29.0]) == []
    # nothing extra, or fewer modelled than supplied
    assert tlg.latent_frames([20.0], [20.0]) == []
    assert tlg.latent_frames([20.0, 41.0], [20.0]) == []


def test_mark_only_opts_in_ball_track_terminals():
    ending = {"kind": "last_visible_sample", "partial_flight": True}
    assert tlg.mark(ending, "off") is ending
    marked = tlg.mark(ending, "on")
    assert marked == {**ending, tlg.RECEIPT_FIELD: tlg.VERSION} and tlg.applies(marked)
    for kind in ("net_stop", "dead_ball"):
        assert not tlg.applies(tlg.mark({"kind": kind}, "on"))
    assert tlg.mark(None, "on") is None
    with pytest.raises(ValueError):
        tlg.mark(ending, "yes")


def _row(latent):
    return {
        "start_frame": 10.0,
        "end_frame": 40.0,
        tlg.RECEIPT_FIELD: {"version": tlg.VERSION, "latent_frames": latent},
    }


def test_track_witness_needs_the_receipt_and_followed_pictures_after_the_latent_ground():
    good = [{"frame": f, "error_px": 4.0} for f in range(10, 41)]
    assert tlg.track_witness(_row([30.0]), good, 30.2)["pictures_after"] == 10
    # no receipt, or not a latent ground of the row
    assert tlg.track_witness({"start_frame": 10.0, "end_frame": 40.0}, good, 30.0) is None
    assert tlg.track_witness(_row([30.0]), good, 25.0) is None
    # too few pictures after it, or the track does not follow the fit
    assert tlg.track_witness(_row([39.0]), good, 39.0) is None
    bad = [{"frame": f, "error_px": 4.0 if f <= 30 else 40.0} for f in range(10, 41)]
    assert tlg.track_witness(_row([30.0]), bad, 30.0) is None


def test_terminal_latent_grounds_is_on_in_the_pipeline_policy_and_reaches_the_search():
    from cv.pipeline import s6_labeled_stage as stage

    assert stage.PIPELINE_COMPONENT_POLICY[tlg.POLICY_FIELD] == "on"
    assert stage.shared_settings({tlg.POLICY_FIELD: "on"})[tlg.POLICY_FIELD] == "on"
    assert tlg.POLICY_FIELD not in stage.shared_settings({})
