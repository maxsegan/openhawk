from cv.pipeline import complete_point_strict as strict
from cv.pipeline import terminal_evidence as te


def _samples(frames, error=2.0, px=lambda f: (900.0, 500.0)):
    return [
        {"frame": float(f), "owner": list(px(f)), "predicted": list(px(f)), "error_px": error}
        for f in frames
    ]


def _view(**over):
    view = {
        "fps": 25.0,
        "receipt_kind": "last_visible_sample",
        "start_frame": 0.0,
        "end_frame": 40.0,
        "start_xyz": [5.0, 0.5, 1.0],
        "dense": [[float(f), 5.0, 0.5 + 0.6 * f, 1.0] for f in range(41)],
        "bounces": [],
        "witnesses": [],
        "latent_frames": [],
        "samples": _samples(range(1, 41)),
    }
    view.update(over)
    return view


def test_arms_switch():
    assert te.arms({}) == frozenset()
    assert te.arms({te.SWITCH: "on"}) == frozenset(te.ARMS)
    assert "post_second_bounce" in te.ARMS
    assert te.arms({te.SWITCH: "fit_bounces,ledger"}) == {"fit_bounces", "ledger"}


def test_supported_out_bounce_and_unsupported_tail():
    out = {"frame": 30.0, "xyz": [5.0, 25.5, 0.03]}
    found = te.adjudicate(_view(bounces=[out]), frozenset({"fit_bounces"}))
    assert found["kind"] == "out_bounce" and found["bounces"][0]["support"] == "samples"
    # Bounce at the last sample: no observation after it.
    late = te.adjudicate(
        _view(bounces=[{"frame": 40.0, "xyz": [5.0, 25.5, 0.03]}]), frozenset({"fit_bounces"})
    )
    assert late["kind"] is None


def test_second_bounce_and_backward_flight():
    b = [{"frame": 20.0, "xyz": [5.0, 18.0, 0.03]}, {"frame": 32.0, "xyz": [5.0, 22.0, 0.03]}]
    assert te.fit_bounces(_view(bounces=b))["kind"] == "second_bounce"
    # A "flight" from the far baseline that lands further back is not a shot.
    back = _view(start_xyz=[5.0, 24.0, 1.0], bounces=[{"frame": 30.0, "xyz": [5.0, 30.0, 0.03]}])
    assert te.fit_bounces(back) is None


def test_picture_exit_and_net_plane():
    def px(f):
        return (1600.0 + 8.0 * f, 600.0)  # reaches x=1920 at f=40

    exit_view = _view(
        samples=_samples(range(30, 41), px=px),
        dense=[[float(f), 5.0 + 0.1 * f, 0.5 + 0.6 * f, 1.0] for f in range(41)],
    )
    assert te.picture_exit(exit_view)["edge"] == "right"
    read = {
        "status": "read",
        "frames": 30,
        "candidate_frames": 30,
        "continuation_frames_after_3": 0,
    }
    dense = [[float(f), 5.0, 11.885 - 0.3 * (40 - f), 0.7] for f in range(41)]
    net = _view(dense=dense, post_read=read)
    assert te.net_plane(net)["kind"] == "net"
    high = _view(dense=[[float(f), 5.0, 11.885 - 0.3 * (40 - f), 1.2] for f in range(41)])
    assert te.net_plane(high) is None


def test_net_plane_is_endpoint_local():
    read = {
        "status": "read",
        "frames": 30,
        "candidate_frames": 30,
        "continuation_frames_after_3": 0,
    }
    dense = [[float(f), 5.0, 11.885 - 0.3 * (40 - f), 0.7] for f in range(41)]
    # No read after the end: no net evidence.
    assert te.net_plane_reason(_view(dense=dense))[1] == "net_no_post_read"
    # The ball is seen going on past the net.
    went_on = {**read, "continuation_frames_after_3": 12}
    assert te.net_plane_reason(_view(dense=dense, post_read=went_on))[1] == "net_ball_went_on"
    # The fitted end is extrapolated well past the last sample (0.4 s at 25 fps).
    early = _view(dense=dense, post_read=read, samples=_samples(range(1, 31)))
    assert te.net_plane_reason(early)[1] in ("net_end_unobserved", "net_last_sample_far")
    # Outside the net's span (beyond the posts).
    wide = [[f, -6.0, y, z] for f, _, y, z in dense]
    assert te.net_plane_reason(_view(dense=wide, post_read=read))[1] == "net_outside_span"
    # Camera-covered frames no detector read are not absence (v3): abstain.
    blind = {**read, "candidate_frames": 3}
    assert te.net_plane_reason(_view(dense=dense, post_read=blind))[1] == "net_post_read_uncovered"
    old = {k: v for k, v in read.items() if k != "candidate_frames"}
    assert te.net_plane_reason(_view(dense=dense, post_read=old))[1] == "net_post_read_unversioned"


def test_receipts_are_versioned():
    found = te.adjudicate(_view(), frozenset({"fit_bounces"}))
    assert found["schema"] == "terminal_evidence_v3"
    assert found["params"]["net_max_gap_s"] == te.NET_MAX_GAP_S


def test_ledger_guard_and_winner():
    out = {"frame": 30.0, "xyz": [5.0, 25.5, 0.03]}
    arms = frozenset({"fit_bounces", "ledger"})
    assert te.adjudicate(_view(bounces=[out]), arms, "far")["kind"] == "out_bounce"
    rejected = te.adjudicate(_view(bounces=[out]), arms, "near")
    assert rejected["kind"] is None and rejected["reason"] == "ledger_conflict"
    rows = [
        {
            "point_index": "1",
            "score_source": "score_grammar_v1",
            "games_1": "0",
            "games_2": "0",
            "points_1": "0",
            "points_2": "0",
        },
        {
            "point_index": "2",
            "score_source": "score_grammar_v1",
            "games_1": "0",
            "games_2": "0",
            "points_1": "0",
            "points_2": "15",
        },
    ]
    assert te.winner_by_point(rows) == {"1": 2}
    assert te.winner_side(2, 1, "near") == "far"


def test_strict_off_by_default(monkeypatch):
    monkeypatch.delenv(te.SWITCH, raising=False)
    assert strict._evidence_arms(None) == frozenset()


def test_post_second_bounce_needs_a_bracketed_read():
    first = {"frame": 20.0, "xyz": [5.0, 18.0, 0.03]}
    read = {"status": "read", "bracketed": True, "ref_frame": 20.0, "next_ground_s": 0.6}
    found = te.post_second_bounce(_view(bounces=[first], post_second=read))
    assert found["kind"] == "second_bounce" and found["frame"] == 35.0
    assert (
        te.post_second_bounce(_view(bounces=[first], post_second={**read, "bracketed": False}))
        is None
    )
    assert te.post_second_bounce(_view(bounces=[first])) is None
    out = {"frame": 20.0, "xyz": [5.0, 25.5, 0.03]}
    assert te.post_second_bounce(_view(bounces=[out], post_second=read)) is None


def test_receipts_report_post_read_coverage():
    dense = [[float(f), 5.0, 11.885 - 0.3 * (40 - f), 0.7] for f in range(41)]
    blind = {"schema": "terminal_post_read_v3", "status": "read", "frames": 20,
             "candidate_frames": 2, "continuation_frames_after_3": 0}  # fmt: skip
    found = te.adjudicate(_view(dense=dense, post_read=blind), frozenset({"net_plane"}))
    assert found["kind"] is None and found["net_reason"] == "net_post_read_uncovered"
    assert found["post_reads"]["post_read"]["coverage_flag"] is True
    # with_post_reads: no camera, no reads (the net arm then abstains).
    assert te.with_post_reads(_view(), None, {}, 1.0, frozenset({"net_plane"})) == _view()
