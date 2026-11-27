"""Tests for the endings-by-kind additions to point_ending (dead-ball veto, event ending)."""

from cv.pipeline import point_ending as pe

W, L = pe.COURT_W, pe.COURT_L


def em(kind, frame, x=None, y=None, abstain=False, p=0.9, clip="pt0001"):
    """A slim-cache emission at court metres (x, y)."""
    return {
        "clip": clip,
        "type": kind,
        "frame": frame,
        "abstain": abstain,
        "p": p,
        "cx": None if x is None else x / W,
        "cy": None if y is None else y / L,
        "reliable": x is not None,
    }


def ending(rows, **kw):
    return pe.event_ending(pe.event_rows(rows, "pt0001"), **kw)


def test_out_bounce_ends_and_ignores_dead_ball_strike():
    rows = [
        em("contact", 10, 5.5, 1.0),  # serve from the near end
        em("bounce", 40, 4.0, 15.0),  # in the far deuce box
        em("contact", 60, 5.0, 23.0),  # far return
        em("bounce", 90, 5.0, -1.5),  # out beyond the near baseline
        em("contact", 100, 5.0, 0.0),  # dead-ball strike by the near player
        em("bounce", 130, 5.0, 18.0),
    ]
    e = ending(rows)
    assert (e["call"], e["reason"], e["hitter_side"], e["contact_frame"]) == (
        "out",
        "out_bounce",
        "far",
        60,
    )


def test_unreturned_in_bounce_and_second_bounce():
    serve = [em("contact", 0, 5.5, 1.0), em("bounce", 5, 4.0, 15.0)]
    e = ending(serve + [em("contact", 10, 5.5, 22.0), em("bounce", 30, 3.0, 4.0)])
    assert (e["call"], e["reason"], e["hitter_side"]) == ("in", "unreturned", "far")
    e = ending(
        serve
        + [
            em("contact", 10, 5.5, 22.0),
            em("bounce", 30, 3.0, 4.0),
            em("bounce", 50, 3.0, 1.0),
            em("contact", 70, 5.0, 0.0),
        ]
    )
    assert (e["call"], e["reason"]) == ("in", "second_bounce")


def test_net_and_rally_continues():
    e = ending(
        [em("contact", 10, 5.5, 22.0), em("contact", 12, 5.5, 22.0), em("bounce", 30, 5.0, 16.0)]
    )
    assert (e["call"], e["reason"]) == ("net", "bounce_on_hitter_half")
    # an in bounce followed by a return does not end the point
    assert (
        ending(
            [em("contact", 10, 5.5, 1.0), em("bounce", 30, 5.0, 18.0), em("contact", 50, 5.0, 23.0)]
        )
        is None
    )


def test_low_probability_abstentions_and_unreliable_locations_are_ignored():
    rows = [em("contact", 10, 5.5, 22.0), em("bounce", 30, 3.0, 4.0, abstain=True, p=0.1)]
    assert ending(rows) is None
    rows = [em("contact", 10, 5.5, 22.0), em("bounce", 30)]
    assert ending(rows) is None


def flight(start, end, start_xyz, bounce, role="mid_rally"):
    y0, y1 = start_xyz[1], bounce[1]
    path = [[start_xyz[0], y0 + (y1 - y0) * t / 10, 2.5 - 2.47 * (t / 10) ** 4] for t in range(11)]
    return {
        "role": role,
        "start_frame": start,
        "end_frame": end,
        "start_xyz_m": list(start_xyz),
        "bounces_xyz_m": [list(bounce)],
        "positions_m": path,
        "confirmed": True,
    }


def test_dead_ball_veto_stops_at_a_clear_out_bounce():
    att = {
        "clip": "pt0001",
        "accepted_flights": [
            flight(0, 50, (5.5, 1.0, 2.5), (4.0, 15.0, 0.03), role="serve"),
            flight(50, 100, (5.0, 23.0, 1.0), (5.0, -2.0, 0.03)),  # out by 2 m
            flight(110, 160, (5.0, 0.0, 1.0), (5.0, 18.0, 0.03)),  # dead-ball strike, lands in
        ],
    }
    assert pe.infer(att, extrapolate_terminal=False)["call"] == "in"
    rec = pe.infer(att, extrapolate_terminal=False, dead_ball_veto=True)
    assert (rec["call"], rec["final_start_frame"], rec["dead_ball_flights"]) == ("out", 50.0, 1)
    assert rec["rally_continues"] is False


def test_infer_with_events_uses_a_later_event_ending():
    att = {
        "clip": "pt0001",
        "accepted_flights": [flight(0, 50, (5.5, 1.0, 2.5), (4.0, 15.0, 0.03), role="serve")],
    }
    rows = [
        em("contact", 0, 5.5, 1.0),
        em("bounce", 30, 4.0, 15.0),
        em("contact", 50, 5.0, 23.0),
        em("bounce", 80, 10.3, 5.0),  # 0.7 m wide of the near singles sideline
    ]
    rec = pe.infer_with_events(att, rows)
    assert (rec["source"], rec["call"], rec["hitter_side"], rec["record_call"]) == (
        "event",
        "out",
        "far",
        "in",
    )
    # no later decisive event: the record stands
    rec = pe.infer_with_events(att, rows[:2])
    assert (rec["source"], rec["call"]) == ("record", "in")


def test_switch_modes_and_annotate(monkeypatch):
    monkeypatch.delenv(pe.SWITCH, raising=False)
    assert pe.mode() == "off"
    monkeypatch.setenv(pe.SWITCH, "events")
    assert pe.mode() == "events"
    monkeypatch.setenv(pe.SWITCH, "bogus")
    try:
        pe.mode()
        raise AssertionError("bad mode accepted")
    except ValueError:
        pass
    rows = [
        {
            "clip": "pt0001",
            "accepted_flights": [flight(0, 50, (5.5, 1.0, 2.5), (4.0, 15.0, 0.03), role="serve")],
        },
        {"clip": "pt0002", "accepted_flights": []},
    ]
    tally = pe.annotate(rows, [], "record")
    assert rows[0]["ending"]["source"] == "record" and rows[1]["ending"] is None
    assert tally == {"record:in": 1, "none": 1}
    emissions = [
        em("contact", 0, 5.5, 22.0, clip="m__pt0002"),
        em("bounce", 20, 3.0, 2.0, clip="m__pt0002"),
    ]
    emissions[0]["cy"] = 22.0 / L
    tally = pe.annotate(rows, emissions, "events")
    assert rows[1]["ending"]["source"] == "event"
    assert "point_ending" in pe.document_block("events", tally)


def _attempt(server_side="near", points=("15", "0"), first_impact=1.4, start=1.0):
    return {
        "clip": "pt0001",
        "ledger": {
            "rally_t_start": str(start),
            "first_impact_t": str(first_impact),
            "points_1": points[0],
            "points_2": points[1],
        },
        "player_identity": {"server_side": server_side},
    }


def test_serve_evidence_reads_server_time_and_box_side():
    s = pe.serve_evidence(_attempt(), 25.0)
    assert s["server_side"] == "near" and s["court"] == "ad" and s["lateral_sign"] == -1.0
    assert abs(s["serve_frame"] - 11.0) < 1e-9
    assert (
        pe.serve_evidence(_attempt(server_side="far", points=("40", "AD")), 25.0)["lateral_sign"]
        == 1.0
    )  # 7 points: ad court; a far server serves ad from +x (deuce from -x)
    assert pe.serve_evidence(_attempt(points=("6", "6")), 25.0)["court"] == "deuce"
    missing = pe.serve_evidence({"clip": "pt0001"}, 25.0)
    assert missing["server_side"] is None and missing["serve_frame"] is None


def test_missed_serve_rally_shot_is_not_judged_against_the_service_box():
    # The serve (frame ~11) was not detected; the first detected contact is the far return,
    # whose ball lands deep in the near court (in for a rally shot, out for a serve).
    rows = [em("contact", 40, 5.0, 23.0), em("bounce", 60, 4.0, 2.0)]
    legacy = ending(rows)
    assert (legacy["call"], legacy["reason"]) == ("out", "out_bounce")
    e = ending(rows, serve=pe.serve_evidence(_attempt(), 25.0))
    assert (e["call"], e["reason"], e["contact_role"]) == ("in", "unreturned", "rally")


def test_serve_side_comes_from_evidence_and_wrong_box_is_out():
    attempt = _attempt(points=("0", "0"))  # deuce: a near server serves from +x into far -x
    serve = pe.serve_evidence(attempt, 25.0)
    # A near server's contact ~3 m up projects past the net; the evidence names the hitter.
    contact = em("contact", 12, 6.5, 13.5)
    e = ending([contact, em("bounce", 20, 4.0, 15.0)], serve=serve)
    assert (e["call"], e["hitter_side"], e["contact_role"]) == ("in", "near", "serve")
    e = ending([contact, em("bounce", 20, 7.0, 15.0)], serve=serve)
    assert (e["call"], e["reason"]) == ("out", "out_bounce")  # wrong box
    # No serve time or server: the contact decides nothing.
    assert (
        ending([contact, em("bounce", 20, 4.0, 15.0)], serve={**serve, "server_side": None}) is None
    )
    # The contact's own lateral side contradicting the score abstains.
    assert ending([em("contact", 12, 4.0, 13.5), em("bounce", 20, 4.0, 15.0)], serve=serve) is None
