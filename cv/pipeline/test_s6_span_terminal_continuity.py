from cv.pipeline import s6_contact_components as components


def _source(rows, fps=25.0):
    return {
        "fps": fps,
        "events": [],
        "owner_ball_labels": [
            {"frame": f, "status": "visible", "x1080": x, "y1080": y} for f, x, y in rows
        ],
    }


# The ball leaves the picture bottom-left at f240; f249 is an object in the next shot.
EXIT_THEN_STRAY = [(228, 481, 692), (229, 450, 703), (230, 419, 716), (231, 386, 732)]
EXIT_THEN_STRAY += [(232, 352, 751), (233, 316, 773), (234, 280, 799), (235, 242, 827)]
EXIT_THEN_STRAY += [(236, 198, 863), (237, 154, 901), (238, 116, 938), (239, 60, 993)]
EXIT_THEN_STRAY += [(240, 9, 1046), (249, 1195, 242)]


def test_off_keeps_last_visible_sample(monkeypatch):
    monkeypatch.delenv("TENNIS_S6_SPAN_TERMINAL_CONTINUITY", raising=False)
    receipt = components._span_terminal(
        _source(EXIT_THEN_STRAY), {"frame": 207.0}, (257.0, "held_camera")
    )
    assert receipt["frame"] == 249.0
    assert "continuous_track_break" not in receipt


def test_on_stops_at_the_continuous_track(monkeypatch):
    monkeypatch.setenv("TENNIS_S6_SPAN_TERMINAL_CONTINUITY", "on")
    receipt = components._span_terminal(
        _source(EXIT_THEN_STRAY), {"frame": 207.0}, (257.0, "held_camera")
    )
    assert receipt["frame"] == 240.0
    assert receipt["continuous_track_break"]["reason"] == "incompatible_native_motion"


def test_on_keeps_a_continuous_track(monkeypatch):
    monkeypatch.setenv("TENNIS_S6_SPAN_TERMINAL_CONTINUITY", "on")
    rows = [(f, 900 + 10 * (f - 230), 500) for f in range(231, 240)]
    receipt = components._span_terminal(_source(rows), {"frame": 230.0}, (245.0, "point_end"))
    assert receipt["frame"] == 239.0
    assert "continuous_track_break" not in receipt


def test_on_keeps_the_legacy_close_for_a_stub(monkeypatch):
    monkeypatch.setenv("TENNIS_S6_SPAN_TERMINAL_CONTINUITY", "on")
    rows = [(f, 900 + 10 * (f - 616), 100 + 30 * (f - 616)) for f in range(617, 624)]
    rows += [(640, 1500, 900)]
    receipt = components._span_terminal(_source(rows), {"frame": 616.5}, (650.0, "held_camera"))
    assert receipt["frame"] == 640.0


def test_on_keeps_the_legacy_close_when_a_labelled_bounce_follows_the_break(monkeypatch):
    monkeypatch.setenv("TENNIS_S6_SPAN_TERMINAL_CONTINUITY", "on")
    source = _source(EXIT_THEN_STRAY)
    source["events"] = [{"event_type": "bounce", "frame": 245.0, "status": "confirmed"}]
    receipt = components._span_terminal(source, {"frame": 207.0}, (257.0, "held_camera"))
    assert receipt["frame"] == 249.0
