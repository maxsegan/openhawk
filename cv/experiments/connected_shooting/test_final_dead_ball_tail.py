import pytest

from cv.experiments.connected_shooting import agent_whole_point_search as search

EVENTS = [
    {"event_type": "contact", "frame": 757.5},
    {"event_type": "bounce", "frame": 801.5},
    {"event_type": "bounce", "frame": 840.0},
]


def test_off_keeps_every_row(monkeypatch):
    monkeypatch.delenv(search.FINAL_DEAD_BALL_TAIL_ENV, raising=False)
    assert search.final_dead_ball_cutoff(EVENTS, 757.5, 904.0, 50.0) is None


def test_cutoff_keeps_the_labelled_second_bounce_wing(monkeypatch):
    monkeypatch.setenv(search.FINAL_DEAD_BALL_TAIL_ENV, "exclude")
    assert search.final_dead_ball_cutoff(EVENTS, 757.5, 904.0, 50.0) == 846.0
    assert search.final_dead_ball_cutoff(EVENTS[:2], 757.5, 904.0, 25.0) == 805.5


def test_net_hit_bounds_a_net_ending(monkeypatch):
    monkeypatch.setenv(search.FINAL_DEAD_BALL_TAIL_ENV, "exclude")
    events = [
        {"event_type": "contact", "frame": 1041.0},
        {"event_type": "net_hit", "frame": 1060.0},
    ]
    assert search.final_dead_ball_cutoff(events, 1041.0, 1100.0, 50.0) == 1066.0


def test_no_ending_impact_is_untouched(monkeypatch):
    monkeypatch.setenv(search.FINAL_DEAD_BALL_TAIL_ENV, "exclude")
    assert search.final_dead_ball_cutoff(EVENTS[:1], 757.5, 904.0, 50.0) is None
    monkeypatch.setenv(search.FINAL_DEAD_BALL_TAIL_ENV, "on")
    with pytest.raises(ValueError):
        search.final_dead_ball_cutoff(EVENTS, 757.5, 904.0, 50.0)
