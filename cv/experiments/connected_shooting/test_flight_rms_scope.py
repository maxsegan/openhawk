import pytest

from cv.experiments.connected_shooting import per_flight_acceptance as acceptance


def _row(after_pictures):
    scopes = {"in_flight": {"training": {"pictures": 23, "rms_px": 6.3}}, "after_flight": {}}
    if after_pictures:
        scopes["after_flight"] = {"training": {"pictures": after_pictures, "rms_px": 40.6}}
    return {"projection_scope_diagnostics": {"scopes": scopes}}


def test_off_keeps_the_legacy_gate(monkeypatch):
    monkeypatch.delenv(acceptance.FLIGHT_RMS_SCOPE_ENV, raising=False)
    assert acceptance._in_flight_gate_rms(_row(69)) is None


def test_in_flight_scores_only_the_flight_rows(monkeypatch):
    monkeypatch.setenv(acceptance.FLIGHT_RMS_SCOPE_ENV, "in_flight")
    assert acceptance._in_flight_gate_rms(_row(69)) == 6.3
    assert acceptance._in_flight_gate_rms(_row(0)) is None


def test_unknown_mode_raises(monkeypatch):
    monkeypatch.setenv(acceptance.FLIGHT_RMS_SCOPE_ENV, "after")
    with pytest.raises(ValueError):
        acceptance._in_flight_gate_rms(_row(69))
