import pytest

from cv.experiments.connected_shooting import per_flight_acceptance as pfa


def rows(errors, start=100):
    return [
        {"frame": float(start + k), "error_px": float(e), "split": "training"}
        for k, e in enumerate(errors)
    ]


def test_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv(pfa.OFF_MODEL_RUNS_ENV, raising=False)
    assert pfa.off_model_trim_enabled() is False
    monkeypatch.setenv(pfa.OFF_MODEL_RUNS_ENV, "trim")
    assert pfa.off_model_trim_enabled() is True
    monkeypatch.setenv(pfa.OFF_MODEL_RUNS_ENV, "loose")
    with pytest.raises(ValueError):
        pfa.off_model_trim_enabled()


def test_a_flight_on_its_model_has_nothing_to_trim():
    assert pfa.off_model_trim(rows([3.0] * 30), 100, 129) is None


def test_a_short_lock_next_to_the_contact_is_left_out_of_the_gate():
    errors = [210.0, 230.0, 240.0] + [4.0] * 27
    trim = pfa.off_model_trim(rows(errors), 100, 129)
    assert trim["applied"] is True
    assert trim["frames"] == [100.0, 101.0, 102.0]
    assert trim["trimmed_rms_px"] == pytest.approx(4.0)
    assert trim["legacy_rms_px"] > 60


def test_rows_off_by_less_than_the_floor_are_kept():
    errors = [35.0] * 3 + [4.0] * 27
    assert pfa.off_model_trim(rows(errors), 100, 129) is None


def test_a_model_that_misses_many_rows_is_not_trimmed():
    errors = [120.0] * 8 + [4.0] * 22
    trim = pfa.off_model_trim(rows(errors), 100, 129)
    assert trim["applied"] is False
    assert trim["reason"] == "too_many_off_model_rows"


def test_a_short_flight_is_not_trimmed():
    errors = [150.0] + [3.0] * 8
    trim = pfa.off_model_trim(rows(errors), 100, 108)
    assert trim["applied"] is False


def test_kept_rows_must_reach_both_ends_of_the_flight():
    # the kept rows stop short of the flight's last third: its end is witnessed only off the model
    trim = pfa.off_model_trim(rows([3.0] * 24) + rows([300.0] * 3, start=127), 100, 135)
    assert trim["applied"] is False
    assert trim["reason"] == "kept_rows_do_not_span_the_flight"
