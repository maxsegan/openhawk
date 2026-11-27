"""Default-off ending repairs in point_ending (ending-repair-20261120): net band (Arm N), continuation merge (Arm C)."""

import numpy as np
import pytest

from cv.pipeline import point_ending as pe
from cv.pipeline.net_geometry import NET_Y


def _event_rec(dy: float, call: str = "in") -> dict:
    return {"source": "event", "call": call, "call_source": "event_unreturned", "hitter_side": "near",
            "landing_xy_m": [5.0, NET_Y + dy], "final_start_frame": 100.0, "bounce_frame": 130.0}  # fmt: skip


def _row(
    kind: str, frame: float, y: float | None = None, abstain: bool = False, p: float = 0.9
) -> dict:
    return {
        "type": kind,
        "frame": frame,
        "abstain": abstain,
        "p": p,
        "xy": None if y is None else (5.0, y),
    }


def test_net_band_flips_with_net_evidence():
    rows = [_row("contact", 100.0, 3.0), _row("net_hit", 125.0), _row("bounce", 130.0, NET_Y + 0.2)]
    out = pe.net_band_repair(_event_rec(0.2), {}, rows, 0.5)
    assert out["call"] == "net" and out["hitter_wins"] is False and out["record_call"] == "in"


def test_net_band_abstains_without_evidence_or_with_crossing():
    assert pe.net_band_repair(_event_rec(0.2), {}, [], 0.5)["call"] == "none"
    rows = [_row("net_hit", 125.0), _row("bounce", 140.0, NET_Y + 3.0)]
    assert (
        pe.net_band_repair(_event_rec(0.2), {}, rows, 0.5)["call_source"] == "net_band_unresolved"
    )


def test_net_band_falls_back_counts_as_net_and_outside_band_unchanged():
    rows = [_row("bounce", 140.0, NET_Y - 0.4)]
    assert pe.net_band_repair(_event_rec(0.3), {}, rows, 0.5)["call"] == "net"
    rec = _event_rec(0.8)
    assert pe.net_band_repair(rec, {}, rows, 0.5) is rec


def _flight(start_frame, end_frame, start, end, bounces, role="mid_rally"):
    pos = np.linspace(start, end, 30)
    return {"start_frame": start_frame, "end_frame": end_frame, "start_xyz_m": list(start), "end_xyz_m": list(end),
            "bounces_xyz_m": bounces, "positions_m": pos.tolist(), "role": role}  # fmt: skip


def test_continuation_merges_travel_away_flight():
    # far hitter -> ball lands in on the near half, runs on; a phantom "flight" starts at 3 m on the near half
    prev = _flight(
        0.0, 40.0, (5.0, 23.0, 1.0), (5.0, NET_Y - 3.0, 0.8), [[5.0, NET_Y - 2.0, 0.0325]]
    )
    final = _flight(40.0, 60.0, (5.0, NET_Y - 3.0, 0.8), (5.0, -2.0, 0.3), [[5.0, -1.0, 0.0325]])
    attempt = {"accepted_flights": [prev, final]}
    rec = {"source": "record", "call": "net", "call_source": "fitted_bounce", "final_start_frame": 40.0,
           "hitter_side": "near", "landing_xy_m": [5.0, -1.0], "final_tier": "best_effort",
           "dead_offset_s": 0.28, "extrapolated_s": 0.1}  # fmt: skip
    out = pe.continuation_merge(rec, attempt, [])
    assert (
        out["call"] == "in"
        and out["hitter_side"] == "far"
        and out["call_source"] == "continuation_second_bounce"
    )
    # derived fields of the replaced final flight / call do not survive the merge
    assert (
        out["final_tier"] == "validated"
        and out["dead_offset_s"] is None
        and out["extrapolated_s"] is None
    )
    # an emitted contact at the start blocks the merge
    blocked = pe.continuation_merge(rec, attempt, [_row("contact", 41.0)])
    assert blocked["call"] == "none" and blocked["continuation"]["why"] == "contact_at_start"
    assert blocked["dead_offset_s"] is None


def test_continuation_leaves_toward_net_flights():
    prev = _flight(0.0, 40.0, (5.0, 23.0, 1.0), (5.0, 2.0, 0.8), [[5.0, 6.0, 0.0325]])
    final = _flight(
        40.0, 60.0, (5.0, 2.0, 0.8), (5.0, NET_Y - 0.5, 0.3), [[5.0, NET_Y - 1.0, 0.0325]]
    )
    rec = {
        "source": "record",
        "call": "net",
        "call_source": "fitted_bounce",
        "final_start_frame": 40.0,
    }
    assert pe.continuation_merge(rec, {"accepted_flights": [prev, final]}, []) is rec


def test_switches_default_off(monkeypatch):
    monkeypatch.delenv(pe.NET_BAND_SWITCH, raising=False)
    monkeypatch.delenv(pe.CONTINUATION_SWITCH, raising=False)
    assert pe.net_band_m() is None and pe.continuation_merge_on() is False
    monkeypatch.setenv(pe.NET_BAND_SWITCH, "0.5")
    monkeypatch.setenv(pe.CONTINUATION_SWITCH, "1")
    assert pe.net_band_m() == 0.5 and pe.continuation_merge_on() is True
    monkeypatch.setenv(pe.CONTINUATION_SWITCH, "maybe")
    with pytest.raises(ValueError):
        pe.continuation_merge_on()


@pytest.mark.parametrize("value", ["1", "1.0", "on", "0.8"])
def test_net_band_refuses_unsupported_or_switch_like_values(monkeypatch, value):
    monkeypatch.setenv(pe.NET_BAND_SWITCH, value)
    with pytest.raises(ValueError):
        pe.net_band_m()


def test_net_band_accepts_supported_band(monkeypatch):
    monkeypatch.setenv(pe.NET_BAND_SWITCH, "0.75")
    assert pe.net_band_m() == 0.75
    monkeypatch.setenv(pe.NET_BAND_SWITCH, "off")
    assert pe.net_band_m() is None


def _event_own_half_case():
    # far contact at 20 -> bounce in on the near half at 40; a phantom near "contact" at 50 (3 m from the net) ->
    # own-half bounce at 70, 9 m deep: the event ending calls the near player's net.
    rows = [_row("contact", 20.0, 22.0), _row("bounce", 40.0, NET_Y - 2.0), _row("contact", 50.0, NET_Y - 3.0),
            _row("bounce", 70.0, NET_Y - 9.0)]  # fmt: skip
    rec = pe.event_ending(rows)
    assert rec["call"] == "net" and rec["hitter_side"] == "near"
    rec = {"source": "event", "call": "net", "call_source": "event_bounce_on_hitter_half",
           "final_start_frame": 50.0, "landing_xy_m": rec["landing_xy_m"], "hitter_side": "near"}  # fmt: skip
    return rows, rec


def test_event_continuation_merges_only_with_fitted_continuity():
    rows, rec = _event_own_half_case()
    spans = _flight(20.0, 80.0, (5.0, 22.0, 1.0), (5.0, 1.0, 0.3), [[5.0, NET_Y - 2.0, 0.0325]])
    out = pe.event_continuation_merge(rec, {"accepted_flights": [spans]}, rows)
    assert out["call"] == "in" and out["hitter_side"] == "far" and out["final_start_frame"] == 20.0
    assert out["continuation"]["kind"] == "spans"
    none = pe.event_continuation_merge(rec, {}, rows)
    assert none["call"] == "none" and none["continuation"]["kind"] == "no_fitted_flight"


def test_event_continuation_scope():
    rows, rec = _event_own_half_case()
    record = {**rec, "source": "record"}
    assert pe.event_continuation_merge(record, {}, rows) is record
    toward = [
        *rows[:2],
        _row("contact", 50.0, NET_Y - 10.0),
        rows[3],
    ]  # contact deeper than the bounce
    assert pe.event_continuation_merge(rec, {}, toward) is rec


def test_continuation_versions(monkeypatch):
    for value, want in (("1", "v1"), ("on", "v1"), ("v2", "v2"), ("off", None), ("", None)):
        monkeypatch.setenv(pe.CONTINUATION_SWITCH, value)
        assert pe.continuation_version() == want
        assert pe.continuation_merge_on() is (want is not None)


def test_event_continuation_keeps_unverified_record_when_not_abstaining():
    rows, rec = _event_own_half_case()
    assert pe.event_continuation_merge(rec, {}, rows, abstain=False) is rec


def test_event_continuation_takes_provenance_from_merged_ending():
    rows, rec = _event_own_half_case()
    rows[0] = _row(
        "contact", 20.0, 22.0, abstain=True, p=0.95
    )  # merged contact is an abstained proposal
    rec = {
        **rec,
        "abstained_used": False,
        "contact_role": "rally",
    }  # stale fields of the removed contact
    spans = _flight(20.0, 80.0, (5.0, 22.0, 1.0), (5.0, 1.0, 0.3), [[5.0, NET_Y - 2.0, 0.0325]])
    out = pe.event_continuation_merge(rec, {"accepted_flights": [spans]}, rows)
    assert out["final_start_frame"] == 20.0 and out["abstained_used"] is True
    assert (
        "contact_role" not in out
    )  # no serve evidence: the merged contact has no role, as in event_ending


def test_net_band_later_bounces_stop_at_the_next_contact():
    # A bounce on the far side after the next stroke belongs to another shot, not this ending.
    rows = [_row("contact", 150.0, NET_Y - 5.0), _row("bounce", 170.0, NET_Y - 0.4)]
    assert pe.net_band_repair(_event_rec(0.3), {}, rows, 0.5)["call"] == "none"
    weak = [
        _row("contact", 150.0, NET_Y - 5.0, abstain=True, p=0.1),
        _row("bounce", 170.0, NET_Y - 0.4),
    ]
    assert pe.net_band_repair(_event_rec(0.3), {}, weak, 0.5)["call"] == "net"


def test_net_band_net_proposals_stop_at_the_next_contact():
    # Bounce 130, return contact 134, return net hit 140: the net hit is the second shot's (advisory 11-21 22:30).
    rows = [
        _row("bounce", 130.0, NET_Y + 0.2),
        _row("contact", 134.0, NET_Y + 3.0),
        _row("net_hit", 140.0),
    ]
    assert pe.net_band_repair(_event_rec(0.2), {}, rows, 0.5)["call"] == "none"
    before = [
        _row("net_hit", 128.0),
        _row("bounce", 130.0, NET_Y + 0.2),
        _row("contact", 134.0, NET_Y + 3.0),
    ]
    assert pe.net_band_repair(_event_rec(0.2), {}, before, 0.5)["call"] == "net"


def _early_attempt(return_bounce_y: float | None, supported: bool = True):
    # near hitter's shot lands 0.4 m long on the far half; the far player strikes a supported return
    final = _flight(0.0, 40.0, (5.0, 2.0, 2.5), (5.0, 26.0, 0.5), [[5.0, 24.17, 0.0325]])
    end_y = return_bounce_y if return_bounce_y is not None else 13.0
    ret = _flight(40.0, 80.0, (5.0, 26.0, 2.5), (5.0, end_y, 0.3),
                  [] if return_bounce_y is None else [[5.0, return_bounce_y, 0.0325]])  # fmt: skip
    ret.update(
        {
            "after_point_end": True,
            "flight_support": {"supported": supported},
            "validation": {"ok": True},
        }
    )
    rec = pe.infer({"accepted_flights": [final]})
    return {**rec, "source": "record"}, {"accepted_flights": [final, ret]}


def test_early_out_retake_and_abstain():
    rec, attempt = _early_attempt(-1.0)  # the return lands out behind the near baseline
    assert rec["call"] == "out" and rec["hitter_side"] == "near" and rec["line_margin_m"] < 1.0
    out = pe.early_out_repair(rec, attempt, "retake")
    assert out["call"] == "out" and out["hitter_side"] == "far" and out["record_call"] == "out"
    assert pe.early_out_repair(rec, attempt, "abstain")["call"] == "none"


def test_early_out_needs_a_supported_crossing_landing():
    rec, attempt = _early_attempt(None)  # return path ends on the far half: no crossing
    assert pe.early_out_repair(rec, attempt, "retake") is rec
    rec, attempt = _early_attempt(5.0, supported=False)
    assert pe.early_out_repair(rec, attempt, "retake") is rec
    rec, attempt = _early_attempt(5.0)
    assert pe.early_out_repair(rec, attempt, "retake", max_margin_m=0.25) is rec


def test_early_out_switch(monkeypatch):
    monkeypatch.delenv(pe.EARLY_SWITCH, raising=False)
    assert pe.early_out_mode() is None
    monkeypatch.setenv(pe.EARLY_SWITCH, "retake")
    assert pe.early_out_mode() == "retake"
    monkeypatch.setenv(pe.EARLY_SWITCH, "1")
    with pytest.raises(ValueError):
        pe.early_out_mode()
