"""Default-off same-type merge of near-duplicate automatic inventory rows."""

import pytest

from cv.experiments.connected_shooting import auto_packet


def _row(etype, frame, status="predicted", confidence=0.9, fps=25.0):
    return {
        "event_type": etype,
        "frame": frame,
        "status": status,
        "occurrence_status": status,
        "automatic_confidence": confidence,
        "automatic_location": {"fps": fps},
    }


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(auto_packet.SAME_TYPE_MERGE_ENV, raising=False)
    assert auto_packet.same_type_merge_seconds() is None
    monkeypatch.setenv(auto_packet.SAME_TYPE_MERGE_ENV, "150")
    assert auto_packet.same_type_merge_seconds() == pytest.approx(0.15)
    monkeypatch.setenv(auto_packet.SAME_TYPE_MERGE_ENV, "400")
    with pytest.raises(ValueError):
        auto_packet.same_type_merge_seconds()


def _sec(row):
    row[auto_packet._SECONDARY] = "evarch_spot"
    return row


def test_accepted_secondary_beats_abstention_within_tolerance():
    rows = [
        _row("contact", 50.0),
        _row("bounce", 73.94, status="ambiguous", confidence=0.6),
        _sec(_row("bounce", 74.0, confidence=0.995)),
        _row("bounce", 90.0),  # 640 ms later: a separate occurrence
    ]
    out = auto_packet.merge_same_type_rows(rows, 0.15)
    bounces = sorted(r["frame"] for r in out if r["event_type"] == "bounce")
    assert bounces == [74.0, 90.0]
    kept = next(r for r in out if r["frame"] == 74.0)
    assert kept["merged_same_type_rows"]["dropped"][0]["frame"] == 73.94
    assert "merged_same_type_rows" not in rows[2]  # inputs are not mutated


def test_primary_rows_never_merge():
    # A rapid volley exchange of the primary stream: 120 ms apart, no secondary row.
    rows = [
        _row("contact", 10.0),
        _row("contact", 13.0),
        _row("bounce", 20.0),
        _row("bounce", 22.0),
    ]
    out = auto_packet.merge_same_type_rows(rows, 0.25)
    assert sorted((r["event_type"], r["frame"]) for r in out) == sorted(
        (r["event_type"], r["frame"]) for r in rows
    )
    assert not any("merged_same_type_rows" in r for r in out)
    # A secondary row between two primary ones goes; both primary rows stay.
    rows = [_row("bounce", 20.0), _sec(_row("bounce", 21.0)), _row("bounce", 23.0)]
    out = auto_packet.merge_same_type_rows(rows, 0.25)
    assert [r["frame"] for r in out] == [20.0, 23.0]
    assert out[0]["merged_same_type_rows"]["dropped"] == [
        {"frame": 21.0, "status": "predicted", "automatic_confidence": 0.9, "source": "evarch_spot"}
    ]


def test_cluster_diameter_is_bounded():
    # Frames 0/5/10 at 25 fps: 200 ms steps would chain across 400 ms under a 250 ms
    # link rule; the diameter bound merges 0 and 5 only.
    rows = [
        _sec(_row("bounce", 0.0)),
        _row("bounce", 5.0, confidence=0.95),
        _sec(_row("bounce", 10.0)),
    ]
    out = auto_packet.merge_same_type_rows(rows, 0.25)
    assert [r["frame"] for r in out] == [5.0, 10.0]


def test_types_never_merge_and_missing_fps_is_kept():
    rows = [
        _row("contact", 10.0),
        _sec(_row("bounce", 10.5)),
        _sec(_row("bounce", 11.0, fps=None)),
    ]
    assert len(auto_packet.merge_same_type_rows(rows, 0.15)) == 3


def test_secondary_ground_guard_keeps_primary_interpretation():
    rows = [
        _row("contact", 182.0),
        _sec(_row("bounce", 192.0)),  # only ground in its span: kept
        _row("contact", 202.0),
        _row("bounce", 213.0),
        _sec(_row("bounce", 226.0)),  # second ground beside a primary one: dropped
        _row("contact", 234.0),
        _row("bounce", 250.0),
        _sec(_row("bounce", 260.0)),  # terminal flight: untouched
    ]
    out = auto_packet.guard_secondary_grounds(rows)
    assert [r["frame"] for r in out if r["event_type"] == "bounce"] == [192.0, 213.0, 250.0, 260.0]
    assert next(r for r in out if r["frame"] == 213.0)["secondary_ground_guard"]["dropped"] == [
        {"frame": 226.0, "source": "evarch_spot"}
    ]
    assert all(auto_packet._SECONDARY not in r for r in out)
    kept = {r["frame"]: r for r in out}
    assert kept[192.0][auto_packet.SECONDARY_OUT_CALL_FIELD] == "evarch_spot"
    assert auto_packet.SECONDARY_OUT_CALL_FIELD not in kept[213.0]


def test_secondary_bounce_never_makes_the_out_call():
    from cv.pipeline import s6_contact_components as components

    out = {
        "event_type": "bounce",
        "frame": 192.0,
        "occurrence_status": "predicted",
        "status": "predicted",
        "annotation_origin": "automatic",
        "exact_epoch_observed": False,
        "timing_status": "predicted",
        "frame_interval": [191.0, 193.0],
        "automatic_location": {
            "court_x_fraction": 0.5,
            "court_y_fraction": 1.25,
            "court_transport": {"reliable_per_frame": True},
        },
    }
    assert components.out_bounce_call([out]) is not None
    marked = dict(out, **{auto_packet.SECONDARY_OUT_CALL_FIELD: "evarch_spot"})
    assert components.out_bounce_call([marked]) is None


def test_secondary_ground_guard_switch(monkeypatch):
    monkeypatch.delenv(auto_packet.SECONDARY_GROUND_GUARD_ENV, raising=False)
    assert auto_packet.secondary_ground_guard() is False
    monkeypatch.setenv(auto_packet.SECONDARY_GROUND_GUARD_ENV, "on")
    assert auto_packet.secondary_ground_guard() is True


def test_support_only_keeps_the_primary_occurrence(monkeypatch):
    rows = [
        _row("contact", 50.0),
        _row("contact", 73.9, status="ambiguous", confidence=0.6),
        _sec(_row("contact", 75.0, confidence=0.995)),
    ]
    out = auto_packet.merge_same_type_rows(rows, 0.25, support_only=True)
    kept = next(r for r in out if r["frame"] == 73.9)
    assert [r["frame"] for r in out] == [50.0, 73.9]
    assert kept["status"] == kept["occurrence_status"] == "ambiguous"
    note = kept["merged_same_type_rows"]
    assert note["admission"] == "support" and note["dropped"][0]["frame"] == 75.0
    # Without support_only the accepted secondary row replaces the abstention.
    out = auto_packet.merge_same_type_rows(rows, 0.25)
    assert [r["frame"] for r in out] == [50.0, 75.0]
    # A secondary-only cluster is unchanged by the mode.
    rows = [_sec(_row("bounce", 10.0, confidence=0.7)), _sec(_row("bounce", 12.0))]
    assert auto_packet.merge_same_type_rows(rows, 0.25, support_only=True)[0]["frame"] == 12.0


def test_secondary_admission_switch(monkeypatch):
    monkeypatch.delenv(auto_packet.SECONDARY_ADMISSION_ENV, raising=False)
    assert auto_packet.secondary_admission() == "off"
    for mode in ("support", "optional", "off"):
        monkeypatch.setenv(auto_packet.SECONDARY_ADMISSION_ENV, mode)
        assert auto_packet.secondary_admission() == mode
    monkeypatch.setenv(auto_packet.SECONDARY_ADMISSION_ENV, "maybe")
    with pytest.raises(ValueError):
        auto_packet.secondary_admission()
