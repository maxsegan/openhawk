"""TENNIS_POINT_GATE_JOBS: parallel point features are the serial ones, in point order."""

from __future__ import annotations

from cv.pipeline import tracking_point_gate as gate


def _fake_features(match_id, match_out, clip, fps, *, spans=None, **_):
    return {"match_id": match_id, "clip": clip, "fps": fps, "spans": spans, "out": str(match_out)}


def test_parallel_rows_equal_serial_in_order(monkeypatch, tmp_path):
    monkeypatch.setattr(gate, "point_features", _fake_features)
    tasks = [
        (("m", tmp_path, f"pt{point:04d}", 50.0), {"spans": [[1.0, float(point)]]})
        for point in range(1, 23)
    ]
    serial = list(gate._point_rows(tasks, 1))
    parallel = list(gate._point_rows(tasks, 4))
    assert parallel == serial
    assert [row["clip"] for row in parallel] == [f"pt{point:04d}" for point in range(1, 23)]


def test_jobs_default_from_environment(monkeypatch, tmp_path):
    seen = {}

    def fake_rows(tasks, jobs):
        seen["jobs"] = jobs
        raise SystemExit(0)

    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"matches": [], "points_per_match": 0}')
    protocol = tmp_path / "protocol.json"
    protocol.write_text('{"gates": {}}')
    monkeypatch.setattr(gate, "_point_rows", fake_rows)
    monkeypatch.setenv("TENNIS_POINT_GATE_JOBS", "6")
    argv = ["x", "--manifest", str(manifest), "--protocol", str(protocol), "--out", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    try:
        gate.main()
    except SystemExit:
        pass
    assert seen["jobs"] == 6
