"""The fit server attributes each launch's busy time to its requests by share (answers
unchanged), and clients record those seconds for the step's receipt."""

import json
import time

import numpy as np

from cv.experiments.gpu_fit import gpu_fit, server


class _Reply:
    def __init__(self):
        self.answers = []

    def put(self, answer):
        self.answers.append(answer)


def _stats():
    return server.Stats([0])


def test_solve_launch_splits_busy_seconds_by_solves(monkeypatch):
    def fake(problems, index, starts, device=None, **options):
        time.sleep(0.02)
        return np.arange(len(index)), 1.0, 2.0

    monkeypatch.setattr(gpu_fit, "solve_local", fake)
    monkeypatch.setattr(server, "_RESULTS", None)
    replies = [_Reply(), _Reply()]
    group = [
        ({"problems": [0], "index": [0], "seeds": [[0.0]], "options": {}}, replies[0], 0.0),
        (
            {"problems": [0], "index": [0, 0, 0], "seeds": [[0.0]] * 3, "options": {}},
            replies[1],
            0.0,
        ),
    ]
    stats = _stats()
    server._launch(group, 0, stats)
    a, b = replies[0].answers[0], replies[1].answers[0]
    assert list(a["results"]) == [0] and list(b["results"]) == [1, 2, 3]
    assert b["gpu_s"] == np.float64(a["gpu_s"] * 3) or abs(b["gpu_s"] - 3 * a["gpu_s"]) < 1e-12
    assert abs(a["gpu_s"] + b["gpu_s"] - stats.total["busy_s"]["0"]) < 1e-9
    assert a["gpu_s"] > 0


def test_evaluate_launch_splits_by_points(monkeypatch):
    def fake_many(items, device=None, precision=64):
        time.sleep(0.01)
        return [("rows", i) for i in range(len(items))]

    monkeypatch.setattr(gpu_fit, "evaluate_many", fake_many)
    monkeypatch.setattr(server, "_RESULTS", None)
    replies = [_Reply(), _Reply()]
    group = [
        (
            {
                "kind": "evaluate",
                "problem": 0,
                "qs": np.zeros((1, 2)),
                "raw": False,
                "precision": 64,
            },
            replies[0],
            0.0,
        ),
        (
            {
                "kind": "evaluate",
                "problem": 0,
                "qs": np.zeros((4, 2)),
                "raw": False,
                "precision": 64,
            },
            replies[1],
            0.0,
        ),
    ]
    stats = _stats()
    server._evaluate(group, 0, stats)
    a, b = replies[0].answers[0], replies[1].answers[0]
    assert a["evaluation"] == ("rows", 0) and b["evaluation"] == ("rows", 1)
    assert abs(b["gpu_s"] - 4 * a["gpu_s"]) < 1e-12
    assert abs(a["gpu_s"] + b["gpu_s"] - stats.total["busy_s"]["0"]) < 1e-9


def test_client_meter_writes_lines_only_when_switched_on(tmp_path, monkeypatch):
    meter = server._Meter()
    monkeypatch.delenv(server.METER_ENV, raising=False)
    meter.add(1.0)
    meter.flush()
    path = tmp_path / "meter.jsonl"
    assert not path.exists()
    monkeypatch.setenv(server.METER_ENV, str(path))
    meter.add(0.25)
    meter.add(0.5)
    meter.flush()
    meter.flush()  # nothing new: no line
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["requests"] == 2
    assert server.meter_total(path) == {"gpu_seconds": 0.8, "requests": 2, "processes": 1}
    assert server.meter_total(tmp_path / "absent.jsonl")["requests"] == 0


def test_product_runner_step_records_fit_server_seconds(tmp_path, monkeypatch):
    from cv.pipeline import product_runner

    monkeypatch.delenv(server.METER_ENV, raising=False)
    with product_runner.fit_server_meter("fit", tmp_path) as summary:
        path = tmp_path / "logs" / "fit_server_gpu_fit.jsonl"
        assert server.os.environ[server.METER_ENV] == str(path)
        path.write_text(
            json.dumps({"pid": 1, "gpu_s": 1.5, "requests": 3})
            + "\n"
            + json.dumps({"pid": 2, "gpu_s": 2.0, "requests": 1})
            + "\n"
        )
        record = summary()
    assert record == {"fit_server_gpu_seconds": 3.5, "fit_server_requests": 4}
    assert server.METER_ENV not in server.os.environ
    with product_runner.fit_server_meter("portal", tmp_path) as summary:
        assert summary() == {}


def test_buffered_requests_reach_the_step_log_before_the_destination_is_restored(
    tmp_path, monkeypatch
):
    """Advisory 2026-11-02 22:30: the summary used to flush after the context restored the
    meter destination, dropping the parent's unflushed tail."""
    from cv.pipeline import product_runner

    monkeypatch.delenv(server.METER_ENV, raising=False)
    monkeypatch.setattr(server._METER, "last", server.time.monotonic())
    with product_runner.fit_server_meter("fit", tmp_path) as summary:
        server._METER.add(0.4)  # buffered: under FLUSH_SECONDS since the last write
    assert summary() == {"fit_server_gpu_seconds": 0.4, "fit_server_requests": 1}
