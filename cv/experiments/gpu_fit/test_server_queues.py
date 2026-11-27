"""The fit server asks CUDA for one hardware work queue per stream beyond 8 (fit-kernel-parallel)."""

import os

from cv.experiments.gpu_fit import server


def test_queues_follow_streams_unless_set(monkeypatch):
    monkeypatch.delenv(server.CONNECTIONS_ENV, raising=False)
    server.hardware_queues(8)
    assert server.CONNECTIONS_ENV not in os.environ
    server.hardware_queues(32)
    assert os.environ[server.CONNECTIONS_ENV] == "32"
    monkeypatch.setenv(server.CONNECTIONS_ENV, "12")
    server.hardware_queues(64)
    assert os.environ[server.CONNECTIONS_ENV] == "12"
    monkeypatch.delenv(server.CONNECTIONS_ENV)
    server.hardware_queues(64)
    assert os.environ[server.CONNECTIONS_ENV] == "32"
