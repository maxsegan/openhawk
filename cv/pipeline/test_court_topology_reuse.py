import numpy as np
import pytest

from cv.pipeline import court_geometry_gate, court_topology


def _lines(rng, n):
    rows = []
    for _ in range(n):
        line = rng.normal(size=3)
        line /= np.hypot(line[0], line[1])
        rows.append(
            court_topology.LineHypothesis(
                line=line,
                length=float(rng.uniform(50, 900)),
                reference=float(rng.uniform(0, 1080)),
                angle_degrees=float(rng.uniform(0, 90)),
            )
        )
    return rows


@pytest.mark.parametrize("family", ["horizontal", "vertical"])
def test_line_costs_match_line_cost(family):
    rng = np.random.default_rng(3)
    observed = _lines(rng, 7)
    projected = [row.line for row in _lines(rng, 5)]
    expected = np.asarray(
        [
            [court_topology._line_cost(row, model, family, 1920, 1080) for model in projected]
            for row in observed
        ]
    )
    got = court_topology._line_costs(observed, projected, family, 1920, 1080)
    assert got.tobytes() == expected.tobytes()


def test_inverse_cache_is_exact(monkeypatch):
    monkeypatch.setenv(court_geometry_gate.REUSE, "on")
    h = np.random.default_rng(1).normal(size=(3, 3))
    first = court_geometry_gate.inverse(h)
    second = court_geometry_gate.inverse(h.copy())
    assert first is second
    assert first.tobytes() == np.linalg.inv(h).tobytes()
    with pytest.raises(np.linalg.LinAlgError):
        court_geometry_gate.inverse(np.zeros((3, 3)))
    monkeypatch.setenv(court_geometry_gate.REUSE, "off")
    assert court_geometry_gate.inverse(h) is not first
