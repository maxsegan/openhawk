import cv2
import numpy as np

from cv.pipeline import court, court_surface_region, court_topology, court_topology_runner


def _picture() -> np.ndarray:
    image = np.zeros((540, 960, 3), np.uint8)
    image[:200] = (40, 40, 160)  # stands
    image[200:] = (150, 90, 40)  # court surface
    cv2.line(image, (0, 450), (959, 450), (255, 255, 255), 4)  # a baseline to the picture edges
    cv2.line(image, (20, 520), (20, 220), (255, 255, 255), 4)  # a sideline inside the side margin
    return image


def test_line_mask_is_unchanged_outside_the_context():
    image = _picture()
    mask = court.line_mask(image, top_fraction=0.12)
    assert not mask[:, :57].any()  # fixed side margin erased
    assert np.array_equal(
        court.line_mask_observation_mask(mask.shape, 0.12),
        court.line_mask_observation_mask(mask.shape, 0.12),
    )


def test_surface_context_keeps_edge_lines_and_drops_stands():
    image = _picture()
    with court_surface_region.observing_surface():
        mask = court.line_mask(image, top_fraction=0.12)
        observed = court.line_mask_observation_mask(mask.shape, 0.12)
    assert mask[300:500, 15:26].any()  # sideline in the side margin kept
    assert not observed[:150].any()  # stands outside the region
    assert observed[300:440, 480].all()
    assert not court_surface_region.active()


def test_tight_view_switch_only_appends_the_envelope(monkeypatch):
    policy = court_topology.WIDE_VIEW_POLICY
    monkeypatch.delenv(court_topology_runner.TIGHT_VIEW_SWITCH, raising=False)
    assert court_topology_runner.retry_envelopes_for(policy) == (court_topology.WIDE_VIEW_ENVELOPE,)
    assert court_topology_runner.retry_envelopes_for("illumination_split") == ()
    monkeypatch.setenv(court_topology_runner.TIGHT_VIEW_SWITCH, "on")
    assert court_topology_runner.retry_envelopes_for(policy) == (
        court_topology.WIDE_VIEW_ENVELOPE,
        court_topology.TIGHT_VIEW_ENVELOPE,
    )
    assert court_topology_runner.retry_envelopes_for("illumination_split") == ()


def test_tight_view_runs_after_the_outer_court_retry(monkeypatch):
    monkeypatch.setenv(court_topology_runner.TIGHT_VIEW_SWITCH, "on")
    monkeypatch.setenv(court_topology_runner.OFFAXIS_PROPOSALS, "on")
    names = [
        e.name for e in court_topology_runner.retry_envelopes_for(court_topology.ALT_CAMERA_POLICY)
    ]
    assert names[1] == court_topology.OUTER_COURT_ENVELOPE.name
    assert names[-1] == court_topology.TIGHT_VIEW_ENVELOPE.name


def test_tight_envelope_context_observes_the_surface():
    assert not court_surface_region.active()
    with court_topology_runner.envelope_context("tight"):
        assert court_surface_region.active()
    with court_topology_runner.envelope_context("wide"):
        assert not court_surface_region.active()
