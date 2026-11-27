import numpy as np

from cv.pipeline import terminal_post_read as tpr


def _camera(frame):
    """Looking down the court's y axis from behind the near baseline (pixels ~ metres)."""
    k = np.array([[100.0, 0.0, 960.0], [0.0, -100.0, 900.0], [0.0, 0.0, 1.0]])
    rt = np.array([[1.0, 0.0, 0.0, -5.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 10.0]])
    return k @ rt


def _view():
    fps = 50.0
    dense = [[float(f), 5.0, 6.0 + 0.4 * f, 1.0] for f in range(16)]  # ends at the net
    samples = []
    for f, x, y, z in dense[1:]:
        px = _camera(f) @ np.array([x, y, z, 1.0])
        uv = [float(px[0] / px[2]), float(px[1] / px[2])]
        samples.append({"frame": f, "owner": uv, "predicted": uv, "error_px": 1.0})
    return {"fps": fps, "dense": dense, "samples": samples, "bounces": []}


def test_read_counts_only_detector_covered_frames():
    view = _view()
    covered = {f: [(0.0, 0.0, 0.01, "wasb")] for f in range(16, 41)}  # rows, none near the ball
    read = tpr.read_after(view, _camera, covered, 1.0)
    assert read["frames"] == read["candidate_frames"] > 0 and read["uncovered_frames"] == []
    # Missing-data control: the same camera-covered window with no detector rows at all.
    blind = tpr.read_after(view, _camera, {}, 1.0)
    assert blind["frames"] == read["frames"] and blind["candidate_frames"] == 0
    assert len(blind["uncovered_frames"]) == blind["frames"] and blind["hits"] == []
