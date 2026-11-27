import numpy as np

from cv.pipeline import shot_boundaries
from cv.pipeline.view_classifier import VIEW_CLASSES, mixed_shot_windows


class StubHead:
    """Calls a frame 'play' when its embedding's first value is positive."""

    classes = list(VIEW_CLASSES)

    def probabilities(self, features):
        p = (features[:, 0] > 0).astype(float)
        out = np.zeros((len(features), len(self.classes)))
        out[:, self.classes.index("play")] = p
        out[:, self.classes.index("crowd")] = 1 - p
        return out


def signals(seconds: float, fps: float = 25.0) -> shot_boundaries.Signals:
    n = int(seconds * fps)
    z = np.ones(n, dtype=np.float32)
    return shot_boundaries.Signals(fps=fps, start_seconds=0.0, distance=z, motion=z,
                                   motion_top=z, motion_bottom=z)  # fmt: skip


def shot(index, t0, t1, fps=25.0):
    return {"shot_index": index, "t_start": t0, "t_end": t1, "frames": int((t1 - t0) * fps),
            "motion_median": 1.0, "motion_p90": 1.0, "motion_top_median": 1.0,
            "motion_bottom_median": 1.0, "duplicate_fraction": 0.0, "cut_distance_in": 0.0}  # fmt: skip


def test_dissolve_into_play_is_split_and_plain_shots_are_kept():
    times = np.arange(0.0, 40.0, 0.5)
    emb = np.where(times[:, None] >= 14.0, 1.0, -1.0) * np.ones((len(times), 4))
    emb[times >= 30.0] = -1.0  # a plain non-play shot 30-40
    shots = [shot(0, 0.0, 6.0), shot(1, 6.0, 30.0), shot(2, 30.0, 40.0)]
    windows, probs, splits = mixed_shot_windows(shots, signals(40.0), emb, times, StubHead())
    assert splits == 1
    assert [w["shot_index"] for w in windows] == [0, 1, 1, 2]
    play = VIEW_CLASSES.index("play")
    assert [round(float(p[play])) for p in probs] == [0, 0, 1, 0]
    assert abs(windows[2]["t_start"] - 14.0) <= 0.5 and windows[2]["t_end"] == 30.0


def test_short_view_flicker_does_not_split():
    times = np.arange(0.0, 20.0, 0.5)
    emb = -np.ones((len(times), 4))
    emb[(times >= 8.0) & (times < 10.0)] = 1.0  # 2 s of "play": under the 4 s run
    _, _, splits = mixed_shot_windows([shot(0, 0.0, 20.0)], signals(20.0), emb, times, StubHead())
    assert splits == 0
