import numpy as np

from cv.pipeline.quiet_gap_split import split_quiet_gaps

TIMES = np.round(np.arange(0.0, 40.0, 0.2), 1)


def scores(peaks: dict[float, float]) -> np.ndarray:
    out = np.zeros_like(TIMES)
    for t, v in peaks.items():
        out[np.argmin(np.abs(TIMES - t))] = v
    return out


ATTEMPT = {"rally_t_start": 1.0, "rally_t_end": 30.0, "start_score": 0.9, "end_score": 0.8}
# fault: impacts 2.0-3.0; silence; second serve 12.0 then a rally to 28.0
ONSETS = np.array(
    [2.0, 2.6, 3.0, 12.0, 13.1, 14.2, 15.4, 16.5, 18.0, 19.5, 21.0, 22.4, 24.0, 26.0, 28.0]
)


def test_off_returns_input():
    assert split_quiet_gaps([ATTEMPT], TIMES, scores({}), scores({}), ONSETS, gap=0.0,
                            last_impact_buffer=1.6) == [ATTEMPT]  # fmt: skip


def test_split_at_quiet_gap_with_end_and_start_evidence():
    out = split_quiet_gaps([ATTEMPT], TIMES, scores({10.6: 0.3}), scores({5.0: 0.7}), ONSETS,
                           gap=5.0, last_impact_buffer=1.6)  # fmt: skip
    assert [(a["rally_t_start"], a["rally_t_end"]) for a in out] == [(1.0, 4.6), (10.0, 30.0)]
    assert all(a["quiet_split"] == 1 for a in out)


def test_no_split_without_end_peak_or_start_evidence_or_short_gap():
    common = dict(gap=5.0, last_impact_buffer=1.6)
    assert (
        len(
            split_quiet_gaps(
                [ATTEMPT], TIMES, scores({10.6: 0.3}), scores({5.0: 0.1}), ONSETS, **common
            )
        )
        == 1
    )
    assert (
        len(split_quiet_gaps([ATTEMPT], TIMES, scores({}), scores({5.0: 0.7}), ONSETS, **common))
        == 1
    )
    assert len(split_quiet_gaps([ATTEMPT], TIMES, scores({10.6: 0.3}), scores({5.0: 0.7}), ONSETS,
                                gap=10.0, last_impact_buffer=1.6)) == 1  # fmt: skip


def test_extra_starts_rescue_and_onset():
    from cv.pipeline.extra_starts import masked_rescue_starts, onset_backed_starts

    times = np.round(np.arange(0.0, 30.0, 0.2), 1)
    play = times >= 10.0  # close-up until the cut at 10.0
    start = np.zeros_like(times)
    start[np.argmin(np.abs(times - 9.0))] = 0.9  # toss peak in the close-up, masked by the gate
    start[np.argmin(np.abs(times - 20.0))] = 0.45  # weak play-view peak with an onset after
    rescued = masked_rescue_starts(start, times, play, [], threshold=0.7, minimum_gap=5.5)
    assert [float(times[i]) for i in rescued] == [10.0]
    assert masked_rescue_starts(start, times, play, rescued, threshold=0.7, minimum_gap=5.5) == []
    onset = onset_backed_starts(
        start, times, play, [], np.array([20.9]), threshold=0.4, minimum_gap=5.5
    )
    assert [float(times[i]) for i in onset] == [20.0]
    assert (
        onset_backed_starts(
            start, times, play, [], np.array([23.0]), threshold=0.4, minimum_gap=5.5
        )
        == []
    )
