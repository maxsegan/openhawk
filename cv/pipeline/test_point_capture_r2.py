"""Round-2 point-capture switches (cv/experiments/point_capture/REPORT_R2.md), all default off."""

import csv

import numpy as np

from cv.pipeline import serve_detector as sd
from cv.pipeline.broadcast_runner import point_capture_r2_inputs, point_capture_switch_flags
from cv.pipeline.extra_starts import fault_split_starts, second_head_starts

TIMES = np.round(np.arange(0.0, 60.0, 0.2), 1)


def peaks(values: dict[float, float]) -> np.ndarray:
    out = np.zeros_like(TIMES)
    for t, v in values.items():
        out[np.argmin(np.abs(TIMES - t))] = v
    return out


def at(indices) -> list[float]:
    return [float(TIMES[i]) for i in indices]


def test_switch_flags_default_off_and_on():
    assert point_capture_switch_flags("serve_attempts", {}) == []
    assert point_capture_r2_inputs({}) == []
    env = {"TENNIS_PC_CUT_CARRY": "on", "TENNIS_PC_SECOND_START": "0.9",
           "TENNIS_PC_SILENT_FALLBACK": "on"}  # fmt: skip
    flags = point_capture_switch_flags("serve_attempts", env)
    assert "--cut-carry" in flags and "--second-start-ungated" in flags
    assert flags[flags.index("--second-start-threshold") + 1] == "0.9"
    assert flags[flags.index("--second-gap-fill-veto") + 1] == "0.2"
    assert flags[flags.index("--silent-start-model") + 1].endswith("serve_silent_v1.pkl")
    assert [p.name for p in point_capture_r2_inputs(env)] == [
        "serve_second_start_v1.pkl",
        "serve_silent_v1.pkl",
    ]
    no_veto = dict(env, TENNIS_PC_GAP_FILL_VETO="off")
    assert "--second-gap-fill-veto" not in point_capture_switch_flags("serve_attempts", no_veto)


def test_second_head_adds_free_peaks_one_second_early():
    play = np.ones_like(TIMES, dtype=bool)
    second = peaks({10.0: 0.95, 13.0: 0.97, 30.0: 0.6, 40.0: 0.92})
    taken = [int(np.argmin(np.abs(TIMES - 12.0)))]  # an accepted start 3 s from 10.0 and 13.0
    added = second_head_starts(second, TIMES, play, taken, threshold=0.9, minimum_gap=5.5)
    assert at(added) == [39.0]
    play[TIMES < 39.6] = False  # the lead stays on contiguous gate steps
    assert at(second_head_starts(second, TIMES, play, [], threshold=0.9, minimum_gap=5.5)) == [39.6]


def test_fault_split_needs_earlier_start_and_quiet_gap():
    play = np.ones_like(TIMES, dtype=bool)
    second = peaks({20.0: 0.5})
    first = [int(np.argmin(np.abs(TIMES - 10.0)))]
    kw = dict(threshold=0.4, minimum_gap=5.5)
    assert at(fault_split_starts(second, TIMES, play, first, np.array([11.0, 12.0]), **kw)) == [
        19.0
    ]
    assert fault_split_starts(second, TIMES, play, first, np.array([19.0]), **kw) == []
    assert fault_split_starts(second, TIMES, play, [], np.array([11.0]), **kw) == []


def shots(*edges):
    return [{"t_start": a, "t_end": b} for a, b in zip(edges, edges[1:])]


def assemble(**kw):
    base = dict(
        start_threshold=0.7, end_threshold=0.1, score_changes=np.empty(0), onsets=np.empty(0)
    )
    return sd.assemble_attempts(TIMES, kw.pop("start"), np.zeros_like(TIMES), **{**base, **kw})


def test_cut_carry_keeps_a_start_peak_just_before_a_cut_to_play():
    start = peaks({19.8: 0.95, 20.2: 0.9})  # the post-cut peak sits inside the 5.5 s gap
    common = dict(start=start, shots=shots(0.0, 20.0, 60.0), play_mask=np.ones_like(TIMES, bool))
    assert assemble(**common) == []
    carried = assemble(**common, cut_carry=True)
    assert [a["rally_t_start"] for a in carried] == [19.8]
    not_play = np.where(TIMES >= 20.0, False, True)
    assert assemble(**dict(common, play_mask=not_play), cut_carry=True) == []


def test_gap_fill_veto_drops_unconfirmed_gap_fill_starts():
    start = peaks({5.0: 0.9, 30.0: 0.3, 55.0: 0.9})  # 30.0 only passes the gap fill
    common = dict(start=start, shots=shots(0.0, 60.0), play_mask=np.ones_like(TIMES, bool),
                  onsets=np.array([30.5]))  # fmt: skip
    assert [a["rally_t_start"] for a in assemble(**common)] == [5.0, 30.0, 55.0]
    second = peaks({30.0: 0.1})
    vetoed = assemble(**common, second_start_scores=second, second_gap_fill_veto=0.2)
    assert [a["rally_t_start"] for a in vetoed] == [5.0, 55.0]
    kept = assemble(**common, second_start_scores=peaks({30.4: 0.5}), second_gap_fill_veto=0.2)
    assert [a["rally_t_start"] for a in kept] == [5.0, 30.0, 55.0]


class Fixed:
    def __init__(self, scores):
        self.scores = scores

    def predict_proba(self, features):
        return np.column_stack([1 - self.scores, self.scores])


def span_dir(tmp_path, z):
    np.savez(tmp_path / "audio_flux_v1.npz", z=z, hop_seconds=0.01, start_seconds=0.0)
    for name, header, row in (
        ("shot_boundaries_v1.csv", ["shot_index", "t_start", "t_end"], [0, 0.0, 60.0]),
        ("shot_views_v1.csv", ["shot_index", "t_start", "t_end", "view", "play"],
         [0, 0.0, 60.0, "crowd", 0.0]),
    ):  # fmt: skip
        with (tmp_path / name).open("w", newline="") as h:
            w = csv.writer(h)
            w.writerow(header)
            w.writerow(row)
    return tmp_path


def test_silent_fallback_only_on_matches_without_audio_onsets(tmp_path):
    features = np.zeros((len(TIMES), 3))
    silent_start = Fixed(peaks({20.0: 0.8}))
    silent_end = Fixed(peaks({26.0: 0.9}))
    kw = dict(start_threshold=0.7, end_threshold=0.1, silent_start_model=silent_start,
              silent_start_threshold=0.7, silent_end_model=silent_end, silent_end_pad=2.5)  # fmt: skip
    play = np.zeros_like(TIMES, dtype=bool)  # the gate sees no play view at all
    zero = Fixed(np.zeros_like(TIMES))
    muted = span_dir(tmp_path, np.zeros(6000, dtype=np.float32))
    out = sd.predict_span(muted, features, TIMES, play, zero, zero, **kw)
    assert [(a["rally_t_start"], a["rally_t_end"]) for a in out] == [(19.0, 28.5)]
    loud = np.zeros(6000, dtype=np.float32)
    loud[2500] = 9.0
    span_dir(tmp_path, loud)
    assert sd.predict_span(tmp_path, features, TIMES, play, zero, zero, **kw) == []
