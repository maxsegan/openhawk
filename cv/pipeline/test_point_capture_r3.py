"""Round-3 point-capture switches (cv/experiments/point_capture_r3/REPORT.md), all default off."""

import json

import numpy as np

from cv.pipeline import serve_context
from cv.pipeline import serve_detector as sd
from cv.pipeline.broadcast_runner import point_capture_r2_inputs, point_capture_switch_flags
from cv.pipeline.extra_starts import anchor_toss_starts, second_head_starts

TIMES = np.round(np.arange(0.0, 60.0, 0.2), 1)


def peaks(values: dict[float, float]) -> np.ndarray:
    out = np.zeros_like(TIMES)
    for t, v in values.items():
        out[np.argmin(np.abs(TIMES - t))] = v
    return out


def at(indices) -> list[float]:
    return [float(TIMES[i]) for i in indices]


def shots(*edges):
    return [{"t_start": a, "t_end": b} for a, b in zip(edges, edges[1:])]


def test_switch_flags_default_off_and_on():
    assert point_capture_switch_flags("serve_attempts", {}) == []
    assert point_capture_r2_inputs({}) == []
    env = {
        "TENNIS_PC_SECOND_START": "0.9",
        "TENNIS_PC_CONTEXT_START": "0.8",
        "TENNIS_PC_SILENT_FALLBACK": "r3",
        "TENNIS_PC_SECOND_LEAD_IN_SHOT": "on",
        "TENNIS_PC_CUT_BRIDGE": "2.5",
        "TENNIS_PC_TOSS_ANCHOR": "0.8",
        "TENNIS_PC_REPLAY_VETO": "0.7",
    }
    flags = point_capture_switch_flags("serve_attempts", env)
    assert flags[flags.index("--second-start-model") + 1].endswith("serve_context_start_v1.pkl")
    assert flags[flags.index("--second-start-threshold") + 1] == "0.8"
    assert flags[flags.index("--silent-start-model") + 1].endswith("serve_context_silent_v1.pkl")
    assert flags[flags.index("--silent-end-model") + 1].endswith("serve_silent_v1.pkl")
    assert flags[flags.index("--silent-start-threshold") + 1] == "0.7"
    assert "--second-lead-in-shot" in flags
    assert flags[flags.index("--cut-bridge") + 1] == "2.5"
    assert flags[flags.index("--toss-anchor") + 1] == "0.8"
    assert flags[flags.index("--replay-veto") + 1] == "0.7"
    assert flags[flags.index("--timeline-model") + 1].endswith("serve_timeline_head_v1.pkl")
    assert sorted(p.name for p in point_capture_r2_inputs(env)) == [
        "serve_context_silent_v1.pkl",
        "serve_context_start_v1.pkl",
        "serve_silent_v1.pkl",
        "serve_timeline_head_v1.pkl",
    ]
    # round 2's switch alone is unchanged
    r2 = point_capture_switch_flags("serve_attempts", {"TENNIS_PC_SECOND_START": "0.9"})
    assert r2[r2.index("--second-start-model") + 1].endswith("serve_second_start_v1.pkl")


def test_second_lead_stays_in_the_peaks_shot():
    play = np.ones_like(TIMES, dtype=bool)
    second = peaks({20.4: 0.95})
    kw = dict(threshold=0.9, minimum_gap=5.5)
    assert at(second_head_starts(second, TIMES, play, [], **kw)) == [19.4]
    starts = np.array([0.0, 20.0, 40.0])
    assert at(second_head_starts(second, TIMES, play, [], shot_starts=starts, **kw)) == [20.0]


def assemble(**kw):
    base = dict(
        start_threshold=0.7, end_threshold=0.1, score_changes=np.empty(0), onsets=np.empty(0)
    )
    return sd.assemble_attempts(TIMES, kw.pop("start"), np.zeros_like(TIMES), **{**base, **kw})


def test_lead_across_a_cut_was_dropped_and_now_starts_in_shot():
    play = np.ones_like(TIMES, dtype=bool)
    common = dict(
        start=np.zeros_like(TIMES),
        shots=shots(0.0, 20.0, 40.0, 60.0),
        play_mask=play,
        second_start_scores=peaks({20.4: 0.95}),
        second_start_threshold=0.9,
    )
    assert assemble(**common) == []  # the 1 s lead put the start 0.6 s before the cut
    kept = assemble(**common, second_lead_in_shot=True)
    assert [a["rally_t_start"] for a in kept] == [20.0]


def test_cut_bridge_carries_a_short_start_across_a_cut_of_any_view():
    play = np.zeros_like(TIMES, dtype=bool)
    play[TIMES < 20.0] = True  # the next shot is not a play view: cut carry does not apply
    common = dict(start=peaks({18.6: 0.95}), shots=shots(0.0, 20.0, 40.0, 60.0), play_mask=play)
    assert [a["rally_t_end"] for a in assemble(**common, cut_carry=True)] == [20.0]
    bridged = assemble(**common, cut_bridge=2.5)
    assert bridged[0]["rally_t_start"] == 18.6 and bridged[0]["rally_t_end"] > 20.0


def test_toss_anchor_moves_start_back_to_strong_peak_not_past_previous_end():
    attempts = [
        {"rally_t_start": 5.0, "rally_t_end": 12.0},
        {"rally_t_start": 20.0, "rally_t_end": 30.0},
    ]
    second = peaks({16.0: 0.9, 11.0: 0.95})
    out = anchor_toss_starts(attempts, TIMES, second, threshold=0.8)
    assert [a["rally_t_start"] for a in out] == [5.0, 15.0]
    weak = anchor_toss_starts(attempts, TIMES, peaks({16.0: 0.5}), threshold=0.8)
    assert [a["rally_t_start"] for a in weak] == [5.0, 20.0]


class _Model:
    """predict_proba = the last column (the embedding context feature) as the score."""

    def predict_proba(self, x):
        p = np.clip(x[:, -1], 0.0, 1.0)
        return np.column_stack([1 - p, p])


def _span(tmp_path, n=120):
    (tmp_path / "frames_native.json").write_text(json.dumps({"fps": 2.0, "start_seconds": 0.0}))
    rng = np.random.default_rng(0)
    e = rng.normal(size=(n, 8)).astype(np.float32)
    np.savez(tmp_path / "frame_embeddings_v1.npz", embeddings=e)
    return e


def test_context_head_binds_embedding_features_to_the_grid(tmp_path):
    _span(tmp_path)
    times = np.arange(0.0, 60.0, 0.2)
    ctx = serve_context.EmbeddingContext.fit([tmp_path], dims=3)
    feats = ctx.features(tmp_path, times, np.ones(len(times), bool))
    assert feats.shape == (len(times), 3 * len(ctx.offsets) + len(serve_context.SIM_OFFSETS) + 1)
    head = serve_context.ContextHead(_Model(), ctx)
    try:
        head.predict_proba(np.zeros((len(times), 76)))
        raise AssertionError("an unbound head must refuse")
    except ValueError:
        pass
    p = head.bind(tmp_path, times, np.ones(len(times), bool)).predict_proba(np.zeros((len(times), 76)))  # fmt: skip
    assert p.shape == (len(times), 2)
    path = tmp_path / "ctx.pkl"
    serve_context.save_context_head(path, head)
    assert sd.load_start_head(path).context.offsets == ctx.offsets
