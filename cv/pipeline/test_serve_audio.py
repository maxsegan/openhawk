import numpy as np

from cv.pipeline import serve_audio


def _fake_reader(total_s: float, hole: tuple[float, float]):
    """Decoder over a ``total_s`` stream with an audio packet hole; the filter fills it."""

    def read(video, start, duration, sample_rate, audio_filter=None):
        end = min(start + duration, total_s)
        seconds = max(0.0, end - start)
        if audio_filter is None:
            overlap = max(0.0, min(end, hole[1]) - max(start, hole[0]))
            seconds -= overlap
        return np.zeros(int(round(seconds * sample_rate)), dtype=np.float32)

    return read


def test_audio_hole_is_filled_and_scan_continues(monkeypatch):
    monkeypatch.setattr(serve_audio, "read_audio", _fake_reader(2000.0, (1332.0, 1338.0)))
    filled: list = []
    flux = serve_audio.full_match_flux("v.mp4", None, "fill", filled)
    hop_s = serve_audio.HOP_SAMPLES / serve_audio.SAMPLE_RATE
    assert abs(len(flux) * hop_s - 2000.0) < 0.1
    assert len(filled) == 1 and filled[0][0] > 1199.0 and abs(filled[0][2] - 600.0) < 0.1


def test_stop_policy_keeps_old_truncation(monkeypatch):
    monkeypatch.setattr(serve_audio, "read_audio", _fake_reader(2000.0, (1332.0, 1338.0)))
    flux = serve_audio.full_match_flux("v.mp4", None, "stop")
    hop_s = serve_audio.HOP_SAMPLES / serve_audio.SAMPLE_RATE
    assert abs(len(flux) * hop_s - 1794.0) < 0.1


def test_robust_z_masks_long_digital_silence():
    rng = np.random.default_rng(0)
    audible = rng.gamma(2.0, 0.1, 4000).astype(np.float32)
    flux = np.concatenate([audible, np.zeros(10000, dtype=np.float32)])
    masked = serve_audio.robust_z(flux, "mask")
    assert np.abs(masked[:4000]).max() < 100  # global rule: MAD 0, z ~1e8
    assert np.abs(serve_audio.robust_z(flux, "global")[:4000]).max() > 1e6
    np.testing.assert_allclose(masked[:4000], serve_audio.robust_z(audible, "mask"), rtol=1e-6)


def test_robust_z_is_global_below_silence_share():
    flux = np.random.default_rng(1).gamma(2.0, 0.1, 10000).astype(np.float32)
    flux[:100] = 0.0  # 1% silent: below the mask threshold
    np.testing.assert_array_equal(
        serve_audio.robust_z(flux, "mask"), serve_audio.robust_z(flux, "global")
    )


def _run_main(monkeypatch, out, *flags):
    monkeypatch.setattr(
        "sys.argv",
        ["serve_audio", "--video", "v.mp4", "--out", str(out), "--duration", "1", *flags],
    )
    assert serve_audio.main() == 0
    return (out / "serve_audio_peaks_v1.csv").read_text()


def test_silence_mode_changes_peaks_but_reuses_cached_flux(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    flux = np.concatenate([rng.gamma(2.0, 0.1, 4000), np.zeros(10000)]).astype(np.float32)
    flux[1000] = 5.0
    np.savez_compressed(
        tmp_path / "serve_audio_flux_v1.npz", flux=flux, gaps="fill", grid="absolute"
    )

    def no_decode(*args, **kwargs):
        raise AssertionError("flux must come from the cache")

    monkeypatch.setattr(serve_audio, "full_match_flux", no_decode)
    monkeypatch.delenv("TENNIS_SERVE_AUDIO_SILENCE", raising=False)
    assert _run_main(monkeypatch, tmp_path) != _run_main(
        monkeypatch, tmp_path, "--silence", "global"
    )


def test_flux_cache_from_another_gap_policy_is_rebuilt(tmp_path, monkeypatch):
    np.savez_compressed(
        tmp_path / "serve_audio_flux_v1.npz", flux=np.ones(10, dtype=np.float32), gaps="stop"
    )
    calls = []

    def decode(video, duration, gaps, filled, grid):
        calls.append(gaps)
        return np.ones(20, dtype=np.float32)

    monkeypatch.setattr(serve_audio, "full_match_flux", decode)
    _run_main(monkeypatch, tmp_path, "--gaps", "fill")
    assert calls == ["fill"]


def test_runner_passes_only_non_default_audio_modes():
    from cv.pipeline.broadcast_runner import serve_audio_switch_flags

    assert serve_audio_switch_flags({}) == []
    assert (
        serve_audio_switch_flags(
            {"TENNIS_SERVE_AUDIO_SILENCE": "mask", "TENNIS_SERVE_AUDIO_GAPS": "fill"}
        )
        == []
    )
    assert serve_audio_switch_flags(
        {"TENNIS_SERVE_AUDIO_SILENCE": "global", "TENNIS_SERVE_AUDIO_GAPS": "stop"}
    ) == ["--silence", "global", "--gaps", "stop"]
    assert serve_audio_switch_flags({"TENNIS_SERVE_AUDIO_GRID": "legacy"}) == ["--grid", "legacy"]


def _signal_reader(total_s: float, signal: np.ndarray):
    """Decoder over one fixed sample stream, cut at absolute sample positions."""

    def read(video, start, duration, sample_rate, audio_filter=None):
        lo = int(round(start * sample_rate))
        hi = int(round(min(start + duration, total_s) * sample_rate))
        return signal[max(lo, 0) : max(hi, 0)].copy()

    return read


def test_chunked_flux_keeps_the_whole_stream_grid(monkeypatch):
    # Advisory 2026-11-27: the old loop lost one hop per complete chunk (10 ms per 600 s).
    total_s, rate = 31.0, serve_audio.SAMPLE_RATE
    signal = np.random.default_rng(3).normal(0, 0.01, int(total_s * rate)).astype(np.float32)
    for t in (5.995, 6.005, 18.0, 29.99):  # clicks either side of chunk boundaries
        signal[int(t * rate) : int(t * rate) + 40] += 0.8
    monkeypatch.setattr(serve_audio, "CHUNK_S", 6.0)
    monkeypatch.setattr(serve_audio, "read_audio", _signal_reader(total_s, signal))
    whole = serve_audio.band_flux(signal)
    chunked = serve_audio.full_match_flux("v.mp4", None, "fill")
    assert len(chunked) == len(whole)  # the last hop needs a window past the end
    np.testing.assert_allclose(chunked[1:], whole[1 : len(chunked)], rtol=1e-4, atol=1e-6)
    legacy = serve_audio.full_match_flux("v.mp4", None, "fill", grid="legacy")
    assert len(chunked) - len(legacy) == 5  # one hop lost at each complete chunk


def test_keyless_flux_cache_is_rebuilt_under_fill(tmp_path, monkeypatch):
    # Caches from before the gap fill carry no policy key and came from the stop decoder.
    np.savez_compressed(tmp_path / "serve_audio_flux_v1.npz", flux=np.ones(10, dtype=np.float32))
    calls = []

    def decode(video, duration, gaps, filled, grid):
        calls.append((gaps, grid))
        return np.ones(20, dtype=np.float32)

    monkeypatch.setattr(serve_audio, "full_match_flux", decode)
    monkeypatch.delenv("TENNIS_SERVE_AUDIO_GAPS", raising=False)
    monkeypatch.delenv("TENNIS_SERVE_AUDIO_GRID", raising=False)
    _run_main(monkeypatch, tmp_path)
    assert calls == [("fill", "absolute")]
    _run_main(monkeypatch, tmp_path)  # the rebuilt cache now matches and is reused
    assert len(calls) == 1
    _run_main(monkeypatch, tmp_path, "--grid", "legacy")
    assert calls[-1] == ("fill", "legacy")
