"""Full-match racket-impact audio peaks -> ``serve_audio_peaks_v1.csv``.

The window-map rebuild (align.py v2, REPORT.md section 3) needs impact evidence at
ABSOLUTE video times, including inside play segments that were never extracted as rally
clips (the per-clip audio caches only cover frozen v1 windows). This stage computes the
same racket-impact-band positive spectral flux as contacts_audio.py (1800-7000 Hz,
20 ms windows / 10 ms hop at 16 kHz), but over the WHOLE broadcast in one pass, with the
robust-z normalization taken against full-match statistics so that a transient in an
otherwise quiet between-points lull cannot self-normalize into a fake peak (the per-clip
normalization would allow that).

Peaks (local maxima above --z-min, minimum separation --min-sep) are written with their
z-scores; consumers apply their own threshold, so re-tuning needs no recompute. Two uses:

- align.py v2 content validation: a candidate rally segment must contain an impact peak
  (serve anchor / ball-strike evidence) or the selector falls through to the next
  overlapping segment (fixes rg pt0329, where the chosen segment shows a ball kid).
- ``broadcast_serve_offcamera`` flagging: a window whose serve is audible before the play
  camera cuts in (rg pt0125 class) has its first peak before the rally segment start.

    .venv/bin/python cv/pipeline/serve_audio.py \
        --video MATCH.mp4 --out data/processed/rg2025f
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from contacts_audio import FFT_SAMPLES, HOP_SAMPLES, SAMPLE_RATE, read_audio  # noqa: E402
from run_manifest import StageRun  # noqa: E402
import source_coverage  # noqa: E402

CHUNK_S = 600.0  # streamed decode chunk; overlapped by one FFT window for continuity
# Insert silence where audio packet timestamps jump, so flux time stays source time.
GAP_FILL_FILTER = "aresample=async=1:min_hard_comp=0.1:first_pts=0"


def band_flux(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Positive spectral flux in the racket-impact band (contacts_audio band), un-normalized.

    Vectorized equivalent of contacts_audio.onset_scores before its robust-z step.
    """
    if len(samples) < 2 * FFT_SAMPLES:
        return np.empty(0, dtype=np.float32)
    window = np.hanning(FFT_SAMPLES)
    n = (len(samples) - FFT_SAMPLES) // HOP_SAMPLES + 1
    idx = np.arange(FFT_SAMPLES)[None, :] + HOP_SAMPLES * np.arange(n)[:, None]
    spectra = np.abs(np.fft.rfft(samples[idx] * window[None, :], axis=1))
    frequencies = np.fft.rfftfreq(FFT_SAMPLES, 1.0 / sample_rate)
    band = (frequencies >= 1800.0) & (frequencies <= 7000.0)
    flux = np.maximum(np.diff(spectra[:, band], axis=0), 0.0).sum(axis=1)
    return np.r_[0.0, flux].astype(np.float32)


def full_match_flux(
    video: str,
    duration: float | None,
    gaps: str = "fill",
    filled: list | None = None,
    grid: str = "absolute",
) -> np.ndarray:
    """Stream the match audio in chunks; concatenate hop-aligned flux frames.

    A chunk that decodes short is either the end of the stream or a hole in the audio packets
    (a 6 s splice hole in one broadcast source ended the old loop 30 min into a 116 min
    match, and every serve after it was lost). With ``gaps="fill"`` a short chunk is decoded
    again with timestamp-driven silence insertion; a longer result means a hole was filled and
    the loop continues, otherwise the short chunk was the real end. Clean chunks never take
    the second decode, so their flux is unchanged. ``gaps="stop"`` is the old behaviour.
    Filled chunks are appended to ``filled`` as (start_s, decoded_s, filled_s).

    ``grid="absolute"`` (default) keeps flux frame i at source time i * hop: each chunk also
    reads one FFT window past its end, so its last hop is real, and keeps exactly its own span
    of frames. ``grid="legacy"`` is the old loop, which lost one hop per complete chunk, so
    frame times ran 10 ms early per 600 s chunk (110 ms by 6,600 s; advisory 2026-11-27).
    """
    if grid not in ("absolute", "legacy"):
        raise ValueError(f"grid must be absolute or legacy, not {grid!r}")
    tail = FFT_SAMPLES / SAMPLE_RATE if grid == "absolute" else 0.0
    chunks: list[np.ndarray] = []
    start = 0.0
    while True:
        span = CHUNK_S if duration is None else min(CHUNK_S, duration - start)
        if span <= 0:
            break
        # one extra FFT window of lead-in so the first diff frame of the chunk is real
        lead = FFT_SAMPLES / SAMPLE_RATE if start > 0 else 0.0
        samples = read_audio(video, start - lead, span + lead + tail, SAMPLE_RATE)
        got_s = min(len(samples) / SAMPLE_RATE - lead, span)
        if gaps == "fill" and got_s < span - 1.0:
            padded = read_audio(
                video, start - lead, span + lead + tail, SAMPLE_RATE, GAP_FILL_FILTER
            )
            padded_s = min(len(padded) / SAMPLE_RATE - lead, span)
            if padded_s > got_s + 1.0:
                if filled is not None:
                    filled.append((round(start, 3), round(got_s, 3), round(padded_s, 3)))
                samples, got_s = padded, padded_s
        if len(samples) < 2 * FFT_SAMPLES:
            break
        flux = band_flux(samples)
        if start > 0:
            skip = int(round(lead * SAMPLE_RATE / HOP_SAMPLES))
            flux = flux[skip:]
        if grid == "absolute":
            flux = flux[: int(round(got_s * SAMPLE_RATE / HOP_SAMPLES))]
        chunks.append(flux)
        start += got_s
        if got_s < span - 1.0:  # ffmpeg returned short: end of stream
            break
        if duration is None and got_s < CHUNK_S - 1.0:
            break
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


# Digital silence (muted uploads, filled packet holes) has exactly zero flux. When it is a large
# share of the match, whole-match median/MAD collapse (MAD 0 -> z ~1e8 on every audible frame),
# so the statistics are taken over the non-silent frames instead. Quiet lulls are not exactly
# zero, so they stay in the population and keep suppressing lull false peaks. Below the share
# threshold the result is byte-identical to the global rule. Rollback: TENNIS_SERVE_AUDIO_SILENCE=global.
SILENT_SHARE_MASK = 0.05


def robust_z(flux: np.ndarray, silence: str | None = None) -> np.ndarray:
    silence = silence or os.environ.get("TENNIS_SERVE_AUDIO_SILENCE", "mask")
    if silence not in ("mask", "global"):
        raise ValueError(f"TENNIS_SERVE_AUDIO_SILENCE must be mask or global, not {silence!r}")
    population = flux
    if silence == "mask" and len(flux):
        audible = flux > 0
        if (1.0 - audible.mean()) >= SILENT_SHARE_MASK and audible.any():
            population = flux[audible]
    median = float(np.median(population))
    mad = float(np.median(np.abs(population - median)))
    return (flux - median) / max(1.4826 * mad, 1e-9)


def peaks(z: np.ndarray, z_min: float, min_sep_s: float) -> list[tuple[float, float]]:
    hop_s = HOP_SAMPLES / SAMPLE_RATE
    sep = max(1, int(round(min_sep_s / hop_s)))
    above = np.where(z >= z_min)[0]
    out: list[tuple[float, float]] = []
    # greedy max-first suppression
    order = above[np.argsort(-z[above])]
    taken = np.zeros(len(z), dtype=bool)
    for i in order:
        if taken[max(0, i - sep) : i + sep + 1].any():
            continue
        taken[i] = True
        out.append((i * hop_s, float(z[i])))
    out.sort()
    return out


def flux_cache_mismatch(cached, args) -> str | None:
    """Why a cached flux cannot serve this run, or None when it can.

    Caches written before a key existed take the behaviour of their time: no ``gaps`` key is
    the old stop-at-first-short-chunk decode, no ``grid`` key the old chunk grid. Source name
    and requested duration must match when recorded.
    """
    files = cached.files
    gaps = str(cached["gaps"]) if "gaps" in files else "stop"
    if gaps != args.gaps:
        return f"gaps={gaps}"
    grid = str(cached["grid"]) if "grid" in files else "legacy"
    if grid != args.grid:
        return f"grid={grid}"
    if "video" in files and str(cached["video"]) != os.path.basename(args.video):
        return f"video={cached['video']}"
    if "duration" in files:
        duration = float(cached["duration"])
        wanted = -1.0 if args.duration is None else float(args.duration)
        if duration != wanted:
            return f"duration={duration}"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--duration", type=float, default=None, help="limit (seconds); default: full stream"
    )
    ap.add_argument(
        "--z-min", type=float, default=3.0, help="write peaks at or above this full-match robust z"
    )
    ap.add_argument("--min-sep", type=float, default=0.2)
    ap.add_argument("--output", default="serve_audio_peaks_v1.csv")
    ap.add_argument("--flux-cache", default="serve_audio_flux_v1.npz")
    ap.add_argument(
        "--gaps",
        choices=("fill", "stop"),
        default=os.environ.get("TENNIS_SERVE_AUDIO_GAPS", "fill"),
        help="audio packet holes: fill with silence and continue (default), or stop the "
        "scan at the first short chunk (rollback; env TENNIS_SERVE_AUDIO_GAPS)",
    )
    ap.add_argument(
        "--silence",
        choices=("mask", "global"),
        default=os.environ.get("TENNIS_SERVE_AUDIO_SILENCE", "mask"),
        help="robust-z population: drop long digital silence (default) or the whole match "
        "(rollback; env TENNIS_SERVE_AUDIO_SILENCE)",
    )
    ap.add_argument(
        "--grid",
        choices=("absolute", "legacy"),
        default=os.environ.get("TENNIS_SERVE_AUDIO_GRID", "absolute"),
        help="flux time grid: frame i at source time i * hop (default), or the old chunk loop "
        "that ran 10 ms early per 600 s chunk (rollback; env TENNIS_SERVE_AUDIO_GRID)",
    )
    args = ap.parse_args()
    stage = StageRun(args.out, "serve_audio_peaks_v1", config=args)

    cache_path = os.path.join(args.out, args.flux_cache)
    filled: list | None = None  # unknown when the cached flux is reused
    cached = np.load(cache_path) if os.path.exists(cache_path) else None
    if cached is not None:
        stale = flux_cache_mismatch(cached, args)
        if stale:
            print(f"flux cache {cache_path} does not match this run ({stale}); rebuilding")
            cached = None
    if cached is not None:
        flux = cached["flux"]
        print(f"reusing cached flux ({len(flux)} frames) from {cache_path}")
    else:
        filled = []
        flux = full_match_flux(args.video, args.duration, args.gaps, filled, args.grid)
        np.savez_compressed(
            cache_path,
            flux=flux,
            hop_s=HOP_SAMPLES / SAMPLE_RATE,
            video=os.path.basename(args.video),
            gaps=args.gaps,
            grid=args.grid,
            duration=-1.0 if args.duration is None else float(args.duration),
            filled_chunks=np.asarray(filled, dtype=np.float64).reshape(-1, 3),
        )
        for chunk_start, decoded_s, filled_s in filled:
            print(
                f"audio hole filled with {filled_s - decoded_s:.2f} s of silence "
                f"in the chunk at {chunk_start:.1f} s"
            )
        print(
            f"flux: {len(flux)} frames ({len(flux) * HOP_SAMPLES / SAMPLE_RATE:.0f} s) "
            f"-> {cache_path}"
        )
    reached = len(flux) * HOP_SAMPLES / SAMPLE_RATE
    expected = args.duration or source_coverage.source_seconds(args.video)
    coverage = source_coverage.check("serve_audio", reached, expected)
    z = robust_z(flux, args.silence)
    found = peaks(z, args.z_min, args.min_sep)
    out_csv = os.path.join(args.out, args.output)
    with open(out_csv, "w", newline="") as f:
        f.write("t,z\n")
        for t, zv in found:
            f.write(f"{t:.2f},{zv:.2f}\n")
    print(f"{len(found)} peaks (z >= {args.z_min}) -> {out_csv}")
    stage.finish(
        outputs={
            "frames": int(len(flux)),
            "peaks": len(found),
            "filled_chunks": None if filled is None else len(filled),
            "coverage": coverage,
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
