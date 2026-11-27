"""Source resolution tier and the sub-1080 ingest adapter (owner 2026-10-26: screened 720p tier).

The pipeline is canonical at 1920x1080 and refuses smaller sources
(``broadcast_source.py``: "canonical minimum is 1920x1080"). The 720p trial
(``cv/experiments/trial_720p/REPORT.md``) measured that a 720p source lanczos-upscaled to
1920x1080 keeps ~0.90x of 1080p flight yield with no rise in wrong accepts, but only on standard
centred main-camera feeds; a 720p source is therefore accepted only after a court
screen passed.

Tiers (``source_resolution_tier`` in ``MATCH_RESULT.json``, ``DATA_VERSION.json`` and the
explorer, so 720p data is always identifiable):

* ``native_1080``: the source is 1080p or larger; nothing changes.
* ``screened_720``: a 720p..1079p source that passed a court screen, ingested
  through the upscale adapter below. The manifest beside the video carries the tier and
  the screen record.

``--sub1080-ingest`` on ``product_runner`` (default ``refuse``: the pin is unchanged):
``upscale_screened`` upscales only a source whose manifest records a screened_720 pass;
``upscale`` upscales any 720p..1079p source (development runs; the tier is still recorded as
``unscreened_720``). The upscaled file is cached in ``OUT/source_ingest/`` with a receipt binding it
to the original's size and sha256; every later step reads it in place of the original.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from cv.pipeline import ffmpeg_pin
from cv.pipeline.resolution import FrameSize, source_geometry_refusal

SCHEMA = "source_resolution_v1"
RECORD = "SOURCE_RESOLUTION.json"
NATIVE_1080 = "native_1080"
SCREENED_720 = "screened_720"
UNSCREENED_720 = "unscreened_720"
TIERS = (NATIVE_1080, SCREENED_720, UNSCREENED_720)
INGEST_MODES = ("refuse", "upscale_screened", "upscale")
CANONICAL_HEIGHT = 1080
TIER_MINIMUM_HEIGHT = 720
#: The 720p tier field name in the manifest beside a video.
ARCHIVE_TIER_FIELD = "source_resolution_tier"
#: Trial measurement (paired panel D, AA_final 134 -> 121 of 172 origins): R = 0.90 [0.84, 0.96].
MEASURED_YIELD_FACTOR = {"ratio": 0.90, "interval_95": [0.84, 0.96], "source": "trial_720p"}
ADAPTER = {
    "name": "lanczos_upscale_1080_v1",
    "method": (
        "ffmpeg scale=1920:1080:flags=lanczos, libx264 preset fast crf 16 yuv420p, "
        "fps_mode passthrough, audio copy (cv/experiments/trial_720p/upscale_ingest.sh)"
    ),
}


def _ffmpeg() -> str:
    pinned = ffmpeg_pin.local_dir() / "bin" / "ffmpeg"
    return str(pinned) if pinned.exists() else (shutil.which("ffmpeg") or "ffmpeg")


def _ffprobe() -> str:
    return str(Path(_ffmpeg()).with_name("ffprobe"))


def probe(path: Path, *, count_packets: bool = False) -> dict[str, Any]:
    command = [_ffprobe(), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    if count_packets:
        command.insert(3, "-count_packets")
    data = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "r_frame_rate": video.get("r_frame_rate"),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "duration": float(data["format"].get("duration") or 0),
        "bit_rate": int(data["format"].get("bit_rate") or 0),
        **({"packets": int(video.get("nb_read_packets") or 0)} if count_packets else {}),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 23), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archive_manifest(video: Path) -> dict[str, Any] | None:
    """The manifest beside a video (``<video>.manifest.json``), if any."""
    path = video.with_name(video.name + ".manifest.json")
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def archive_screen(video: Path) -> dict[str, Any] | None:
    """The manifest's screened_720 record for this video, when its screen passed."""
    manifest = archive_manifest(video) or {}
    if manifest.get(ARCHIVE_TIER_FIELD) != SCREENED_720:
        return None
    screen = manifest.get("court_screen") or {}
    return screen if screen.get("verdict") == "pass" else None


def upscale(video: Path, out_dir: Path, *, threads: int = 5) -> tuple[Path, dict[str, Any]]:
    """Lanczos-upscale to 1920x1080 (frames 1:1); cached by content identity.

    A cached file is reused only when its receipt names this adapter and the original's sha256
    and the cached output still has the sha256 the receipt recorded (sizes alone do not bind a
    replaced or re-encoded source, nor a cache made by another adapter version).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{video.stem}.1080up.mp4"
    receipt_path = target.with_name(target.name + ".receipt.json")
    size = video.stat().st_size
    source_sha = sha256_file(video)
    if receipt_path.exists() and target.exists():
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt.get("adapter") == ADAPTER
            and receipt["source"].get("sha256") == source_sha
            and receipt["output"]["bytes"] == target.stat().st_size
            and receipt["output"].get("sha256") == sha256_file(target)
        ):
            return target, receipt
    partial = target.with_name(target.stem + ".tmp.mp4")
    subprocess.run(
        [
            _ffmpeg(),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-vf",
            "scale=1920:1080:flags=lanczos",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            str(threads),
            "-fps_mode",
            "passthrough",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(partial),
        ],
        check=True,
    )
    source, output = probe(video, count_packets=True), probe(partial, count_packets=True)
    if source["packets"] != output["packets"]:
        partial.unlink()
        raise RuntimeError(
            f"upscale changed the frame count {source['packets']} -> {output['packets']}"
        )
    os.replace(partial, target)
    receipt = {
        "schema": "source_upscale_receipt_v1",
        "adapter": ADAPTER,
        "source": {"path": str(video), "bytes": size, "sha256": source_sha, **source},
        "output": {
            "path": str(target),
            "bytes": target.stat().st_size,
            "sha256": sha256_file(target),
            **output,
        },
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return target, receipt


def resolve_ingest(video: Path, out: Path, mode: str) -> tuple[Path, dict[str, Any]]:
    """The video every step reads, and the tier record (written to ``OUT/SOURCE_RESOLUTION.json``).

    A source meeting the native minimum (1920x1080, ``resolution.meets_native_tracking_minimum``)
    is returned unchanged as ``native_1080``; one refused by ``resolution.source_geometry_refusal``
    (``narrow_1080``, ``non_16x9``) is returned unchanged and refused. A sub-1080 source is
    returned unchanged under ``refuse`` (the upstream then refuses it, as before) and when it is
    below the tier floor; otherwise it is upscaled and the tier recorded.
    """
    if mode not in INGEST_MODES:
        raise ValueError(f"unknown sub-1080 ingest mode {mode!r}")
    facts = probe(video)
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "ingest_mode": mode,
        "native": {"width": facts["width"], "height": facts["height"]},
    }
    size = FrameSize(facts["width"], facts["height"])
    geometry = source_geometry_refusal(size)
    if geometry is None and facts["height"] >= CANONICAL_HEIGHT:
        record.update(tier=NATIVE_1080, ingest_video=str(video))
        return video, record
    if geometry is not None:
        # One predicate with broadcast_source's check (pin-fix 2026-11-12): a narrow 1080
        # source is not native and is never stretched; a non-16:9 source is not upscaled.
        record.update(tier=None, refused=geometry, ingest_video=str(video))
        return video, record
    screen = archive_screen(video)
    if (
        mode == "refuse"
        or facts["height"] < TIER_MINIMUM_HEIGHT
        or (mode == "upscale_screened" and screen is None)
    ):
        record.update(
            tier=None,
            refused=(
                "below_tier_minimum"
                if facts["height"] < TIER_MINIMUM_HEIGHT
                else "ingest_mode_refuse"
                if mode == "refuse"
                else "no_screened_720_archive_record"
            ),
            ingest_video=str(video),
        )
        return video, record
    target, receipt = upscale(video, out / "source_ingest")
    record.update(
        tier=SCREENED_720 if screen is not None else UNSCREENED_720,
        original_video=str(video),
        ingest_video=str(target),
        adapter=ADAPTER,
        upscale_receipt=receipt,
        court_screen=screen,
        measured_yield_factor=MEASURED_YIELD_FACTOR,
    )
    return target, record


def match_result_fields(out: Path) -> dict[str, Any]:
    """The ``MATCH_RESULT.json`` fields: ``source_resolution_tier`` and the full record."""
    try:
        record = json.loads((out / RECORD).read_text())
    except (OSError, ValueError):
        record = None
    if record is None:
        return {"source_resolution_tier": None, "source_resolution": None}
    return {"source_resolution_tier": record.get("tier"), "source_resolution": record}
