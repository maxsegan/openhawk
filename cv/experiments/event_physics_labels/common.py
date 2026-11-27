"""Shared paths and archive readers for the physics-checked event labels.

Inputs are read-only: published production matches under ``PRODUCTION`` and their source
videos. Dataset files (labels, crop shards) go under ``DATASET``; only small
summaries stay under ``ARTIFACTS``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
from collections.abc import Callable, Iterator
from pathlib import Path

DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
PRODUCTION = Path("data/runs/production")
DATASET = Path("data/datasets/event-physics-labels")
ARTIFACTS = DATA / "processed" / "event-physics-labels-20261009"
#: The ffmpeg production pinned (steps/*.json ``ffmpeg.path``); frame bytes depend on it.
FFMPEG_BIN = DATA / "tools" / "ffmpeg-8.0.1_4-d959337b" / "bin"
#: Production wrote runs under ``runs/``, later roots (``runs_b/``, ...) and ``product_work/``.
RUN_ROOT = re.compile(r"^processed/(?:production-20261005/runs[^/]*|product_work)/")


def published_matches() -> list[str]:
    return sorted(p.parent.name for p in PRODUCTION.glob("*/PUBLISHED.json"))


def stream_members(archive: Path, wanted: Callable[[str], bool]) -> Iterator[tuple[str, bytes]]:
    """(name, bytes) of every regular member of a ``.tar.zst`` whose name passes ``wanted``.

    One sequential pass; nothing is written to disk.
    """
    proc = subprocess.Popen(
        ["zstd", "--long=31", "-dc", str(archive)], stdout=subprocess.PIPE, bufsize=1 << 20
    )
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                if member.isfile() and wanted(member.name):
                    handle = tar.extractfile(member)
                    yield member.name, handle.read() if handle else b""
    finally:
        proc.stdout.close()
        proc.wait()


def run_relative(path: str, match_id: str) -> str:
    """A ``TENNIS_DATA_ROOT``-relative run path as the member name inside the match archives."""
    head = RUN_ROOT.match(path)
    if not head or not path[head.end() :].startswith(f"{match_id}/"):
        raise ValueError(f"{path} is not under a production run root of {match_id}")
    return path[head.end() + len(match_id) + 1 :]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json_bytes(raw: bytes):
    return json.load(io.BytesIO(raw))


def code_identity() -> dict:
    root = Path(__file__).resolve().parents[3]
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "status",
                    "--porcelain",
                    "--",
                    "cv/experiments/event_physics_labels",
                ],
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except OSError:
        commit, dirty = "", True
    return {"commit": commit, "dirty": dirty}
