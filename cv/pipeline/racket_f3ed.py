"""Optional label-free F3ED second opinion for the racket step.

``TENNIS_RACKET_F3ED=on`` enables the frozen ``untype`` rule from the pose/stroke
comparison. Native pictures are resized only for this model's declared 224-pixel input;
50/60 fps inputs keep every other frame. Missing pictures/inference are unavailable,
never evidence of no contact. The isolated worker holds its own GPU lease.

Assets (not fetched at inference): ``TENNIS_F3ED_CODE``, ``TENNIS_F3ED_WEIGHTS``
(directory containing config.json and checkpoint_049.pt), ``TENNIS_F3ED_PYTHON``.
Defaults live under TENNIS_DATA_ROOT/external/{F3Set,f3ed_weights,f3ed_venv}.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

from cv.pipeline import gpu_lease, provenance

ENV = "TENNIS_RACKET_F3ED"
VERSION = "f3ed_untype_v1"
HALF_S = 4.0
NEAR_S = 0.3
STRIDE = 2
ELEMENTS = (
    "near far deuce middle ad serve return stroke fh bh gs slice volley smash drop lob "
    "T B W CC DL DM II IO approach in winner forced-err unforced-err"
).split()
GROUPS = {"side": (0, 2), "shot": (5, 8), "hand": (8, 10), "technique": (10, 16)}


def enabled() -> bool:
    value = os.environ.get(ENV, "off")
    if value not in ("on", "off"):
        raise ValueError(f"{ENV} must be on or off, got {value!r}")
    return value == "on"


def root() -> Path:
    return Path(os.environ.get("TENNIS_DATA_ROOT", "data"))


def assets() -> dict[str, Path]:
    ext = root() / "external"
    return {
        "code": Path(os.environ.get("TENNIS_F3ED_CODE", str(ext / "F3Set"))).resolve(),
        "weights": Path(os.environ.get("TENNIS_F3ED_WEIGHTS", str(ext / "f3ed_weights"))).resolve(),
        "python": Path(
            os.environ.get("TENNIS_F3ED_PYTHON", str(ext / "f3ed_venv/bin/python"))
        ).absolute(),
    }


def normal_hand(value) -> str | None:
    return {"l": "LH", "lh": "LH", "left": "LH", "r": "RH", "rh": "RH", "right": "RH"}.get(
        str(value or "").lower()
    )


def name_key(value: str) -> str:
    return " ".join(
        "".join(c for c in unicodedata.normalize("NFKD", value) if not unicodedata.combining(c))
        .replace("-", " ")
        .lower()
        .split()
    )


@lru_cache(maxsize=4)
def player_hands(data_root: Path) -> tuple[dict, list[dict]]:
    """Existing metadata table handedness, using full player names (ambiguous names abstain)."""
    values: dict[str, set[str]] = {}
    sources = []
    metadata = data_root / "external/match_metadata/tennis_sackmann"
    for tour in ("atp", "wta"):
        path = metadata / tour / f"{tour}_players.csv"
        if not path.is_file():
            continue
        sources.append(provenance.file_record(path))
        with path.open() as handle:
            for row in csv.DictReader(handle):
                hand = normal_hand(row.get("hand"))
                if hand:
                    key = name_key(f"{row['name_first']} {row['name_last']}")
                    values.setdefault(key, set()).add(hand)
    return {k: next(iter(v)) for k, v in values.items() if len(v) == 1}, sources


def handedness(contact: dict) -> dict:
    """Per-end dominant hand, never inferred from the nearest wrist on a two-handed shot.

    Explicit per-end/contact handedness wins; otherwise resolve the existing player
    names against the existing metadata table. Unknown ends use the model's RH default,
    with the assumption recorded. End changes follow each document's player names.
    """
    lookup, _ = player_hands(root())
    names = contact.get("player_names") or {}
    explicit = contact.get("player_handedness") or {}
    out = {}
    for side in ("far", "near"):
        value = normal_hand(explicit.get(side))
        source = "contact.player_handedness"
        if value is None and side == contact.get("side"):
            value = normal_hand(contact.get("handedness"))
            source = "contact.handedness"
        if value is None:
            value = lookup.get(name_key(names.get(side) or ""))
            source = "player_metadata"
        out[side] = {"hand": value or "RH", "source": source if value else "assumed_RH"}
    return out


def decode(hit: np.ndarray, elements: np.ndarray) -> list[dict]:
    """Published hit-class winner plus five-step NMS, as in the comparison lane."""
    rows = []
    for i in range(len(hit)):
        window = hit[max(0, i - 2) : i + 3, 0]
        if hit[i].argmax() != 1 or hit[i, 0] != window.min():
            continue
        row = {"step": i, "score": float(hit[i, 1])}
        for group, (lo, hi) in GROUPS.items():
            row[group] = ELEMENTS[lo + int(elements[i, lo:hi].argmax())]
            row[f"{group}_p"] = float(elements[i, lo:hi].max())
        rows.append(row)
    return rows


def summarize(meta: dict, hit: np.ndarray, elements: np.ndarray) -> dict:
    hits = decode(hit, elements)
    native = meta["native_frames"]
    # Use the actual sub-frame contact epoch and native cadence, not integer rounding.
    candidates = []
    for h in hits:
        frame = native[h["step"] * STRIDE]
        dt = (frame - meta["contact_frame"]) / meta["native_fps"]
        if abs(dt) <= NEAR_S:
            candidates.append({**h, "native_frame": frame, "dt_s": round(dt, 4)})
    nearest = min(candidates, key=lambda h: abs(h["dt_s"]), default=None)
    same_side = nearest is not None and nearest["side"] == meta["side"]
    stroke = None
    if same_side:
        stroke = (
            "serve"
            if nearest["shot"] == "serve"
            else {"fh": "forehand", "bh": "backhand"}[nearest["hand"]]
        )
    return {
        "version": VERSION,
        "status": "ok",
        "hit": nearest,
        "stroke_type": stroke,
        "hits_in_window": len(hits),
        "no_contact_in_clip_signal": nearest is None,
        "no_hit_in_window": not hits,
        "side_agrees": same_side if nearest else None,
        "handedness": meta["handedness"],
        "native_frames": [native[0], native[-1]],
        "native_fps": meta["native_fps"],
        "sample_step": meta["sample_step"],
        "signal_scope": "no decoded hit within 0.3s of supplied contact; not proof of no contact",
    }


def apply(record: dict, result: dict) -> None:
    """Annotate every contact; untype only a sided, matched gs/slice disagreement."""
    record["f3ed"] = result
    record["stroke_type"] = result.get("stroke_type")
    hit = result.get("hit") or {}
    check = {"gs": "topspin", "slice": "slice"}.get(hit.get("technique"))
    pc = record.get("path_class") or {}
    label = pc.get("label")
    base = "slice" if label and label.startswith("slice") else label
    if (
        result.get("status") == "ok"
        and result.get("side_agrees")
        and hit.get("shot") != "serve"
        and not record.get("serve")
        and record.get("status") in ("ok", "type_only")
        and base in ("topspin", "slice")
        and check is not None
        and base != check
    ):
        record["f3ed"] = {
            **result,
            "action": "untype_disagreement",
            "racket_type": label,
            "racket_type_confidence": record.get("type_confidence"),
        }
        record["path_class"] = {**pc, "label": "unresolved", "type_source": VERSION}
        record["type_confidence"] = {"label": "none", "source": VERSION}
    else:
        record["f3ed"] = {**result, "action": "keep"}


def prepare(contacts: list[dict], frame_path, work: Path) -> tuple[list[dict], dict[int, dict]]:
    import cv2

    cv2.setNumThreads(1)
    videos, unavailable = [], {}
    for i, c in enumerate(contacts):
        fps, centre = c["fps"], round(c["frame"])
        step = 2 if fps > 40 else 1
        half = math.ceil(HALF_S * fps)
        lo, hi = c.get("frame_range") or (1, 10**9)
        # Anchor sampling on the contact parity, even when half is odd.
        wanted = [
            f
            for f in range(centre - half, centre + half + 1)
            if lo <= f <= hi and (f - centre) % step == 0
        ]
        paths = [Path(frame_path(c, f)) for f in wanted]
        if not wanted or not all(p.is_file() for p in paths):
            unavailable[i] = {
                "version": VERSION,
                "status": "unavailable_frames",
                "stroke_type": None,
                "no_contact_in_clip_signal": None,
            }
            continue
        dest = work / "frames" / str(i)
        dest.mkdir(parents=True, exist_ok=True)
        for j, path in enumerate(paths):
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError(f"unreadable F3ED input: {path}")
            h, w = img.shape[:2]
            small = cv2.resize(img, (round(w * 224 / h), 224), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(dest / f"{j:06d}.jpg"), small):
                raise OSError(f"cannot write F3ED input {dest}")
        hands = handedness(c)
        videos.append(
            {
                "key": str(i),
                "native_frames": wanted,
                "contact_frame": c["frame"],
                "native_fps": fps,
                "fps": fps / step,
                "sample_step": step,
                "side": c["side"],
                "handedness": hands,
                "match": c.get("match"),
                "clip": c.get("clip"),
                "source_frames_sha256": hashlib.sha256(
                    json.dumps(
                        [[f, provenance.file_sha256(path)] for f, path in zip(wanted, paths)]
                    ).encode()
                ).hexdigest(),
            }
        )
    (work / "videos.json").write_text(json.dumps(videos))
    return videos, unavailable


def run(contacts: list[dict], records: list[dict], frame_path, work: Path, device="0") -> dict:
    """Run once per racket batch; errors are explicit and preserve the racket calls."""
    started = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    paths = assets()
    try:
        required = [
            paths["python"],
            paths["code"] / "train_f3set_f3ed.py",
            paths["weights"] / "config.json",
            paths["weights"] / "checkpoint_049.pt",
        ]
        for p in required:
            if not p.is_file():
                raise FileNotFoundError(p)
        prepare_start = time.monotonic()
        videos, results = prepare(contacts, frame_path, work)
        prepare_s = time.monotonic() - prepare_start
        receipt = {
            "version": VERSION,
            "rule": "untype_disagreement",
            "paid_calls": 0,
            "paid_usd": 0,
            "config": provenance.file_record(required[2]),
            "checkpoint": provenance.file_record(required[3]),
            "code": provenance.git_record(paths["code"]),
            "wrapper": provenance.file_record(Path(__file__)),
            "worker": provenance.file_record(Path(__file__).with_name("racket_f3ed_worker.py")),
            "player_metadata_tables": player_hands(root())[1],
            "input_manifest": provenance.file_record(work / "videos.json"),
        }
        (work / "receipt.json").write_text(json.dumps(receipt))
        gpu_s = 0.0
        worker_s = 0.0
        if videos:
            cmd = [
                str(paths["python"]),
                "-I",
                str(Path(__file__).with_name("racket_f3ed_worker.py")),
                "--work",
                str(work.resolve()),
                "--code",
                str(paths["code"]),
                "--weights",
                str(paths["weights"]),
                "--device",
                device,
            ]
            worker_start = time.monotonic()
            with (work / "worker.log").open("w") as log:
                completed = gpu_lease.run(
                    cmd,
                    stage="racket_f3ed",
                    need_gb=4,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=900,
                )
            worker_s = time.monotonic() - worker_start
            if completed.returncode:
                raise RuntimeError(
                    f"F3ED worker exit {completed.returncode}; {work / 'worker.log'}"
                )
            with np.load(work / "scores.npz") as scores:
                gpu_s = float(scores["seconds"])
                for v in videos:
                    key = v["key"]
                    results[int(key)] = summarize(v, scores[f"hit__{key}"], scores[f"el__{key}"])
        for i, rec in enumerate(records):
            apply(rec, results[i])
        return {
            "status": "ok",
            "wall_s": round(time.monotonic() - started, 3),
            "gpu_inference_s": gpu_s,
            "prepare_s": prepare_s,
            "worker_wall_s": worker_s,
            "model_input_frames": sum(len(v["native_frames"]) for v in videos),
            "contacts": len(contacts),
            "inferred": len(videos),
            "receipt": str(work / "receipt.json"),
            "paid_usd": 0,
        }
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        error = {
            "version": VERSION,
            "status": "inference_error",
            "error": str(exc),
            "stroke_type": None,
            "no_contact_in_clip_signal": None,
        }
        for rec in records:
            apply(rec, error.copy())
        return {
            "status": "inference_error",
            "error": str(exc),
            "wall_s": time.monotonic() - started,
            "paid_usd": 0,
        }
    finally:
        # These are owned 224-pixel model inputs, reproducible from the native-frame
        # manifest. Keep observations, manifests, scores, receipts and worker logs.
        shutil.rmtree(work / "frames", ignore_errors=True)
