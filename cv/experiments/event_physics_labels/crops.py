"""Re-cut the event model's input crops for the physics-label windows from the source videos.

Question: can the exact production crops behind each label be rebuilt after compaction deleted
them? Production cut its crops (``event_crops_v1``: 16-frame 192x108 tight sequence, 384x216
context, 0.5 s log-mel) from native JPEG frames that compaction also deleted. This module

1. picks the rows to keep per match (every physics-implied missed event at +-``MISS_ROWS``,
   a type-stratified sample of physics-checked events at their detector and fitted rows, every
   hard negative at +-1, a sample of ordinary physics negatives); a row must be one production
   scored (``event_emissions.predictions.npz``), so its crop centre is production's own;
2. re-extracts, per needed point, exactly the pictures those rows read (each row's 16-frame
   unique-exposure sequence, by production's cadence rules) with the ffmpeg production pinned
   and production's own command (``players.native_extract_command``, measured native epochs,
   plus a frame-index select so unread pictures are decoded but not encoded), and checks EVERY
   extracted JPEG against the sha256 production recorded in its extraction receipt
   (``archive/s6_frames.tar.zst``); a clip with any mismatch is dropped;
3. cuts the rows with production's own ``event_crops.build_broadcast_shard`` (CPU decode),
   at production's recorded centres, audio from the same source reel and point windows, and
   writes one uncompressed shard per match plus a ``CropStore``-readable manifest whose rows
   are production's own ``rows_index`` entries, so the trainer reads it unchanged.

No GPU. Writes <DATASET>/crops/<match>/{<match>.npz, manifest.json, ROWS.json, RECUT.json} and a
local copy of RECUT.json under <ARTIFACTS>/recut/.

Usage: python -m cv.experiments.event_physics_labels.crops [--matches M ...] [--jobs 3]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from cv.experiments.event_physics_labels import exclusions
from cv.experiments.event_physics_labels.common import (
    ARTIFACTS,
    DATASET,
    FFMPEG_BIN,
    PRODUCTION,
    code_identity,
    load_json_bytes,
    published_matches,
    sha256_file,
    stream_members,
)

SCHEMA = "event_physics_labels_recut_v1"
SCRATCH = ARTIFACTS / "scratch" / "recut"
#: Rows kept around a physics-implied missed event (the label time is uncertain to ~1 frame).
MISS_ROWS = 1
#: Physics-checked events kept per match (all net hits first, then contacts/bounces evenly).
CHECKED_CAP = 300
#: Hard-negative candidates per match (each +-1 row) and ordinary negative rows per match.
HARD_CAP = 150
NEGATIVE_CAP = 300
#: Clips extracted, verified and cut together before their pictures are deleted (local disk).
CLIP_BATCH = 8
UPSTREAM_FILES = (
    "event_crops_v1/manifest.json",
    "event_emissions.predictions.npz",
)
MATCH_FILES = (
    "frame_cadence_v1.json",
    "audit_frames_native_1080.coordinates.json",
    "audit_reel_point_map.csv",
    "contact_audio_scores_16k_native_v1.npz",
)


def _rng(match_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(match_id.encode()).hexdigest()[:12], 16))


def select_rows(doc: dict, available: dict[str, set[int]]) -> tuple[dict, Counter]:
    """{(clip, frame): {"roles": [...], "labels": [...]}} chosen from one label file."""
    match_id = doc["match_id"]
    rng = _rng(match_id)
    chosen: dict[tuple[str, int], dict] = {}
    counts: Counter = Counter()

    def add(clip: str, frame: int, role: str, ref: str) -> bool:
        if frame not in available.get(clip, ()):
            counts[f"row_outside_production_scope:{role}"] += 1
            return False
        entry = chosen.setdefault((clip, frame), {"roles": [], "refs": []})
        entry["roles"].append(role)
        entry["refs"].append(ref)
        return True

    checked: dict[str, list] = defaultdict(list)
    for a in doc["attempts"]:
        clip = a["clip"]
        for i, e in enumerate(a["events"]):
            ref = f"{a['attempt']}#e{i}"
            times = [
                e[k]
                for k in ("detector_frame", "fitted_frame", "supplied_frame")
                if e[k] is not None
            ]
            if e["kind"] == "physics_implied_missed":
                frames = {
                    int(round(t)) + d for t in times for d in range(-MISS_ROWS, MISS_ROWS + 1)
                }
                kept = [add(clip, f, "missed", ref) for f in sorted(frames)]
                counts["missed_events"] += 1
                counts["missed_events_cut"] += any(kept)
            elif e["kind"] == "physics_checked":
                checked[e["event_type"]].append((clip, ref, sorted({int(round(t)) for t in times})))
        hard = a["hard_negatives"]
        for h in hard:
            counts["hard_negative_candidates"] += 1
        a["_hard"] = hard
    # physics-checked: all net hits, then contacts and bounces evenly up to the cap
    pool = checked.get("net_hit", [])[:]
    for kind in ("contact", "bounce"):
        rng.shuffle(checked.get(kind, []))
    room = max(CHECKED_CAP - len(pool), 0)
    per = room // 2
    pool += checked.get("contact", [])[:per] + checked.get("bounce", [])[: room - per]
    for clip, ref, frames in pool:
        kept = [add(clip, f, "checked", ref) for f in frames]
        counts["checked_events_cut"] += any(kept)
    counts["checked_events"] = sum(len(v) for v in checked.values())
    hards = [
        (a["clip"], f"{a['attempt']}#h{i}", h)
        for a in doc["attempts"]
        for i, h in enumerate(a["_hard"])
    ]
    rng.shuffle(hards)
    for clip, ref, h in hards[:HARD_CAP]:
        kept = [add(clip, h["row_frame"] + d, "hard_negative", ref) for d in (-1, 0, 1)]
        counts["hard_negatives_cut"] += any(kept)
    negatives = [
        (a["clip"], f"{a['attempt']}#n{n['flight']}", f)
        for a in doc["attempts"]
        for n in a["negatives"]
        for lo, hi in n["ranges"]
        for f in range(lo, hi + 1)
    ]
    counts["negative_rows_available"] = len(negatives)
    for clip, ref, f in rng.sample(negatives, min(NEGATIVE_CAP, len(negatives))):
        counts["negative_rows_cut"] += add(clip, f, "negative", ref)
    for a in doc["attempts"]:
        a.pop("_hard", None)
    return chosen, counts


def _receipts(match_dir: Path) -> dict[str, dict]:
    out = {}
    for name, raw in stream_members(
        match_dir / "archive" / "s6_frames.tar.zst",
        lambda n: n.endswith("/extraction_receipt.json"),
    ):
        clip = name.split("/audit_frames_native_1080/")[1].split("/")[0]
        out[clip] = load_json_bytes(raw)
    return out


def _stage_match_root(match_id: str, work: Path) -> tuple[dict, dict]:
    """Copy the small upstream inputs the cut reads into ``work/<match>`` (no pictures)."""
    root = work / match_id
    root.mkdir(parents=True, exist_ok=True)
    wanted = {f"upstream/{n}" for n in UPSTREAM_FILES} | {
        f"upstream/{match_id}/{n}" for n in MATCH_FILES
    }
    manifest, predictions = None, None
    for name, raw in stream_members(
        PRODUCTION / match_id / "archive" / "upstream.tar.zst", lambda n: n in wanted
    ):
        tail = name.rsplit("/", 1)[-1]
        if tail == "manifest.json":
            manifest = load_json_bytes(raw)
        elif tail == "event_emissions.predictions.npz":
            with np.load(io.BytesIO(raw), allow_pickle=False) as z:
                predictions = {
                    k: z[k]
                    for k in ("clips", "frames", "centres", "track_observed", "probabilities")
                }
        else:
            (root / tail).write_bytes(raw)
    if manifest is None or predictions is None:
        raise RuntimeError("crop manifest or predictions missing from the upstream archive")
    return manifest, predictions


def needed_frames(rows: list[int], duplicates: list[int], total: int) -> list[int]:
    """Every picture the rows' 16-frame sequences and context crops read (production rules)."""
    from cv.pipeline.event_crops import sequence_frames, unique_exposures

    exposures = unique_exposures(duplicates, total)
    out = set(rows)
    for frame in rows:
        out.update(sequence_frames(exposures, frame))
    return sorted(out)


def _extract_clip(video: str, receipt: dict, frames: list[int], fps: float, out: Path) -> dict:
    """Production's extraction command, encoding only ``frames``; sha256-check every picture.

    The seek, decode and JPEG settings are production's (``players.native_extract_command``
    with measured native epochs); a frame-index ``select`` after production's own PTS select
    skips encoding the pictures no crop reads. Pictures are named by their production frame.
    The last needed frame bounds the exposure list exactly as the full clip would (no row's
    sequence reaches past it), so the cut is unchanged.
    """
    from cv.pipeline.players import native_extract_command, native_frame_window

    point = receipt["identity"]["point"]
    start, _ = native_frame_window(point["t0"], point["t1"], fps)
    out.mkdir(parents=True, exist_ok=True)
    command, _, _ = native_extract_command(
        video,
        str(out / "o_%06d.jpg"),
        start,
        start + frames[-1] - 1,
        fps,
        native=True,
        measured_native_epochs=True,
    )
    spans = ranges(frames)
    terms = "+".join(f"between(n\\,{a - 1}\\,{b - 1})" for a, b in spans)
    vf = command.index("-vf") + 1
    if not command[vf].endswith(",showinfo"):
        raise RuntimeError("production extraction filter changed")
    command[vf] = command[vf].removesuffix(",showinfo") + f",select={terms},showinfo"
    command[command.index("-frames:v") + 1] = str(len(frames))
    with (out / "native_extraction.log").open("w") as log:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=log)
    produced = sorted(out.glob("o_*.jpg"))
    expected = {f["name"]: f["sha256"] for f in receipt["frames"]}
    same = differ = 0
    for path, frame in zip(produced, frames):
        name = f"f_{frame:04d}.jpg"
        if hashlib.sha256(path.read_bytes()).hexdigest() == expected.get(name):
            same += 1
        else:
            differ += 1
        path.rename(out / name)
    return {
        "requested": len(frames),
        "produced": len(produced),
        "identical": same,
        "different": differ,
        "decoded_through": frames[-1],
    }


def ranges(frames: list[int]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [(a, b) for a, b in out]


def recut(match_id: str) -> dict:
    from cv.pipeline.event_crops import ShardRow, build_broadcast_shard

    t0 = time.time()
    os.environ["PATH"] = f"{FFMPEG_BIN}:{os.environ.get('PATH', '')}"
    labels = DATASET / "labels" / f"{match_id}.json.gz"
    with gzip.open(labels, "rt") as handle:
        doc = json.load(handle)
    work = SCRATCH / match_id
    shutil.rmtree(work, ignore_errors=True)
    manifest, pred = _stage_match_root(match_id, work)
    root = work / match_id
    video = json.loads((PRODUCTION / match_id / "RECEIPT.json").read_text())["video"]
    (root / "audit_reel_native_1080.mp4").symlink_to(video)  # read-only: the source video
    fps = float(json.loads((root / "audit_frames_native_1080.coordinates.json").read_text())["fps"])
    shard_meta = next(s for s in manifest["shards"] if s["broadcast"] == match_id)
    index = {}
    available: dict[str, set[int]] = defaultdict(set)
    for i, (c, f) in enumerate(zip(pred["clips"], pred["frames"], strict=True)):
        clip = str(c).rsplit("__", 1)[-1]
        index[(clip, int(f))] = i
        available[clip].add(int(f))
    rows_index = [r for r in manifest["rows_index"] if r["broadcast"] == match_id]
    if len(rows_index) != len(pred["frames"]) or any(
        (r["clip"], r["frame"]) != (str(c), int(f))
        for r, c, f in zip(rows_index[:200], pred["clips"][:200], pred["frames"][:200])
    ):
        raise RuntimeError("crop manifest rows and prediction rows disagree")
    chosen, counts = select_rows(doc, available)
    receipts = _receipts(PRODUCTION / match_id)
    by_clip: dict[str, list[int]] = defaultdict(list)
    for clip, frame in chosen:
        by_clip[clip].append(frame)
    from cv.pipeline.event_crops import _cadence, point_windows

    setup = (
        {},
        1.0,
        1.0,
        shard_meta.get("track_coordinate_space"),
        fps,
        _cadence(root),
        point_windows(root),
    )
    frames_check: Counter = Counter()
    dropped = []
    parts: list[dict] = []
    rows: list[tuple[str, int]] = []
    shard_rows: list[ShardRow] = []
    missing = audio = 0
    clips = sorted(by_clip)
    for start in range(0, len(clips), CLIP_BATCH):
        batch_rows = []
        for clip in clips[start : start + CLIP_BATCH]:
            receipt = receipts.get(clip)
            if receipt is None:
                dropped.append([clip, "no_extraction_receipt"])
                continue
            frames = sorted(by_clip[clip])
            total = len(receipt["frames"])
            pictures = [
                f for f in needed_frames(frames, setup[5].get(clip, []), total) if f <= total
            ]
            check = _extract_clip(
                video, receipt, pictures, fps, root / "audit_frames_native_1080" / clip
            )
            frames_check.update(check)
            if check["different"] or check["produced"] != check["requested"]:
                dropped.append([clip, f"frames {check}"])
                continue
            for f in frames:
                i = index[(clip, f)]
                batch_rows.append(
                    ShardRow(
                        clip=clip,
                        frame=f,
                        centre_x=float(pred["centres"][i, 0]),
                        centre_y=float(pred["centres"][i, 1]),
                        track_observed=bool(pred["track_observed"][i]),
                    )
                )
        if batch_rows:
            members: dict = {}
            info = build_broadcast_shard(
                work, match_id, batch_rows, None, keep=members, setup=setup
            )
            missing += info["missing_source_frames"]
            audio += info["audio_rows"]
            parts.append({k: np.asarray(v) for k, v in members.items()})
            shard_rows += batch_rows
            rows += [(r.clip, r.frame) for r in batch_rows]
        shutil.rmtree(root / "audit_frames_native_1080", ignore_errors=True)
    out_dir = DATASET / "crops" / match_id
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / f"{match_id}.npz"
    merged = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    tmp = shard_path.with_name(shard_path.name + ".tmp.npz")
    np.savez(tmp, **merged)
    tmp.replace(shard_path)
    clips_out = [str(c) for c in merged["clips"]]
    frames_out = [int(f) for f in merged["frames"]]
    centres_out = merged["centres"]
    del merged
    full = [f"{match_id}__{c}" for c, _ in rows]
    if clips_out != full or frames_out != [f for _, f in rows]:
        raise RuntimeError("shard row order differs from the selection")
    expected_centres = np.asarray([[r.centre_x, r.centre_y] for r in shard_rows], dtype=np.float32)
    centres_equal = bool(np.array_equal(centres_out, expected_centres))
    sub_rows = [rows_index[index[(c, f)]] for c, f in rows]
    shard_sha = sha256_file(shard_path)
    sub_manifest = {
        **{k: v for k, v in manifest.items() if k not in ("rows_index", "shards", "rows", "fused")},
        "rows": len(sub_rows),
        "rows_index": sub_rows,
        "shards": [
            {
                **shard_meta,
                "path": str(shard_path),
                "rows": len(sub_rows),
                "bytes": shard_path.stat().st_size,
                "sha256": shard_sha,
                "subset_of": shard_meta.get("path"),
                "subset_rule": "physics-label rows, re-cut from the source video (event_physics_labels.crops)",
                "missing_source_frames": missing,
                "audio_rows": audio,
            }
        ],
    }
    (out_dir / "manifest.json").write_text(json.dumps(sub_manifest))
    roles = {f"{c}:{f}": chosen[(c, f)] for c, f in rows}
    (out_dir / "ROWS.json").write_text(json.dumps(roles))
    report = {
        "schema": SCHEMA,
        "match_id": match_id,
        "labels": str(labels),
        "labels_sha256": sha256_file(labels),
        "video": video,
        "ffmpeg": str(FFMPEG_BIN / "ffmpeg"),
        "code": code_identity(),
        "rules": {
            "miss_rows": MISS_ROWS,
            "checked_cap": CHECKED_CAP,
            "hard_cap": HARD_CAP,
            "negative_cap": NEGATIVE_CAP,
            "pictures": "only frames the rows' sequences read (production cadence rules)",
        },
        "selection": dict(counts),
        "rows": len(rows),
        "rows_by_role": dict(Counter(r for v in roles.values() for r in set(v["roles"]))),
        "clips": len({c for c, _ in rows}),
        "clips_dropped": dropped,
        "frames_check": dict(frames_check),
        "centres_equal_production": centres_equal,
        "missing_source_frames": missing,
        "audio_rows": audio,
        "shard": str(shard_path),
        "shard_bytes": shard_path.stat().st_size,
        "shard_sha256": shard_sha,
        "manifest_sha256": sha256_file(out_dir / "manifest.json"),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "RECUT.json").write_text(json.dumps(report, indent=1))
    local = ARTIFACTS / "recut" / f"{match_id}.json"
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(report, indent=1))
    shutil.rmtree(work, ignore_errors=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--matches", nargs="*")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    eligible = exclusions.eligible(published_matches())
    labelled = {p.name.removesuffix(".json.gz") for p in (DATASET / "labels").glob("*.json.gz")}
    todo = [m for m in (args.matches or eligible) if m in eligible and m in labelled]
    if args.matches and len(todo) != len(args.matches):
        raise SystemExit("refusing: a requested match is not eligible or not labelled")
    if not args.redo:
        todo = [m for m in todo if not (ARTIFACTS / "recut" / f"{m}.json").is_file()]
    print(f"{len(todo)} matches to re-cut", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(recut, m): m for m in todo}
        for fut in as_completed(futures):
            m = futures[fut]
            try:
                r = fut.result()
                print(
                    m,
                    r["seconds"],
                    r["rows"],
                    r["frames_check"],
                    len(r["clips_dropped"]),
                    r["centres_equal_production"],
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001 - one bad match must not stop the rest
                print(m, "FAILED", repr(error), flush=True)
                shutil.rmtree(SCRATCH / m, ignore_errors=True)


if __name__ == "__main__":
    main()
