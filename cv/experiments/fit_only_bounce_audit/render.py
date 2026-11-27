"""Blind evidence renders for the fit-only bounce audit (same render for both arms).

Question: what does the broadcast actually show at a validated flight's modelled bounce?
Per sampled case this re-decodes native frames around the bounce from the source
video with production's pinned ffmpeg and production's extraction command (CPU), checks every
picture against the sha256 in production's extraction receipt, and draws on top only what the
product published: the fitted flight states of the point document projected through the
fitter's own per-frame camera (``fit/attempts/<key>/inputs/cameras.json`` from the S6 archive,
checked against the document's bound sha256) and the modelled bounce point. Nothing about the
detector record (the arm) is drawn or written into the render folder.

Images per case (``<renders>/<case_id>/``):

1. ``1_full_clean.jpg``: the full native broadcast frame nearest the modelled bounce.
2. ``2_full_overlay.jpg``: the same frame with the fitted path (yellow), the modelled bounce
   (red ring) and the zoom box (white).
3. ``3_sequence.jpg``: clean zoomed tiles of consecutive native frames -12..+12 around it.
4. ``4_trail.jpg``: zoom at the bounce frame (clean), a clean motion composite of frames
   -8..+8 (each pixel from the frame that differs most from the stack median, so the moving
   ball leaves a dotted trail), and the composite with the fitted positions per frame
   (orange before the bounce, cyan after) and the red bounce ring.

Usage: python -m cv.experiments.fit_only_bounce_audit.render [--cases c000 ...] [--jobs 4]
Inputs: ``ARTIFACTS/SAMPLE.json`` (or ``--sample``). Writes ``<out>/<case_id>/`` and
``<out>/<case_id>/RENDER.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cv.experiments.event_physics_labels.common import (
    FFMPEG_BIN,
    load_json_bytes,
    run_relative,
    stream_members,
)
from cv.experiments.event_physics_labels.crops import _extract_clip
from cv.experiments.fit_only_bounce_audit.common import (
    ARTIFACTS,
    PRODUCTION,
    code_identity,
    portal_documents,
)
from cv.pipeline.portal_flight_overlay import packet_cameras
from cv.viz.flight_overlay_geometry import project

SCHEMA = "fit_only_bounce_audit_render_v1"
SEQ = 12
TRAIL = 8
ZOOM = 720
TILE = 220
ORANGE, CYAN, RED, YELLOW = (255, 150, 0), (0, 230, 255), (255, 40, 40), (255, 235, 0)


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def gather(match_id: str, cases: list[dict], scratch: Path) -> dict:
    """Receipts, fps and fitter cameras for the cases of one match (archives streamed once)."""
    mdir = PRODUCTION / match_id
    clips = {c["clip"] for c in cases}
    receipts = {}
    for name, raw in stream_members(
        mdir / "archive" / "s6_frames.tar.zst",
        lambda n: n.endswith("/extraction_receipt.json"),
    ):
        clip = name.split("/audit_frames_native_1080/")[1].split("/")[0]
        if clip in clips:
            receipts[clip] = load_json_bytes(raw)
    fps = None
    wanted = f"upstream/{match_id}/audit_frames_native_1080.coordinates.json"
    for _name, raw in stream_members(mdir / "archive" / "upstream.tar.zst", lambda n: n == wanted):
        fps = float(load_json_bytes(raw)["fps"])
    bindings, want = {}, {}
    for c in cases:
        # a parent attempt document binds no camera; its pieces bind the same attempt file
        for path in portal_documents(match_id, c["attempt"]):
            doc = json.loads(path.read_text())
            binding = ((doc.get("provenance") or {}).get("input_bindings") or {}).get("cameras")
            if binding:
                bindings[c["case_id"]] = binding
                want.setdefault(run_relative(binding["path"], match_id), []).append(c["case_id"])
                break
    camera_files = {}
    if want:
        for name, raw in stream_members(
            mdir / "archive" / "s6_stages.tar.zst", lambda n: n in want
        ):
            for case_id in want[name]:
                path = scratch / f"{case_id}_cameras.json"
                path.write_bytes(raw)
                camera_files[case_id] = {
                    "path": path,
                    "member": name,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "bound_sha256": bindings[case_id].get("sha256"),
                }
    return {"receipts": receipts, "fps": fps, "cameras": camera_files}


def fitted_states(doc: dict, segment: str) -> dict[int, list[float]]:
    frames = doc["frames"]
    out = {}
    for i, f in enumerate(frames["frame"]):
        if frames["segment"][i] != segment:
            continue
        p = [frames[a][i] for a in ("x", "y", "z")]
        if all(isinstance(v, (int, float)) for v in p):
            out[int(f)] = p
    return out


def crop_box(points: list[tuple[float, float]], size: tuple[int, int]) -> tuple[int, int, int, int]:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) + 120
    side = int(min(max(side, 180), 560))
    x0 = int(round(min(max(cx - side / 2, 0), size[0] - side)))
    y0 = int(round(min(max(cy - side / 2, 0), size[1] - side)))
    return x0, y0, x0 + side, y0 + side


def ring(draw: ImageDraw.ImageDraw, xy, r: float, colour, width: int = 3) -> None:
    draw.ellipse([xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r], outline=colour, width=width)


def render_case(case: dict, extra: dict, out: Path, work: Path) -> dict:
    t0 = time.time()
    match_id, clip = case["match_id"], case["clip"]
    mdir = PRODUCTION / match_id
    doc = json.loads((mdir / "portal" / "3d" / "data" / case["bounce"]["document"]).read_text())
    receipt = extra["receipts"][clip]
    total = len(receipt["frames"])
    bounce_frame = float(case["bounce"]["frame"])
    centre = int(round(bounce_frame))
    frames = [f for f in range(centre - SEQ, centre + SEQ + 1) if 1 <= f <= total]
    pictures = work / "frames"
    check = _extract_clip(case_video(match_id), receipt, frames, extra["fps"], pictures)
    if check["different"] or check["produced"] != check["requested"]:
        return {"case_id": case["case_id"], "status": "frames_differ", "frames_check": check}
    cam_info = extra["cameras"].get(case["case_id"])
    if cam_info is None:
        return {"case_id": case["case_id"], "status": "no_camera"}
    cameras = packet_cameras(cam_info["path"])
    states = fitted_states(doc, case["bounce"]["segment"])
    if case.get("state_shift"):  # calibration only: draw the fitted path N frames late
        states = {f + int(case["state_shift"]): p for f, p in states.items()}

    def px(frame: int, xyz) -> tuple[float, float] | None:
        cam = cameras.get(frame) or cameras.get(centre)
        return project(cam[0], xyz) if cam else None

    bounce_px = px(centre, case["bounce"]["xyz_m"])
    if bounce_px is None:
        return {"case_id": case["case_id"], "status": "bounce_not_projectable"}
    trail = {f: px(f, states[f]) for f in range(centre - TRAIL, centre + TRAIL + 1) if f in states}
    trail = {f: p for f, p in trail.items() if p is not None}
    images = {f: Image.open(pictures / f"f_{f:04d}.jpg").convert("RGB") for f in frames}
    full = images[centre]
    size = full.size
    box = crop_box([bounce_px, *trail.values()], size)
    out.mkdir(parents=True, exist_ok=True)
    full.save(out / "1_full_clean.jpg", quality=92)
    # 2: full overlay
    over = full.copy()
    d = ImageDraw.Draw(over)
    path = [px(f, s) for f, s in sorted(states.items())]
    path = [p for p in path if p is not None]
    if len(path) > 1:
        d.line(path, fill=YELLOW, width=2)
    ring(d, bounce_px, 14, RED, 3)
    d.rectangle(box, outline=(255, 255, 255), width=2)
    over.save(out / "2_full_overlay.jpg", quality=92)
    # 3: sequence grid
    cols = 5
    rows = (len(frames) + cols - 1) // cols
    grid = Image.new("RGB", (cols * TILE, rows * (TILE + 24)), (20, 20, 20))
    gd = ImageDraw.Draw(grid)
    font = _font(18)
    for i, f in enumerate(frames):
        tile = images[f].crop(box).resize((TILE, TILE), Image.NEAREST)
        x, y = (i % cols) * TILE, (i // cols) * (TILE + 24)
        grid.paste(tile, (x, y + 24))
        label = f"{f - centre:+d}" if f != centre else "0 (marked)"
        gd.text((x + 6, y + 2), label, fill=(255, 255, 255), font=font)
        if f == centre:
            gd.rectangle([x, y + 24, x + TILE - 1, y + 24 + TILE - 1], outline=RED, width=3)
    grid.save(out / "3_sequence.jpg", quality=92)
    # 4: trail
    stack_frames = [f for f in frames if abs(f - centre) <= TRAIL]
    stack = np.stack([np.asarray(images[f].crop(box), dtype=np.int16) for f in stack_frames])
    median = np.median(stack, axis=0)
    diff = np.abs(stack - median).sum(axis=3)
    pick = np.argmax(diff, axis=0)
    comp = np.take_along_axis(stack, pick[None, :, :, None], axis=0)[0]
    keep = diff.max(axis=0) > 40
    comp = np.where(keep[..., None], comp, median).clip(0, 255).astype(np.uint8)
    scale = ZOOM / (box[2] - box[0])

    def zoom(img: Image.Image) -> Image.Image:
        return img.resize((ZOOM, ZOOM), Image.NEAREST)

    def local(p):
        return ((p[0] - box[0]) * scale, (p[1] - box[1]) * scale)

    clean = zoom(full.crop(box))
    composite = zoom(Image.fromarray(comp))
    marked = composite.copy()
    md = ImageDraw.Draw(marked)
    for f, p in sorted(trail.items()):
        q = local(p)
        colour = ORANGE if f < bounce_frame else CYAN
        md.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], outline=colour, width=2)
    ring(md, local(bounce_px), 16, RED, 3)
    panel = Image.new("RGB", (3 * ZOOM + 40, ZOOM + 34), (20, 20, 20))
    pd = ImageDraw.Draw(panel)
    for i, (img, title) in enumerate(
        (
            (clean, "A: marked frame, clean"),
            (composite, f"B: motion composite {-TRAIL:+d}..{TRAIL:+d}, clean"),
            (marked, "C: B + fitted positions (hypothesis)"),
        )
    ):
        panel.paste(img, (i * (ZOOM + 20), 34))
        pd.text((i * (ZOOM + 20) + 6, 6), title, fill=(255, 255, 255), font=font)
    panel.save(out / "4_trail.jpg", quality=92)
    meta = {
        "schema": SCHEMA,
        "case_id": case["case_id"],
        "status": "ok",
        "code": code_identity(),
        "video": case_video(match_id),
        "ffmpeg": str(FFMPEG_BIN / "ffmpeg"),
        "frames": [frames[0], frames[-1]],
        "centre_frame": centre,
        "bounce_frame": bounce_frame,
        "frames_check": check,
        "camera": {k: str(v) for k, v in cam_info.items()},
        "camera_sha256_verified": cam_info["sha256"] == cam_info["bound_sha256"],
        "camera_kind_at_centre": (cameras.get(centre) or (None, None, None))[1:],
        "bounce_px": [round(v, 1) for v in bounce_px],
        "zoom_box": list(box),
        "trail_frames": sorted(trail),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "RENDER.json").write_text(json.dumps(meta, indent=1))
    return meta


def case_video(match_id: str) -> str:
    return json.loads((PRODUCTION / match_id / "RECEIPT.json").read_text())["video"]


def render_match(match_id: str, cases: list[dict], out_root: Path) -> list[dict]:
    os.environ["PATH"] = f"{FFMPEG_BIN}:{os.environ.get('PATH', '')}"
    results = []
    with tempfile.TemporaryDirectory(prefix="fob_", dir=ARTIFACTS / "scratch") as tmp:
        work = Path(tmp)
        extra = gather(match_id, cases, work)
        for case in cases:
            case_work = work / case["case_id"]
            try:
                meta = render_case(case, extra, out_root / case["case_id"], case_work)
            except Exception as error:  # noqa: BLE001 - one bad case must not stop the rest
                meta = {"case_id": case["case_id"], "status": f"error: {error!r}"}
            if meta.get("status") != "ok":
                (out_root / case["case_id"]).mkdir(parents=True, exist_ok=True)
                (out_root / case["case_id"] / "RENDER.json").write_text(json.dumps(meta))
            shutil.rmtree(case_work, ignore_errors=True)
            results.append(meta)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sample", default=str(ARTIFACTS / "SAMPLE.json"))
    parser.add_argument("--out", default=str(ARTIFACTS / "renders"))
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--redo", action="store_true")
    args = parser.parse_args()
    cases = json.loads(Path(args.sample).read_text())["cases"]
    if args.cases:
        cases = [c for c in cases if c["case_id"] in set(args.cases)]
    out_root = Path(args.out)
    if not args.redo:
        cases = [c for c in cases if not (out_root / c["case_id"] / "RENDER.json").is_file()]
    by_match: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_match[c["match_id"]].append(c)
    (ARTIFACTS / "scratch").mkdir(parents=True, exist_ok=True)
    print(f"{len(cases)} cases in {len(by_match)} matches", flush=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(render_match, m, cs, out_root): m for m, cs in by_match.items()}
        for fut in as_completed(futures):
            for meta in fut.result():
                print(
                    meta["case_id"],
                    meta.get("status"),
                    meta.get("frames_check"),
                    meta.get("camera_sha256_verified"),
                    meta.get("seconds"),
                    flush=True,
                )


if __name__ == "__main__":
    main()
