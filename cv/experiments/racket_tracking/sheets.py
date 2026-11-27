"""Contact sheets for the step-1 hand check: crops with every arm's racket drawn.

Question: when an arm reports a racket, is it on the racket? Per contact, frames -4..+4 around
the fitted contact are cropped to a square of 2.4 hitter heights around the hitter's box at the
contact, scaled to 300 px,
and overlaid with: YOLO26x-seg mask long axis (green, box thin green), production's YOLOv8m box
(white), RacketVision keypoints (magenta head quad top-left-bottom-right, blue line bottom to
handle), RTMW hitting hand (cyan dots) and the automatic ball detection (yellow ring;
observation). The fitted contact frame is outlined red. Tile labels give the frame offset.

    python -m cv.experiments.racket_tracking.sheets --recut ART/recut --dets ART/survey \\
        --out ART/sheets --n 48 [--ids c0001 c0002]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detect_yolo import hitter_crop  # noqa: E402
from survey import HAND  # noqa: E402

TILE = 300
SPAN = 4


def font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def index(path: Path) -> dict:
    out = {}
    if path.is_file():
        for line in path.open():
            r = json.loads(line)
            out[(r["contact_id"], r["frame"])] = r
    return out


def best(row: dict | None, score: float = 0.25) -> dict | None:
    if not row:
        return None
    dets = [d for d in row.get("dets", []) if d["score"] >= score]
    return max(dets, key=lambda d: d["score"]) if dets else None


def render(meta: dict, arms: dict, recut: Path, out: Path) -> None:
    c = round(meta["frame"])
    box = next(
        (p["box"] for p in meta["per_frame"][str(c)]["players"] if p["side"] == meta["side"]), None
    )
    if box is None:
        crop = hitter_crop(meta)
    else:
        side = max(2.4 * (box[3] - box[1]), 160)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2 - 0.1 * (box[3] - box[1])
        x0 = int(min(max(cx - side / 2, 0), 1920 - side))
        y0 = int(min(max(cy - side / 2, 0), 1080 - side))
        crop = (x0, y0, int(x0 + side), int(y0 + side))
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    s = TILE / max(w, h)
    frames = [f for f in meta["frames"] if abs(f - c) <= SPAN]
    cols = 9
    sheet = Image.new("RGB", (cols * TILE, TILE + 60), (15, 15, 15))
    sd = ImageDraw.Draw(sheet)
    sd.text(
        (6, 4),
        f"{meta['contact_id']} {meta['stroke']} {meta['side']} {meta['fps_class'] if 'fps_class' in meta else ''} "
        f"{meta['match'][:40]} {meta['clip']} f{meta['frame']:.1f}  green=YOLO26x-seg white=YOLOv8m "
        "magenta/blue=RacketVision cyan=RTMW hand yellow=ball",
        fill=(255, 255, 255),
        font=font(15),
    )

    def P(xy):
        return ((xy[0] - crop[0]) * s, (xy[1] - crop[1]) * s)

    for i, f in enumerate(frames):
        img = Image.open(recut / "frames" / meta["match"] / meta["clip"] / f"f_{f:04d}.jpg")
        tile = img.convert("RGB").crop(crop).resize((round(w * s), round(h * s)), Image.BILINEAR)
        d = ImageDraw.Draw(tile)
        ball = meta["per_frame"][str(f)]["auto"]
        if ball:
            x, y = P(ball)
            d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 235, 0), width=1)
        yb = best(arms["v8m"].get((meta["contact_id"], f)))
        if yb:
            b = yb["box"]
            d.rectangle([*P(b[:2]), *P(b[2:])], outline=(255, 255, 255), width=1)
        ys = best(arms["seg"].get((meta["contact_id"], f)))
        if ys:
            b = ys["box"]
            d.rectangle([*P(b[:2]), *P(b[2:])], outline=(0, 160, 0), width=1)
            if "mask" in ys:
                d.line([P(ys["mask"]["end_a"]), P(ys["mask"]["end_b"])], fill=(0, 255, 0), width=2)
        rv = best(arms["rv"].get((meta["contact_id"], f)))
        if rv:
            kp = [P(p) for p in rv["kp"]]
            d.line([kp[0], kp[3], kp[1], kp[4], kp[0]], fill=(255, 0, 255), width=2)
            d.line([kp[1], kp[2]], fill=(60, 120, 255), width=2)
        wb = arms["rtmw"].get((meta["contact_id"], f))
        if wb and wb.get("kp"):
            for k in HAND[meta.get("hand") or "right"]:
                p = wb["kp"][str(k)]
                if p[2] >= 3.0:
                    x, y = P(p)
                    d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=(0, 230, 255))
        x0 = i * TILE
        sheet.paste(tile, (x0, 50))
        sd.text((x0 + 4, 28), f"{f - c:+d}", fill=(255, 255, 255), font=font(16))
        if f == c:
            sd.rectangle([x0, 50, x0 + TILE - 1, 50 + TILE - 1], outline=(255, 40, 40), width=3)
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / f"{meta['contact_id']}.jpg", quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recut", required=True)
    parser.add_argument("--dets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=48)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    recut, dets = Path(args.recut), Path(args.dets)
    metas = [json.loads(line) for line in (recut / "meta.jsonl").open()]
    if args.ids:
        metas = [m for m in metas if m["contact_id"] in set(args.ids)]
    else:
        metas = random.Random(args.seed).sample(metas, min(args.n, len(metas)))
    arms = {
        "v8m": index(dets / "yolo_yolov8m_640.jsonl"),
        "seg": index(dets / "yolo_yolo26x-seg_640.jsonl"),
        "rv": index(dets / "racketvision.jsonl"),
        "rtmw": index(dets / "rtmw.jsonl"),
    }
    for m in metas:
        render(m, arms, recut, Path(args.out))
    print(len(metas), "sheets")


if __name__ == "__main__":
    main()
