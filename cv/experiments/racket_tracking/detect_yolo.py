"""Step-1 detector survey, arm (a): COCO "tennis racket" (class 38) from Ultralytics YOLO.

Question: how often, and how well, does an off-the-shelf COCO detector find the hitter's racket
in the native frames around a contact? Runs each weight on the hitter crop of every recut frame
(fixed crop per contact: union of the hitter's boxes over the window, widened by 0.6 box
heights, at least 320 px; detections mapped back to native coordinates). Segmentation weights
also give the mask's centroid, long axis (principal direction) and extent along it.

Standalone (needs only ultralytics, numpy, PIL) so it runs on a borrowed box:

    python detect_yolo.py --recut RECUT_DIR --weights yolov8m.pt yolo26x-seg.pt --out OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

RACKET = 38
PAD_H = 0.6
MIN_SIDE = 320


def hitter_crop(meta: dict) -> tuple[int, int, int, int]:
    boxes = []
    for f in meta["frames"]:
        for p in meta["per_frame"][str(f)]["players"]:
            if p["side"] == meta["side"] and p.get("box"):
                boxes.append(p["box"])
    if not boxes:
        return (0, 0, 1920, 1080)
    b = np.array(boxes, dtype=float)
    h = float(np.median(b[:, 3] - b[:, 1]))
    x0, y0 = b[:, 0].min() - PAD_H * h, b[:, 1].min() - PAD_H * h
    x1, y1 = b[:, 2].max() + PAD_H * h, b[:, 3].max() + 0.2 * h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, hh = max(x1 - x0, MIN_SIDE), max(y1 - y0, MIN_SIDE)
    x0, x1 = int(max(0, cx - w / 2)), int(min(1920, cx + w / 2))
    y0, y1 = int(max(0, cy - hh / 2)), int(min(1080, cy + hh / 2))
    return (x0, y0, x1, y1)


def mask_axis(polygon: np.ndarray) -> dict | None:
    if polygon is None or len(polygon) < 3:
        return None
    pts = polygon.astype(float)
    c = pts.mean(axis=0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    proj = (pts - c) @ axis
    width = (pts - c) @ vt[1]
    return {
        "centroid": c.tolist(),
        "axis": axis.tolist(),
        "length_px": float(proj.max() - proj.min()),
        "width_px": float(width.max() - width.min()),
        "end_a": (c + axis * proj.min()).tolist(),
        "end_b": (c + axis * proj.max()).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recut", required=True)
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.05)
    args = parser.parse_args()
    from ultralytics import YOLO

    recut = Path(args.recut)
    metas = [json.loads(line) for line in (recut / "meta.jsonl").open()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for weight in args.weights:
        model = YOLO(weight)
        name = Path(weight).stem
        timing = []
        with (out / f"yolo_{name}_{args.imgsz}.jsonl").open("w") as handle:
            for meta in metas:
                crop = hitter_crop(meta)
                images = []
                for f in meta["frames"]:
                    path = recut / "frames" / meta["match"] / meta["clip"] / f"f_{f:04d}.jpg"
                    images.append(
                        np.asarray(Image.open(path).convert("RGB").crop(crop))[:, :, ::-1]
                    )
                t0 = time.time()
                results = model.predict(
                    images,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    classes=[RACKET],
                    verbose=False,
                    batch=16,
                )
                timing.append({"frames": len(images), "seconds": time.time() - t0})
                for f, res in zip(meta["frames"], results):
                    dets = []
                    boxes = res.boxes
                    polys = res.masks.xy if res.masks is not None else [None] * len(boxes)
                    for b, s, poly in zip(
                        boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), polys
                    ):
                        d = {
                            "box": [
                                float(b[0] + crop[0]),
                                float(b[1] + crop[1]),
                                float(b[2] + crop[0]),
                                float(b[3] + crop[1]),
                            ],
                            "score": float(s),
                        }
                        if poly is not None:
                            ax = mask_axis(np.asarray(poly) + np.array(crop[:2]))
                            if ax:
                                d["mask"] = ax
                        dets.append(d)
                    handle.write(
                        json.dumps(
                            {
                                "contact_id": meta["contact_id"],
                                "frame": f,
                                "crop": list(crop),
                                "dets": dets,
                            }
                        )
                        + "\n"
                    )
        secs = sum(t["seconds"] for t in timing[1:])
        frames = sum(t["frames"] for t in timing[1:])
        (out / f"yolo_{name}_{args.imgsz}.timing.json").write_text(
            json.dumps(
                {
                    "weight": weight,
                    "imgsz": args.imgsz,
                    "windows": len(timing) - 1,
                    "seconds": secs,
                    "frames": frames,
                    "ms_per_frame": 1000 * secs / max(frames, 1),
                }
            )
        )
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
