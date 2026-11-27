"""RacketVision racket box + 5 keypoints on image crops (runs in the RacketVision venv).

Standalone helper of ``cv.pipeline.racket_path`` (no repository imports: the RacketVision
mmdet/mmpose environment is its own venv, ``$TENNIS_DATA_ROOT/external/RacketVision/.venv``).
RTMDet-M racket detector (tennis class), then RTMPose-M on every kept box, both from the
RacketVision release (MIT code and weights, Dong et al. 2025), as in
``cv/experiments/racket_tracking/detect_mm.py``; images are batched through the detector.
``--torch-nms`` swaps mmcv's compiled NMS for torchvision's where mmcv has no kernel.

    RV/.venv/bin/python racket_detect_rv.py --jobs JOBS.json --racketvision RV --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

TENNIS_LABEL = 2
THRESHOLD = 0.05
TOP = 1  # boxes per frame kept for pose (``--top``); the fuse takes the best that passes its gates


def patch_nms() -> None:
    import importlib

    import torchvision

    mnms = importlib.import_module("mmcv.ops.nms")

    def forward(ctx, bboxes, scores, iou_threshold, offset, score_threshold, max_num):
        idx = torch.nonzero(scores > score_threshold).flatten()
        k = idx[torchvision.ops.nms(bboxes[idx].float(), scores[idx].float(), float(iou_threshold))]
        return k[:max_num] if max_num > 0 else k

    mnms.NMSop.forward = staticmethod(forward)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", required=True)
    parser.add_argument("--racketvision", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-nms", action="store_true")
    parser.add_argument("--decode", choices=("pil", "nvjpeg"), default="pil")
    parser.add_argument("--top", type=int, default=TOP)
    args = parser.parse_args()
    torch.load = functools.partial(torch.load, weights_only=False)
    if args.torch_nms:
        patch_nms()
    root = Path(args.racketvision) / "source" / "RacketPose"
    sys.path.insert(0, str(root))
    from mmdet.apis import inference_detector, init_detector
    from mmengine.registry import DefaultScope
    from mmpose.apis import inference_topdown, init_model

    det = init_detector(
        str(root / "configs/detection/rtmdet_m_racket_infer.py"),
        str(root / "checkpoints/epoch_300.pth"),
        device=args.device,
    )
    pose = init_model(
        str(root / "configs/pose/rtmpose_m_racket_infer.py"),
        str(root / "checkpoints/best_PCK_epoch_90.pth"),
        device=args.device,
    )
    # GPU time of the two networks themselves (CUDA-synchronised around each test step): the
    # card's real work, as opposed to the wall time the step holds it (decode, pipelines, NMS).
    gpu = {"seconds": 0.0}

    def timed(model):
        inner = model.test_step

        def test_step(*a, **k):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t = time.time()
            out = inner(*a, **k)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gpu["seconds"] += time.time() - t
            return out

        model.test_step = test_step

    timed(det)
    timed(pose)
    jobs = json.loads(Path(args.jobs).read_text())
    queue = [
        (j["id"], int(f), p, j["crop"]) for j in jobs for f, p in j.get("rv_images", j["images"])
    ]
    t0 = time.time()
    with open(args.out, "w") as handle:
        for start in range(0, len(queue), args.batch):
            part = queue[start : start + args.batch]
            if args.decode == "nvjpeg" and args.device != "cpu":
                from torchvision.io import decode_jpeg, read_file

                decoded = decode_jpeg([read_file(p) for _, _, p, _ in part], device="cuda")
                views = [
                    img[:, y0:y1, x0:x1].flip(0).permute(1, 2, 0).contiguous().cpu().numpy()
                    for img, (_, _, _, (x0, y0, x1, y1)) in zip(decoded, part)
                ]
                del decoded
            else:
                views = [
                    np.asarray(Image.open(p).convert("RGB").crop(tuple(crop)))[:, :, ::-1].copy()
                    for _, _, p, crop in part
                ]
            # A hitter crop clipped to nothing at the picture edge: no detections, not a crash.
            empty = {i for i, v in enumerate(views) if v.shape[0] == 0 or v.shape[1] == 0}
            for i in sorted(empty):
                job, frame = part[i][:2]
                handle.write(json.dumps({"id": job, "frame": frame, "dets": []}) + "\n")
            part = [x for i, x in enumerate(part) if i not in empty]
            views = [v for i, v in enumerate(views) if i not in empty]
            if not views:
                continue
            with DefaultScope.overwrite_default_scope("mmdet"):
                results = inference_detector(det, views)
            for (job, frame, _, crop), view, res in zip(part, views, results):
                inst = res.pred_instances
                boxes = inst.bboxes.cpu().numpy()
                scores = inst.scores.cpu().numpy()
                keep = (inst.labels.cpu().numpy() == TENNIS_LABEL) & (scores >= THRESHOLD)
                order = np.argsort(-scores[keep], kind="stable")[: args.top]
                boxes, scores = boxes[keep][order], scores[keep][order]
                dets = []
                if len(boxes):
                    with DefaultScope.overwrite_default_scope("mmpose"):
                        poses = inference_topdown(pose, view, boxes)
                    for b, s, p in zip(boxes, scores, poses):
                        kp = p.pred_instances.keypoints[0] + np.array(crop[:2], float)
                        dets.append(
                            {
                                "box": (b + np.array(list(crop[:2]) * 2, float)).tolist(),
                                "score": float(s),
                                "kp": kp.tolist(),
                                "kp_score": p.pred_instances.keypoint_scores[0].tolist(),
                            }
                        )
                handle.write(json.dumps({"id": job, "frame": frame, "dets": dets}) + "\n")
    summary = {
        "images": len(queue),
        "seconds": round(time.time() - t0, 2),
        "network_gpu_seconds": round(gpu["seconds"], 2),
    }
    Path(args.out).with_suffix(".timing.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
