"""Isolated F3ED worker; runs in the checkpoint's own environment under a GPU lease.

No repository or evaluation imports. The product wrapper prepares the model's inputs
and decodes its outputs. No weights are fetched here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--code", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    if args.device != "cpu":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.device)
    import timm
    import torch
    from torch.utils.data import DataLoader

    torch.set_num_threads(2)
    original = timm.create_model
    timm.create_model = lambda name, pretrained=False, **kw: original(name, pretrained=False, **kw)
    os.chdir(args.code)
    sys.path.insert(0, str(args.code))
    from dataset.frame_process import ActionSeqVideoDataset
    from train_f3set_f3ed import F3Set
    from util.dataset import load_classes

    cfg = json.loads((args.weights / "config.json").read_text())
    if cfg["stride"] != 2 or cfg["clip_len"] != 96 or cfg["crop_dim"] != 224:
        raise ValueError("unsupported F3ED checkpoint configuration")
    classes = load_classes("data/f3set-tennis/elements.txt")
    model = F3Set(
        len(classes),
        cfg["feature_arch"],
        cfg["temporal_arch"],
        clip_len=cfg["clip_len"],
        step=cfg["stride"],
        window=cfg["window"],
        use_ctx=cfg["use_ctx"],
        multi_gpu=False,
        device="cpu" if args.device == "cpu" else "cuda",
    )
    model.load(
        torch.load(args.weights / "checkpoint_049.pt", weights_only=False, map_location="cpu")
    )
    videos = json.loads((args.work / "videos.json").read_text())
    listing = args.work / "list.json"
    listing.write_text(
        json.dumps(
            [
                {
                    "video": v["key"],
                    "fps": v["fps"],
                    "num_frames": len(v["native_frames"]),
                    "far_hand": v["handedness"]["far"]["hand"],
                    "near_hand": v["handedness"]["near"]["hand"],
                    "events": [],
                }
                for v in videos
            ]
        )
    )
    step = cfg["stride"]
    counts = {v["key"]: len(v["native_frames"]) // step for v in videos}
    hits = {k: np.zeros((n, 2), np.float32) for k, n in counts.items()}
    elements = {k: np.zeros((n, len(classes)), np.float32) for k, n in counts.items()}
    support = {k: np.zeros(n, np.int32) for k, n in counts.items()}
    ds = ActionSeqVideoDataset(
        classes,
        str(listing),
        str(args.work / "frames"),
        cfg["clip_len"],
        overlap_len=cfg["clip_len"] // 2,
        crop_dim=cfg["crop_dim"],
        stride=step,
    )
    torch.cuda.synchronize() if args.device != "cpu" else None
    started = time.monotonic()
    for batch in DataLoader(ds, num_workers=2, batch_size=8):
        _, coarse, fine = model.predict(batch["frame"], batch["hand"])
        for j in range(len(coarse)):
            key, c, f, start = batch["video"][j], coarse[j], fine[j], int(batch["start"][j])
            if start < 0:
                c, f, start = c[-start:], f[-start:], 0
            end = min(start + len(c), counts[key])
            if end <= start:
                continue
            hits[key][start:end] += c[: end - start]
            elements[key][start:end] += f[: end - start]
            support[key][start:end] += 1
    torch.cuda.synchronize() if args.device != "cpu" else None
    seconds = time.monotonic() - started
    out = {}
    for key in counts:
        if not np.all(support[key] > 0):
            raise ValueError(f"uncovered F3ED output steps: {key}")
        out[f"hit__{key}"] = hits[key] / support[key][:, None]
        out[f"el__{key}"] = elements[key] / support[key][:, None]
    np.savez_compressed(args.work / "scores.npz", seconds=seconds, **out)
    print(
        json.dumps(
            {
                "videos": len(videos),
                "seconds": seconds,
                "frames": sum(len(v["native_frames"]) for v in videos),
            }
        )
    )


if __name__ == "__main__":
    main()
