"""Fused per-frame racket: YOLO26x-seg and RacketVision with physical gates.

Question: the hand check (``handcheck/VERDICTS.json``) found the segmentation arm cleanest
(rarely on the wrong object) and RacketVision the most complete on groundstrokes but prone to
marking the player's head on serves and, for far players, the ball. Can simple gates and a
priority rule keep the best of both?

Per frame, candidate head points (``survey.head_point``) from each arm's best detection at or
above ``SCORE``, kept only when:

* reach: within ``REACH_BOXH`` hitter-box heights of the hitter's 2D wrist (the hitting hand,
  else the nearer wrist), the racket being at most ~0.7 m from the hand;
* not the head: farther than ``HEAD_BOXH`` box heights from the hitter's nose keypoint.

Priority: when both pass and agree (within ``AGREE_BOXH``), RacketVision (it has keypoints for
the face); when they disagree, segmentation; otherwise whichever passes. The output keeps the
source and, for RacketVision, the five keypoints.
"""

from __future__ import annotations

import numpy as np

from cv.experiments.racket_tracking.survey import head_point

SCORE = 0.25
REACH_BOXH = 0.6
HEAD_BOXH = 0.12
AGREE_BOXH = 0.15
WRISTS = {"left": 5, "right": 6}  # overlay 13-joint list
NOSE = 0


def best(row: dict | None) -> dict | None:
    if not row:
        return None
    dets = [d for d in row.get("dets", []) if d["score"] >= SCORE]
    return max(dets, key=lambda d: d["score"]) if dets else None


def hitter_joints(meta: dict, f: int):
    p = next((p for p in meta["per_frame"][str(f)]["players"] if p["side"] == meta["side"]), None)
    if p is None or not p.get("box"):
        return None, None, None
    h = p["box"][3] - p["box"][1]
    joints = p.get("joints") or []
    return p, h, joints


def wrist_for(meta: dict, joints: list, point: np.ndarray) -> np.ndarray | None:
    hand = meta.get("hand")
    order = [WRISTS[hand]] if hand in WRISTS else list(WRISTS.values())
    cands = [np.array(joints[i], float) for i in order if i < len(joints) and joints[i]]
    if not cands:
        return None
    return min(cands, key=lambda w: np.linalg.norm(w - point))


def racket_at(meta: dict, f: int, seg_row: dict | None, rv_row: dict | None) -> dict | None:
    p, h, joints = hitter_joints(meta, f)
    if p is None:
        return None
    nose = np.array(joints[NOSE], float) if joints and joints[NOSE] else None
    picks = {}
    for name, det in (("seg", best(seg_row)), ("rv", best(rv_row))):
        if det is None:
            continue
        rough = head_point("racketvision" if name == "rv" else "seg", det, None)
        wrist = wrist_for(meta, joints, rough)
        if wrist is None:
            continue
        point = head_point("racketvision" if name == "rv" else "seg", det, wrist)
        if np.linalg.norm(point - wrist) > REACH_BOXH * h:
            continue
        if nose is not None and np.linalg.norm(point - nose) < HEAD_BOXH * h:
            continue
        picks[name] = {"head": point, "det": det, "wrist": wrist}
    if not picks:
        return None
    if "rv" in picks and "seg" in picks:
        agree = np.linalg.norm(picks["rv"]["head"] - picks["seg"]["head"]) <= AGREE_BOXH * h
        name = "rv" if agree else "seg"
    else:
        name = next(iter(picks))
    out = {
        "source": name,
        "head": picks[name]["head"].tolist(),
        "wrist2d": picks[name]["wrist"].tolist(),
        "box_h": h,
        "score": picks[name]["det"]["score"],
    }
    if name == "rv":
        out["kp"] = picks[name]["det"]["kp"]
    elif "mask" in picks[name]["det"]:
        out["mask"] = picks[name]["det"]["mask"]
    return out


def main() -> None:
    """Score the fused racket: hand-check verdicts at the contact frame, and window rates.

    python -m cv.experiments.racket_tracking.fuse --recut ART/recut --dets ART/survey \\
        --verdicts ART/handcheck/VERDICTS.json --out ART/FUSE.json
    """
    import argparse
    import json
    from collections import Counter, defaultdict
    from pathlib import Path

    from cv.experiments.racket_tracking.sheets import index

    parser = argparse.ArgumentParser(description="Score the fused racket arm")
    parser.add_argument("--recut", required=True)
    parser.add_argument("--dets", required=True)
    parser.add_argument("--verdicts")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    recut, dets = Path(args.recut), Path(args.dets)
    metas = {json.loads(x)["contact_id"]: json.loads(x) for x in (recut / "meta.jsonl").open()}
    seg = index(dets / "yolo_yolo26x-seg_640.jsonl")
    rv = index(dets / "racketvision.jsonl")
    result = {
        "rule": {
            "score": SCORE,
            "reach_boxh": REACH_BOXH,
            "head_boxh": HEAD_BOXH,
            "agree_boxh": AGREE_BOXH,
        },
        "note": "rule chosen after viewing the hand-check tiles: development-tuned",
    }
    if args.verdicts:
        rows = json.loads(Path(args.verdicts).read_text())["rows"]
        counts = defaultdict(Counter)
        for r in rows:
            m = metas[r["contact_id"]]
            f = round(m["frame"])
            x = racket_at(m, f, seg.get((m["contact_id"], f)), rv.get((m["contact_id"], f)))
            v = "none" if x is None else r["racketvision" if x["source"] == "rv" else "yolo26x_seg"]
            for key in ("all", m["side"], "serve" if m["stroke"] == "serve" else "groundstroke"):
                counts[key][v] += 1
        result["handcheck_contact_frame"] = {k: dict(v) for k, v in counts.items()}
    rates = defaultdict(list)
    for cid, m in metas.items():
        c = round(m["frame"])
        got = {
            f: racket_at(m, f, seg.get((cid, f)), rv.get((cid, f))) is not None for f in m["frames"]
        }
        win = float(np.mean(list(got.values())))
        near = float(np.mean([v for f, v in got.items() if abs(f - c) <= 1]))
        for key in ("all/all", f"all/{m['side']}", f"{m['stroke']}/{m['side']}"):
            rates[key].append((win, near))
    result["rates"] = {
        k: {
            "contacts": len(v),
            "window_rate": round(float(np.mean([a for a, _ in v])), 3),
            "contact_rate": round(float(np.mean([b for _, b in v])), 3),
        }
        for k, v in sorted(rates.items())
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
