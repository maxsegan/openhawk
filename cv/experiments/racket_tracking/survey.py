"""Score the step-1 detector survey: detection rate, agreement and the ball-at-racket proxy.

Question: which detector sees the hitter's racket around contacts, by stroke and side?

Per arm, each recut frame keeps its best detection in the hitter crop at or above ``--score``.
The racket "head point" per arm: YOLO box centre (box covers the handle too, so biased toward
the hand); YOLO segmentation mask: the far end of the mask's long axis from the hitter's wrist,
moved a quarter of the mask length back toward the centroid (head centre); RacketVision: the
mean of the head keypoints top, bottom, left, right. RTMW gives no racket, only the hitting hand
(mean of the 21 hand keypoints of the hitting side), reported as the grip point.

Measures (medians and shares; development data, no truth labels except the hand check):

* detection rate over the window and at the fitted contact (+-1 frame);
* ``ball_to_head``: at the fitted contact frame, distance from the automatic ball detection
  (observation) to the head point, in hitter-box heights (a racket that is seen should sit on
  the ball at contact, up to timing error);
* agreement between arms (head points within 0.15 box heights);
* speed per frame and per window (``*.timing.json``).

    python -m cv.experiments.racket_tracking.survey --recut ARTIFACTS/recut \\
        --dets ARTIFACTS/survey --out ARTIFACTS/SURVEY.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

WRIST = {"left": 5, "right": 6}  # index in the overlay's 13-joint list
HAND = {"left": range(91, 112), "right": range(112, 133)}
WB_WRIST = {"left": 9, "right": 10}


def hitter(meta: dict, f: int) -> dict | None:
    return next(
        (p for p in meta["per_frame"][str(f)]["players"] if p["side"] == meta["side"]), None
    )


def box_height(meta: dict, f: int) -> float | None:
    p = hitter(meta, f)
    return None if p is None or not p.get("box") else p["box"][3] - p["box"][1]


def wrist_xy(meta: dict, f: int) -> np.ndarray | None:
    p = hitter(meta, f)
    if p is None or not p.get("joints"):
        return None
    j = p["joints"][WRIST[meta.get("hand") or "right"]]
    return None if j is None else np.array(j, float)


def head_point(arm: str, det: dict, wrist: np.ndarray | None) -> np.ndarray | None:
    if arm.startswith("racketvision"):
        kp = np.array(det["kp"], float)
        return kp[[0, 1, 3, 4]].mean(axis=0)
    if "mask" in det:
        m = det["mask"]
        a, b, c = np.array(m["end_a"]), np.array(m["end_b"]), np.array(m["centroid"])
        far = a if wrist is None or np.linalg.norm(a - wrist) > np.linalg.norm(b - wrist) else b
        return far + 0.5 * (c - far)
    b = det["box"]
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def load_arm(path: Path, score: float) -> dict:
    out = {}
    for line in path.open():
        r = json.loads(line)
        dets = [d for d in r.get("dets", []) if d["score"] >= score]
        out[(r["contact_id"], r["frame"])] = max(dets, key=lambda d: d["score"]) if dets else None
    return out


def load_rtmw(path: Path, metas: dict, score: float) -> dict:
    out = {}
    for line in path.open():
        r = json.loads(line)
        kp = r.get("kp")
        meta = metas.get(r["contact_id"])
        if not kp or meta is None:
            out[(r["contact_id"], r["frame"])] = None
            continue
        hand = meta.get("hand") or "right"
        pts = np.array([kp[str(i)] for i in HAND[hand]], float)
        good = pts[:, 2] >= score
        out[(r["contact_id"], r["frame"])] = (
            {
                "grip": pts[good, :2].mean(axis=0).tolist(),
                "n": int(good.sum()),
                "wrist": kp[str(WB_WRIST[hand])],
            }
            if good.sum() >= 5
            else None
        )
    return out


def summarise(values: list) -> dict:
    v = np.array([x for x in values if x is not None], float)
    if not len(v):
        return {"n": 0}
    return {
        "n": int(len(v)),
        "p25": round(float(np.percentile(v, 25)), 3),
        "p50": round(float(np.median(v)), 3),
        "p75": round(float(np.percentile(v, 75)), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--recut", required=True)
    parser.add_argument("--dets", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--score", type=float, default=0.25)
    parser.add_argument("--rtmw-score", type=float, default=3.0)
    args = parser.parse_args()
    metas = {}
    for line in (Path(args.recut) / "meta.jsonl").open():
        m = json.loads(line)
        metas[m["contact_id"]] = m
    dets_dir = Path(args.dets)
    arms = {p.stem: load_arm(p, args.score) for p in sorted(dets_dir.glob("yolo_*.jsonl"))}
    if (dets_dir / "racketvision.jsonl").is_file():
        arms["racketvision"] = load_arm(dets_dir / "racketvision.jsonl", args.score)
    rtmw = (
        load_rtmw(dets_dir / "rtmw.jsonl", metas, args.rtmw_score)
        if (dets_dir / "rtmw.jsonl").is_file()
        else {}
    )
    cells = defaultdict(list)
    for cid, m in metas.items():
        cells[(m["stroke"], m["side"])].append(cid)
        cells[("all", m["side"])].append(cid)
        cells[("all", "all")].append(cid)
    result = {
        "data": "development: 24 already-opened production matches",
        "score": args.score,
        "arms": {},
        "agreement": {},
    }
    per_contact = {}
    for arm, table in list(arms.items()) + ([("rtmw_hand", rtmw)] if rtmw else []):
        rows = {}
        for cid, m in metas.items():
            frames = m["frames"]
            c = round(m["frame"])
            hits = [table.get((cid, f)) is not None for f in frames]
            near = [table.get((cid, f)) is not None for f in frames if abs(f - c) <= 1]
            b2h = None
            det = table.get((cid, c))
            ball = m["per_frame"][str(c)]["auto"] if str(c) in m["per_frame"] else None
            h = box_height(m, c)
            if det is not None and ball and h:
                if arm == "rtmw_hand":
                    pt = np.array(det["grip"])
                else:
                    pt = head_point(arm, det, wrist_xy(m, c))
                b2h = float(np.linalg.norm(pt - np.array(ball)) / h)
            rows[cid] = {
                "window_rate": float(np.mean(hits)),
                "contact_rate": float(np.mean(near)) if near else 0.0,
                "ball_to_head": b2h,
            }
        per_contact[arm] = rows
        out = {}
        for key, cids in sorted(cells.items()):
            out["/".join(key)] = {
                "contacts": len(cids),
                "window_rate": round(float(np.mean([rows[c]["window_rate"] for c in cids])), 3),
                "contact_rate": round(float(np.mean([rows[c]["contact_rate"] for c in cids])), 3),
                "ball_to_head_boxh": summarise([rows[c]["ball_to_head"] for c in cids]),
                "ball_within_0p25_boxh": round(
                    float(np.mean([(rows[c]["ball_to_head"] or 9) < 0.25 for c in cids])), 3
                ),
            }
        timing = dets_dir / f"{arm if arm != 'rtmw_hand' else 'rtmw'}.timing.json"
        if timing.is_file():
            out["timing"] = json.loads(timing.read_text())
        result["arms"][arm] = out
    names = list(arms)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            agree = []
            for cid, m in metas.items():
                for f in m["frames"]:
                    da, db = arms[a].get((cid, f)), arms[b].get((cid, f))
                    h = box_height(m, f)
                    if da is None or db is None or not h:
                        continue
                    w = wrist_xy(m, f)
                    pa, pb = head_point(a, da, w), head_point(b, db, w)
                    agree.append(float(np.linalg.norm(pa - pb) / h))
            if agree:
                result["agreement"][f"{a}~{b}"] = {
                    "both_detected_frames": len(agree),
                    "median_boxh": round(float(np.median(agree)), 3),
                    "within_0p15": round(float(np.mean(np.array(agree) < 0.15)), 3),
                }
    Path(args.out).write_text(json.dumps(result, indent=1))
    Path(args.out).with_suffix(".per_contact.json").write_text(json.dumps(per_contact))
    for arm, out in result["arms"].items():
        a = out["all/all"]
        print(
            f"{arm:28s} win {a['window_rate']:.2f} contact {a['contact_rate']:.2f} "
            f"b2h p50 {a['ball_to_head_boxh'].get('p50')} within.25 {a['ball_within_0p25_boxh']}"
        )


if __name__ == "__main__":
    main()
