"""Reader-verified scoreboard relocation (score-reading lane 2026-10-23; default off).

``broadcast_source`` localises the scoreboard once per broadcast from a stability map and never
checks the box with the reader.  On 4 of 52 point-capture matches the box missed the board and
every read came back ``present: false`` (a plain board, two muted WTA videos), and 37
of the 1,000 frozen production matches have under 5% read coverage; those matches carry no
score, so no player identity and no labelled points.

When the reader saw a board on fewer than ``TRIGGER_PRESENT`` of the crops it was sent
(``score_vlm --relocate-video``), this module samples ``SAMPLES`` native frames over the video,
builds candidate boxes (the production rule on those frames, every stability component of both
maps, six top/bottom corner bands), asks the reader on ``VERIFY`` frames per candidate, keeps
the candidate with the most two-row score reads (ties to the production rule), and re-cuts the
native 1 fps crops with it.  ``score_vlm`` then reads the new crops unchanged.  Dev (42
point-capture matches): the 3 triggered matches went from 0-1% to 67-72% present and score
link on Sinner-Auger-Aliassime from 0/31 to 31/31; muted uploads 0/44 -> 44/44.
"""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from cv.pipeline import broadcast_source as bs

TRIGGER_PRESENT = 0.10
# Score-reading round 2, post-hoc after the sealed panel (2026-10-24): a box on a court's venue
# scoreboard (US Open back wall, Berrettini-Ramos) reads small, garbled boards that often name
# one player, so the foreign-evidence trigger never fired (0/46).  The box is also verified when
# fewer than OWN_MIN of the sent crops show a board naming both players (4 of 973 pool matches).
OWN_MIN = 0.30
SAMPLES = 160
VERIFY = 16
BANDS = {  # (left, top, right, bottom) normalised
    "band_bottom_left": (0.0, 0.72, 0.45, 1.0),
    "band_top_left": (0.0, 0.0, 0.45, 0.28),
    "band_bottom_right": (0.55, 0.72, 1.0, 1.0),
    "band_top_right": (0.55, 0.0, 1.0, 0.28),
    "band_bottom_centre": (0.25, 0.72, 0.75, 1.0),
    "band_top_centre": (0.25, 0.0, 0.75, 0.28),
}
RECEIPT = "score_relocation.json"


def duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return float(out.stdout.strip())


def grab(video: Path, t: float) -> np.ndarray | None:
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
         "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True,
    )  # fmt: skip
    if not out.stdout:
        return None
    return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)


def candidates(proxies: list[Path]) -> dict[str, tuple[float, float, float, float]]:
    """Every stability component of both maps (padded as production pads it) + corner bands."""
    maps = bs._stability_maps(proxies)
    h, w = maps[0][0].shape
    out = {}
    for k, (agreement, edge) in enumerate(maps):
        for j, (_, x, y, bw, bh) in enumerate(sorted(bs._components(agreement, edge), reverse=True)):  # fmt: skip
            pad_x = max(10, int(bs.SCOREBOARD_PAD_X * bw))
            pad_y = max(10, int(bs.SCOREBOARD_PAD_Y * bh))
            growth = max(pad_x, int(bs.SCOREBOARD_PAD_GROWTH * bw))
            right_grow = (x + bw / 2) < w / 2
            left = max(0, x - (pad_x if right_grow else growth))
            right = min(w, x + bw + (growth if right_grow else pad_x))
            out[f"map{k}_c{j}"] = (left / w, max(0, y - pad_y) / h, right / w, min(h, y + bh + pad_y) / h)  # fmt: skip
    out.update(BANDS)
    return out


def cut(frame: np.ndarray, box) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[int(box[1] * h) : int(box[3] * h), int(box[0] * w) : int(box[2] * w)]


def is_board(obj: dict | None) -> bool:
    from cv.pipeline import score_vlm

    return bool(obj and obj.get("present") and len(obj.get("rows") or []) == 2 and score_vlm.norm_read(obj))  # fmt: skip


def roster_tokens(match_id: str | None):
    """The match id's players as ``score_grammar.roster_splits`` (every split the id allows),
    or None when it names no players."""
    from cv.pipeline.score_grammar import roster_splits

    return roster_splits(match_id) or None


def own_board(obj: dict | None, roster, require_read: bool = True, min_rows: int = 2) -> bool:
    """A two-row board whose rows name this match's two players (one each).

    Score-reading sealed set, 2026-10-23: a broadcast whose stability box sat on a top ticker
    read other matches' boards on 13% of crops, so a present-share trigger never fired
    (Boulter-Osorio, score link 0/40); only boards naming the match's own players count.
    Round 2 (2026-10-24): any split of an uncertain id and three-letter abbreviations
    (``score_grammar.roster_rows``).  ``require_read=False`` skips the score-read check.
    ``min_rows=1`` also counts a board naming one of the players (the trigger: a misread
    first name, e.g. TENNYS for Tommy Paul, is not a ticker of other matches)."""
    from cv.pipeline.score_grammar import ROSTER_MIN_LEN, _name_tokens, roster_rows

    if not roster or not obj or not obj.get("present") or len(obj.get("rows") or []) != 2:
        return False
    if require_read and not is_board(obj):
        return False
    names = tuple(_name_tokens(r.get("name"), ROSTER_MIN_LEN) for r in obj["rows"])
    return all(names) and roster_rows(names, roster) >= min_rows


def foreign_board(obj: dict | None, roster) -> bool:
    """A board whose two named rows name neither of this match's players: positive evidence
    of another match (ticker, other court, a mislabelled source).  Boards without names, or
    with one of the players, are not foreign."""
    from cv.pipeline.score_grammar import ROSTER_MIN_LEN, _name_tokens, roster_rows

    if not roster or not obj or not obj.get("present") or len(obj.get("rows") or []) != 2:
        return False
    names = tuple(_name_tokens(r.get("name"), ROSTER_MIN_LEN) for r in obj["rows"])
    return all(names) and roster_rows(names, roster) == 0


def trigger_share(raws: list[dict | None], sent: int, roster=None) -> float:
    """Share of sent crops showing a usable board; with ``roster`` foreign boards do not count.

    Round 1's own rule counted only boards naming both players, so boards read without names
    (3 production matches), with a box cutting the names (RG 2016 ``OVIC / RAY``, Federer-
    Berdych ``CH / ER``) or with a misread first name triggered a relocation of a board that
    was read fine (pool scan, score-reading round 2)."""
    if not sent:
        return 0.0
    return sum(is_board(r) and not foreign_board(r, roster) for r in raws) / sent


def needs_relocation(
    raws: list[dict | None], sent: int, roster=None, own_min: float | None = OWN_MIN
) -> bool:
    """The relocation trigger: too few usable boards (``trigger_share``), or, with a roster and
    ``own_min``, too few boards naming both players."""
    if trigger_share(raws, sent, roster) < TRIGGER_PRESENT:
        return True
    if roster and own_min is not None and sent:
        return sum(own_board(r, roster) for r in raws) / sent < own_min
    return False


def current_box(out: Path) -> list[float] | None:
    """The normalised box ``broadcast_source`` cut ``score_crops_native`` with, if recorded."""
    path = out / "score_crops_native.coordinates.json"
    if not path.is_file():
        return None
    return list(json.loads(path.read_text())["localisation"]["box_normalised"])


def verified_box(video: Path, work: Path, jobs: int = 8, roster=None, current=None) -> dict:
    """Candidate boxes scored by the reader; ``box`` is the one with the most score reads.

    With ``roster`` (``roster_tokens``) only reads naming this match's players count, and the
    plain board count breaks ties (and decides when no candidate shows an own board).
    ``current`` (the box the crops were cut with) is verified as candidate ``current``."""
    from cv.pipeline import score_vlm

    (work / "proxy").mkdir(parents=True, exist_ok=True)
    (work / "verify").mkdir(parents=True, exist_ok=True)
    dur = duration(video)
    times = [dur * (i + 0.5) / SAMPLES for i in range(SAMPLES)]
    with ThreadPoolExecutor(jobs) as ex:
        frames = [f for f in ex.map(lambda t: grab(video, t), times) if f is not None]
    proxies = []
    for i, f in enumerate(frames):
        p = work / "proxy" / f"p_{i:04d}.jpg"
        cv2.imwrite(str(p), cv2.resize(f, (960, round(960 * f.shape[0] / f.shape[1]))))
        proxies.append(p)
    production = bs.locate_scoreboard(proxies)
    cands = {"production_rule": tuple(production["box_normalised"]), **candidates(proxies)}
    if current is not None:
        cands["current"] = tuple(current)
    verify_frames = frames[:: max(1, len(frames) // VERIFY)][:VERIFY]
    scores, own, one = {}, {}, {}
    for name, box in cands.items():
        paths = []
        for i, f in enumerate(verify_frames):
            p = work / "verify" / f"{name}_{i:02d}.jpg"
            cv2.imwrite(str(p), cut(f, box))
            paths.append(str(p))
        with ThreadPoolExecutor(jobs) as ex:
            objs = list(ex.map(score_vlm.query_vlm, paths))
        scores[name] = sum(is_board(o) for o in objs)
        own[name] = sum(own_board(o, roster) for o in objs) if roster else 0
        one[name] = sum(own_board(o, roster, min_rows=1) for o in objs) if roster else 0
    best = max(cands, key=lambda k: (own[k], one[k], scores[k], k == "production_rule"))
    return dict(video=str(video), duration_s=dur, samples=len(frames), verify=len(verify_frames),
                production_rule=production, chosen=best, box=list(cands[best]),
                own_rule=roster is not None,
                # no candidate names the match's players: the source may be another match
                own_board_found=bool(roster and max(own.values()) + max(one.values()) > 0),
                candidates={k: dict(box=[round(v, 4) for v in b], boards=scores[k], own_boards=own[k], one_player_boards=one[k])
                            for k, b in cands.items()})  # fmt: skip


def relocate_crops(
    video: Path,
    out: Path,
    crop_dir: str,
    present_share: float,
    fps: float = 1.0,
    roster=None,
    plain_share: float | None = None,
    require_gain: bool = False,
    current=None,
) -> dict:
    """Re-cut ``out/crop_dir`` with the reader-verified box; writes ``score_relocation.json``.

    With ``roster``: when no candidate box shows a board naming either player while the
    current box does read boards (``plain_share`` >= the trigger), the source shows another
    match (mislabelled upload) and moving the box cannot help, so the crops are kept and the
    receipt says ``relocated: false``.  ``require_gain`` (the trigger was only ``OWN_MIN``):
    the box moves only to a candidate with more own boards than ``current`` (the box the crops
    were cut with; the recomputed production rule can differ from it: Berrettini-Ramos)."""
    import shutil

    # score_vlm passes --relocate-video as a str, and broadcast_source.probe needs a Path: every
    # relocation that moved the box raised AttributeError after deleting the native crops, so a
    # retried run read the low-resolution overlay crops instead (capture-holes lane 2026-10-27).
    video = Path(video)
    work = out / "score_relocation_work"
    loc = verified_box(video, work, roster=roster, current=current)
    keep = bool(roster) and not loc["own_board_found"] and (plain_share or 0.0) >= TRIGGER_PRESENT
    if require_gain:  # triggered only by few own boards: move only to a box that shows more
        cands = loc["candidates"]
        ref = cands.get("current", cands["production_rule"])
        keep = keep or cands[loc["chosen"]]["own_boards"] <= ref["own_boards"]
    if keep:
        shutil.rmtree(work, ignore_errors=True)
        receipt = dict(schema="score_relocation_v1", trigger_present=TRIGGER_PRESENT, relocated=False,
                       reason="no own-board gain" if require_gain else "no candidate names a player of this match", present_share_before=round(present_share, 4),
                       plain_share_before=round(plain_share or 0.0, 4), **loc)  # fmt: skip
        (out / RECEIPT).write_text(json.dumps(receipt, indent=1) + "\n")
        return receipt
    meta = bs.probe(video)  # before deleting the crops: a failure keeps the old ones
    native = out / crop_dir
    for p in native.glob("s_*.jpg"):
        p.unlink()
    written, pixel_box = bs.extract_native_scoreboard_crops(
        video, native, loc["box"], source_width=meta["width"], source_height=meta["height"], fps=fps
    )
    shutil.rmtree(work, ignore_errors=True)
    receipt = dict(schema="score_relocation_v1", trigger_present=TRIGGER_PRESENT, relocated=True,
                   present_share_before=round(present_share, 4), crops=written,
                   crop_pixels_xywh=pixel_box, **loc)  # fmt: skip
    (out / RECEIPT).write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt
