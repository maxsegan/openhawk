"""Score-reading switches: default off, flags, and the reader-triggered relocation in score_vlm."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cv2
import numpy as np

from cv.pipeline import score_relocate, score_vlm
from cv.pipeline.broadcast_runner import score_reading_switch_flags

BOARD = {"present": True, "rows": [{"name": "A", "values": ["3"], "points": "15"},
                                   {"name": "B", "values": ["2"], "points": "30"}], "serving_row": 1}  # fmt: skip
ABSENT = {"present": False, "rows": [], "serving_row": None}


def test_switches_are_off_by_default_except_own_relocation() -> None:
    # TENNIS_SCORE_RELOCATE defaults to own (score-abstention-20261103); off is the rollback
    assert score_reading_switch_flags("score_reading", "v.mp4", {}, match_id="m") == [
        "--relocate-video", "v.mp4", "--relocate-match-id", "m"
    ]  # fmt: skip
    off = {"TENNIS_SCORE_RELOCATE": "off"}
    assert score_reading_switch_flags("score_reading", "v.mp4", off, match_id="m") == []
    assert score_reading_switch_flags("score_reading", None, {}) == []
    assert score_reading_switch_flags("point_ledger", None, {}) == []


def test_switch_flags() -> None:
    env = {"TENNIS_SCORE_RELOCATE": "on", "TENNIS_SCORE_HEARTBEAT": "4", "TENNIS_SCORE_ATTACH_LOOKAHEAD": "3"}  # fmt: skip
    assert score_reading_switch_flags("score_reading", "v.mp4", env) == [
        "--relocate-video", "v.mp4", "--heartbeat", "4.0"
    ]  # fmt: skip
    assert score_reading_switch_flags("point_ledger", None, env) == [
        "--score-attach-lookahead",
        "3.0",
    ]
    # without a video the relocation cannot run, so no flag
    assert score_reading_switch_flags("score_reading", None, env) == ["--heartbeat", "4.0"]


def _crops(folder, n, value):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.full((40, 120, 3), value + (i % 2) * 60, np.uint8)
        cv2.imwrite(str(folder / f"s_{i + 1:06d}.jpg"), img)


def test_relocation_runs_only_below_the_trigger_and_rereads(tmp_path, monkeypatch) -> None:
    _crops(tmp_path / "score_crops_native", 12, 20)
    calls = {"relocate": 0}

    def relocate(
        video,
        out,
        crop_dir,
        present,
        fps,
        roster=None,
        plain_share=None,
        require_gain=False,
        current=None,
    ):
        calls["relocate"] += 1
        assert present < score_relocate.TRIGGER_PRESENT
        _crops(out / crop_dir, 12, 120)  # the new box: brighter crops the fake reader can read
        receipt = {"chosen": "band_bottom_left", "relocated": True}
        (out / score_relocate.RECEIPT).write_text(json.dumps(receipt))
        return receipt

    def query(path):
        return BOARD if cv2.imread(path).mean() > 100 else ABSENT

    monkeypatch.setattr(score_relocate, "relocate_crops", relocate)
    monkeypatch.setattr(score_vlm, "query_vlm", query)
    argv = ["--out", str(tmp_path), "--heartbeat", "2", "--relocate-video", "v.mp4"]
    assert score_vlm.main(argv) == 0
    assert calls["relocate"] == 1
    reads = [json.loads(x) for x in (tmp_path / "vlm_reads.jsonl").open()]
    assert reads and all(r["read"] for r in reads)

    # a board that is read is never relocated
    calls["relocate"] = 0
    assert score_vlm.main(argv) == 0
    assert calls["relocate"] == 0


def test_own_relocation_flag_carries_the_match_id() -> None:
    env = {"TENNIS_SCORE_RELOCATE": "own"}
    assert score_reading_switch_flags("score_reading", "v.mp4", env, match_id="m") == [
        "--relocate-video", "v.mp4", "--relocate-match-id", "m"
    ]  # fmt: skip


def test_own_board_needs_both_players() -> None:
    roster = score_relocate.roster_tokens("wta_2026_2085_r16_292_katie_boulter_camila_osorio")
    ours = {"present": True, "rows": [{"name": "BOULTER", "values": ["3"], "points": "15"},
                                      {"name": "OSORIO", "values": ["2"], "points": "30"}]}  # fmt: skip
    foreign = {"present": True, "rows": [{"name": "ALCARAZ", "values": ["3"], "points": "15"},
                                         {"name": "SINNER", "values": ["2"], "points": "30"}]}  # fmt: skip
    assert score_relocate.own_board(ours, roster)
    assert not score_relocate.own_board(foreign, roster)
    assert score_relocate.roster_tokens(None) is None


def test_own_boards_switch_passes_the_match_id_to_score_state() -> None:
    env = {"TENNIS_SCORE_OWN_BOARDS": "on"}
    assert score_reading_switch_flags("score_state", None, env, match_id="m") == [
        "--drop-foreign-boards", "--match-id", "m"
    ]  # fmt: skip
    assert score_reading_switch_flags("score_state", None, {}, match_id="m") == []
    env = {"TENNIS_SCORE_SETS_WON": "on"}
    assert score_reading_switch_flags("score_state", None, env, match_id="m") == [
        "--sets-won-column"
    ]


def test_trigger_counts_only_foreign_boards_against_the_match() -> None:
    roster = score_relocate.roster_tokens("atp_2016_520_f_226_novak_djokovic_andy_murray")

    def board(a, b):
        return {"present": True, "rows": [{"name": a, "values": ["3"], "points": "15"},
                                          {"name": b, "values": ["2"], "points": "30"}]}  # fmt: skip

    cut = board("OVIC", "RAY")  # the box cuts the names' start
    unnamed = board("", "")
    ticker = board("ALCARAZ", "SINNER")
    assert not score_relocate.foreign_board(cut, roster) and score_relocate.own_board(cut, roster)
    assert not score_relocate.foreign_board(unnamed, roster)
    assert score_relocate.foreign_board(ticker, roster)
    assert score_relocate.trigger_share([cut, unnamed, ticker, None], 4, roster) == 0.5
    assert score_relocate.trigger_share([ticker], 1, None) == 1.0  # plain rule counts any board


def test_weak_own_share_triggers_a_verification() -> None:
    """A venue scoreboard read with garbled names (Berrettini-Ramos, post-hoc round 2)."""
    roster = score_relocate.roster_tokens("atp_2024_560_r128_138_matteo_berrettini_albert_ramos")

    def board(a, b):
        return {"present": True, "rows": [{"name": a, "values": ["4"], "points": "15"},
                                          {"name": b, "values": ["3"], "points": "30"}]}  # fmt: skip

    venue = [board("RUBLEV", "BERRETTINI")] * 8 + [board("RAMOS-VINOLAS", "BERRETTINI")] * 2
    assert score_relocate.trigger_share(venue, 10, roster) == 1.0  # one-player reads: no ticker
    assert score_relocate.needs_relocation(venue, 10, roster)  # but only 20% name both
    assert not score_relocate.needs_relocation([board("RAMOS", "BERRETTINI")] * 10, 10, roster)
    assert not score_relocate.needs_relocation(venue, 10, roster, own_min=None)


def test_round3_switch_flags() -> None:
    assert score_reading_switch_flags("score_state", None, {}, match_id="m") == []
    env = {"TENNIS_SCORE_JUMP": "40", "TENNIS_SCORE_KNOWN_RESULT": "on", "TENNIS_SCORE_OWN_BOARDS": "on",
           "TENNIS_SCORE_GAP_FILL": "on"}  # fmt: skip
    flags = score_reading_switch_flags("score_state", None, env, match_id="m")
    assert flags[:3] == ["--drop-foreign-boards", "--match-id", "m"]
    assert flags[3:5] == ["--jump-penalty", "40.0"]
    assert flags[5] == "--known-result-metadata" and flags[6].endswith("matches.csv")
    assert flags.count("--match-id") == 1
    assert score_reading_switch_flags("point_ledger", None, env) == ["--score-gap-fill"]


def _fake_location(*args, **kwargs) -> dict:
    box = [0.0, 0.72, 0.45, 1.0]
    cands = {"production_rule": {"box": box, "boards": 0, "own_boards": 0, "one_player_boards": 0}}
    return {"chosen": "band_bottom_left", "box": box, "own_board_found": True, "candidates": cands}


def test_relocate_crops_accepts_the_cli_string_video(tmp_path, monkeypatch) -> None:
    """score_vlm passes --relocate-video as a str; probe must still get a Path (it reads .name)."""
    _crops(tmp_path / "score_crops_native", 3, 20)
    seen = {}

    def probe(video):
        seen["video"] = video
        return {"width": 1920, "height": 1080, "name": video.name}

    def extract(video, native, box, **kwargs):
        _crops(native, 5, 120)
        return 5, [0, 778, 864, 302]

    monkeypatch.setattr(score_relocate, "verified_box", _fake_location)
    monkeypatch.setattr(score_relocate.bs, "probe", probe)
    monkeypatch.setattr(score_relocate.bs, "extract_native_scoreboard_crops", extract)
    receipt = score_relocate.relocate_crops("v.mp4", tmp_path, "score_crops_native", 0.0)
    assert isinstance(seen["video"], Path) and receipt["relocated"] and receipt["crops"] == 5


def test_relocate_crops_keeps_the_old_crops_when_probe_fails(tmp_path, monkeypatch) -> None:
    _crops(tmp_path / "score_crops_native", 3, 20)

    def probe(video):
        raise RuntimeError("ffprobe failed")

    monkeypatch.setattr(score_relocate, "verified_box", _fake_location)
    monkeypatch.setattr(score_relocate.bs, "probe", probe)
    with pytest.raises(RuntimeError):
        score_relocate.relocate_crops("v.mp4", tmp_path, "score_crops_native", 0.0)
    assert len(list((tmp_path / "score_crops_native").glob("s_*.jpg"))) == 3
