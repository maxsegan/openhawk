from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cv.pipeline import racket_f3ed as f3
from cv.pipeline import racket_path as rp


def record(label="topspin", **extra):
    return {
        "status": "ok",
        "serve": False,
        "path_class": {"label": label, "elevation_deg": 20},
        "type_confidence": {"label": "high"},
        "path": {"xyz_m": [[1, 2, 3]]},
        **extra,
    }


def result(technique="slice", **extra):
    return {
        "status": "ok",
        "stroke_type": "backhand",
        "side_agrees": True,
        "hit": {"technique": technique, "shot": "stroke"},
        **extra,
    }


def test_disagreement_untypes_but_preserves_geometry_and_audit():
    rec = record()
    before = copy.deepcopy(rec)
    f3.apply(rec, result())
    assert rec["path_class"]["label"] == "unresolved"
    assert rec["type_confidence"]["label"] == "none"
    assert rec["path"] == before["path"]
    assert rec["path_class"]["elevation_deg"] == 20
    assert rec["status"] == "ok"
    assert rec["f3ed"]["racket_type"] == "topspin"
    assert rec["f3ed"]["racket_type_confidence"] == {"label": "high"}
    assert rec["stroke_type"] == "backhand"
    assert rp.compact_record(rec)["f3ed"] == rec["f3ed"]


@pytest.mark.parametrize(
    "rec,res",
    [
        (record(), result("gs")),
        (record("slice-biting"), result("slice")),
        (record(), result("volley")),
        (record(), result(side_agrees=False)),
        (record(serve=True), result()),
        (record(), result(hit={"shot": "serve", "technique": "slice"})),
        (record(status="rejected_fit"), result()),
        (record(), result(status="inference_error")),
        (record(), {"status": "ok", "hit": None, "stroke_type": None, "side_agrees": None}),
    ],
)
def test_noncomparable_or_agreed_outputs_keep_type(rec, res):
    original = copy.deepcopy(rec)
    f3.apply(rec, res)
    assert rec["path_class"] == original["path_class"]
    assert rec["type_confidence"] == original["type_confidence"]
    assert rec["f3ed"]["action"] == "keep"


def test_native_epoch_nms_and_no_contact_signal():
    meta = {
        "native_frames": list(range(1, 122, 2)),
        "contact_frame": 61.3,
        "native_fps": 60,
        "sample_step": 2,
        "side": "far",
        "handedness": {},
    }
    hit = np.tile([0.9, 0.1], (30, 1))
    el = np.zeros((30, 29))
    no_hit = f3.summarize(meta, hit, el)
    assert no_hit["no_contact_in_clip_signal"] is True
    assert no_hit["no_hit_in_window"] is True
    hit[15] = [0.1, 0.9]  # step 15 -> retained index 30 -> native frame 61
    el[15, [1, 7, 9, 11]] = 1
    got = f3.summarize(meta, hit, el)
    assert got["hit"]["native_frame"] == 61
    assert got["hit"]["dt_s"] == -0.005
    assert got["stroke_type"] == "backhand"
    assert got["no_contact_in_clip_signal"] is False
    meta["side"] = "near"
    assert f3.summarize(meta, hit, el)["stroke_type"] is None
    meta["contact_frame"] = 2
    out = f3.summarize(meta, hit, el)
    assert out["no_contact_in_clip_signal"] is True
    assert out["no_hit_in_window"] is False


def test_left_hander_follows_document_end_changes(monkeypatch):
    monkeypatch.setattr(
        f3, "player_hands", lambda _: ({"rafael nadal": "LH", "roger federer": "RH"}, [])
    )
    a = f3.handedness(
        {"side": "near", "player_names": {"near": "Rafael Nadal", "far": "Roger Federer"}}
    )
    b = f3.handedness(
        {"side": "far", "player_names": {"far": "Rafael Nadal", "near": "Roger Federer"}}
    )
    assert (a["near"]["hand"], a["far"]["hand"]) == ("LH", "RH")
    assert (b["far"]["hand"], b["near"]["hand"]) == ("LH", "RH")
    c = f3.handedness({"side": "far", "handedness": "left", "hand": "right"})
    assert c["far"] == {"hand": "LH", "source": "contact.handedness"}
    assert c["near"]["source"] == "assumed_RH"


def test_prepare_keeps_contact_parity_and_rejects_missing_pictures(tmp_path, monkeypatch):
    import cv2

    monkeypatch.setattr(f3, "handedness", lambda _: {})
    src = tmp_path / "src"
    src.mkdir()
    for i in range(1, 62):
        cv2.imwrite(str(src / f"{i}.jpg"), np.zeros((270, 480, 3), np.uint8))
    c = {"fps": 60, "frame": 31.2, "side": "near", "frame_range": [1, 61]}
    videos, missing = f3.prepare([c], lambda _, f: src / f"{f}.jpg", tmp_path)
    assert not missing
    assert videos[0]["native_frames"] == list(range(1, 62, 2))
    assert videos[0]["fps"] == 30
    (src / "31.jpg").unlink()
    videos, missing = f3.prepare([c], lambda _, f: src / f"{f}.jpg", tmp_path)
    assert videos == []
    assert missing[0]["no_contact_in_clip_signal"] is None


def test_missing_assets_are_not_no_contact(tmp_path, monkeypatch):
    monkeypatch.setattr(
        f3, "assets", lambda: {k: tmp_path / k for k in ("python", "code", "weights")}
    )
    rec = record()
    timing = f3.run([{}], [rec], None, tmp_path)
    assert timing["status"] == "inference_error"
    assert rec["path_class"]["label"] == "topspin"
    assert rec["f3ed"]["no_contact_in_clip_signal"] is None


@pytest.mark.parametrize("outcome", ["ok", "worker_error", "prepare_error"])
def test_model_frames_are_cleaned_without_removing_evidence(tmp_path, monkeypatch, outcome):
    work = tmp_path / "work"
    native = tmp_path / "native.jpg"
    native.write_bytes(b"native observation")
    paths = {k: tmp_path / k for k in ("python", "code", "weights")}
    paths["python"].touch()
    paths["code"].mkdir()
    (paths["code"] / "train_f3set_f3ed.py").touch()
    paths["weights"].mkdir()
    for name in ("config.json", "checkpoint_049.pt"):
        (paths["weights"] / name).touch()
    monkeypatch.setattr(f3, "assets", lambda: paths)
    monkeypatch.setattr(f3, "player_hands", lambda _: ({}, []))
    monkeypatch.setattr(f3.provenance, "git_record", lambda _: {"commit": "test"})

    def prepare(*args):
        (work / "frames" / "0").mkdir(parents=True)
        (work / "frames" / "0" / "000000.jpg").write_bytes(b"derived")
        (work / "videos.json").write_text("[]")
        if outcome == "prepare_error":
            raise ValueError("unreadable source")
        return [{"key": "0", "native_frames": [1, 2]}], {}

    def worker(*args, **kwargs):
        kwargs["stdout"].write("worker diagnostic\n")
        np.savez(work / "scores.npz", seconds=0.1, hit__0=[0], el__0=[0])
        return SimpleNamespace(returncode=1 if outcome == "worker_error" else 0)

    monkeypatch.setattr(f3, "prepare", prepare)
    monkeypatch.setattr(f3.gpu_lease, "run", worker)
    monkeypatch.setattr(f3, "summarize", lambda *args: result())
    rec = record()
    timing = f3.run([{}], [rec], None, work)
    assert not (work / "frames").exists()
    assert native.read_bytes() == b"native observation"
    assert (work / "videos.json").is_file()
    if outcome != "prepare_error":
        assert (work / "receipt.json").is_file()
        assert (work / "scores.npz").is_file()
        assert "worker diagnostic" in (work / "worker.log").read_text()
    assert timing["status"] == ("ok" if outcome == "ok" else "inference_error")
    assert rec["path_class"]["label"] == ("unresolved" if outcome == "ok" else "topspin")


def test_run_contacts_switch_is_default_off_and_after_readers(tmp_path, monkeypatch):
    monkeypatch.delenv(f3.ENV, raising=False)
    monkeypatch.setattr(rp, "HITTER_CHECK", False)
    monkeypatch.setattr(rp, "hitting_hand", lambda *a: "left")
    monkeypatch.setattr(rp, "hitter_crop", lambda *a: None)
    monkeypatch.setattr(rp, "contact_record", lambda *a: record())
    for key in ("IMG_READER", "IMG_CONF_CHECK", "NEAR_BOUNDARY"):
        monkeypatch.setattr(rp, key, False)
    for key in ("NEAR_FUSION", "NEAR_FUSION_CONF", "FOLLOW_THROUGH", "RISING_CUT", "STEEP_CUT"):
        monkeypatch.setattr(rp, key, None)
    calls = []

    def run(contacts, records, *args):
        calls.append(contacts)
        f3.apply(records[0], result())
        return {"status": "ok"}

    monkeypatch.setattr(f3, "run", run)
    c = {"frame": 20, "fps": 25, "side": "near"}
    off = rp.run_contacts([c], None, lambda *a: tmp_path / "none", None, tmp_path)
    assert not calls and "f3ed" not in off["records"][0]
    assert "type_confidence" not in rp.compact_record(off["records"][0])
    monkeypatch.setenv(f3.ENV, "on")
    on = rp.run_contacts([c], None, lambda *a: tmp_path / "none", None, tmp_path)
    assert len(calls) == 1
    assert on["records"][0]["path_class"]["label"] == "unresolved"
    assert on["timing"]["f3ed"]["status"] == "ok"
    monkeypatch.setenv(f3.ENV, "yes")
    with pytest.raises(ValueError):
        f3.enabled()


def test_names_reach_contact_inputs_only_when_enabled(tmp_path, monkeypatch):
    p = tmp_path / "doc.json"
    p.write_text(
        json.dumps(
            {
                "match": "m",
                "clip": "c",
                "fps": 25,
                "players": {"names": {"near": "Rafael Nadal", "far": "Roger Federer"}},
                "contacts": [{"fit": True, "status": "fit", "frame": 20, "side": "near"}],
            }
        )
    )
    monkeypatch.setenv(f3.ENV, "on")
    assert rp.contacts_from_documents([p])[0]["player_names"]["near"] == "Rafael Nadal"
    monkeypatch.setenv(f3.ENV, "off")
    assert "player_names" not in rp.contacts_from_documents([p])[0]
