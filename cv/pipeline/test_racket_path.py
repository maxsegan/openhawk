"""Racket path step: switch, inputs, the fuse gates, path class and the stored outputs."""

import gzip
import json

import numpy as np
import pytest

from cv.pipeline import racket_path as rp


def test_switch_defaults_off_and_validates(monkeypatch):
    monkeypatch.delenv(rp.ENV, raising=False)
    assert rp.enabled() is False
    monkeypatch.setenv(rp.ENV, "on")
    assert rp.enabled() is True
    monkeypatch.setenv(rp.ENV, "yes")
    with pytest.raises(ValueError):
        rp.enabled()


def test_off_adds_no_product_step(monkeypatch):
    monkeypatch.delenv(rp.ENV, raising=False)
    from cv.pipeline import product_runner

    assert product_runner._racket_steps() == ()
    monkeypatch.setenv(rp.ENV, "on")
    assert product_runner._racket_steps() == ("racket",)


def _doc(tmp_path, name, clip, contacts):
    doc = {
        "match": "m",
        "source_clip": clip,
        "fps": 25.0,
        "frame_range": [1, 100],
        "contacts": contacts,
        "provenance": {"input_bindings": {"cameras": {"path": "x/cameras.json"}}},
    }
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return path


def test_contacts_are_fitted_and_deduplicated_across_components(tmp_path):
    fitted = {"fit": True, "status": "fit", "frame": 40.02, "side": "near", "x": 1, "y": 2, "z": 1}
    serve = {**fitted, "frame": 10.0, "side": "far", "legacy_index_phase": "serve"}
    incoming = {**fitted, "frame": 70.0, "status": "incoming_only"}
    a = _doc(tmp_path, "a.json", "pt0001", [serve, fitted, incoming])
    b = _doc(tmp_path, "b.json", "pt0001", [{**fitted, "frame": 40.01}])
    rows = rp.contacts_from_documents([a, b])
    assert [(r["frame"], r["serve"]) for r in rows] == [(10.0, True), (40.02, False)]
    assert rows[0]["attempt"] == "m__pt0001"
    assert rp.window_frames(rows[1]) == list(range(32, 49))  # +-0.3 s at 25 fps


def test_fuse_keeps_a_racket_within_reach_and_away_from_the_head():
    kp2 = np.full((17, 3), np.nan)
    kp2[rp.NOSE, :2] = [500, 300]
    kp2[rp.WRIST["right"], :2] = [560, 420]
    box = np.array([450, 280, 650, 680])  # 400 px tall
    near = {"score": 0.9, "box": [580, 380, 640, 440]}
    on_head = {"score": 0.95, "box": [490, 290, 510, 310]}
    far_away = {"score": 0.9, "box": [1000, 380, 1060, 440]}
    assert rp.fuse({"seg": [near]}, kp2, box, "right")["source"] == "seg"
    assert rp.fuse({"seg": [on_head]}, kp2, box, "right") is None
    assert rp.fuse({"seg": [far_away]}, kp2, box, "right") is None
    rv = {"score": 0.8, "kp": [[600, 400], [610, 410], [560, 420], [600, 410], [610, 400]]}
    assert rp.fuse({"seg": [near], "rv": [rv]}, kp2, box, "right")["source"] == "rv"
    assert rp.fuse({"rv": [{**rv, "score": 0.1}]}, kp2, box, "right") is None  # below SCORE


def test_path_class_and_confidence():
    contact = {"side": "near", "serve": False}
    up = rp.path_class(np.array([0.0, 8.0, 4.0]), np.ones(3), contact)
    assert up["label"] == "topspin" and up["confidence"] == "normal"
    down = rp.path_class(np.array([0.0, 8.0, -2.0]), np.ones(3), {"side": "far", "serve": False})
    assert down["label"] == "slice" and down["confidence"] == "low"
    flat = rp.path_class(np.array([0.0, 8.0, 0.5]), np.ones(3), {"side": "near", "serve": True})
    assert flat["label"] == "flat" and flat["confidence"] == "low"


def _record(status="ok"):
    return {
        "attempt": "m__pt0001",
        "clip": "pt0001",
        "contact_frame": 40.0,
        "side": "near",
        "serve": False,
        "hand": "right",
        "status": status,
        "coverage": {"frames": 17, "detected": 9},
        "path": {
            "frames": [39, 40, 41],
            "t_s": [-0.04, 0.0, 0.04],
            "xyz_m": [[1, 2, 1]] * 3,
            "sd_m": [[0.1, 0.1, 0.1]] * 3,
        },
        "peak_speed_mps": 20.0,
        "path_class": {"label": "topspin"},
        "joint": {"face_mean": [0, 1, 0], "face_cone90_deg": 3.0},
    }


def test_outputs_match_result_and_viewer_layer(tmp_path):
    mr = tmp_path / "MATCH_RESULT.json"
    mr.write_text(json.dumps({"attempts": [{"key": "m__pt0001"}, {"key": "m__pt0002"}]}))
    assert rp.attach_match_result(mr, [_record(), _record("no_cameras")]) == 2
    doc = json.loads(mr.read_text())
    assert len(doc["attempts"][0]["racket_paths"]) == 2 and "racket_paths" not in doc["attempts"][1]
    assert doc["racket_path"]["caveat"] == rp.CAVEAT
    assert doc["attempts"][0]["racket_paths"][0]["joint"]["face_cone90_deg"] == 3.0
    data = tmp_path / "data"
    data.mkdir()
    _doc(data, "pt0001.json", "pt0001", [])
    assert rp.attach_viewer(data, [_record()]) == 1
    bound = json.loads((data / "pt0001.json").read_text())["racket_layer"]
    layer = json.loads(gzip.decompress((data / bound["file"]).read_bytes()))
    assert layer["schema"] == rp.LAYER_SCHEMA and len(layer["paths"]) == 1
    receipt = rp.write_outputs(tmp_path, [_record()], {"contacts": 1}, {})
    assert json.loads((tmp_path / "racket" / "racket_path_v1.json").read_text())[
        "status_counts"
    ] == {"ok": 1}
    assert len(receipt["sha256"]) == 64


def _swing_model():
    from cv.experiments.swing_spin import swing as sw

    t = np.linspace(-0.3, 0.3, 16)
    W = np.c_[0.3 * np.sin(4 * t), 1.0 + 2 * t, 1.1 + 0.2 * t]
    S = W + [0.0, -0.2, 0.4]
    P = np.array([[1000, 0, 960, 0], [0, -1000, 540, 1500], [0, 0, 1, 15]], float)
    heads = W + [0.4, 0.2, 0.1]
    obs = []
    for k in range(0, 16, 2):
        h = P @ np.r_[heads[k], 1.0]
        obs.append((k, P, h[:2] / h[2] + 1.0, 3.0))
    model = sw.Swing(t, W, S, obs, 0.0, heads[8])
    x = sw.init_from_directions(
        model, {k: (heads[k] - W[k]) / np.linalg.norm(heads[k] - W[k]) for k in range(16)}
    )
    return model, x


def test_grouped_jacobian_equals_scipys_dense_forward_difference():
    from scipy.optimize._numdiff import approx_derivative

    model, x = _swing_model()
    jac = rp.grouped_jacobian(model, x)
    assert jac.groups < len(x) / 2
    x = x + 0.01 * np.random.default_rng(1).standard_normal(len(x))
    dense = approx_derivative(model.residuals, x, method="2-point")
    np.testing.assert_array_equal(jac(x), dense)


def test_settings_presets_and_sampling():
    try:
        rp.apply_settings("production")
        assert rp.ACCEPTED_ONLY and rp.DECODE == "nvjpeg" and rp.SPARSE_STEP == 3
        contact = {"frame": 40.2, "fps": 50.0}
        frames = list(range(25, 56))
        picked = rp.sampled_frames(contact, frames)
        assert all(f in picked for f in range(35, 46))  # +-0.1 s dense
        assert 28 in picked and 29 not in picked  # every 3rd frame from the hit beyond
        with pytest.raises(ValueError):
            rp.apply_settings('{"dense": 0.1}')
    finally:
        rp.apply_settings("reference")
    assert rp.sampled_frames({"frame": 40.0, "fps": 50.0}, frames) == frames


# ----------------------------------------------------------------------------- v2


def _contact(side="near", serve=False, fps=50.0):
    return {"side": side, "serve": serve, "fps": fps, "frame": 40.0, "xyz": [1.0, 2.0, 1.0]}


def test_hitter_decision_keeps_switches_and_abstains():
    near_ok = {"wrist_ball_m": 1.0, "wrist_ball_boxh": 0.3}
    far_bad = {"wrist_ball_m": 22.0, "wrist_ball_boxh": 4.0}
    keep = rp.hitter_decision(_contact("near"), {"near": near_ok, "far": far_bad})
    assert keep["side"] == "near" and not keep["switched"]
    moved = rp.hitter_decision(_contact("far"), {"near": near_ok, "far": far_bad})
    assert moved["side"] == "near" and moved["switched"] and moved["fitted_side"] == "far"
    # in the picture but metres away in 3D (a far baseline player behind a net contact)
    deep = {"wrist_ball_m": 7.0, "wrist_ball_boxh": 0.5}
    none = rp.hitter_decision(_contact("far"), {"near": far_bad, "far": deep})
    assert none["side"] is None and not none["switched"]
    # no evidence: keep the fitted hitter
    assert rp.hitter_decision(_contact("near"), {})["side"] == "near"


def test_sanity_rejects_runaways_and_confidence_grades():
    clean = {
        "head_ball_across_m": 0.1,
        "px_rms_boxh": 0.01,
        "turn_deg": 500,
        "peak_speed_mps": 25,
        "dets_near_hit": 6,
        "max_gap_s": 0.05,
    }
    v = rp.sanity(clean, _contact())
    assert v == {"reject": [], "weak": []}
    assert rp.confidence(_contact(), clean, v, {})["label"] == "high"
    far = rp.confidence(_contact("far", fps=25.0), {**clean, "dets_near_hit": 1}, v, {})
    assert far["label"] in ("medium", "low") and "far side" in far["reasons"]
    for bad in (
        {"head_ball_across_m": 1.2},
        {"px_rms_boxh": 0.2},
        {"turn_deg": 2000},
        {"peak_speed_mps": 90},
    ):
        verdict = rp.sanity({**clean, **bad}, _contact())
        assert verdict["reject"]
        assert rp.confidence(_contact(), {**clean, **bad}, verdict, {})["label"] == "none"


def test_serve_type_needs_measured_ball_spin_and_spin_note():
    joint = {
        "status": "ok",
        "top_q": [-300.0, 50.0, 400.0],
        "side_q": [180.0, 220.0, 260.0],
        "evidence": {"outgoing": "S6 velocity only"},
    }
    assert rp.serve_type(joint)[0] == "unresolved"
    measured = {**joint, "evidence": {"outgoing": "S6 velocity and top/side spin"}}
    assert rp.serve_type(measured)[0] == "slice"
    assert (
        rp.serve_type({**measured, "side_q": [-50.0, 0.0, 60.0], "top_q": [-30.0, 0.0, 100.0]})[0]
        == "flat"
    )
    note = rp.spin_note(joint)
    assert note["label"] == "wide" and "not measured" in note["text"]


def test_production_preset_turns_v2_on_and_v1_preset_off():
    try:
        s = rp.apply_settings("production")
        assert s["hitter_check"] and s["checks"] and s["serve_v2"] and s["knot_dense_s"] == 0.02
        assert rp.DECODE == "nvjpeg" and rp.SPARSE_STEP == 3  # r10 cost settings kept
        s = rp.apply_settings("v1")
        assert not s["hitter_check"] and s["knot_dense_s"] is None and rp.SPARSE_STEP == 3
    finally:
        rp.apply_settings("reference")


def test_knots_are_restored_for_the_lane_module():
    from cv.experiments.swing_spin import swing as sw

    lane = sw.KNOTS.copy()
    try:
        rp.apply_settings("production")
        rp.set_knots()
        assert len(sw.KNOTS) > len(lane)
        rp.restore_knots()
        np.testing.assert_array_equal(sw.KNOTS, lane)
    finally:
        rp.apply_settings("reference")
        rp.restore_knots()


def test_grouped_jacobian_equals_dense_for_the_v2_swing():
    from scipy.optimize._numdiff import approx_derivative

    from cv.experiments.swing_spin import swing as sw

    try:
        rp.apply_settings(
            '{"knot_dense_s": 0.02, "unit_fine": 61, "kin_prior": true, '
            '"delta_sigma_along": 0.4, "delta_sigma_across": 0.12}'
        )
        rp.set_knots()
        t = np.linspace(-0.3, 0.3, 16)
        W = np.c_[0.3 * np.sin(4 * t), 1.0 + 2 * t, 1.1 + 0.2 * t]
        P = np.array([[1000, 0, 960, 0], [0, -1000, 540, 1500], [0, 0, 1, 15]], float)
        heads = W + [0.4, 0.2, 0.1]
        obs = [
            (k, P, (P @ np.r_[heads[k], 1.0])[:2] / (P @ np.r_[heads[k], 1.0])[2] + 1.0, 3.0)
            for k in range(0, 16, 2)
        ]
        reach = [
            (k, P, (P @ np.r_[W[k], 1.0])[:2] / (P @ np.r_[W[k], 1.0])[2], 30.0) for k in range(16)
        ]
        tt = np.arange(t[0], t[-1] + 1e-9, rp.KIN_DT)
        kin = {
            "B": sw.basis(tt),
            "W": np.stack([np.interp(tt, t, W[:, a]) for a in range(3)], 1),
            "dt": rp.KIN_DT,
        }
        model = rp.swing_model(
            t, W, W + [0.0, -0.2, 0.4], obs, heads[8], [0.0, 1.0, -0.3], reach, kin
        )
        assert not np.allclose(model.delta_R, np.eye(3))
        x = sw.init_from_directions(
            model, {k: (heads[k] - W[k]) / np.linalg.norm(heads[k] - W[k]) for k in range(16)}
        )
        x = x + 0.01 * np.random.default_rng(2).standard_normal(len(x))
        jac = rp.grouped_jacobian(model, x)
        np.testing.assert_array_equal(
            jac(x), approx_derivative(model.residuals, x, method="2-point")
        )
    finally:
        rp.apply_settings("reference")
        rp.restore_knots()


def test_smooth_track_removes_jitter():
    t = np.linspace(-0.3, 0.3, 31)
    truth = np.c_[np.sin(5 * t), t, 0.5 * t**2]
    noisy = truth + 0.03 * np.random.default_rng(3).standard_normal(truth.shape)
    smooth, at = rp.smooth_track(t, noisy, 0.08)
    assert np.abs(smooth - truth).mean() < np.abs(noisy - truth).mean()
    np.testing.assert_allclose(at(t), smooth)


def test_type_on_reject_keeps_only_a_clear_swing_type(monkeypatch):
    monkeypatch.setattr(rp, "TYPE_ON_REJECT", (20.0, -15.0))
    for e, status, label in ((35.0, "type_only", "topspin"), (-30.0, "type_only", "slice"),
                             (5.0, "rejected_fit", "flat")):  # fmt: skip
        rec = {"status": "rejected_fit", "path_class": {"label": "flat", "elevation_deg": e}}
        rp.type_only(rec)
        assert (rec["status"], rec["path_class"]["label"]) == (status, label)
    assert rp.apply_settings("production")["type_on_reject"] is None


def test_match_result_extras_accepts_net_hit_count(tmp_path):
    """The new pin's MATCH_RESULT publishes ``net_hits`` as an int (EDD round 3 replay crash)."""
    import json

    from cv.pipeline import racket_path as rp

    flight = {"start_frame": 10.0, "end_frame": 40.0, "launch_spin": {"top": 1.0}, "net_hits": 1}
    mr = {"attempts": [{"key": "a", "accepted_flights": [flight]}]}
    path = tmp_path / "MATCH_RESULT.json"
    path.write_text(json.dumps(mr))
    launch, _ = rp.match_result_extras(path)({"attempt": "a", "frame": 10.0})
    assert launch["net_hits"] == 1 and launch["bounces"] == 0


def test_wrist_crops_follow_the_swinging_wrist(tmp_path):
    from types import SimpleNamespace

    from PIL import Image

    from cv.pipeline import racket_path_img as ri

    frames = list(range(0, 21))
    kp2 = np.zeros((len(frames), 17, 3))
    kp2[:, 9, :2] = [100, 300]  # the still wrist
    kp2[:, 10, 0] = 200 + 10 * np.arange(len(frames))  # the swinging wrist moves right
    kp2[:, 10, 1] = 300
    box = np.tile([100.0, 100.0, 300.0, 500.0], (len(frames), 1))
    pose = SimpleNamespace(
        kp2=kp2, box=box, row=lambda clip, f, side: f if 0 <= f < len(frames) else None
    )
    for f in frames:
        im = Image.new("RGB", (800, 600))
        im.putpixel((int(kp2[f, 10, 0]), 300), (255, 0, 0))  # a red dot on the moving wrist
        im.save(tmp_path / f"{f}.jpg")
    cs = ri.wrist_crops(pose, "c", 10, 20.0, 0, lambda f: tmp_path / f"{f}.jpg", frames)
    assert len(cs) == len(ri.READER_S) and all(c is not None for c in cs)
    mid = np.asarray(cs[ri.READER_S.index(0.0)], float)
    y, x = np.unravel_index(mid[:, :, 0].argmax(), mid.shape[:2])
    assert abs(x - ri.SIZE / 2) < 6 and abs(y - ri.SIZE / 2) < 6  # centred on the swinging wrist


def test_lease_device_maps_the_leased_card(monkeypatch):
    """Round 7: the in-process image readers use the leased card, not the default one."""
    # isolate from earlier tests that initialised CUDA in this process
    monkeypatch.setattr(rp, "_TORCH_MASK", False)
    monkeypatch.setattr(rp, "note_torch_mask", lambda: None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert rp.lease_device({"CUDA_VISIBLE_DEVICES": "2"}) == "cuda:2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    assert rp.lease_device({"CUDA_VISIBLE_DEVICES": "3"}) == "cuda:1"
    assert rp.lease_device({}) == rp.IMG_READER_DEVICE
    # round 8: torch initialised CUDA under the detector lease's mask (card 2 only)
    monkeypatch.setattr(rp, "_TORCH_MASK", "2")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert rp.lease_device({"CUDA_VISIBLE_DEVICES": "2"}) == "cuda:0"
    assert rp.lease_device({"CUDA_VISIBLE_DEVICES": "1"}) == "cpu"  # not visible: never cuda:1


def test_wrist_rise_and_steep_cut():
    """Round 7: a steep topspin commit whose wrist chops down and finishes low becomes slice."""
    from types import SimpleNamespace

    n = 80
    kp2 = np.zeros((n, 17, 3))
    kp2[:, 5, 1] = kp2[:, 6, 1] = 200.0  # shoulder line
    kp2[:, 10, 1] = np.where(np.arange(n) < 40, 150.0, 260.0)  # high take-back, low hit/finish
    box = np.tile([0.0, 100.0, 100.0, 500.0], (n, 1))  # 400 px tall
    pose = SimpleNamespace(kp2=kp2, box=box, row=lambda clip, f, side: f if 0 <= f < n else None)
    c = {"side": "near", "frame": 50, "fps": 50.0, "clip": "c"}
    assert rp.wrist_rise(c, pose, "right") == pytest.approx(-110 / 400)
    rec = {"hand": "right", "path_class": {"label": "topspin", "elevation_deg": 40.0,
                                           "vertical_speed_mps": 1.0}}  # fmt: skip
    rp.STEEP_CUT = {}
    try:
        assert not rp.steep_cut(rec, c, pose, 0.9)  # firm fusion topspin: unchanged
        assert rp.steep_cut(rec, c, pose, 0.5)
        assert rec["path_class"]["label"] == "slice"
        assert rec["type_confidence"]["source"] == "steep_cut"
    finally:
        rp.STEEP_CUT = None


def test_near_boundary_states_the_fitted_type():
    """Round 8: the fitted boundary types a near swing from its standardised inputs."""
    model = {
        "keys": ["el20", "fin"], "median": [0.0, 0.0], "mean": [0.0, 0.0], "scale": [1.0, 0.1],
        "coef": [2.0, 1.0], "intercept": 0.0, "version": "t",
    }  # fmt: skip
    f = rp.boundary_features({"e": 200.0, "fin": None}, 0.5, None)
    assert f["el20"] == 3.0 and f["lb"] == 0.0 and f["lw"] is None  # clipped at 60 deg
    assert rp.linear_probability(model, f) == pytest.approx(1 / (1 + np.exp(-6.0)))
    rec = {
        "path_class": {"label": "topspin", "elevation_deg": 10.0},
        "near_fusion": {"finish_boxh": -0.3},
    }  # fmt: skip
    rp.near_boundary(rec, {"xyz": [0.0, 0.0, 1.0]}, model, 0.5, 0.5)  # 1.0 - 3.0 < 0: slice
    assert rec["path_class"]["label"] == "slice"
    assert rec["path_class"]["swing_label"] == "topspin"
    assert rec["type_confidence"]["source"] == "near_boundary"
    assert rec["type_confidence"]["label"] == "medium"  # p = 0.119


def test_published_source_video_uses_ingest_copy_for_upscaled_720(tmp_path):
    # Pose boxes and frame hashes of a screened_720 match are in its 1080 ingest copy's space.
    native = tmp_path / "native"
    native.mkdir()
    (native / "SOURCE_RESOLUTION.json").write_text(json.dumps({"tier": "native_1080"}))
    assert rp.published_source_video(native, "/src/orig.mkv") == "/src/orig.mkv"
    up = tmp_path / "up"
    (up / "source_ingest").mkdir(parents=True)
    (up / "SOURCE_RESOLUTION.json").write_text(json.dumps({"tier": "screened_720"}))
    with pytest.raises(FileNotFoundError):
        rp.published_source_video(up, "/src/orig.mkv")
    (up / "source_ingest" / "orig.1080up.mp4").write_bytes(b"")
    (up / "source_ingest" / "orig.1080up.mp4.receipt.json").write_text("{}")
    assert rp.published_source_video(up, "/src/orig.mkv") == str(
        up / "source_ingest" / "orig.1080up.mp4"
    )
