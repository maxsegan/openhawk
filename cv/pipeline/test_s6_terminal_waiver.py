import json

import pytest

from cv.pipeline import s6_terminal_waiver as waiver

THRESHOLDS = {
    "flight_reprojection_rms_limit_px": 32.0,
    "directional_only_waiver_px": 48.0,
    "bounce_uncertainty_frames": 3.5,
}
#: Ball-track pictures after the extra ground at 80.0, on the fitted path.
TRACK = [{"frame": f, "error_px": 4.0} for f in (82.0, 84.0, 86.0, 88.0)]


def row(failures, *, inside=20.0, after_pictures=10, window=30.0, supplied=(50.0,), role="final"):
    return {
        "role": role,
        "start_frame": 40.0,
        "end_frame": 90.0,
        "accepted": False,
        "failures": list(failures),
        "reprojection_rms_px": 80.0,
        "maximum_window_rms_px": window,
        "bounce_witness": [{"supplied_frame": s} for s in supplied],
        "projection_scope_diagnostics": {
            "scopes": {
                "in_flight": {"training": {"pictures": 30, "rms_px": inside}},
                "after_flight": {"training": {"pictures": after_pictures, "rms_px": 150.0}},
            }
        },
    }


def gate(r, modelled=(50.2,), window=120.0, *, level="on", projection=TRACK, kind="wall"):
    return waiver.gate_reasons(
        r,
        THRESHOLDS,
        list(modelled),
        window,
        level=level,
        projection=projection,
        receipt_kind=kind,
    )


def test_mode_default_off_and_strict_values():
    assert waiver.mode({}) == "off"
    assert waiver.mode({waiver.SWITCH: "reprojection"}) == "reprojection"
    assert waiver.mode({waiver.SWITCH: "on"}) == "on"
    with pytest.raises(ValueError):
        waiver.mode({waiver.SWITCH: "yes"})


def test_reprojection_waived_only_when_rows_after_the_flight_explain_it():
    rms = ["flight_reprojection_supported"]
    assert gate(row(rms), level="reprojection")[0]
    ok, m = gate(row(rms, inside=40.0), level="reprojection")
    assert not ok and m["refused"] == ["in_flight_rms"]
    # No rows after the flight: the gate rms is already the in-flight rms.
    ok, m = gate(row(rms, after_pictures=0), level="reprojection")
    assert not ok and "in_flight_rms" in m["refused"]


def test_missed_terminal_bounce_shape_witness_and_guards():
    bct = ["bounce_count_timing"]
    assert gate(row(bct), [50.4, 80.0])[0]
    # Two extra grounds, an unmatched supplied bounce, or an extra ground before the last supplied one.
    assert not gate(row(bct), [50.4, 70.0, 85.0])[0]
    assert not gate(row(bct), [60.0, 80.0])[0]
    assert not gate(row(bct, supplied=(70.0,)), [45.0, 70.1])[0]
    # Dead-ball guard: the flight ends at the attempt's window end.
    ok, m = gate(row(bct), [50.4, 80.0], 91.0)
    assert not ok and m["refused"] == ["window_end"]
    # The waived fit alone is not a witness: the ball track must follow it past the extra ground.
    ok, m = gate(row(bct), [50.4, 80.0], projection=TRACK[:2])
    assert not ok and m["refused"] == ["no_track_witness"]
    off_path = [{"frame": f, "error_px": 40.0} for f in (82.0, 84.0, 86.0)]
    assert not gate(row(bct), [50.4, 80.0], projection=off_path)[0]
    # Shapes main's terminal_latent_grounds already accepts are not re-implemented here.
    ok, m = gate(row(bct), [50.4, 80.0], kind="last_visible_sample")
    assert not ok and m["refused"] == ["latent_rule_covers"]
    # Level "reprojection" never waives a missed bounce.
    ok, m = gate(row(bct), [50.4, 80.0], level="reprojection")
    assert not ok and m["refused"] == ["bounce_count_not_in_level"]


def test_unwaivable_failures_serves_and_directional_alone_are_refused():
    assert not gate(row(["bounce_rays_agree"]))[0]
    assert not gate(row(["flight_reprojection_supported"], role="serve"))[0]
    assert not gate(row(["directional_windows_supported"]))[0]
    both = ["flight_reprojection_supported", "directional_windows_supported"]
    assert gate(row(both), level="reprojection")[0]
    assert not gate(row(both, window=60.0), level="reprojection")[0]


def whole_result(final_failures):
    serve = {
        "flight_index": 0,
        "role": "serve",
        "start_frame": 0.0,
        "end_frame": 40.0,
        "accepted": True,
        "failures": [],
    }
    final = {"flight_index": 1, **row(final_failures)}
    return {
        "source_plan": {"original_native_window": [0.0, 120.0]},
        "verdict": {
            "thresholds": THRESHOLDS,
            "flights": [serve, final],
            "accepted_flight_count": 1,
            "accepted_flight_indices": [0],
            "rejected_flight_indices": [1],
        },
        "measurement": {"native_projection": TRACK},
    }


@pytest.fixture
def terminal(monkeypatch):
    from cv.pipeline import complete_point_strict, s6_emitted_states

    monkeypatch.setattr(
        s6_emitted_states,
        "dense_states",
        lambda result: {(None, 1, False): {"bounces": [{"frame": 50.3}, {"frame": 80.0}]}},
    )
    kind = {"kind": None}
    monkeypatch.setattr(
        complete_point_strict,
        "chain_from_result",
        lambda result, terminal_arms=(): {"terminal": kind["kind"]},
    )
    return kind


def test_amend_needs_terminal_evidence_and_writes_a_receipt(tmp_path, terminal):
    result = whole_result(["flight_reprojection_supported"])
    assert waiver.amend(result, (), level="off")[0] is None
    amended, receipt = waiver.amend(result, ("fit_bounces",), level="reprojection")
    assert amended is None and receipt["reason"] == "no_waiver_terminal"
    terminal["kind"] = "net"
    assert waiver.amend(result, (), level="reprojection")[0] is None  # never on a net ending
    terminal["kind"] = "out_bounce"
    amended, receipt = waiver.amend(result, (), level="reprojection")
    final = amended["verdict"]["flights"][1]
    assert final["accepted"] and final[waiver.RECEIPT_FIELD]["terminal"] == "out_bounce"
    assert amended["verdict"]["accepted_flight_indices"] == [0, 1]
    assert amended["verdict"]["rejected_flight_indices"] == []
    assert not result["verdict"]["flights"][1]["accepted"]  # the input is not changed

    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    assert waiver.amend_file(path, (), level="reprojection")["waived"]
    assert (tmp_path / "result.unwaived.json").is_file()
    assert json.loads(path.read_text())["verdict"]["flights"][1]["accepted"]
    assert waiver.amend_file(path, (), level="reprojection")["reason"] == "already_amended"


def test_missed_bounce_waiver_reads_the_case_track(terminal):
    terminal["kind"] = "picture_exit"
    result = whole_result(["bounce_count_timing"])
    assert waiver.amend(result, (), level="reprojection")[0] is None
    assert waiver.amend(result, (), level="on")[0] is not None
    result["measurement"]["native_projection"] = TRACK[:1]
    assert waiver.amend(result, (), level="on")[0] is None


def test_other_refused_flight_blocks_the_waiver():
    result = whole_result(["flight_reprojection_supported"])
    assert waiver.gate_waivable(result, "reprojection") is not None
    result["verdict"]["flights"][0]["accepted"] = False
    assert waiver.gate_waivable(result, "reprojection") is None


def test_rebind_amended_moves_the_first_fit_binding(tmp_path, terminal):
    import hashlib

    terminal["kind"] = "out_bounce"
    stage = tmp_path / "fit" / "attempts" / "k" / "stage"
    stage.mkdir(parents=True)
    path = stage / "result.json"
    path.write_text(json.dumps(whole_result(["flight_reprojection_supported"])))
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    binding = {"path": str(path), "path_base": "absolute", "sha256": before}
    (tmp_path / "fit" / "summary.json").write_text(json.dumps({"attempts": [{"result": binding}]}))
    assert waiver.rebind_amended(tmp_path) == 0  # nothing amended yet
    assert waiver.amend_file(path, (), level="reprojection")["waived"]
    assert waiver.rebind_amended(tmp_path) == 1
    bound = json.loads((tmp_path / "fit" / "summary.json").read_text())["attempts"][0]["result"]
    assert bound["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert bound["unwaived_sha256"] == before
    assert waiver.rebind_amended(tmp_path) == 0  # idempotent


def test_amended_verdict_is_hash_chained_to_the_invocation_binding(terminal):
    terminal["kind"] = "out_bounce"
    result = whole_result(["flight_reprojection_supported"])
    result["final_state_binding"] = {"sha256": {"verdict": waiver.value_sha256(result["verdict"])}}
    assert not waiver.waived_verdict_ok(result)  # unamended: nothing recorded
    amended, _ = waiver.amend(result, (), level="reprojection")
    assert (
        amended["final_state_binding"] == result["final_state_binding"]
    )  # invocation binding kept
    assert waiver.waived_verdict_ok(amended)
    tampered = json.loads(json.dumps(amended))
    tampered["verdict"]["flights"][0]["accepted"] = False
    assert not waiver.waived_verdict_ok(tampered)
    other = json.loads(json.dumps(amended))
    other["final_state_binding"]["sha256"]["verdict"] = "0" * 64
    assert not waiver.waived_verdict_ok(other)


def test_reamend_tree_upgrades_an_earlier_amendment(tmp_path, terminal):
    terminal["kind"] = "out_bounce"
    stage = tmp_path / "fit" / "attempts" / "k" / "stage"
    stage.mkdir(parents=True)
    path = stage / "result.json"
    result = whole_result(["flight_reprojection_supported"])
    result["final_state_binding"] = {"sha256": {"verdict": waiver.value_sha256(result["verdict"])}}
    path.write_text(json.dumps(result))
    import hashlib

    binding = {"path": str(path), "path_base": "absolute"}
    binding["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "fit" / "summary.json").write_text(json.dumps({"attempts": [{"result": binding}]}))
    assert waiver.amend_file(path, (), level="reprojection")["waived"]
    waiver.rebind_amended(tmp_path)
    old = json.loads(path.read_text())
    old.pop(waiver.BINDING_FIELD)  # as written before the binding existed
    path.write_text(json.dumps(old))
    assert waiver.reamend_tree(tmp_path, (), level="reprojection") == 1
    assert waiver.waived_verdict_ok(json.loads(path.read_text()))
    bound = json.loads((tmp_path / "fit" / "summary.json").read_text())["attempts"][0]["result"]
    assert bound["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert waiver.reamend_tree(tmp_path, (), level="reprojection") == 0
