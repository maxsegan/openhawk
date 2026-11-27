import json
import os
from pathlib import Path

import pytest

from cv.pipeline import event_cascade_rebind as rebind
from cv.pipeline import product_runner as runner
from cv.pipeline import provenance


def _args(tmp_path, *extra):
    return runner.parser().parse_args(
        [
            "--video",
            str(tmp_path / "match.mp4"),
            "--match-id",
            "m",
            "--surface",
            "clay",
            "--out",
            str(tmp_path / "out"),
            *extra,
        ]
    )


def test_upstream_command_is_the_production_profile_and_stops_before_s6(tmp_path):
    args = _args(tmp_path)
    command = runner.upstream_command(args)
    text = " ".join(command)
    for flag in runner.UPSTREAM_PROFILE:
        assert flag in command
    assert "--stop-after upstream" in text
    assert "--s6-backend" not in text
    assert "--event-marginal-threshold 0.9907168846560898" in text
    assert "--resume" in command
    # torso lock and court-anchor play camera stay at the runner's own defaults (on)
    assert "--no-torso-lock" not in command
    assert "--no-active-play-court-anchor-camera" not in command
    assert "label" not in text.lower()
    assert command[command.index("--event-model") + 1] == str(runner.EVENT_MODEL)
    assert args.event_detector_v3_model is None
    assert args.event_detector_v3_threshold is None


@pytest.mark.parametrize(
    "extra",
    [
        ("--event-detector-v3-model", "/candidate.pt"),
        ("--event-detector-v3-threshold", "0.99"),
    ],
)
def test_v3_model_and_threshold_must_be_paired(tmp_path, extra):
    with pytest.raises(ValueError, match="required together"):
        runner.upstream_command(_args(tmp_path, *extra))


def test_v3_explicit_candidate_uses_sha_bound_export_and_threshold(tmp_path):
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"model fixture for command construction")
    sidecar = candidate.with_suffix(".pt.json")
    sidecar.write_text(
        json.dumps(
            {
                "schema": "event_detector_v3_runtime_export_v1",
                "checkpoint_sha256": provenance.file_sha256(candidate),
            }
        )
    )
    args = _args(
        tmp_path,
        "--event-detector-v3-model",
        str(candidate),
        "--event-detector-v3-threshold",
        "0.991",
    )
    command = runner.upstream_command(args)
    assert command[command.index("--event-model") + 1] == str(candidate.resolve())
    assert command[command.index("--event-marginal-threshold") + 1] == "0.991"
    candidate.write_bytes(b"changed weights")
    with pytest.raises(ValueError, match="differs from its export"):
        runner.upstream_command(args)


@pytest.mark.parametrize("threshold", ["0", "-0.1", "1.01", "nan", "inf"])
def test_v3_refuses_invalid_threshold_before_reading_candidate(tmp_path, threshold):
    args = _args(
        tmp_path,
        "--event-detector-v3-model",
        "/absent.pt",
        "--event-detector-v3-threshold",
        threshold,
    )
    with pytest.raises(ValueError, match="finite and in"):
        runner.upstream_command(args)


def test_v3_refuses_checkpoint_without_export_schema(tmp_path):
    candidate = tmp_path / "candidate.pt"
    candidate.with_suffix(".pt.json").write_text("{}")
    args = _args(
        tmp_path,
        "--event-detector-v3-model",
        str(candidate),
        "--event-detector-v3-threshold",
        "0.99",
    )
    with pytest.raises(ValueError, match="compatible runtime export"):
        runner.upstream_command(args)


def test_v3_resume_rejects_cached_production_and_changed_candidate(tmp_path):
    candidate = tmp_path / "candidate.pt"
    candidate.write_bytes(b"candidate")
    candidate.with_suffix(".pt.json").write_text(
        json.dumps(
            {
                "schema": "event_detector_v3_runtime_export_v1",
                "checkpoint_sha256": provenance.file_sha256(candidate),
            }
        )
    )
    args = _args(
        tmp_path,
        "--event-detector-v3-model",
        str(candidate),
        "--event-detector-v3-threshold",
        "0.99",
    )
    steps = args.out / "steps"
    steps.mkdir(parents=True)
    (steps / "upstream.json").write_text('{"status": "done"}')
    with pytest.raises(ValueError, match="fresh output"):
        runner.run(args)
    (steps / "upstream.json").unlink()
    runner._bind_event_detector_v3(args)
    runner._bind_event_detector_v3(args)
    args.event_detector_v3_threshold = 0.98
    with pytest.raises(ValueError, match="configuration changed"):
        runner.run(args)
    with pytest.raises(ValueError, match="original flags"):
        runner.run(_args(tmp_path))


def test_v3_incomplete_flags_refused_before_completed_marker(tmp_path):
    args = _args(tmp_path, "--event-detector-v3-threshold", "0.99")
    steps = args.out / "steps"
    steps.mkdir(parents=True)
    (steps / "upstream.json").write_text('{"status": "done"}')
    with pytest.raises(ValueError, match="required together"):
        runner.run(args)


def test_policy_file_is_complete_after_the_pipeline_defaults(tmp_path, monkeypatch):
    from cv.pipeline import s6_broadcast_backend as backend
    from cv.pipeline import s6_labeled_stage as stage

    monkeypatch.setenv("TENNIS_DATA_ROOT", str(tmp_path))
    prior = tmp_path / "prior.json"
    prior.write_text("{}")
    policy = dict(json.loads(runner.POLICY_FILE.read_text())["policy"])
    policy["serve_location_prior"] = provenance.file_record(prior)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    loaded = backend.load_policy(path)
    for key, value in stage.PIPELINE_COMPONENT_POLICY.items():
        assert loaded[key] == policy.get(key, value)


def test_fit_attempts_expands_split_children(tmp_path):
    fit = tmp_path / "fit"
    fit.mkdir()
    summary = {
        "match_id": "m",
        "attempts": [
            {
                "key": "m__pt0001",
                "clip": "pt0001",
                "status": "completed",
                "ledger_row": {"pt": "1"},
            },
            {
                "key": "m__pt0002",
                "clip": "pt0002",
                "status": "children_incomplete",
                "ledger_row": {"pt": "2"},
                "children": [
                    {"key": "m__pt0002__a01", "child_index": 1, "status": "completed"},
                    {"key": "m__pt0002__a02", "child_index": 2, "status": "preparation_held"},
                ],
            },
            {"key": "m__pt0003", "clip": "pt0003", "status": "preparation_held", "reason": "x"},
        ],
    }
    (fit / "summary.json").write_text(json.dumps(summary))
    _, attempts = runner.fit_attempts(fit)
    assert [a["key"] for a in attempts] == [
        "m__pt0001",
        "m__pt0002__a01",
        "m__pt0002__a02",
        "m__pt0003",
    ]
    assert attempts[1]["stage"] == fit / "attempts/m__pt0002/child_01/stage"
    assert attempts[3]["reason"] == "x"


def _dense(start, end):
    return {
        "start_frame": start,
        "end_frame": end,
        "start_xyz": [0, 0, 1],
        "end_xyz": [0, 20, 0],
        "positions": [[0, y, 1] for y in range(12)],
        "bounces": [{"x": [0, 18, 0.03]}],
        "net_hits": [],
    }


def test_attempt_flights_keeps_accepted_flights_with_their_fitted_states():
    result = {
        "component_results": [
            {"component_index": 0, "result": {"measurement": {"dense_flights": [_dense(10, 30)]}}},
            {
                "component_index": 1,
                "result": {"measurement": {"dense_flights": [_dense(40, 60), _dense(60, 80)]}},
            },
        ],
        "verdict": {
            "flights": [
                {"accepted": True, "component_index": 0, "flight_index": 0, "start_frame": 10.0},
                {"accepted": False, "component_index": 1, "flight_index": 0, "start_frame": 40.0},
                {"accepted": True, "component_index": 1, "flight_index": 1, "start_frame": 60.0},
                {"accepted": False, "original_flight_index": 7, "start_frame": 90.0},
            ]
        },
    }
    flights = runner.attempt_flights(result, step=4)
    assert [f["start_frame"] for f in flights] == [10.0, 60.0]
    assert flights[1]["bounces_xyz_m"] == [[0, 18, 0.03]]
    assert len(flights[0]["positions_m"]) == 3


def test_edited_automatic_packet_gets_a_producer_that_binds_it(tmp_path, monkeypatch):
    monkeypatch.setenv("TENNIS_DATA_ROOT", str(tmp_path))
    old = tmp_path / "prep"
    old.mkdir()
    for name in ("packet.json", "observations.json", "cameras.json", "boxes.csv"):
        (old / name).write_text(name)
    video = {"path": "video.mp4", "path_base": "TENNIS_DATA_ROOT", "sha256": "v" * 64}
    parent = provenance.build_provenance(
        root=Path(__file__).resolve().parents[2],
        mode=provenance.AUTOMATIC_MODE,
        source_videos=[video],
        models=[{"name": "event_model"}],
        configuration={"stage": "prep"},
        reused_artifacts=[
            provenance.file_record(old / name)
            for name in ("packet.json", "observations.json", "cameras.json", "boxes.csv")
        ],
    )
    parent_path = provenance.write_provenance(old / "automatic_provenance.json", parent)
    row = {
        "observation_origin": "automatic",
        "packet": provenance.file_record(old / "packet.json"),
        "labels": provenance.file_record(old / "observations.json"),
        "automatic_provenance": provenance.file_record(parent_path),
    }
    folder = tmp_path / "edited"
    folder.mkdir()
    (folder / "packet.json").write_text("new packet")
    (folder / "observations.json").write_text("new document")
    decisions = {
        ("bounce", 10.0): {
            "event_type": "bounce",
            "frame": 10.0,
            "action": "confirm",
            "receipts": [
                {"tier": 1, "model": "Qwen/Qwen3.8-27B-FP8", "usd": 0.0},
                {"tier": 2, "model": "google/gemini-3.8-flash", "usd": 0.001},
            ],
        }
    }
    path = rebind.automatic_producer(row, folder, decisions)
    document = provenance.load_provenance(path, require_automatic=True)
    bound = {(r["path"], r["sha256"]) for r in document["reused_artifacts"]}
    new_packet = provenance.file_record(folder / "packet.json")
    assert (new_packet["path"], new_packet["sha256"]) in bound
    assert (row["packet"]["path"], row["packet"]["sha256"]) not in bound
    assert (row["labels"]["path"], row["labels"]["sha256"]) not in bound
    cameras = provenance.file_record(old / "cameras.json")
    assert (cameras["path"], cameras["sha256"]) in bound
    assert document["source_videos"] == [video]
    roles = {m.get("role"): m["name"] for m in document["models"]}
    assert roles["event_cascade_gemini"] == "google/gemini-3.8-flash"
    assert roles["event_cascade_qwen"] == "Qwen/Qwen3.8-27B-FP8"
    assert json.loads((folder / "cascade_decisions.json").read_text())["decisions"][0][
        "action"
    ] == ("confirm")


def test_write_manifest_refuses_an_automatic_edit_without_decisions(tmp_path, monkeypatch):
    monkeypatch.setenv("TENNIS_DATA_ROOT", str(tmp_path))
    manifest = {"policy": {}, "rows": [{"observation_origin": "automatic"}]}
    with pytest.raises(ValueError, match="settled decisions"):
        rebind.write_manifest(manifest, {}, {}, tmp_path / "edited")


def test_fitter_adjudicated_packet_names_no_model(tmp_path, monkeypatch):
    from cv.pipeline import event_cascade as cascade

    monkeypatch.setenv("TENNIS_DATA_ROOT", str(tmp_path))
    old = tmp_path / "prep"
    old.mkdir()
    for name in ("packet.json", "observations.json", "cameras.json"):
        (old / name).write_text(name)
    video = {"path": "video.mp4", "path_base": "TENNIS_DATA_ROOT", "sha256": "v" * 64}
    parent = provenance.build_provenance(
        root=Path(__file__).resolve().parents[2],
        mode=provenance.AUTOMATIC_MODE,
        source_videos=[video],
        models=[{"name": "event_model"}],
        configuration={"stage": "prep"},
        reused_artifacts=[
            provenance.file_record(old / name)
            for name in ("packet.json", "observations.json", "cameras.json")
        ],
    )
    parent_path = provenance.write_provenance(old / "automatic_provenance.json", parent)
    row = {
        "observation_origin": "automatic",
        "packet": provenance.file_record(old / "packet.json"),
        "labels": provenance.file_record(old / "observations.json"),
        "automatic_provenance": provenance.file_record(parent_path),
    }
    folder = tmp_path / "edited"
    folder.mkdir()
    (folder / "packet.json").write_text("new packet")
    (folder / "observations.json").write_text("new document")
    walk = cascade.fitter_settle({})
    decisions = {("bounce", 10.0): {"event_type": "bounce", "frame": 10.0, **walk}}
    document = provenance.load_provenance(
        rebind.automatic_producer(row, folder, decisions), require_automatic=True
    )
    assert document["configuration"]["producer"] == "fitter_adjudication_rebind"
    assert document["configuration"]["confirms"] == 1
    assert [m["name"] for m in document["models"]] == ["event_model"]


def test_event_adjudication_flag_defaults_to_the_cascade_default(tmp_path):
    assert _args(tmp_path).event_adjudication is None
    assert _args(tmp_path, "--event-adjudication", "paid").event_adjudication == "paid"


def test_resumed_refit_redoes_an_interrupted_attempt(tmp_path, monkeypatch):
    import argparse

    from cv.pipeline import s6_broadcast_backend

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"rows": [{"key": "a"}], "policy": {}}))
    wave = tmp_path / "cascade" / "CASCADE_WAVE.json"
    wave.parent.mkdir(parents=True)
    wave.write_text(
        json.dumps({"jobs": [{"attempt": "a", "manifest": str(manifest), "timeout_seconds": 5}]})
    )
    (tmp_path / "refit" / "a" / "stage_run").mkdir(parents=True)  # killed mid-refit

    def run_stage(job, stage, timeout):
        assert not stage.exists() and not (stage.parent / "stage_run").exists()
        return {"status": "completed"}

    monkeypatch.setattr(s6_broadcast_backend, "run_stage", run_stage)
    detail = runner.step_refit(argparse.Namespace(out=tmp_path, workers=1))
    assert {k: detail[k] for k in ("refits", "completed")} == {"refits": 1, "completed": 1}
    assert list((tmp_path / "refit" / "a").glob("stage_run.partial.*"))


def test_a_step_running_in_a_live_runner_is_not_started_twice(tmp_path, monkeypatch):
    marker = tmp_path / "steps" / "refit.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"status": "running", "pid": 424242}))
    monkeypatch.setattr(runner, "_runner_alive", lambda pid: pid == 424242)
    with pytest.raises(RuntimeError, match="already running"):
        runner.metered("refit", tmp_path, lambda: {})
    monkeypatch.setattr(runner, "_runner_alive", lambda pid: False)
    assert runner.metered("refit", tmp_path, lambda: {"ok": 1})["detail"] == {"ok": 1}


def test_event_beam_and_flight_validation_default_on_with_rollbacks(tmp_path):
    args = _args(tmp_path)
    assert (args.event_beam, args.flight_validation) == ("on", "on")
    off = _args(tmp_path, "--event-beam", "off", "--flight-validation", "off")
    assert (off.event_beam, off.flight_validation) == ("off", "off")
    assert runner.step_beam(off) == {"event_beam": "off"}
    assert runner.STEPS.index("beam") == runner.STEPS.index("refit") + 1


def test_validate_flights_keeps_failing_flights_unconfirmed(tmp_path):
    cameras = tmp_path / "cameras.json"
    cameras.write_text(json.dumps({"cameras": []}))
    result = {
        "verdict": {
            "flights": [
                {
                    "start_frame": 10.0,
                    "end_frame": 60.0,
                    "accepted": True,
                    "contacts": [{"end": "start", "kind": "contact", "contact_xyz_m": [5, 2, 1.0]}],
                },
                {
                    "start_frame": 60.0,
                    "end_frame": 90.0,
                    "accepted": True,
                    "contacts": [
                        {"end": "start", "kind": "contact", "contact_xyz_m": [5, 22, 4.5]}
                    ],
                },
            ]
        }
    }
    flights = runner.attempt_flights(result)
    tally = runner.validate_flights(result, {"cameras": str(cameras)}, flights)
    assert tally == {"launch_height": 1}
    assert flights[0]["confirmed"] is True
    assert flights[1]["confirmed"] is False
    assert flights[1]["validation"]["reasons"] == ["launch_height"]


def test_upstream_decodes_video_on_the_leased_card(tmp_path, monkeypatch):
    # The dispatcher's index would name another card (0 = the scoreboard card); under the
    # step's CUDA_VISIBLE_DEVICES the leased card is device 0.
    monkeypatch.setenv("TENNIS_VIDEO_DECODE", "nvdec:2")
    seen = []
    monkeypatch.setattr(runner, "_broadcast_runner", lambda command, env, log: seen.append(env))
    args = _args(tmp_path, "--gpu", "3", "--score-vlm-url", "http://hq:1/v1")
    runner.step_upstream(args)
    assert seen and all(
        (e["CUDA_VISIBLE_DEVICES"], e["TENNIS_VIDEO_DECODE"], e["TENNIS_NVDEC_GPU"])
        == ("3", "nvdec", "0")
        for e in seen
    )
    monkeypatch.delenv("TENNIS_VIDEO_DECODE")
    seen.clear()
    runner.step_upstream(args)
    assert "TENNIS_VIDEO_DECODE" not in seen[0]


def test_upstream_sees_the_decode_card_after_its_own(tmp_path, monkeypatch):
    # TENNIS_NVDEC_CARD: the step's card stays device 0; the decode card is visible after it.
    monkeypatch.setenv("TENNIS_VIDEO_DECODE", "nvdec")
    monkeypatch.setenv("TENNIS_NVDEC_CARD", "0")
    seen = []
    monkeypatch.setattr(runner, "_broadcast_runner", lambda command, env, log: seen.append(env))
    runner.step_upstream(_args(tmp_path, "--gpu", "3", "--score-vlm-url", "http://hq:1/v1"))
    assert seen and all(e["CUDA_VISIBLE_DEVICES"] == "3,0" for e in seen)
    seen.clear()
    monkeypatch.setenv("TENNIS_NVDEC_CARD", "3")  # already the step's card: unchanged
    runner.step_upstream(_args(tmp_path, "--gpu", "3", "--score-vlm-url", "http://hq:1/v1"))
    assert all(e["CUDA_VISIBLE_DEVICES"] == "3" for e in seen)


def test_recorded_job_paths_are_read_from_the_current_copy_of_the_match(tmp_path):
    # A cascade wave or BEAM.json written on another box (or before the match moved)
    # records that copy's absolute paths; the steps read this copy's file instead.
    from cv.pipeline.product_runner import in_match

    here = tmp_path / "data_b" / "processed" / "q" / "m1"
    there = tmp_path / "box" / "data" / "processed" / "q" / "m1"
    for root in (here, there):
        (root / "cascade" / "manifests").mkdir(parents=True)
        (root / "cascade" / "manifests" / "m1__pt0001.json").write_text(str(root))
    recorded = str(there / "cascade" / "manifests" / "m1__pt0001.json")
    assert in_match(recorded, here) == here / "cascade" / "manifests" / "m1__pt0001.json"
    # Unmoved: the recorded path itself; a file this copy lacks: the recorded path.
    assert in_match(recorded, there) == Path(recorded)
    assert in_match(str(there / "cascade" / "x.json"), here) == there / "cascade" / "x.json"


def test_a_match_without_processable_attempts_ends_done_with_a_reason(tmp_path, monkeypatch):
    from cv.pipeline import broadcast_runner, product_outcomes

    args = _args(tmp_path)
    args.video.write_bytes(b"")
    upstream = args.out / "upstream" / "m"

    def upstream_step(_args):
        upstream.mkdir(parents=True)
        (upstream / "automatic_point_ledger_v1.csv").write_text("rally_t_start,rally_t_end\n")
        (upstream / "automatic_point_ledger_v1.json").write_text(json.dumps({"attempts": 0}))
        assert broadcast_runner.declare_no_processable_attempts(
            upstream,
            upstream / "automatic_point_ledger_v1.csv",
            upstream / "automatic_point_ledger_v1.json",
        )
        return {}

    ran = []
    monkeypatch.setattr(runner, "step_upstream", upstream_step)
    monkeypatch.setattr(runner, "step_compact", lambda _args: ran.append("compact") or {})
    for step in ("fit", "cascade", "refit", "beam", "portal"):
        monkeypatch.setattr(runner, f"step_{step}", lambda _args, s=step: ran.append(s))
    runner.run(args)
    assert ran == ["compact"]
    outcomes = json.loads((args.out / product_outcomes.FILE).read_text())
    assert outcomes["status"] == "done" and outcomes["failure"] is None
    assert outcomes["counts"]["accepted_flights"] == 0
    assert outcomes["no_processable_attempts"]["reason"] == "point_ledger_empty"
    assert outcomes["stages"]["point_segmentation"]["reason"] == "ledger_empty"
    result = json.loads((args.out / "MATCH_RESULT.json").read_text())
    assert result["counts"]["attempts_with_flights"] == 0 and result["attempts"] == []
    # The failure index is not part of the public release (cv/pipeline/failure_index.py).
    assert "failed_flights" not in outcomes and "missed_play" not in outcomes
    assert not (args.out / "FAILED_FLIGHTS.json").exists()


def test_long_feed_switches_reach_the_upstream_command_only_when_asked(tmp_path):
    plain = runner.upstream_command(_args(tmp_path))
    assert "--long-shot-view-windows" not in plain
    assert "--scoreboard-map-agreement" not in plain
    asked = runner.upstream_command(
        _args(tmp_path, "--long-shot-view-windows", "--scoreboard-map-agreement")
    )
    assert {"--long-shot-view-windows", "--scoreboard-map-agreement"} <= set(asked)


def test_trim_record_cuts_the_flight():
    positions = [[5.0, 0.4 * i, 1.0] for i in range(97)]  # 0.4 s at 240 Hz, frames 0..20
    dense = {
        "start_frame": 0.0,
        "end_frame": 20.0,
        "positions": positions,
        "bounces": [{"frame": 5.0, "x": [5, 8, 0]}, {"frame": 15.0, "x": [5, 30, 0]}],
        "net_hits": [],
    }
    flight = {"start_frame": 0.0, "end_frame": 20.0, "positions_m": positions[::4]}
    runner._trim_record(flight, {"end_frame": 10.0, "reason": "past_back_wall"}, dense)
    assert flight["end_frame"] == 10.0
    assert flight["end_xyz_m"] == positions[48]
    assert len(flight["positions_m"]) == 13
    assert flight["bounces_xyz_m"] == [[5, 8, 0]]
    assert flight["trim"] == {
        "end_frame": 10.0,
        "reason": "past_back_wall",
        "end_frame_before": 20.0,
    }


def test_write_policy_pins_terminal_latent_grounds(tmp_path, monkeypatch):
    prior = tmp_path / "prior.json"
    prior.write_text("{}")
    monkeypatch.setattr(runner, "SERVE_PRIOR", prior)
    monkeypatch.delenv("TENNIS_S6_TERMINAL_LATENT_GROUNDS", raising=False)
    default = json.loads(runner.write_policy(tmp_path).read_text())
    for value in ("off", "on"):
        monkeypatch.setenv("TENNIS_S6_TERMINAL_LATENT_GROUNDS", value)
        assert (
            json.loads(runner.write_policy(tmp_path).read_text())["terminal_latent_grounds"]
            == value
        )
    assert default["terminal_latent_grounds"] == "on"
    monkeypatch.setenv("TENNIS_S6_TERMINAL_LATENT_GROUNDS", "yes")
    with pytest.raises(ValueError):
        runner.write_policy(tmp_path)


def test_strict_receipt_follows_published_demotions(monkeypatch):
    # The strict chain reads raw S6 acceptance; a guard-demoted interior flight must still
    # make the published receipt strictly incomplete (advisory 2026-10-29).
    monkeypatch.setattr(
        runner,
        "_terminal_record",
        lambda result, *args, **kwargs: {
            "strict_complete": True,
            "strict_reasons": [],
            "receipt": None,
        },
    )
    kept = [{"confirmed": True}, {"confirmed": True}]
    demoted = [{"confirmed": True}, {"confirmed": False, "origin_guards": {"demote": True}}]
    assert runner._published_terminal_record(kept, {}, None)["strict_complete"]
    record = runner._published_terminal_record(demoted, {}, None)
    assert not record["strict_complete"]
    assert record["strict_reasons"] == ["published_flight_demoted"]


def test_strict_receipt_requires_confirmed_flights_only_behind_the_switch(monkeypatch):
    """F7 (pin-fix 2026-11-12): a validation-failed flight with no demotion block keeps the
    strict flag under the default (the run pin's rule) and clears it with the switch on."""
    monkeypatch.setattr(
        runner,
        "_terminal_record",
        lambda result, *args, **kwargs: {
            "strict_complete": True,
            "strict_reasons": [],
            "receipt": None,
        },
    )
    failed = [
        {"confirmed": True},
        {"confirmed": False, "validation": {"ok": False, "reasons": ["foot_reach"]}},
    ]
    monkeypatch.delenv(runner.STRICT_CONFIRMED_ENV, raising=False)
    assert runner._published_terminal_record(failed, {}, None)["strict_complete"]  # default
    monkeypatch.setenv(runner.STRICT_CONFIRMED_ENV, "on")
    record = runner._published_terminal_record(failed, {}, None)
    assert not record["strict_complete"]
    assert record["strict_reasons"] == ["published_flight_unconfirmed"]
    assert runner._published_terminal_record([{"confirmed": True}], {}, None)["strict_complete"]


def test_ledger_winner_side_from_score_context():
    # Ledger winner 2, server 1 serving from the near end: the winner is at the far end.
    assert (
        runner._ledger_winner_side({"winner_row": 2, "server_row": 1, "server_side": "near"})
        == "far"
    )
    assert (
        runner._ledger_winner_side({"winner_row": 1, "server_row": 1, "server_side": "near"})
        == "near"
    )
    assert (
        runner._ledger_winner_side({"winner_row": 1, "server_row": 1, "server_side": None}) is None
    )
    assert runner._ledger_winner_side(None) is None


def test_published_terminal_record_passes_the_winner(monkeypatch):
    seen = {}

    def record(result, *args, winner_side=None):
        seen["winner_side"] = winner_side
        return {"strict_complete": False, "strict_reasons": [], "receipt": None}

    monkeypatch.setattr(runner, "_terminal_record", record)
    runner._published_terminal_record([], {}, None, winner_side="far")
    assert seen["winner_side"] == "far"
    runner._published_terminal_record([], {}, None)
    assert seen["winner_side"] is None


def test_event_checkpoint_variant_is_default_off(tmp_path, monkeypatch):
    prior = tmp_path / "prior.json"
    prior.write_text("{}")
    monkeypatch.setattr(runner, "SERVE_PRIOR", prior)
    monkeypatch.delenv("TENNIS_EVENT_CHECKPOINT_VARIANT", raising=False)
    assert runner.event_checkpoint_variant() is None
    assert runner.event_model_path() == runner.EVENT_MODEL
    default = json.loads(runner.write_policy(tmp_path).read_text())
    assert default["automatic_event_operating_point"] == 0.9521754400734156
    monkeypatch.setenv("TENNIS_EVENT_CHECKPOINT_VARIANT", "off")
    assert runner.event_model_path() == runner.EVENT_MODEL


def test_event_checkpoint_variant_swaps_checkpoint_and_floor(tmp_path, monkeypatch):
    from cv.pipeline import provenance

    prior = tmp_path / "prior.json"
    prior.write_text("{}")
    checkpoint = tmp_path / "event_video_model.pt"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(runner, "SERVE_PRIOR", prior)
    variant = {
        "checkpoint": checkpoint,
        "sha256": provenance.file_sha256(checkpoint),
        "operating_point": "t2_far_events_v1",
    }
    monkeypatch.setitem(runner.EVENT_CHECKPOINT_VARIANTS, "t2_far_v1", variant)
    monkeypatch.setenv("TENNIS_EVENT_CHECKPOINT_VARIANT", "t2_far_v1")
    assert runner.event_model_path() == checkpoint
    policy = json.loads(runner.write_policy(tmp_path).read_text())
    assert policy["automatic_event_operating_point"] == "t2_far_events_v1"
    checkpoint.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="sha256"):
        runner.event_model_path()
    monkeypatch.setenv("TENNIS_EVENT_CHECKPOINT_VARIANT", "t9")
    with pytest.raises(ValueError):
        runner.event_checkpoint_variant()


def test_registered_event_checkpoint_variants_name_declared_floors():
    from cv.pipeline.s6_event_operating_point import FPS_BAND_FLOORS

    for variant in runner.EVENT_CHECKPOINT_VARIANTS.values():
        assert variant["operating_point"] in FPS_BAND_FLOORS
    l2, frozen = (runner.EVENT_CHECKPOINT_VARIANTS[n] for n in ("t2_far_l2_v1", "t2_far_v1"))
    assert (l2["checkpoint"], l2["sha256"]) == (frozen["checkpoint"], frozen["sha256"])
    assert l2["operating_point"] == "t2_far_events_l2_v1"


def test_a_failed_then_successful_step_records_both_attempts(tmp_path, monkeypatch):
    """Advisory 2026-11-15 14:30: the marker kept only the last attempt (Swiatek-Bucsa's
    upstream marker said 83 s; its first lease began ~60 min earlier). Every attempt is kept
    and summed; the top-level fields stay the final attempt's."""
    import time as _time

    def boom():
        _time.sleep(0.2)
        raise ValueError("first attempt fails")

    with pytest.raises(ValueError):
        runner.metered("refit", tmp_path, boom)
    failed = json.loads((tmp_path / "steps" / "refit.json").read_text())
    assert failed["status"] == "failed" and len(failed["attempts"]) == 1
    assert (
        failed["attempts"][0]["status"] == "failed"
        and "first attempt" in failed["attempts"][0]["error"]
    )
    assert failed["attempts_total"]["wall_seconds"] >= 0.2

    def ok():
        _time.sleep(0.1)
        return {"ok": 1}

    record = runner.metered("refit", tmp_path, ok)
    assert record["status"] == "done" and [a["status"] for a in record["attempts"]] == [
        "failed",
        "done",
    ]
    total = record["attempts_total"]
    assert total["attempts"] == 2 and total["wall_seconds"] >= record["wall_seconds"] + 0.15
    assert record["wall_seconds"] < total["wall_seconds"]  # top level: the final attempt only


def test_an_older_failed_marker_and_a_dead_running_marker_count_as_attempts(tmp_path, monkeypatch):
    marker = tmp_path / "steps" / "fit.json"
    marker.parent.mkdir()
    marker.write_text(
        json.dumps(
            {
                "status": "failed",
                "started": 1.0,
                "wall_seconds": 3600.0,
                "gpu_seconds": 5.0,
                "error": "x",
            }
        )
    )
    record = runner.metered("fit", tmp_path, lambda: {})
    assert [a["status"] for a in record["attempts"]] == ["failed", "done"]
    assert record["attempts_total"]["wall_seconds"] >= 3600.0
    marker2 = tmp_path / "steps" / "beam.json"
    marker2.write_text(
        json.dumps({"status": "running", "started": 2.0, "pid": 999999, "attempts": []})
    )
    monkeypatch.setattr(runner, "_runner_alive", lambda pid: False)
    record = runner.metered("beam", tmp_path, lambda: {})
    assert [a["status"] for a in record["attempts"]] == ["interrupted", "done"]


def _server_lines(out, step, gpu_s, requests):
    log = out / "logs" / f"fit_server_gpu_{step}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write(json.dumps({"pid": 1, "gpu_s": gpu_s, "requests": requests}) + "\n")


def test_all_attempts_carry_fit_server_seconds_of_every_attempt(tmp_path):
    """Advisory 2026-11-15 22:30: fit_server_gpu_seconds was final-attempt only (a retry
    renames the meter log). Both attempts' server requests reach attempts_total."""
    import time as _time

    def first():
        _server_lines(tmp_path, "fit", 1.5, 3)
        raise ValueError("first attempt fails")

    with pytest.raises(ValueError):
        runner.metered("fit", tmp_path, first)
    _time.sleep(1.1)  # the rotated log is named by its mtime second

    def second():
        _server_lines(tmp_path, "fit", 2.0, 1)
        return {}

    record = runner.metered("fit", tmp_path, second)
    assert [a.get("fit_server_requests") for a in record["attempts"]] == [3, 1]
    total = record["attempts_total"]
    assert total["fit_server_gpu_seconds"] == 3.5 and total["fit_server_requests"] == 4
    assert record["fit_server_requests"] == 1  # the top level stays the final attempt
    assert total["interrupted_attempts"] == 0 and "lower_bound" not in total


def test_meter_logs_rotated_in_the_same_second_are_all_kept(tmp_path):
    """Advisory 2026-11-16 22:30: rotated logs were named by integer mtime alone, so two
    rotations in one second overwrote the earlier log and step_server_totals undercounted."""
    log = tmp_path / "logs" / "fit_server_gpu_fit.jsonl"
    for gpu_s, requests in ((1.0, 1), (2.0, 2)):

        def failing(gpu_s=gpu_s, requests=requests):
            _server_lines(tmp_path, "fit", gpu_s, requests)
            raise ValueError("attempt fails")

        with pytest.raises(ValueError):
            runner.metered("fit", tmp_path, failing)
        os.utime(log, (100, 100))  # every attempt's log ends in the same second

    def last():
        _server_lines(tmp_path, "fit", 4.0, 4)
        return {}

    record = runner.metered("fit", tmp_path, last)
    assert len(list(log.parent.glob("fit_server_gpu_fit.*.jsonl"))) == 2
    total = record["attempts_total"]
    assert total["fit_server_gpu_seconds"] == 7.0 and total["fit_server_requests"] == 7


def test_an_interrupted_attempt_makes_the_totals_a_lower_bound(tmp_path, monkeypatch):
    marker = tmp_path / "steps" / "beam.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"status": "running", "started": 2.0, "pid": 999999}))
    # The dead runner's server requests sit in its log, rotated when the next attempt starts.
    _server_lines(tmp_path, "beam", 4.0, 2)
    monkeypatch.setattr(runner, "_runner_alive", lambda pid: False)
    record = runner.metered("beam", tmp_path, lambda: {})
    total = record["attempts_total"]
    assert total["interrupted_attempts"] == 1 and total["lower_bound"] is True
    assert total["fit_server_gpu_seconds"] == 4.0 and total["fit_server_requests"] == 2
    summed = runner.all_attempt_totals([record, {"wall_seconds": 5.0, "cpu_seconds": 1.0}])
    assert summed["attempts"] == 3 and summed["lower_bound"] is True  # 2 attempts + 1 old marker


def test_legacy_markers_make_the_totals_a_lower_bound(tmp_path):
    # A failed marker written before attempts were kept has no CPU: unknown, not zero.
    marker = tmp_path / "steps" / "fit.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"status": "failed", "started": 1.0, "wall_seconds": 9.0}))
    record = runner.metered("fit", tmp_path, lambda: {})
    total = record["attempts_total"]
    assert total["attempts"] == 2 and total["interrupted_attempts"] == 0
    assert total["cpu_unknown_attempts"] == 1 and total["lower_bound"] is True
    # A done marker without per-attempt records may have overwritten earlier failed attempts.
    legacy_done = {"status": "done", "wall_seconds": 5.0, "cpu_seconds": 1.0}
    summed = runner.all_attempt_totals([legacy_done])
    assert summed["legacy_markers"] == 1 and summed["lower_bound"] is True
    clean = runner.metered("cascade", tmp_path, lambda: {})
    assert "lower_bound" not in runner.all_attempt_totals([clean])
    assert runner.all_attempt_totals([clean, record])["lower_bound"] is True


def _stitch_fixture(tmp_path, monkeypatch):
    """Two attempts: a1 (first fit), a2 (completed refit); a fake stitch run and a serial
    pool (a process pool would not see the fakes)."""
    import contextlib

    from cv.pipeline import s6_broadcast_backend, s6_component_stitch

    out = tmp_path / "out"
    plan = {"original_slot_count": 1, "original_slots": [{"status": "ok"}]}
    rows = []
    for key in ("a1", "a2"):
        place = out / "fit" / "attempts" / key
        (place / "stage").mkdir(parents=True)
        (place / "stage" / "component_plan.json").write_text(json.dumps(plan))
        (place / "job.json").write_text(json.dumps({"row": {"key": key}}))
        rows.append({"key": key, "clip": key, "status": "completed"})
    (out / "fit" / "summary.json").write_text(json.dumps({"attempts": rows}))
    (out / "refit" / "a2" / "stage").mkdir(parents=True)
    (out / "refit" / "a2" / "stage" / "component_plan.json").write_text(json.dumps(plan))
    (out / "refit" / "a2" / "job.json").write_text(json.dumps({"row": {"key": "a2"}}))
    (out / "refit" / "REFIT.json").write_text(
        json.dumps({"runs": [{"attempt": "a2", "status": "completed"}]})
    )
    called: list[str] = []

    def fake_run(folder, execute, output):
        called.append(str(Path(folder).relative_to(out)))
        result = Path(output) / "runs" / "r0" / "result.json"
        return {
            "runs": [
                {
                    "accepted_all": True,
                    "original_flight_indices": [0],
                    "complete_original_source": True,
                    "result_path": str(result),
                }
            ]
        }

    class Serial:
        def map(self, fn, *iterables):
            return map(fn, *iterables)

    monkeypatch.setattr(s6_component_stitch, "run", fake_run)
    monkeypatch.setattr(
        s6_broadcast_backend, "attempt_pool", lambda workers: contextlib.nullcontext(Serial())
    )
    monkeypatch.setenv("TENNIS_S6_STITCH", "on")
    monkeypatch.delenv("TENNIS_S6_TERMINAL_WAIVER", raising=False)
    return out, called, Serial()


def test_beam_off_still_stitches_the_first_fit_and_refit_finals(tmp_path, monkeypatch):
    """Advisory 2026-11-16 14:30: --event-beam off returned before the stitch, so beam-off
    (and --beam deferred until its reprocess) forfeited every stitched complete."""
    out, called, _ = _stitch_fixture(tmp_path, monkeypatch)
    off = _args(tmp_path, "--event-beam", "off")
    record = runner.step_beam(off)
    assert record["event_beam"] == "off"
    assert record["stitch"] == {"attempts": 2, "runs": 2, "replaced": 2}
    stitch = json.loads((out / "stitch" / "STITCH.json").read_text())
    assert set(stitch["replacing"]) == {"a1", "a2"}
    assert called == ["fit/attempts/a1/stage", "refit/a2/stage"]  # first fit, then the refit
    # Stitch and waiver both off: beam-off reads nothing and returns as before.
    monkeypatch.setenv("TENNIS_S6_STITCH", "off")
    assert runner.step_beam(_args(tmp_path / "x", "--event-beam", "off")) == {"event_beam": "off"}


def test_stitch_is_byte_identical_with_an_unchanged_beam_and_restitches_without_double_count(
    tmp_path, monkeypatch
):
    out, called, pool = _stitch_fixture(tmp_path, monkeypatch)
    args = _args(tmp_path)
    attempts = runner.fit_attempts(out / "fit")[1]
    refits = {
        r["attempt"]: r for r in json.loads((out / "refit" / "REFIT.json").read_text())["runs"]
    }
    runner._stitch_and_waive(args, attempts, refits, {}, pool)  # beam off
    off_bytes = (out / "stitch" / "STITCH.json").read_bytes()
    runner._stitch_and_waive(args, attempts, refits, {"changed": {}}, pool)  # beam on, no change
    assert (out / "stitch" / "STITCH.json").read_bytes() == off_bytes
    # A deferred beam later changes a2: the stitch is rebuilt from the new finals, each
    # attempt once (a2 now from the beam's stage), nothing counted twice.
    beam_stage = out / "beam" / "a2" / "r1" / "b1" / "stage"
    beam_stage.mkdir(parents=True)
    (beam_stage / "component_plan.json").write_text(
        json.dumps({"original_slot_count": 1, "original_slots": [{"status": "ok"}]})
    )
    manifest = out / "beam" / "a2" / "r1" / "b1" / "manifest.json"
    manifest.write_text(json.dumps({"rows": [{"key": "a2"}]}))
    beam = {
        "changed": {"a2": {"result": str(beam_stage / "result.json"), "manifest": str(manifest)}}
    }
    called.clear()
    extra = runner._stitch_and_waive(args, attempts, refits, beam, pool)
    stitch = json.loads((out / "stitch" / "STITCH.json").read_text())
    assert extra["stitch"]["replaced"] == 2 and sorted(stitch["replacing"]) == ["a1", "a2"]
    assert called == ["fit/attempts/a1/stage", "beam/a2/r1/b1/stage"]


def test_strict_reasons_name_the_demoted_flights_and_every_unevaluated_attempt(monkeypatch):
    """Addendum 2026-11-16 23:52 item 4: published_flight_demoted carried no cause (it lived
    only in the 3D flights) and attempts without a final fit had no terminal-evidence record at
    all. Both now carry an explicit reason; no verdict changes."""
    monkeypatch.setattr(
        runner,
        "_terminal_record",
        lambda result, *a, winner_side=None: {
            "terminal": "double_bounce",
            "strict_complete": True,
            "strict_reasons": [],
        },
    )
    flights = [
        {"original_flight_index": 0, "role": "serve"},
        {
            "original_flight_index": 1,
            "role": "final",
            "fit_only_bounce_rules": {"demote": True, "reasons": ["fit_only_bounce_unwitnessed"]},
        },
    ]
    record = runner._published_terminal_record(flights, {}, ("fit_bounces",), None, None, {}, 1080)
    assert record["strict_complete"] is False
    assert record["strict_reasons"] == ["published_flight_demoted"]
    assert record["demoted_flights"] == [
        {"original_flight_index": 1, "role": "final", "reasons": ["fit_only_bounce_unwitnessed"]}
    ]
    clean = runner._published_terminal_record(
        flights[:1], {}, ("fit_bounces",), None, None, {}, 1080
    )
    assert clean["strict_complete"] is True and "demoted_flights" not in clean
    none = runner._no_terminal_record({"status": "preparation_held"}, None, ("fit_bounces",))
    assert none["strict_reasons"] == ["no_final_fit:preparation_held"]
    assert none["evaluated"] is False and none["strict_complete"] is False
    off = runner._no_terminal_record({"status": "completed"}, Path("stage"), ())
    assert off["strict_reasons"] == ["terminal_arms_off"]
