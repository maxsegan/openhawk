"""TENNIS_S6_CONTRACT_RECOVERY: pre-fit contract deaths route to components or the no-pose path."""

import json

import pytest

from cv.experiments.connected_shooting import candidate_attempts as attempts
from cv.pipeline import s6_attempt_execution as execution
from cv.pipeline import s6_contract_recovery as recovery

COVERAGE = "worker exit 1: ValueError: flight 0 lacks fixed train/check coverage"
PRE_BOUNCE = "worker exit 1: ValueError: image initializer needs four pre-bounce training pictures"
CAP = (
    "worker exit 1: cv.experiments.connected_shooting.measured_dynamics.BounceCapacityError: "
    "measured dynamics bounce cap reached"
)
TOPOLOGY = "worker exit 1: ValueError: distinct ordered net and ground impact brackets required"
POSE = "worker exit 1: ValueError: automatic far-side player pose is absent at contact"
NO_FINITE = (
    "worker exit 1: ValueError: no finite full-point candidate with recorded input-only rank"
)
NUMERICAL = (
    "worker exit 1: cv.experiments.connected_shooting.candidate_attempts.CandidateFailure: "
    "no completed candidate after 15 numerical failures"
)
NET_STOP = (
    "worker exit 1: ValueError: net-stop seed measured dynamics bounce cap reached "
    "at frame 120.0 after 3 impacts"
)
SEED = "worker exit 1: ValueError: unidentified or nonascending outgoing gravity seed"
ON = {"whole_point_seed_fallback": "on"}


@pytest.mark.parametrize(
    "switch, reason, expected",
    [
        ("off", COVERAGE, None),
        ("coverage", COVERAGE, "coverage"),
        ("coverage", PRE_BOUNCE, None),
        ("pre_bounce", PRE_BOUNCE, "pre_bounce"),
        ("bounce_cap", CAP, "bounce_cap"),
        ("bounce_cap", "ValueError: net-stop seed measured dynamics bounce cap reached", None),
        ("contract", TOPOLOGY, "contract"),
        # Numerical seed death keeps its unchanged route (reopen 2026-10-28).
        ("contract", NO_FINITE, None),
        ("all", NO_FINITE, None),
        ("all", NUMERICAL, None),
        ("all", NET_STOP, None),
        ("contract", "worker exit 1: ValueError: some new message", None),
        ("contract", SEED, "contract"),
        ("contract", COVERAGE, None),  # named classes keep their own switch
        ("coverage,contract,bounce_cap,pre_bounce", POSE, None),  # pose stays fatal here
        ("pose_components", POSE, "pose_components"),
        ("all", COVERAGE, "coverage"),
    ],
)
def test_component_class(switch, reason, expected) -> None:
    assert recovery.component_class(reason, {recovery.ENV: switch}) == expected


def test_fallback_needs_the_switch_and_the_seed_fallback(monkeypatch) -> None:
    monkeypatch.delenv(recovery.ENV, raising=False)
    assert not attempts.should_fallback_to_components(COVERAGE, ON)
    monkeypatch.setenv(recovery.ENV, "coverage")
    assert attempts.should_fallback_to_components(COVERAGE, ON)
    assert not attempts.should_fallback_to_components(COVERAGE, {})
    assert not attempts.should_fallback_to_components(POSE, ON)
    monkeypatch.setenv(recovery.ENV, "pose_components")
    assert attempts.should_fallback_to_components(POSE, ON)


def test_numerical_seed_death_routes_without_a_contract_receipt(monkeypatch) -> None:
    monkeypatch.setenv(recovery.ENV, "all")
    for reason in (NO_FINITE, NUMERICAL, NET_STOP):
        assert attempts.should_fallback_to_components(reason, ON)
        assert recovery.component_receipt(reason) == {}


def test_unknown_class_is_refused() -> None:
    with pytest.raises(ValueError):
        recovery.enabled({recovery.ENV: "coverage,nope"})


def test_court_root() -> None:
    assert recovery.has_court_root({"court_x": "1.0", "court_y": "-3"})
    assert not recovery.has_court_root({"court_x": "", "court_y": "2"})
    assert not recovery.has_court_root({"court_x": "nan", "court_y": "2"})


ROW = {"key": "k__AA", "surface": "clay", "declared_flights": 3, "packet": "p"}


def _run(tmp_path, monkeypatch, switch, first_reason, policy=None):
    monkeypatch.setattr(execution.stage, "validated_row", lambda row: (None, {"attempts": [{}]}))
    monkeypatch.setenv(recovery.ENV, switch)
    monkeypatch.delenv("TENNIS_S6_GPU_FIT_CPU_RETRY", raising=False)
    policies = []

    def worker(row, command, log, worker_env, timeout):
        policies.append(
            json.loads(execution.Path(command[command.index("--job") + 1]).read_text())["policy"]
        )
        log.write_text("x\n")
        execution.Path(command[-1]).mkdir(parents=True, exist_ok=True)
        if len(policies) == 1:
            return execution.failure(row, "execution_failed", first_reason)
        return {"key": row["key"], "status": "measured", "verdict": {"accepted_flight_count": 2}}

    monkeypatch.setattr(execution, "_run_worker", worker)
    return execution.execute(dict(ROW), tmp_path, policy or {}, 600.0), policies


def test_pose_retry_runs_the_no_pose_path(tmp_path, monkeypatch) -> None:
    result, policies = _run(tmp_path, monkeypatch, "pose", POSE)
    assert [p.get("missing_player_position") for p in policies] == [None, "abstain"]
    receipt = result["contract_recovery"]
    assert receipt["class"] == "pose" and receipt["first_reason"] == POSE
    assert receipt["accepted_flight_count"] == 2
    assert (tmp_path / receipt["failed_case"]).is_dir()
    # Portal export accepts exactly this receipt-bound delta (next-pin-r3 Auger-Aliassime-Kopriva).
    from cv.viz import export_local_s6 as export

    saved = tmp_path / "cases" / ROW["key"] / "result.json"
    assert export.frozen_policy({}, json.loads(saved.read_text()), saved) == {
        "missing_player_position": "abstain"
    }


@pytest.mark.parametrize(
    "switch, reason, policy",
    [
        ("off", POSE, None),
        ("pose", COVERAGE, None),
        ("pose", POSE, {"missing_player_position": "abstain"}),  # already on that path
    ],
)
def test_no_pose_retry(tmp_path, monkeypatch, switch, reason, policy) -> None:
    result, policies = _run(tmp_path, monkeypatch, switch, reason, policy)
    assert len(policies) == 1 and "contract_recovery" not in result


def test_recovery_holds_unknown_origin_flights() -> None:
    result = {
        "verdict": {
            "flights": [
                {"role": "serve", "accepted": False},
                {"role": "unknown_origin_flight", "accepted": True},
                {"role": "interior_contact_flight", "accepted": True},
            ],
            "accepted_flight_count": 2,
            "accepted_flight_indices": [1, 2],
            "complete_point": False,
        },
        "contract_recovery": {"class": "pose_components"},
    }
    held = recovery.hold_unknown_origin(result)
    assert held["verdict"]["accepted_flight_count"] == 1
    assert held["verdict"]["accepted_flight_indices"] == [2]
    assert held["verdict"]["flights"][1]["contract_recovery_hold"] == recovery.HOLD_REASON
    assert held["contract_recovery"]["unknown_origin_flights_held"] == 1


def test_pose_retry_then_numerical_death_keeps_its_receipt(tmp_path, monkeypatch) -> None:
    # Reopen 2026-10-28: the no-pose retry dies numerically and takes the unchanged seed
    # fallback; the result keeps the pose receipt, with no contract inventory field or hold.
    from cv.pipeline import s6_component_orchestration, s6_component_scope
    from cv.pipeline import s6_contact_components as components

    monkeypatch.setattr(execution.stage, "validated_row", lambda row: (None, {"attempts": [{}]}))
    monkeypatch.setattr(execution.stage, "resolve", lambda path: tmp_path / "packet.json")
    (tmp_path / "packet.json").write_text(json.dumps({"attempts": [{}]}))
    monkeypatch.setattr(s6_component_scope, "active", lambda attempt: False)
    classes = []
    monkeypatch.setattr(
        components, "as_unresolved_source", lambda packet, cls=None: classes.append(cls) or packet
    )
    monkeypatch.setattr(
        s6_component_orchestration,
        "run_source",
        lambda *a, **k: {"status": "measured", "seed_failure_fallback": True, "verdict": {}},
    )
    monkeypatch.setenv(recovery.ENV, "all")
    monkeypatch.delenv("TENNIS_S6_GPU_FIT_CPU_RETRY", raising=False)
    calls = []

    def worker(row, command, log, worker_env, timeout):
        calls.append(1)
        log.write_text("x\n")
        execution.Path(command[-1]).mkdir(parents=True, exist_ok=True)
        return execution.failure(row, "execution_failed", POSE if len(calls) == 1 else NO_FINITE)

    monkeypatch.setattr(execution, "_run_worker", worker)
    result = execution.execute(dict(ROW), tmp_path, dict(ON), 600.0)
    assert classes == [None]
    assert result["contract_recovery"]["class"] == "pose"
    assert result["contract_recovery"]["then"] == "seed_failure_fallback"
    assert "unknown_origin_flights_held" not in result["contract_recovery"]
