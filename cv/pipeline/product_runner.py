"""One broadcast in, 3D flights for every point out.

    python -m cv.pipeline.product_runner --video MATCH.mp4 --match-id KEY --surface clay \\
        --out $TENNIS_DATA_ROOT/processed/.../KEY [--best-of 3] [--gpu 1] [--qwen-gpus 2,3]

Steps, each resumable from its own marker under ``OUT/steps`` (rerun the same command):

1. ``upstream``: ``broadcast_runner`` with the production upstream profile (camera,
   torso-lock ball track, players, court-anchor play camera, events, automatic point
   ledger into attempts), stopped before reconstruction. With ``TENNIS_POST_END_TAIL_S=<s>``
   (default off) also the ball track of ``s`` seconds past every attempt window, saved under
   ``OUT/post_end_tail`` and read by no later step (``cv.pipeline.post_end_tail``).
2. ``fit``: broadcast_runner's shared S6 backend on the production composed policy
   (``product_s6_policy.json`` + ``PIPELINE_COMPONENT_POLICY``), component policy through
   the shared attempt executor.
3. ``cascade``: event adjudication of the first fits' uncertain events
   (``--event-adjudication``). ``fitter``: every candidate is confirmed with provenance
   ``fitter_adjudicated``, no model is asked ($0), and the refit's physics gates decide.
   ``paid`` (rollback): the FREEZE v2 event cascade (Gemini Flash then Opus via
   OpenRouter, or local Qwen first with ``--cascade-first-tier qwen``; every paid call's
   model, tokens and dollars kept; hard cap ``--cap-usd``).
4. ``refit``: a second S6 fit of every attempt the adjudication edited, on an edited
   packet bound by its own automatic producer provenance.
5. ``beam``: the event beam (``event_beam``; ``--event-beam off`` rolls back): a per-match
   audio delay calibration, then label-free contact candidates from independent time
   witnesses re-fitted per attempt on top of the cascade's decisions; an attempt's final
   fit moves to a beam fit only when it accepts more flights and loses none.
6. ``assemble``: ``OUT/MATCH_RESULT.json``: per attempt the final flights (beam if it
   moved, else refit if edited, else first fit) with fitted 3D states, each tagged
   ``after_point_end`` by ``point_end_tag`` and with its post-validation
   (``flight_validation``; ``--flight-validation off`` rolls back): flights failing it stay
   listed with their reasons but are not ``confirmed``. Also the audio delay calibration,
   the cascade receipts and dollars, and wall, CPU- and GPU-occupied seconds per step.
7. ``portal``: stage the final flights for the 3D portal under ``OUT/portal/3d``.
8. ``pose``: 3D player pose (near and far, 17 COCO joints, every native frame of every staged
   attempt window; ``cv.pipeline.player_pose_3d``) into ``OUT/pose`` and per-clip portal pose
   layers bound into the documents (``TENNIS_PLAYER_POSE_3D=off``: rollback, skipped).
9. ``compact``: first the overlay-video layer (court, player boxes, 2D skeletons, fitted
   flights) is written into the attempt documents from the run's own fitter cameras and pose
   (``cv.pipeline.portal_flight_overlay``; ``TENNIS_PORTAL_FLIGHT_OVERLAY=off``: rollback);
   then bounded per-match disk (``product_artifacts``): portal pictures become one
   H.264 clip per kept attempt, S6 stage trees and upstream outputs go into verified
   archives, event crops and native frame folders are deleted (``--keep full``: nothing).

``--score-vlm-url`` / ``--qwen-ports`` use queue-owned servers of the same model
(``cv.pipeline.product_queue``) instead of starting servers per match.

No evaluation label is read. The event cascade refuses packets whose ball or events
are not automatic. Rollback to first fits only: ``--until fit``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from cv.pipeline import (
    best_effort_tier,
    bounce_consensus,
    camera_fallback_hold,
    catastrophic_catcher,
    complete_point_strict,
    failure_index,
    ffmpeg_pin,
    fit_only_bounce_rules,
    flight_support,
    flight_validation,
    gpu_lease,
    missed_play,
    nvdec_video,
    origin_guards,
    point_end_guard,
    point_end_tag,
    point_ending,
    pose_gpu,
    portal_documents,
    post_end_tail,
    post_fit_checks,
    product_outcomes,
    provenance,
    s6_component_stitch,
    s6_terminal_waiver,
    s6_emitted_states,
    source_resolution,
    switch_fallbacks,
    terminal_evidence,
    terminal_post_read,
    wrong_accept_risk,
)
from physics import bounce_reference

REPO = Path(__file__).resolve().parents[2]
PIPELINE = Path(__file__).resolve().parent
POLICY_FILE = PIPELINE / "product_s6_policy.json"
SCHEMA = "product_match_result_v1"
DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))

#: The event model and operating threshold of the measured production upstream
#: (combined-v2 and cascade-mainline panels): translation-robustness ``off`` arm,
#: calibration_v3 path-marginal threshold.
EVENT_MODEL = (
    DATA / "processed/s6_local_20260911/systemic_flight_audit_v1/current_transfer_recheck_v1"
    "/upstream_event_feature_diagnosis_v1/translation_robustness_v1/training_v1/off"
    "/event_video_model.pt"
)
EVENT_MARGINAL_THRESHOLD = 0.9907168846560898
SERVE_PRIOR = DATA / "processed/serve_prior/serve_location_prior_v1.json"
#: Default-off event checkpoint variants, ``TENNIS_EVENT_CHECKPOINT_VARIANT=<name>`` (unset or
#: ``off``: production's ``EVENT_MODEL`` at the shipped consumer floor). A variant swaps the event
#: checkpoint (same decoder, crops and producer threshold) and names its own consumer operating
#: point in ``s6_event_operating_point.FPS_BAND_FLOORS``, calibrated for that checkpoint.
#: ``t2_far_v1``: the TC60-ADD treatment run s20261102 (events-tarm-20261102,
#: cv/experiments/events_tarm/REPORT.md); zero added runtime.
EVENT_CHECKPOINT_VARIANTS: dict[str, dict] = {
    "t2_far_v1": {
        "checkpoint": DATA
        / "processed/s5-far-court-training-20261031/training/treatment_s20261102"
        / "event_video_model.pt",
        "sha256": "ae357c4bbf0da33092a0a77a8fd8c72e69fa4ed45b00ac854223384f71a783cb",
        "operating_point": "t2_far_events_v1",
    },
    #: ``t2_far_l2_v1``: the same checkpoint at its L2-only floors (events-t2l-20261103,
    #: cv/experiments/events_t2l/PREREG.md); a candidate only if that lane's bars pass.
    "t2_far_l2_v1": {
        "checkpoint": DATA
        / "processed/s5-far-court-training-20261031/training/treatment_s20261102"
        / "event_video_model.pt",
        "sha256": "ae357c4bbf0da33092a0a77a8fd8c72e69fa4ed45b00ac854223384f71a783cb",
        "operating_point": "t2_far_events_l2_v1",
    },
}


def event_checkpoint_variant(verify: bool = True) -> dict | None:
    """The declared event checkpoint variant (``None`` when off), checkpoint sha256 checked
    unless ``verify`` is False (a rerun names the path before copying it into its data root)."""
    name = os.environ.get("TENNIS_EVENT_CHECKPOINT_VARIANT", "off") or "off"
    if name == "off":
        return None
    if name not in EVENT_CHECKPOINT_VARIANTS:
        raise ValueError(
            f"TENNIS_EVENT_CHECKPOINT_VARIANT must be off or one of {sorted(EVENT_CHECKPOINT_VARIANTS)}"
        )
    variant = EVENT_CHECKPOINT_VARIANTS[name]
    if verify and provenance.file_sha256(variant["checkpoint"]) != variant["sha256"]:
        raise ValueError(f"event checkpoint variant {name}: checkpoint sha256 changed")
    return {"name": name, **variant}


def event_model_path(verify: bool = True) -> Path:
    variant = event_checkpoint_variant(verify)
    return EVENT_MODEL if variant is None else Path(variant["checkpoint"])


#: Scoreboard reader for the point ledger (``score_vlm``); served locally only for phase A.
SCORE_VLM = "Qwen/Qwen3.8-27B-FP8"
SCORE_VLM_WEIGHTS = "models/vlm_frontier/Qwen3.8-27B-FP8"
SCORE_VLM_PORT = 8399

#: broadcast_runner flags of the production upstream. Everything else is the runner's
#: own default (torso-lock ball track and court-anchor play camera are default on).
UPSTREAM_PROFILE = (
    "--court-jobs",
    "8",
    "--court-surface-witness",
    # Shade-tolerant line mask after every other route fails (court-gaps 2026-10-02: +8
    # sun/shadow attempts on Muguruza-Halep, 0 of 840 displaced courts); wide-view retry for low
    # main cameras (court-paris 2026-10-03: De Minaur-Kecmanovic 0 -> 193/200 courts; held-out
    # 54 wide courts on 3 matches, 0 wrong). Rollback: illumination_split_shade_lines.
    "illumination_split_shade_lines_wide_view",
    "--court-registration-mask",
    "court_observation",
    "--interpolated-camera-policy",
    "qualify_retry",
    "--supported-impulse-events",
    "--native-net-evidence",
    "--native-ground-evidence",
    "--event-court-geometry",
    "reliable_per_frame",
    "--event-court-frame-missing",
    "hold",
    "--event-track",
    "s4_current",
    "--live-shot-camera",
    # Owner 2026-09-29: heal before refusing. Regular 25->50 / 25->30 repeats are restored to
    # native cadence; what cannot be healed is processed point-gated (broadcast_source).
    "--cadence-restore",
)


def _save(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, default=str) + "\n")
    temporary.replace(path)


def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_policy(out: Path) -> Path:
    """The composed policy file the shared S6 backend loads, with the prior bound.

    ``PIPELINE_COMPONENT_POLICY`` is written out explicitly (same effective policy), so a
    default changed in the code while a long queue runs cannot reinterpret this match's file
    between its fit and its portal export.
    """
    from cv.pipeline.s6_labeled_stage import pipeline_policy

    policy = pipeline_policy(dict(_load(POLICY_FILE)["policy"]))
    # TENNIS_S6_PASSIVE_BOUNCE: the 3D Coulomb bounce (sidespin deflects the bounce) for an
    # experiment arm; unset keeps the policy file's value (off). The GPU fit refuses it, so
    # attempts fall back to the CPU fit when it is on.
    passive = os.environ.get("TENNIS_S6_PASSIVE_BOUNCE")
    if passive:
        if passive not in ("off", "coupled_slip", "lateral_kick"):
            raise ValueError("TENNIS_S6_PASSIVE_BOUNCE must be off, coupled_slip or lateral_kick")
        policy["passive_bounce_response"] = passive
    # TENNIS_S6_TERMINAL_LATENT_GROUNDS: a run script pins the terminal latent grounds component
    # (cv/experiments/s6_terminal_recovery/REPORT.md) explicitly; unset keeps the code default.
    latent = os.environ.get("TENNIS_S6_TERMINAL_LATENT_GROUNDS")
    if latent:
        if latent not in ("off", "on"):
            raise ValueError("TENNIS_S6_TERMINAL_LATENT_GROUNDS must be off or on")
        policy["terminal_latent_grounds"] = latent
    # TENNIS_EVENT_CHECKPOINT_VARIANT: the variant's own consumer floor (its checkpoint's scale).
    variant = event_checkpoint_variant()
    if variant is not None:
        policy["automatic_event_operating_point"] = variant["operating_point"]
    policy["serve_location_prior"] = provenance.file_record(SERVE_PRIOR)
    path = out / "s6_policy.json"
    _save(path, policy)
    return path


def upstream_command(args, python: str = sys.executable) -> list[str]:
    candidate = getattr(args, "event_detector_v3_model", None)
    threshold = getattr(args, "event_detector_v3_threshold", None)
    if (candidate is None) != (threshold is None):
        raise ValueError(
            "--event-detector-v3-model and --event-detector-v3-threshold are required together"
        )
    event_model, event_threshold = event_model_path(), EVENT_MARGINAL_THRESHOLD
    if candidate is not None:
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("event detector v3 threshold must be finite and in (0, 1]")
        candidate = Path(candidate).resolve()
        sidecar = _load(candidate.with_suffix(candidate.suffix + ".json"))
        if sidecar.get("schema") != "event_detector_v3_runtime_export_v1":
            raise ValueError("event detector v3 requires a compatible runtime export sidecar")
        if sidecar.get("checkpoint_sha256") != provenance.file_sha256(candidate):
            raise ValueError("event detector v3 checkpoint differs from its export sidecar")
        event_model, event_threshold = candidate, threshold
    return [
        python,
        "-m",
        "cv.pipeline.broadcast_runner",
        "--video",
        str(args.video),
        "--out",
        str(args.out / "upstream"),
        "--match-id",
        args.match_id,
        "--surface",
        args.surface,
        "--best-of",
        str(args.best_of),
        "--deciding-tiebreak-target",
        str(args.deciding_tiebreak_target),
        "--event-model",
        str(event_model),
        "--event-marginal-threshold",
        repr(event_threshold),
        "--device",
        "0",
        *UPSTREAM_PROFILE,
        *(["--concurrent-tracking"] if getattr(args, "concurrent_tracking", False) else []),
        *(["--long-shot-view-windows"] if getattr(args, "long_shot_view_windows", False) else []),
        *(["--event-spotter-union"] if getattr(args, "event_spotter_union", False) else []),
        *(
            ["--scoreboard-map-agreement"]
            if getattr(args, "scoreboard_map_agreement", False)
            else []
        ),
        "--resume",
        "--stop-after",
        "upstream",
        *(["--max-points", str(args.max_points)] if args.max_points else []),
    ]


#: ``on``: steps also record ``gpu_card_seconds``, the card time their processes had kernels
#: running (NVML per-process SM samples, like ``nvidia-smi pmon``'s "sm" column). Occupancy
#: (``gpu_seconds``) counts a process holding a CUDA context through CPU work as GPU time; card
#: time is what stages actually take from a shared, time-sliced card (efficiency-r2 lane:
#: racket path 450 occupied vs 19 card seconds on one match). Measurement only; default off.
GPU_METER_CARD_ENV = "TENNIS_GPU_METER_CARD"


def card_seconds_from_samples(samples, ours: set[int], interval: float) -> float:
    """Card seconds of ``ours`` over one sampling interval from NVML process samples.

    ``samples`` are (pid, sm_percent) rows; a pid's mean SM share over the interval, summed
    over our pids, times the interval (pmon's per-process "sm" integrated over time)."""
    by_pid: dict[int, list[float]] = {}
    for pid, sm in samples:
        if pid in ours:
            by_pid.setdefault(pid, []).append(float(sm))
    share = sum(sum(v) / len(v) for v in by_pid.values()) / 100.0
    return min(share, 1.0) * interval


class GpuMeter:
    """GPU-occupied seconds of this process tree, sampled from nvidia-smi.

    A GPU counts for a sample interval when one of our descendants holds a compute
    context on it. That is occupancy, not utilisation: it is what the step reserves.
    With ``TENNIS_GPU_METER_CARD=on`` it also integrates the card time our processes had
    kernels running (:func:`card_seconds_from_samples`).
    """

    def __init__(self, interval: float = 5.0) -> None:
        self.interval = interval
        self.card = os.environ.get(GPU_METER_CARD_ENV, "off") == "on"
        self.card_seconds: dict[str, float] = {}
        self._card_handles: dict | None = None
        self._card_last: dict[str, int] = {}
        self.seconds: dict[str, float] = {}
        #: Device utilisation (percent x seconds) while we held it; includes any other
        #: tenant of the same GPU, so it is an upper bound on ours.
        self.utilisation: dict[str, float] = {}
        #: Peak MiB our processes held on each device.
        self.peak_mib: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _descendants(self) -> set[int]:
        try:
            table = subprocess.run(
                ["ps", "-eo", "pid=,ppid="], capture_output=True, text=True, check=True
            ).stdout
        except (OSError, subprocess.CalledProcessError):
            return set()
        children: dict[int, list[int]] = {}
        for line in table.splitlines():
            pid, ppid = (int(x) for x in line.split())
            children.setdefault(ppid, []).append(pid)
        found, stack = set(), [os.getpid()]
        while stack:
            pid = stack.pop()
            for child in children.get(pid, []):
                if child not in found:
                    found.add(child)
                    stack.append(child)
        return found

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                apps = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-compute-apps=pid,gpu_uuid,used_memory",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                ).stdout
                devices = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=uuid,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=30,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            ours = self._descendants()
            busy: dict[str, float] = {}
            for line in apps.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 3 and parts[0].isdigit() and int(parts[0]) in ours:
                    memory = float(parts[2]) if parts[2].replace(".", "").isdigit() else 0.0
                    busy[parts[1]] = busy.get(parts[1], 0.0) + memory
            load = {}
            for line in devices.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) == 2 and parts[1].isdigit():
                    load[parts[0]] = float(parts[1])
            if self.card and busy:
                self._sample_card(set(busy), ours)
            for gpu, memory in busy.items():
                self.seconds[gpu] = self.seconds.get(gpu, 0.0) + self.interval
                self.utilisation[gpu] = (
                    self.utilisation.get(gpu, 0.0) + load.get(gpu, 0.0) * self.interval
                )
                self.peak_mib[gpu] = max(self.peak_mib.get(gpu, 0.0), memory)

    def _sample_card(self, uuids: set[str], ours: set[int]) -> None:
        """Add this interval's card seconds of our processes on each card we occupy."""
        try:
            import pynvml

            if self._card_handles is None:
                pynvml.nvmlInit()
                self._card_handles = {}
                for index in range(pynvml.nvmlDeviceGetCount()):
                    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                    uuid = pynvml.nvmlDeviceGetUUID(handle)
                    self._card_handles[uuid if isinstance(uuid, str) else uuid.decode()] = handle
            now = int(time.time() * 1e6)
            for uuid in uuids:
                handle = self._card_handles.get(uuid)
                if handle is None:
                    continue
                since = self._card_last.get(uuid, now - int(self.interval * 1e6))
                try:
                    rows = pynvml.nvmlDeviceGetProcessUtilization(handle, since)
                except pynvml.NVMLError:
                    rows = []  # no sample in the interval (not found) or unsupported
                self._card_last[uuid] = now
                seconds = card_seconds_from_samples(
                    [(row.pid, row.smUtil) for row in rows], ours, self.interval
                )
                self.card_seconds[uuid] = self.card_seconds.get(uuid, 0.0) + seconds
        except Exception:  # noqa: BLE001 - measurement must never fail a step
            self.card = False

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=60)

    @property
    def card_total(self) -> float:
        return round(sum(self.card_seconds.values()), 1)

    @property
    def total(self) -> float:
        return round(sum(self.seconds.values()), 1)

    @property
    def mean_utilisation(self) -> dict[str, float]:
        """Mean device utilisation (percent) over the seconds we held each device."""
        return {
            gpu: round(self.utilisation.get(gpu, 0.0) / seconds, 1)
            for gpu, seconds in self.seconds.items()
            if seconds
        }


def _runner_alive(pid: int) -> bool:
    """A live product runner (or reprocess) process: its pid exists and runs our module."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return False
    return (
        "product_runner" in command or "product_reprocess" in command or "product_queue" in command
    )


def metered(step: str, out: Path, body) -> dict:
    """Run one step once: wall, children CPU and GPU-occupied seconds, then a marker."""
    marker = out / "steps" / f"{step}.json"
    if marker.is_file() and _load(marker).get("status") == "done":
        return _load(marker)
    if marker.is_file():
        owner = _load(marker).get("pid")
        if _load(marker).get("status") == "running" and owner and owner != os.getpid():
            if _runner_alive(owner):
                raise RuntimeError(f"step {step} is already running in pid {owner}")
    # Every attempt of the step (the queue runs 1 + --retries): the marker used to keep only
    # the last one, so a failed-then-successful step under-reported its cost.
    attempts = previous_attempts(_load(marker) if marker.is_file() else None)
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.time()
    # The switches the step runs under (cv.pipeline.switch_fallbacks: reruns replay them).
    switches = switch_fallbacks.snapshot()
    _save(
        marker,
        {
            "step": step,
            "status": "running",
            "started": started,
            "pid": os.getpid(),
            "switches": switches,
            **({"attempts": attempts} if attempts else {}),
        },
    )
    with (
        GpuMeter() as meter,
        step_fallback_log(step, out) as fallbacks,
        fit_server_meter(step, out) as fit_server,
    ):
        try:
            detail = body()
            fit_record = fit_server()
        except BaseException as error:
            error_text = f"{type(error).__name__}: {error}"[:2000]
            server_now = fit_server()
            failed_attempts = attempts + [
                attempt_record(
                    started, before, self_before, meter.total, "failed", error_text[:400]
                )
                | {k: server_now[k] for k in SERVER_KEYS if k in server_now}
            ]
            _save(
                marker,
                {
                    "step": step,
                    "status": "failed",
                    "started": started,
                    "wall_seconds": round(time.time() - started, 1),
                    "gpu_seconds": meter.total,
                    **fit_server(),
                    "error": error_text,
                    "fallbacks": fallbacks(),
                    "switches": switches,
                    "attempts": failed_attempts,
                    "attempts_total": attempts_total(
                        failed_attempts, step_server_totals(out, step)
                    ),
                },
            )
            raise
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_after = resource.getrusage(resource.RUSAGE_SELF)
    record = {
        "step": step,
        "status": "done",
        "started": started,
        "wall_seconds": round(time.time() - started, 1),
        "cpu_seconds": round(
            (after.ru_utime - before.ru_utime)
            + (after.ru_stime - before.ru_stime)
            + (self_after.ru_utime - self_before.ru_utime)
            + (self_after.ru_stime - self_before.ru_stime),
            1,
        ),
        "gpu_seconds": meter.total,
        "gpu_seconds_by_device": meter.seconds,
        **(
            {
                "gpu_card_seconds": meter.card_total,
                "gpu_card_seconds_by_device": {
                    k: round(v, 1) for k, v in meter.card_seconds.items()
                },
            }
            if os.environ.get(GPU_METER_CARD_ENV, "off") == "on"
            else {}
        ),
        "gpu_utilisation_percent_by_device": meter.mean_utilisation,
        "gpu_peak_mib_by_device": meter.peak_mib,
        **fit_record,
        "detail": detail or {},
        "ffmpeg": ffmpeg_pin.identity(),
        "fallbacks": fallbacks(),
        "switches": switches,
        # The match folder after the step; bulk only grows until compact, so the largest
        # value over the steps is the match's local disk high-water (RECEIPT.json).
        "disk_bytes_after": _disk_bytes(out),
    }
    done_attempts = attempts + [
        {
            "started": started,
            "ended": round(started + record["wall_seconds"], 1),
            "status": "done",
            **{k: record[k] for k in ("wall_seconds", "cpu_seconds", "gpu_seconds")},
            **{k: record[k] for k in SERVER_KEYS if k in record},
        }
    ]
    record["attempts"] = done_attempts
    record["attempts_total"] = attempts_total(done_attempts, step_server_totals(out, step))
    _save(marker, record)
    return record


def attempt_record(started, before, self_before, gpu_seconds, status, error=None) -> dict:
    """One attempt's wall, CPU (children + self since ``before``) and GPU seconds."""
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    self_after = resource.getrusage(resource.RUSAGE_SELF)
    ended = time.time()
    return {
        "started": started,
        "ended": round(ended, 1),
        "status": status,
        "wall_seconds": round(ended - started, 1),
        "cpu_seconds": round(
            (after.ru_utime - before.ru_utime)
            + (after.ru_stime - before.ru_stime)
            + (self_after.ru_utime - self_before.ru_utime)
            + (self_after.ru_stime - self_before.ru_stime),
            1,
        ),
        "gpu_seconds": gpu_seconds,
        **({"error": error} if error else {}),
    }


def previous_attempts(marker: dict | None) -> list[dict]:
    """Attempts already made of a step not yet done: the marker's list, or one record built
    from an older marker (written before attempts were kept); a ``running`` marker left by a
    runner that died is an ``interrupted`` attempt."""
    if not marker or marker.get("status") == "done":
        return []
    if marker.get("attempts") is not None:
        kept = list(marker["attempts"])
        if marker.get("status") == "running":
            kept.append({"started": marker.get("started"), "status": "interrupted"})
        return kept
    if marker.get("status") == "failed":
        return [
            {
                "started": marker.get("started"),
                "status": "failed",
                "wall_seconds": marker.get("wall_seconds"),
                "gpu_seconds": marker.get("gpu_seconds"),
                # An old failed marker recorded no CPU: unknown, not zero.
                "cpu_unknown": True,
                "error": (marker.get("error") or "")[:400],
            }
        ]
    return [{"started": marker.get("started"), "status": "interrupted"}]


#: The fit-server meter fields an attempt record carries.
SERVER_KEYS = ("fit_server_gpu_seconds", "fit_server_requests")


def all_attempt_totals(markers) -> dict:
    """Every attempt of the given step markers: wall, CPU, GPU, fit-server GPU seconds and
    requests, attempts, interrupted attempts; ``lower_bound`` when any attempt was interrupted,
    a part is itself a lower bound, or a marker predates per-attempt records. Such a legacy
    marker counts as one attempt (its own fields) and in ``legacy_markers``: its earlier
    attempts, if any, were overwritten, so the history is incomplete."""
    keys = ("wall_seconds", "cpu_seconds", "gpu_seconds", *SERVER_KEYS)
    totals = dict.fromkeys(keys, 0.0) | {"attempts": 0, "interrupted_attempts": 0}
    legacy, partial = 0, False
    for marker in markers:
        if not marker:
            continue
        part = marker.get("attempts_total")
        if not part:
            legacy += 1
            part = {k: marker.get(k) for k in keys} | {"attempts": 1}
        partial = partial or bool(part.get("lower_bound"))
        for key in keys:
            totals[key] += float(part.get(key) or 0)
        totals["attempts"] += int(part.get("attempts") or 0)
        totals["interrupted_attempts"] += int(part.get("interrupted_attempts") or 0)
    out = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in totals.items()}
    out["fit_server_requests"] = int(totals["fit_server_requests"])
    if legacy:
        out["legacy_markers"] = legacy
    if totals["interrupted_attempts"] or legacy or partial:
        out["lower_bound"] = True
    return out


def step_server_totals(out: Path, step: str) -> dict:
    """Fit-server GPU seconds and requests of every attempt of ``step``: its meter log and the
    ones earlier attempts left (``fit_server_meter`` renames ``fit_server_gpu_<step>.jsonl`` to
    ``fit_server_gpu_<step>.<mtime>.jsonl`` when a new attempt starts), interrupted ones too."""
    from cv.experiments.gpu_fit import server

    logs = Path(out) / "logs"
    files = [logs / f"fit_server_gpu_{step}.jsonl", *logs.glob(f"fit_server_gpu_{step}.*.jsonl")]
    gpu, requests = 0.0, 0
    for path in files:
        if path.is_file():
            total = server.meter_total(path)
            gpu += float(total["gpu_seconds"] or 0)
            requests += int(total["requests"] or 0)
    return {"fit_server_gpu_seconds": round(gpu, 1), "fit_server_requests": requests}


def attempts_total(attempts: list[dict], server: dict | None = None) -> dict:
    """Wall, CPU, GPU and fit-server seconds over every attempt. An interrupted attempt's own
    wall/CPU/GPU are unknown (0 here), so the sums are then a lower bound (``lower_bound``);
    its fit-server share is counted from its rotated meter log (``server``). An attempt rebuilt
    from an old failed marker has no CPU (``cpu_unknown``), which also makes it a lower bound."""
    interrupted = sum(a.get("status") == "interrupted" for a in attempts)
    cpu_unknown = sum(bool(a.get("cpu_unknown")) for a in attempts)
    if server is None:
        server = {
            key: round(sum(float(a.get(key) or 0) for a in attempts), 1) for key in SERVER_KEYS
        }
    return {
        "attempts": len(attempts),
        **{
            key: round(sum(float(a.get(key) or 0) for a in attempts), 1)
            for key in ("wall_seconds", "cpu_seconds", "gpu_seconds")
        },
        **server,
        "interrupted_attempts": interrupted,
        **({"cpu_unknown_attempts": cpu_unknown} if cpu_unknown else {}),
        **({"lower_bound": True} if interrupted or cpu_unknown else {}),
    }


def _disk_bytes(out: Path) -> int | None:
    from cv.pipeline.product_artifacts import disk_bytes

    try:
        return disk_bytes(out)
    except OSError:
        return None


#: Steps whose solves use the GPU fit (a box that declined it fits them on the CPU).
GPU_FIT_STEPS = ("fit", "refit", "beam", "cascade")


@contextlib.contextmanager
def step_fallback_log(step: str, out: Path):
    """Point every process of the step at ``logs/fallbacks_<step>.jsonl``
    (``cv.pipeline.switch_fallbacks``); yields the summary function for the step marker.

    A previous attempt's log is kept beside it, timestamped. A box that declined the GPU fit
    (``TENNIS_S6_GPU_FIT_DECLINED``, set by product_boxes) is recorded for each fit step.
    """
    log = out / "logs" / f"fallbacks_{step}.jsonl"
    if log.is_file():
        log.rename(log.with_name(f"fallbacks_{step}.{int(log.stat().st_mtime)}.jsonl"))
    previous = os.environ.get(switch_fallbacks.ENV)
    os.environ[switch_fallbacks.ENV] = str(log)
    switch_fallbacks.reset()
    declined = os.environ.get(switch_fallbacks.GPU_FIT_DECLINED_ENV)
    if declined and step in GPU_FIT_STEPS:
        switch_fallbacks.record("TENNIS_S6_GPU_FIT", "box_declined", declined, where=step)
    try:
        yield lambda: switch_fallbacks.summary(log)
    finally:
        if previous is None:
            os.environ.pop(switch_fallbacks.ENV, None)
        else:
            os.environ[switch_fallbacks.ENV] = previous


@contextlib.contextmanager
def fit_server_meter(step: str, out: Path):
    """Point the step's GPU-fit clients at ``logs/fit_server_gpu_<step>.jsonl``
    (``cv.experiments.gpu_fit.server.METER_ENV``); yields a function giving the step record's
    ``fit_server_gpu_seconds`` (launch-busy seconds on the shared fit server attributed to this
    step's requests, which the step's own :class:`GpuMeter` cannot see: the server is not one of
    its processes) and ``fit_server_requests``; both absent when the step sent no request."""
    from cv.experiments.gpu_fit import server

    log = out / "logs" / f"fit_server_gpu_{step}.jsonl"
    if log.is_file():
        # Two rotations in the same second must not overwrite each other (rename replaces).
        stamp = int(log.stat().st_mtime)
        rotated = log.with_name(f"fit_server_gpu_{step}.{stamp}.jsonl")
        n = 1
        while rotated.exists():
            rotated = log.with_name(f"fit_server_gpu_{step}.{stamp}-{n}.jsonl")
            n += 1
        log.rename(rotated)
    log.parent.mkdir(parents=True, exist_ok=True)
    previous = os.environ.get(server.METER_ENV)
    os.environ[server.METER_ENV] = str(log)

    def summary() -> dict:
        server._METER.flush()  # this process's own requests (in-process fits)
        total = server.meter_total(log)
        if not total["requests"]:
            return {}
        return {
            "fit_server_gpu_seconds": total["gpu_seconds"],
            "fit_server_requests": total["requests"],
        }

    try:
        yield summary
    finally:
        # Write this process's buffered requests to the step's log before the destination
        # is restored: a flush after that would drop them (or send them to an outer meter).
        server._METER.flush()
        if previous is None:
            os.environ.pop(server.METER_ENV, None)
        else:
            os.environ[server.METER_ENV] = previous


def _last_error(log: Path) -> str | None:
    """The last exception line of a log (``ValueError: source cadence rejected: ...``)."""
    try:
        lines = log.read_text(errors="replace").splitlines()[-400:]
    except OSError:
        return None
    for line in reversed(lines):
        text = line.strip()
        head = text.split(":", 1)[0]
        if ":" in text and head.split(".")[-1].endswith(("Error", "Exception", "Failure")):
            return text[:1000]
    return None


def _broadcast_runner(command: list[str], env: dict, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as handle:
        handle.write(f"$ {' '.join(command)}\n")
        handle.flush()
        code = subprocess.run(
            command, cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False
        ).returncode
    if code:
        # The step marker (and OUTCOMES.json) carry the cause, not only the exit status.
        cause = _last_error(log) or "no exception line in the log"
        raise RuntimeError(f"broadcast_runner exited {code}: {cause} (log {log.name})")


def step_upstream(args) -> dict:
    """Phase A with the scoreboard VLM up (through the point ledger), then phase B.

    Stops before reconstruction, so a change to S6 never invalidates upstream work.
    """
    from cv.pipeline import event_cascade_models as models

    command = upstream_command(args)
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "VLM_MODEL": SCORE_VLM,
        "VLM_URL": args.score_vlm_url or f"http://127.0.0.1:{SCORE_VLM_PORT}/v1/chat/completions",
    }
    if nvdec_video.requested_gpu() is not None:
        # NVDEC on the leased card: device 0 under CUDA_VISIBLE_DEVICES above. An index from
        # the dispatcher's environment would name another card (0 = the scoreboard card).
        env["TENNIS_VIDEO_DECODE"], env["TENNIS_NVDEC_GPU"] = "nvdec", "0"
        card = os.environ.get("TENNIS_NVDEC_CARD", "").strip()
        if card and card != str(args.gpu):
            # TENNIS_NVDEC_CARD: the unleased decode stages also see that card (after the
            # step's own, which stays device 0) and decode there (nvdec_video.requested_gpu).
            env["CUDA_VISIBLE_DEVICES"] = f"{args.gpu},{card}"
    if getattr(args, "gpu_lease", None):
        env[gpu_lease.ENV_SPEC] = args.gpu_lease
        env[gpu_lease.ENV_LOG] = str(args.out / "logs" / "gpu_leases.jsonl")
        env.pop(gpu_lease.ENV_HELD, None)
    ledger = args.out / "upstream" / args.match_id / "automatic_point_ledger_v1.csv"
    if not ledger.is_file() and args.score_vlm_url:
        # A queue-owned server of the same model (cv.pipeline.product_queue).
        _broadcast_runner(
            [*command, "--stop-after", "point-ledger"],
            env,
            args.out / "logs" / "upstream_phase_a.log",
        )
    elif not ledger.is_file():
        server = models.vllm_command(
            SCORE_VLM_WEIGHTS,
            SCORE_VLM,
            SCORE_VLM_PORT,
            max_model_len=32768,
            memory_fraction=0.85,
        )
        with models.vllm_servers({args.score_gpu: server}, args.out / "logs" / "score_vlm"):
            models.wait_ready((SCORE_VLM_PORT,))
            _broadcast_runner(
                [*command, "--stop-after", "point-ledger"],
                env,
                args.out / "logs" / "upstream_phase_a.log",
            )
    _broadcast_runner(command, env, args.out / "logs" / "upstream.log")
    # TENNIS_POST_END_TAIL_S (default off): ball tracking past each attempt window, saved
    # under OUT/post_end_tail for post-run research; nothing later in the run reads it.
    tail = post_end_tail.run_for_product(args.out, args.match_id, env)
    return {
        "command": command,
        "score_vlm": SCORE_VLM,
        "score_vlm_server": "shared" if args.score_vlm_url else "per_match",
        **({"post_end_tail": tail} if tail is not None else {}),
    }


def step_fit(args) -> dict:
    """First S6 fit of every ledger attempt: broadcast_runner's shared S6 backend."""
    from cv.pipeline.broadcast_runner import run_shared_s6_backend
    from cv.pipeline.s6_broadcast_backend import gpu_fit_route
    from cv.pipeline.broadcast_source import processing_source

    policy = write_policy(args.out)
    upstream = args.out / "upstream"
    match_out = upstream / args.match_id
    processing_video, _ = processing_source(
        args.video, match_out, _load(match_out / "source_integrity.json")
    )
    fit = args.out / "fit"
    if fit.exists():
        # An interrupted shared-S6 pass is kept aside; the fit starts afresh.
        fit.rename(fit.with_name(f"fit.partial.{int(time.time())}"))
    backend = argparse.Namespace(
        out=upstream,
        video=args.video,
        match_id=args.match_id,
        max_points=args.max_points,
        physical_player_motion=False,
        shared_s6_policy=policy,
        shared_s6_output=fit,
        shared_s6_workers=args.workers,
    )
    summary = _load(run_shared_s6_backend(backend, processing_video))
    return {
        "policy": provenance.file_record(policy),
        "counts": summary["counts"],
        "court_bounce_law": bounce_reference.LAW_NAME,
        "gpu_fit_route": gpu_fit_route(),
    }


def fit_attempts(fit: Path) -> tuple[dict, list[dict]]:
    """Every attempt of the first-fit summary, split children as their own attempts."""
    summary = _load(fit / "summary.json")
    attempts = []
    for row in summary["attempts"]:
        folder = fit / "attempts" / row["key"]
        members = (
            [(child, folder / f"child_{child['child_index']:02d}") for child in row["children"]]
            if row.get("children")
            else [(row, folder)]
        )
        for member, place in members:
            attempts.append(
                {
                    "key": member["key"],
                    "parent_key": row["key"],
                    "clip": row["clip"],
                    "status": member["status"],
                    "reason": member.get("reason"),
                    "ledger_row": row.get("ledger_row"),
                    "job": place / "job.json",
                    "stage": place / "stage",
                }
            )
    return summary, attempts


def cascade_jobs(summary: dict, attempts: list[dict], out: Path) -> list[dict]:
    """First fits in the cascade's job shape: one manifest per fitted attempt."""
    jobs = []
    for attempt in attempts:
        if attempt["status"] != "completed":
            continue
        job = _load(attempt["job"])
        manifest = out / "manifests" / f"{attempt['key']}.json"
        _save(manifest, {"policy": job["policy"], "rows": [job["row"]]})
        jobs.append(
            {
                "name": attempt["key"],
                "attempt": attempt["key"],
                "panel": summary["match_id"],
                "input_arm": "AA",
                "manifest": str(manifest),
                "stage": str(attempt["stage"]),
            }
        )
    return jobs


def _plan(job: dict) -> Path | None:
    path = Path(job["stage"]) / "component_plan.json"
    return path if path.is_file() else None


def step_cascade(args) -> dict:
    from cv.pipeline import event_cascade_models as models
    from cv.pipeline import event_cascade_runner as runner

    out = args.out / "cascade"
    summary, attempts = fit_attempts(args.out / "fit")
    jobs = cascade_jobs(summary, attempts, out)
    adjudication = getattr(args, "event_adjudication", None) or runner.cascade.DEFAULT_ADJUDICATION
    scope = runner.cascade.candidate_scope_for(adjudication)
    candidates = runner.build_candidates(jobs, scope=scope, plan_for=_plan)
    candidates["wave_attempts"] = len(attempts)
    _save(out / "candidates.json", candidates)
    if adjudication == "fitter":
        document, _cost = runner.fitter_adjudicate(out, attempts=len(attempts))
        wave = runner.build_wave(jobs, document["decisions"], out, f"{args.match_id}_cascade")
        _save(out / "CASCADE_WAVE.json", wave)
        return {
            "adjudication": adjudication,
            "candidate_scope": scope,
            "candidates": candidates["candidates"],
            "decisions": document["actions"],
            "edited_attempts": len(wave["jobs"]),
            "receipt_usd": document["receipt_usd"],
        }
    shared = bool(args.qwen_ports)
    ports = args.qwen_ports or tuple(8523 + n for n in range(len(args.qwen_gpus)))
    first_tier = (
        getattr(args, "cascade_first_tier", None) or runner.cascade.DEFAULT_SETTINGS["first_tier"]
    )
    if first_tier == "none":
        raise SystemExit("--cascade-first-tier none: paid adjudication needs a model first tier")
    chosen = runner.cascade.settings({"first_tier": first_tier})
    if candidates["rows"]:
        local = (
            not shared
            and first_tier == "qwen"
            and any(
                not models.reply_is_good(
                    models.reply_path(out / "adjudicate", "qwen", 1, row, chosen)
                )
                for row in candidates["rows"]
            )
        )
        servers = (
            models.qwen_servers(args.qwen_gpus, ports, args.out / "logs" / "vllm")
            if local
            else contextlib.nullcontext()
        )
        with servers:
            document, cost = runner.adjudicate(
                out,
                qwen_ports=",".join(map(str, ports)),
                cap_usd=args.cap_usd,
                first_tier=first_tier,
            )
    else:
        document = runner.decision_document([], {}, {}, chosen)
        _save(out / "adjudicate" / "decisions.json", document)
        cost = runner.cost_summary(
            document, attempts=len(attempts), qwen_gpu_seconds=0.0, qwen_new_calls=0
        )
        _save(out / "COST.json", cost)
    wave = runner.build_wave(jobs, document["decisions"], out, f"{args.match_id}_cascade")
    _save(out / "CASCADE_WAVE.json", wave)
    return {
        "adjudication": adjudication,
        "candidate_scope": scope,
        "candidates": candidates["candidates"],
        "decisions": document["actions"],
        "edited_attempts": len(wave["jobs"]),
        "receipt_usd": document["receipt_usd"],
        "qwen_server": "shared" if shared else "per_match",
    }


def in_match(recorded: str | Path, out: Path) -> Path:
    """A file path a step recorded (``CASCADE_WAVE.json`` jobs, ``BEAM.json``), read from this
    copy of the match: steps record absolute paths, and the match may since have moved (stage
    placement runs a step on another box at the same data-relative path; a published or
    restored match lives elsewhere). The moved-match rule of
    ``resolution.declared_source_path``: the file under this match directory first, the
    recorded path as the fallback (unchanged for a match read where it was made)."""
    from cv.pipeline import resolution

    return resolution.declared_source_path(recorded, out / "MATCH_RESULT.json")


def _refit_one(job: dict, root: Path) -> dict:
    """One cascade refit (module level: the attempt pool may run it in a worker process)."""
    from cv.pipeline.s6_broadcast_backend import run_stage

    manifest = _load(in_match(job["manifest"], root.parent))
    folder = root / job["attempt"]
    result = _load(folder / "run.json") if (folder / "run.json").is_file() else None
    if result is None:
        folder.mkdir(parents=True, exist_ok=True)
        # An interrupted refit left a stage without its run record: kept aside, redone
        # (run_stage refuses an existing output and would record a false failure).
        for partial in (folder / "stage", folder / "stage_run"):
            if partial.is_symlink():
                partial.unlink()
            elif partial.exists():
                partial.rename(folder / f"{partial.name}.partial.{int(time.time())}")
        _save(folder / "job.json", {"row": manifest["rows"][0], "policy": manifest["policy"]})
        result = run_stage(folder / "job.json", folder / "stage", job["timeout_seconds"])
        _save(folder / "run.json", result)
    return {"attempt": job["attempt"], **result}


def step_refit(args) -> dict:
    from cv.pipeline.s6_broadcast_backend import (
        attempt_pool,
        gpu_fit_error_log,
        gpu_fit_on,
        gpu_fit_route,
    )

    wave = _load(args.out / "cascade" / "CASCADE_WAVE.json")
    root = args.out / "refit"
    root.mkdir(parents=True, exist_ok=True)
    with gpu_fit_error_log(root) as fallbacks, attempt_pool(args.workers) as pool:
        runs = list(pool.map(_refit_one, wave["jobs"], [root] * len(wave["jobs"])))
    _save(root / "REFIT.json", {"runs": runs})
    return {
        "refits": len(runs),
        "completed": sum(r["status"] == "completed" for r in runs),
        "court_bounce_law": bounce_reference.LAW_NAME,
        **({"gpu_fit_cpu_fallbacks": fallbacks()} if gpu_fit_on() else {}),
        "gpu_fit_route": gpu_fit_route(),
    }


def _cascade_manifest(args, key: str) -> Path:
    return args.out / "cascade" / "manifests" / f"{key}.json"


def step_beam(args) -> dict:
    """Event beam over every completed attempt (see ``event_beam``)."""

    from cv.pipeline import event_beam
    from cv.pipeline import event_cascade_rebind as rebind
    from cv.pipeline.s6_broadcast_backend import (
        attempt_pool,
        gpu_fit_error_log,
        gpu_fit_on,
        gpu_fit_route,
    )

    if getattr(args, "event_beam", "on") == "off":
        if s6_component_stitch.mode() != "on" and s6_terminal_waiver.mode() == "off":
            return {"event_beam": "off"}  # nothing to run after the (absent) beam
        # No beam, but the complete-point stitch and the terminal waiver still run on the
        # first-fit / refit finals (an empty beam record): before, beam-off (and --beam
        # deferred until its reprocess) silently forfeited every stitched complete.
        _summary, attempts = fit_attempts(args.out / "fit")
        refits = {}
        if (args.out / "refit" / "REFIT.json").is_file():
            refits = {r["attempt"]: r for r in _load(args.out / "refit" / "REFIT.json")["runs"]}
        with attempt_pool(args.workers) as pool:
            extra = _stitch_and_waive(args, attempts, refits, {}, pool)
        return {"event_beam": "off", **extra}
    _summary, attempts = fit_attempts(args.out / "fit")
    wave = _load(args.out / "cascade" / "CASCADE_WAVE.json")
    timeouts = {j["attempt"]: j.get("timeout_seconds", 4200) for j in wave["jobs"]}
    decisions = _load(args.out / "cascade" / "adjudicate" / "decisions.json")["decisions"]
    refits = {}
    if (args.out / "refit" / "REFIT.json").is_file():
        refits = {r["attempt"]: r for r in _load(args.out / "refit" / "REFIT.json")["runs"]}
    beam_attempts = []
    for attempt in attempts:
        manifest = _cascade_manifest(args, attempt["key"])
        if attempt["status"] != "completed" or not manifest.is_file():
            continue
        refit = refits.get(attempt["key"])
        baseline = (
            args.out / "refit" / attempt["key"] / "stage" / "result.json"
            if refit and refit["status"] == "completed"
            else attempt["stage"] / "result.json"
        )
        settled = rebind.settling([d for d in decisions if d.get("attempt") == attempt["key"]])
        beam_attempts.append(
            event_beam.Attempt.build(
                attempt["key"],
                _load(manifest),
                settled,
                baseline,
                timeouts.get(attempt["key"], 4200),
            )
        )
    match = event_beam.load_match(args.out / "upstream", args.match_id)

    (args.out / "beam").mkdir(parents=True, exist_ok=True)
    with gpu_fit_error_log(args.out / "beam") as fallbacks, attempt_pool(args.workers) as pool:

        def fit_many(jobs):
            list(pool.map(event_beam.fit_one, *zip(*jobs))) if jobs else None

        summary = event_beam.run(
            match,
            beam_attempts,
            args.out / "beam",
            fit_many,
            prune=getattr(args, "event_beam_prune", "off"),
            # A reprocess of some attempts reuses the match's own calibration (product_reprocess).
            calibration=getattr(args, "beam_calibration", None),
        )
        extra = _stitch_and_waive(
            args, attempts, refits, _load(args.out / "beam" / "BEAM.json"), pool
        )
    return {k: summary[k] for k in ("attempts", "candidates", "fits", "attempts_changed")} | {
        **extra,
        "audio_delay_frames": summary["calibration"]["delay_frames"],
        "audio_delay_confident": summary["calibration"]["confident"],
        **({"gpu_fit_cpu_fallbacks": fallbacks()} if gpu_fit_on() else {}),
        "gpu_fit_route": gpu_fit_route(),
    }


def _stitch_and_waive(args, attempts: list[dict], refits: dict, beam_record: dict, pool) -> dict:
    """The complete-point stitch (``TENNIS_S6_STITCH``) and the terminal waiver
    (``TENNIS_S6_TERMINAL_WAIVER``), each default off, over every attempt's final result:
    after the beam when it ran (``beam_record`` its BEAM.json), else ({}) after first fit and
    refit. The stitch rebuilds STITCH.json from these finals each time (a deferred beam's later
    run re-stitches its changed attempts; nothing is counted twice)."""
    out: dict = {}
    if s6_component_stitch.mode() == "on":
        # The joint refit of every attempt's final component fit (``s6_component_stitch``).
        finals = [
            (a["key"], _final_stage(a, refits, beam_record, args.out, stitches=False)[0])
            for a in attempts
        ]
        stitched = s6_component_stitch.product_stitch(args.out, finals, pool)
        out["stitch"] = {k: stitched[k] for k in ("attempts", "runs", "replaced")}
    if s6_terminal_waiver.mode() != "off":
        # Final-flight terminal waiver (after the stitch): every attempt's final result.
        waived = s6_terminal_waiver.product_waive(
            args.out,
            [(a["key"], _final_stage(a, refits, beam_record, args.out)[0]) for a in attempts],
        )
        out["terminal_waiver"] = {k: waived[k] for k in ("attempts", "gate_waivable", "waived")}
    return out


def dense_flights(result: dict) -> dict[tuple, dict]:
    """Fitted 3D flights of one S6 result keyed by (component, flight index, split fallback)
    (``s6_emitted_states``)."""
    return s6_emitted_states.dense_states(result)


def _flight_record(verdict_flight: dict, dense: dict | None, step: int) -> dict:
    record = {
        "role": verdict_flight.get("role"),
        "start_frame": verdict_flight.get("start_frame"),
        "end_frame": verdict_flight.get("end_frame"),
        "original_flight_index": verdict_flight.get("original_flight_index"),
    }
    if dense is not None:
        record.update(
            start_xyz_m=dense["start_xyz"],
            end_xyz_m=dense["end_xyz"],
            bounces_xyz_m=[bounce["x"] for bounce in dense.get("bounces") or []],
            net_hits=len(dense.get("net_hits") or []),
            positions_m=dense["positions"][::step],
            positions_note=f"dense 240 Hz samples, every {step}th kept",
        )
        # Spin package (TENNIS_S6_RIFLE_SPIN / TENNIS_S6_SPIN_TIE / lateral_kick): the decoded
        # launch spin and each bounce's sideways kick; absent with every switch off.
        if dense.get("launch_spin") is not None:
            record["launch_spin"] = dense["launch_spin"]
        kicks = [_bounce_spin(bounce) for bounce in dense.get("bounces") or []]
        if any(kick is not None for kick in kicks):
            record["bounces_spin"] = kicks
    return record


_BOUNCE_SPIN_FIELDS = (
    "passive_bounce_response",
    "lateral_kick_mps",
    "lateral_deflection_deg",
    "lateral_roll_in",
    "lateral_roll_used",
)


def _bounce_spin(bounce: dict) -> dict | None:
    """One fitted bounce's spin record (lateral_kick), or None under the heading-preserving law."""
    if "lateral_kick_mps" not in bounce:
        return None
    return {
        "frame": bounce.get("frame"),
        **{name: bounce.get(name) for name in _BOUNCE_SPIN_FIELDS},
        "w_in_rad_s": bounce.get("w_in"),
        "w_out_rad_s": bounce.get("w_out"),
    }


def attempt_flights(result: dict, step: int = 4) -> list[dict]:
    """Accepted flights of one S6 result with their fitted 3D states."""
    dense = dense_flights(result)
    flights = []
    for flight in (result.get("verdict") or {}).get("flights") or []:
        if not flight.get("accepted"):
            continue
        # A split-fallback slot carries the split child's fit, not the component's rejected one.
        record = _flight_record(flight, s6_emitted_states.emitted_state(flight, dense), step)
        if flight.get("split_fallback"):
            record["split_fallback"] = True
        flights.append(record)
    return flights


def validate_flights(result: dict, row: dict, flights: list[dict]) -> dict:
    """Post-validation tags on ``flights`` (``attempt_flights`` records, by start frame);
    a flight failing it gets ``confirmed`` False. Returns the reasons tally."""
    from cv.pipeline import event_beam
    from cv.pipeline import flight_validation as fv

    cameras = _load(event_beam._resolve(row["cameras"]))
    boxes = event_beam.player_boxes(row)
    rows = fv.validate(result, lambda f, xyz: fv.foot_reach(cameras, boxes, f, xyz))
    by_start = {round(float(r["start_frame"]), 3): r for r in rows}
    dense = fv._dense(result)
    tally: dict[str, int] = {}
    for flight in flights:
        r = by_start.get(round(float(flight["start_frame"]), 3))
        if r is None:
            continue
        flight["validation"] = {k: r[k] for k in ("ok", "reasons", "tags")}
        flight["confirmed"] = bool(r["ok"])
        for reason in r["reasons"]:
            tally[reason] = tally.get(reason, 0) + 1
        if r.get("trim"):
            _trim_record(flight, r["trim"], dense.get(round(float(flight["start_frame"]))))
            key = f"trim:{r['trim']['reason']}"
            tally[key] = tally.get(key, 0) + 1
    return tally


def _trim_record(flight: dict, trim: dict, dense: dict | None, step: int = 4) -> None:
    """Cut an ``attempt_flights`` record at ``trim["end_frame"]`` (TENNIS_FLIGHT_TRIM); the
    original end and the reason stay in ``trim``."""
    if dense is None or not flight.get("positions_m"):
        return
    start, end = float(dense["start_frame"]), float(dense["end_frame"])
    cut = float(trim["end_frame"])
    n = len(dense["positions"])
    keep = int((cut - start) / (end - start) * (n - 1)) if end > start else 0
    positions = dense["positions"][: keep + 1]
    flight["trim"] = {**trim, "end_frame_before": flight["end_frame"]}
    flight["end_frame"] = min(float(flight["end_frame"]), cut)
    flight["end_xyz_m"] = positions[-1]
    flight["positions_m"] = positions[::step]
    flight["bounces_xyz_m"] = [
        b["x"] for b in dense.get("bounces") or [] if float(b["frame"]) <= cut and "x" in b
    ]
    if "bounces_spin" in flight:
        flight["bounces_spin"] = [
            b for b in flight["bounces_spin"] if b is None or float(b["frame"]) <= cut
        ]
    flight["net_hits"] = sum(float(h["frame"]) <= cut for h in dense.get("net_hits") or [])


def _cut_continuation(flight: dict, dense: dict | None, end: float, step: int = 4) -> None:
    """Fit-only bounce rule 1: drop the fitted states past the verdict flight's end (a modelled
    continuation, never validated) from an ``attempt_flights`` record; recorded in
    ``continuation``. A trim that already cut earlier wins."""
    if dense is None or not flight.get("positions_m"):
        return
    start, dense_end = float(dense["start_frame"]), float(dense["end_frame"])
    # A bounce at the (4-decimal span_key) end is the flight's own ending bounce: one tolerance
    # for bounces, net hits and states, so rounding direction cannot move it to the continuation.
    limit = end + fit_only_bounce_rules.CONTINUATION_EPS
    after = [b for b in dense.get("bounces") or [] if float(b["frame"]) > limit]
    if dense_end <= limit and not after:
        return
    flight["continuation"] = {
        "label": fit_only_bounce_rules.CONTINUATION,
        "from_frame": end,
        "dense_end_frame": dense_end,
        "after_bounces": len(after),
        "rules_version": fit_only_bounce_rules.RULES_VERSION,
    }
    if flight.get("trim") and float(flight["end_frame"]) <= end:
        return
    n = len(dense["positions"])
    keep = int((end - start) / (dense_end - start) * (n - 1)) if dense_end > start else 0
    positions = dense["positions"][: keep + 1]
    flight["end_xyz_m"] = positions[-1]
    flight["positions_m"] = positions[::step]
    flight["bounces_xyz_m"] = [
        b["x"] for b in dense.get("bounces") or [] if float(b["frame"]) <= limit and "x" in b
    ]
    if "bounces_spin" in flight:
        flight["bounces_spin"] = [
            b for b in flight["bounces_spin"] if b is None or float(b["frame"]) <= limit
        ]
    flight["net_hits"] = sum(float(h["frame"]) <= limit for h in dense.get("net_hits") or [])


def terminal_net_prefix_rule_decision(decision: dict, proposal: dict) -> dict:
    """Reclassify only the states removed by an eligible terminal-net trim."""
    if not proposal.get("eligible"):
        raise ValueError("eligible witnessed net prefix required")
    return {
        **decision,
        "demote": False,
        "reason": None,
        "reasons": [],
        "bounces": [
            {**b, "position": "after", "reason": None}
            if float(b["fitted_frame"]) >= proposal["end_frame"]
            else b
            for b in decision["bounces"]
        ],
        "effective_end_frame": proposal["end_frame"],
        "original_reasons": decision["reasons"],
        "terminal_net_prefix": proposal,
    }


def apply_fit_only_bounce_rules(
    result: dict,
    flights: list[dict],
    detector: fit_only_bounce_rules.DetectorRecord,
    clip: str,
    packet: Path | None,
    *,
    score_context: dict | None = None,
) -> dict[str, int]:
    """``TENNIS_FIT_ONLY_BOUNCE_RULES=on``: rules 1-3 on one attempt's ``attempt_flights``
    records (after ``validate_flights``). A demoted flight gets ``confirmed`` False, its reason
    in ``validation.reasons`` and the evidence in ``fit_only_bounce_rules``; every record is cut
    at its verdict end. Returns the tally."""
    events = (
        fit_only_bounce_rules.packet_events(_load(packet))
        if packet is not None and packet.is_file()
        else None
    )

    def verdict_span(f: dict) -> tuple[float, float]:
        end = (f.get("trim") or {}).get("end_frame_before", f["end_frame"])
        return fit_only_bounce_rules.span_key({"start_frame": f["start_frame"], "end_frame": end})

    spans = [verdict_span(f) for f in flights if f.get("confirmed")]
    decisions = fit_only_bounce_rules.evaluate_result(result, events, detector, clip, spans)
    dense = flight_validation._dense(result)
    from cv.pipeline import terminal_net_prefix

    prefix_on = terminal_net_prefix.enabled()
    prefix_point = None
    if prefix_on:
        prefix_point = post_fit_checks.point_inputs(result)
        prefix_point["score"] = score_context or {}
    tally: dict[str, int] = {}
    for flight in flights:
        span = verdict_span(flight)
        _cut_continuation(flight, dense.get(round(float(flight["start_frame"]))), span[1])
        if flight.get("continuation"):
            tally["continuation_cut"] = tally.get("continuation_cut", 0) + 1
        decision = decisions.get(span) if flight.get("confirmed") else None
        if decision is None:
            continue
        fit_only = [b for b in decision["bounces"] if b["fit_only"]]
        if not fit_only:
            continue
        if prefix_on and decision["demote"]:
            matched = next(
                (
                    i
                    for i, f in enumerate(prefix_point["flights"])
                    if post_fit_checks.span_key(f["start_frame"], f["end_frame"]) == span
                ),
                None,
            )
            measures = (
                post_fit_checks.measure_scoreboard(prefix_point, matched)
                if matched is not None
                else {}
            )
            proposal = terminal_net_prefix.propose(
                flight,
                dense.get(round(float(flight["start_frame"]))),
                decision,
                events=point_end_tag.result_events(result),
                detector=detector,
                clip=clip,
                score_measures=measures,
                observed_frames=set(prefix_point["used_frames"]),
            )
            flight["terminal_net_prefix"] = proposal
            if proposal["eligible"]:
                if flight.get("trim"):
                    proposal["previous_trim"] = dict(flight["trim"])
                _trim_record(flight, proposal, dense.get(round(float(flight["start_frame"]))))
                # Keep the S6 identity for subsequent checks after multiple trims.
                flight["trim"]["end_frame_before"] = span[1]
                decision = terminal_net_prefix_rule_decision(decision, proposal)
                tally["terminal_net_prefix_retained"] = (
                    tally.get("terminal_net_prefix_retained", 0) + 1
                )
        flight["fit_only_bounce_rules"] = decision
        tally["flights_with_fit_only_bounce"] = tally.get("flights_with_fit_only_bounce", 0) + 1
        if decision["demote"]:
            flight["confirmed"] = False
            validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
            validation["ok"] = False
            validation["reasons"] = list(validation.get("reasons") or []) + decision["reasons"]
            key = f"demoted:{decision['reason']}"
            tally[key] = tally.get(key, 0) + 1
        else:
            tally["kept_witnessed_or_after_only"] = tally.get("kept_witnessed_or_after_only", 0) + 1
    return tally


#: Flight blocks whose ``demote`` moves a flight out of the validated tier and its point out of
#: complete (``camera_fallback_hold``: TENNIS_CAMERA_FALLBACK_HOLD, set only when on).
DEMOTING_BLOCKS = (
    "fit_only_bounce_rules",
    "post_fit_checks",
    "origin_guards",
    "camera_fallback_hold",
)


def _demoted(flight: dict) -> bool:
    """Left the validated tier by the fit-only bounce rules, the post-fit checks, the origin
    guards or the camera-fallback hold."""
    return any((flight.get(block) or {}).get("demote") for block in DEMOTING_BLOCKS)


def _demotion_reasons(flight: dict) -> list[str]:
    out = []
    for block in DEMOTING_BLOCKS:
        decision = flight.get(block) or {}
        if decision.get("demote"):
            out += list(decision["reasons"])
    return out


def _trim_measures(measures: dict, keep: int = 5) -> dict:
    """Per-frame residual lists cut to the ``keep`` largest (the record stays small)."""
    out = {}
    for key, value in measures.items():
        if isinstance(value, list) and value and isinstance(value[0], list):
            out[key] = sorted(value, key=lambda r: -r[-1])[:keep]
            out[f"{key}_count"] = len(value)
        else:
            out[key] = value
    return out


def post_fit_point(result: dict, row: dict | None) -> dict:
    """``post_fit_checks.point_inputs`` of one attempt from its fit row (cameras, ball
    observations and player boxes the fit itself read)."""
    from cv.pipeline import event_beam

    cameras = observations = None
    reach = None
    if row:
        if row.get("cameras"):
            cameras = _load(event_beam._resolve(row["cameras"]))
        if row.get("labels"):
            observations = _load(event_beam._resolve(row["labels"]))
        boxes = event_beam.player_boxes(row)
        if cameras and boxes:
            reach = lambda f, xyz: flight_validation.foot_reach(cameras, boxes, f, xyz)  # noqa: E731
    return post_fit_checks.point_inputs(
        result, cameras=cameras, observations=observations, reach=reach
    )


def apply_post_fit_checks(
    result: dict, flights: list[dict], row: dict | None, score: dict
) -> dict[str, int]:
    """``TENNIS_POST_FIT_CHECKS=on``: the checks on every still-validated flight (after
    ``validate_flights`` and the fit-only bounce rules). Every checked flight records the
    decision in ``post_fit_checks`` (which checks ran, passed, failed, abstained, and the
    measures); a failing one gets ``confirmed`` False and the reasons in ``validation.reasons``
    (best-effort tier, never repaired). Returns the tally."""

    def verdict_span(f: dict) -> tuple[float, float]:
        end = (f.get("trim") or {}).get("end_frame_before", f["end_frame"])
        return post_fit_checks.span_key(f["start_frame"], end)

    spans = [verdict_span(f) for f in flights if f.get("confirmed")]
    tally: dict[str, int] = {}
    if not spans:
        return tally
    point = {**post_fit_point(result, row), "score": score}
    decisions = post_fit_checks.evaluate(point, spans)
    for flight in flights:
        decision = decisions.get(verdict_span(flight)) if flight.get("confirmed") else None
        if decision is None:
            continue
        for name, check in decision["checks"].items():
            check["measures"] = _trim_measures(check["measures"])
            key = f"{name}:{check['status']}"
            tally[key] = tally.get(key, 0) + 1
        flight["post_fit_checks"] = decision
        tally["checked"] = tally.get("checked", 0) + 1
        if decision["demote"]:
            flight["confirmed"] = False
            validation = flight.setdefault("validation", {"ok": False, "reasons": [], "tags": []})
            validation["ok"] = False
            validation["reasons"] = list(validation.get("reasons") or []) + decision["reasons"]
            tally["demoted"] = tally.get("demoted", 0) + 1
    return tally


def _terminal_record(
    result: dict,
    arms,
    cameras,
    binding,
    candidates: dict,
    image_height: float,
    winner_side: str | None = None,
) -> dict:
    """Strict owner-rule reading of one attempt (``complete_point_strict.chain_from_result``)
    with the terminal-evidence arms and their post-flight reads (no camera: the net and B2 arms
    abstain). ``winner_side``: the score ledger's point winner (near/far) for the ``ledger``
    guard; None (the assemble default) never blocks."""
    camera = flight_support.camera_lookup(cameras) if cameras is not None else None
    chain = complete_point_strict.chain_from_result(
        result,
        terminal_arms=arms,
        winner_side=winner_side,
        post_reads=lambda view: terminal_evidence.with_post_reads(
            view, camera, candidates, image_height / 1080.0, arms
        ),
    )
    verdict = complete_point_strict.strict_complete_point(chain)
    return {
        "schema": terminal_evidence.SCHEMA,
        "strict_schema": complete_point_strict.SCHEMA,
        "camera_binding": binding,
        **({"winner_side": winner_side} if "ledger" in (arms or ()) else {}),
        "terminal": chain.get("terminal"),
        "strict_complete": verdict["complete"],
        "strict_reasons": verdict["reasons"],
        "receipt": chain.get("terminal_evidence"),
    }


def _ledger_winner_side(context: dict | None) -> str | None:
    """Court side (near/far) of the ledger's point winner from one attempt's score context
    (``post_fit_context``); None when the winner, server or server's end is unknown."""
    context = context or {}
    return terminal_evidence.winner_side(
        context.get("winner_row"), context.get("server_row"), context.get("server_side")
    )


#: F7 (fable audit; pin-fix 2026-11-12). ``on``: the OUTCOMES strict flag also requires every
#: published flight to be confirmed (its own ``validation.ok`` / ``confirmed``), not only free
#: of the four demotion blocks. DEFINITION CHANGE: default ``off`` (the run pin's rule) until
#: the coordinator/owner decides; the headline reader (``complete_point_strict.match_counts``
#: with ``published``) already books an unconfirmed flight as not accepted.
STRICT_CONFIRMED_ENV = "TENNIS_STRICT_REQUIRES_CONFIRMED"


def strict_requires_confirmed() -> bool:
    return os.environ.get(STRICT_CONFIRMED_ENV, "off").strip().lower() == "on"


def _unconfirmed(flight: dict) -> bool:
    """A published flight that failed post-validation or was otherwise not confirmed."""
    return flight.get("confirmed") is False or (flight.get("validation") or {}).get("ok") is False


def _published_terminal_record(
    flights: list[dict], result: dict, *args, winner_side: str | None = None
) -> dict:
    """``_terminal_record`` read against the published flights: the strict chain reads the raw
    S6 ``accepted`` flags, so a flight the rules, checks or guards demoted (``_demoted``, which
    also clears the outcome's ``complete_point``) makes the attempt strictly incomplete too.
    With ``TENNIS_STRICT_REQUIRES_CONFIRMED=on`` so does any unconfirmed flight (F7)."""
    record = _terminal_record(result, *args, winner_side=winner_side)
    if record["strict_complete"] and any(map(_demoted, flights)):
        record["strict_complete"] = False
        record["strict_reasons"] = [*record["strict_reasons"], "published_flight_demoted"]
        # Which flights and why (measurement only): the cause otherwise lives only in the
        # published 3D flights.
        record["demoted_flights"] = [
            {
                "original_flight_index": flight.get("original_flight_index"),
                "role": flight.get("role"),
                "reasons": [
                    reason
                    for block in DEMOTING_BLOCKS
                    if (flight.get(block) or {}).get("demote")
                    for reason in (flight.get(block) or {}).get("reasons") or [block]
                ],
            }
            for flight in flights
            if _demoted(flight)
        ]
    if (
        record["strict_complete"]
        and strict_requires_confirmed()
        and any(map(_unconfirmed, flights))
    ):
        record["strict_complete"] = False
        record["strict_reasons"] = [*record["strict_reasons"], "published_flight_unconfirmed"]
    return record


def _no_terminal_record(attempt: dict, stage, terminal_arms) -> dict:
    """The explicit strict reason of an attempt the terminal reading never evaluated
    (measurement only; the S6 and strict verdicts are unchanged): no final fit (its first-fit
    status, e.g. preparation_failed / preparation_held), or the terminal arms are off."""
    reason = f"no_final_fit:{attempt.get('status') or 'none'}" if not stage else "terminal_arms_off"
    return {
        "schema": terminal_evidence.SCHEMA,
        "evaluated": False,
        "terminal": None,
        "strict_complete": False,
        "strict_reasons": [reason],
    }


def _final_stage(attempt: dict, refits: dict, beam: dict, out: Path, stitches: bool = True):
    """(stage folder, final source, fit row) of an attempt's final S6 result, or Nones.

    With ``TENNIS_S6_STITCH=on`` an accepted stitch over every slot of the attempt's final
    component fit (``s6_component_stitch``, written by the beam step) replaces it."""
    if stitches and s6_component_stitch.mode() == "on":
        record = _stitch_records(out).get(attempt["key"])
        if record is not None:
            return Path(record["result_path"]).parent, "stitch", _load(record["job"])["row"]
    refit = refits.get(attempt["key"])
    moved = (beam.get("changed") or {}).get(attempt["key"])
    if moved:
        stage = in_match(moved["result"], out).parent
        return stage, "event_beam", _load(in_match(moved["manifest"], out))["rows"][0]
    if refit and refit["status"] == "completed":
        folder = out / "refit" / attempt["key"]
        return folder / "stage", "cascade_refit", _load(folder / "job.json")["row"]
    if attempt["status"] == "completed":
        return attempt["stage"], "first_fit", _load(attempt["job"])["row"]
    return None, None, None


def _stitch_records(out: Path) -> dict:
    path = out / "stitch" / "STITCH.json"
    return _load(path)["replacing"] if path.is_file() else {}


def post_fit_context(attempts: list[dict], refits: dict, beam: dict, out: Path) -> dict:
    """Score context per attempt key (``post_fit_checks.score_context``) with the server's end
    from the fitted serves of the same game (a pre-pass over the final results)."""
    context = post_fit_checks.score_context(
        [(a["key"], a.get("ledger_row") or {}) for a in attempts]
    )
    sides = []
    for attempt in attempts:
        stage, _, _ = _final_stage(attempt, refits, beam, out)
        if stage is None or not (stage / "result.json").is_file():
            continue
        side = post_fit_checks.serve_side(_load(stage / "result.json"))
        sides.append((context.get(attempt["key"], {}).get("game"), side))
    ends = post_fit_checks.server_sides(sides)
    for score in context.values():
        game = score.get("game")
        score["server_side"] = ends.get(tuple(game)) if game else None
    return context


def step_assemble(args) -> dict:
    summary, attempts = fit_attempts(args.out / "fit")
    refits = {}
    if (args.out / "refit" / "REFIT.json").is_file():
        refits = {r["attempt"]: r for r in _load(args.out / "refit" / "REFIT.json")["runs"]}
    beam = {}
    if (args.out / "beam" / "BEAM.json").is_file():
        beam = _load(args.out / "beam" / "BEAM.json")
    validation = getattr(args, "flight_validation", "on")
    # TENNIS_FLIGHT_PLAUSIBILITY=on adds two validation reasons; recorded only when on.
    plausibility = validation == "on" and flight_validation.plausibility_enabled()
    # TENNIS_FLIGHT_TRIM=on adds the trim/reject checks, and a flight failing validation leaves
    # the validated tier for the best-effort tiers with its reasons; recorded only when on.
    trim = validation == "on" and flight_validation.trim_enabled()
    failing: dict[str, int] = {}
    decisions = _load(args.out / "cascade" / "adjudicate" / "decisions.json")
    cost = _load(args.out / "cascade" / "COST.json")
    rows = []
    gates = product_outcomes.upstream_gates(args.out / "upstream")
    files = product_outcomes.StageFiles(args.out)
    outcomes, policy = [], None
    # Best-effort tier (TENNIS_BEST_EFFORT_TIER=on): separate rows and counts; when off, nothing
    # below differs from the validated-only document.
    best_effort = best_effort_tier.enabled()
    best_effort_slots, s6_complete = [], []
    # Fit-only bounce rules (TENNIS_FIT_ONLY_BOUNCE_RULES=on): demoted flights leave the
    # validated tier like trim-rejected ones; recorded only when on.
    rules_on = fit_only_bounce_rules.enabled()
    rules_tally: dict[str, int] = {}
    detector = None
    # Post-fit checks (TENNIS_POST_FIT_CHECKS=on): after the rules, failing flights leave the
    # validated tier the same way; recorded only when on.
    checks_on = post_fit_checks.enabled()
    checks_tally: dict[str, int] = {}
    from cv.pipeline import terminal_net_prefix

    prefix_on = terminal_net_prefix.enabled()
    context = post_fit_context(attempts, refits, beam, args.out) if checks_on or prefix_on else {}
    # Point-end guard (TENNIS_POINT_END_GUARD=annotate|demote): non-play score and dead tail
    # on every flight after the checks; demote moves flagged flights out of the validated tier.
    guard_mode = point_end_guard.mode()
    guard_model = point_end_guard.load_model() if guard_mode != "off" else None
    tail_cut = guard_model is not None and point_end_guard.tail_mode() == "cut"
    guard_tally: dict[str, int] = {}
    # Catastrophic catcher (TENNIS_CATASTROPHIC_CATCHER=annotate|demote): cheap physical
    # consistency checks after the guard; demote moves flagged flights out of the validated tier.
    catcher_mode = catastrophic_catcher.mode()
    catcher_tally: dict[str, int] = {}
    # Origin guards (TENNIS_S6_SPLIT_FALLBACK_GUARD / TENNIS_S6_GROUND_START_GUARD =
    # annotate|demote): split-fallback slots re-checked on the child's own receipt, low starts
    # on the detector's contact evidence; demote moves failing flights out of the validated tier.
    split_guard = origin_guards.split_mode()
    ground_guard = origin_guards.ground_mode()
    latent_guard = origin_guards.latent_mode()
    guards_tally: dict[str, int] = {}
    # Flight-support witness (TENNIS_FLIGHT_SUPPORT_WITNESS=annotate|demote): the published
    # flight against the raw candidates of both ball detectors (not the selected track) after
    # the catcher; demote moves rejected flights out of the validated tier.
    support_mode = flight_support.mode()
    support_tally: dict[str, int] = {}
    support_inputs: tuple[dict, float] | None = None
    # Camera-fallback hold (TENNIS_CAMERA_FALLBACK_HOLD=<share>): a match whose point cameras
    # fell back above the share publishes every flight demoted (camera_fallback_hold).
    hold_share = camera_fallback_hold.threshold()
    hold_decision = (
        camera_fallback_hold.decide(
            camera_fallback_hold.upstream_record(args.out / "upstream" / args.match_id),
            hold_share,
        )
        if hold_share is not None
        else None
    )
    hold_tally: dict[str, int] = {}
    # Bounce consensus (TENNIS_BOUNCE_CONSENSUS=annotate|publish): fitted bounce combined with
    # S6's self-calibrated picture witness, once all attempts are assembled (per-match offsets).
    consensus_mode = bounce_consensus.mode()
    # Terminal evidence (TENNIS_TERMINAL_EVIDENCE=<arms>|on): a versioned receipt of how each
    # attempt's last flight ended (owner rule), read from the accepted fit plus the raw
    # candidates after it; measurement only, complete_point is unchanged.
    terminal_arms = terminal_evidence.arms()
    # The ledger guard (arm "ledger") needs the point winner: assemble's own score context.
    if "ledger" in (terminal_arms or ()) and not context:
        context = post_fit_context(attempts, refits, beam, args.out)
    terminal_tally: dict[str, int] = {}
    point_attempt = dict(
        zip(
            (a["key"] for a in attempts),
            point_end_guard.point_attempt_indices([a.get("ledger_row") or {} for a in attempts]),
        )
    )
    # TENNIS_POINT_END_RALLY_VETO=last_attempt reads whether a later serve attempt follows.
    last_serve = dict(
        zip(
            (a["key"] for a in attempts),
            point_end_tag.last_serve_attempts([a.get("ledger_row") or {} for a in attempts]),
        )
    )
    for attempt in attempts:
        refit = refits.get(attempt["key"])
        moved = (beam.get("changed") or {}).get(attempt["key"])
        stage, source, row = _final_stage(attempt, refits, beam, args.out)
        flights, point_end, result = [], None, None
        terminal_record = None
        if stage:
            result = _load(stage / "result.json")
            flights = attempt_flights(result)
            # Post-processing only: flights after an automatic point-end call stay
            # emitted, marked ``after_point_end`` for consumers to drop or keep.
            point_end = point_end_tag.tag_result(result, flights, last_serve[attempt["key"]])
            for flight in flights:
                flight["confirmed"] = True
            if validation == "on":
                for reason, n in validate_flights(result, row, flights).items():
                    failing[reason] = failing.get(reason, 0) + n
            if rules_on:
                if detector is None:
                    upstream = args.out / "upstream"
                    detector = fit_only_bounce_rules.DetectorRecord.from_bytes(
                        _load(upstream / "event_emissions.json"),
                        (upstream / "event_emissions.predictions.npz").read_bytes(),
                    )
                packet = attempt["stage"].parent / "inputs" / "packet.json"
                for key, n in apply_fit_only_bounce_rules(
                    result,
                    flights,
                    detector,
                    attempt["clip"],
                    packet if source == "first_fit" else None,
                    **({"score_context": context.get(attempt["key"]) or {}} if prefix_on else {}),
                ).items():
                    rules_tally[key] = rules_tally.get(key, 0) + n
            if checks_on:
                for key, n in apply_post_fit_checks(
                    result, flights, row, context.get(attempt["key"]) or {}
                ).items():
                    checks_tally[key] = checks_tally.get(key, 0) + n
            if guard_model is not None:
                for key, n in point_end_guard.annotate_result(
                    result,
                    flights,
                    attempt.get("ledger_row") or {},
                    point_attempt[attempt["key"]],
                    guard_model,
                    demote=guard_mode == "demote",
                    cut_tails=tail_cut,
                ).items():
                    guard_tally[key] = guard_tally.get(key, 0) + n
            if catcher_mode != "off":
                for key, n in catastrophic_catcher.annotate_result(
                    result, flights, demote=catcher_mode == "demote"
                ).items():
                    catcher_tally[key] = catcher_tally.get(key, 0) + n
            if split_guard != "off" or ground_guard != "off" or latent_guard != "off":
                if ground_guard != "off" and detector is None:
                    upstream = args.out / "upstream"
                    detector = fit_only_bounce_rules.DetectorRecord.from_bytes(
                        _load(upstream / "event_emissions.json"),
                        (upstream / "event_emissions.predictions.npz").read_bytes(),
                    )
                for key, n in origin_guards.apply(
                    result,
                    flights,
                    split=split_guard,
                    ground=ground_guard,
                    detector=detector,
                    clip=attempt["clip"],
                    latent=latent_guard,
                ).items():
                    guards_tally[key] = guards_tally.get(key, 0) + n
            if hold_decision is not None:
                for key, n in camera_fallback_hold.hold_flights(flights, hold_decision).items():
                    hold_tally[key] = hold_tally.get(key, 0) + n
            cameras = camera_binding = None
            if support_mode != "off" or terminal_arms:
                if support_inputs is None:
                    support_inputs = flight_support.upstream_candidates(
                        args.out / "upstream" / args.match_id
                    )
                from cv.pipeline import event_beam

                cameras, camera_binding = flight_support.effective_cameras(
                    _load(event_beam._resolve(row["cameras"])),
                    result,
                    [
                        Path(stage) / "court_paint_cache",
                        Path(attempt["stage"]) / "court_paint_cache",
                    ],
                )
            if support_mode != "off":
                for key, n in flight_support.annotate_result(
                    result,
                    flights,
                    cameras,
                    support_inputs[0].get(attempt["clip"], {}),
                    support_inputs[1],
                    demote=support_mode == "demote",
                ).items():
                    support_tally[key] = support_tally.get(key, 0) + n
            if consensus_mode != "off":
                bounce_consensus.pair_result(result, flights)
            if terminal_arms:
                terminal_record = _published_terminal_record(
                    flights,
                    result,
                    terminal_arms,
                    cameras,
                    camera_binding,
                    support_inputs[0].get(attempt["clip"], {}),
                    support_inputs[1],
                    winner_side=(
                        _ledger_winner_side(context.get(attempt["key"]))
                        if "ledger" in terminal_arms
                        else None
                    ),
                )
                kind = (terminal_record.get("receipt") or {}).get("kind")
                verdict = (
                    "strict_complete" if terminal_record["strict_complete"] else "strict_incomplete"
                )
                terminal_tally[verdict] = terminal_tally.get(verdict, 0) + 1
                if kind:
                    terminal_tally[kind] = terminal_tally.get(kind, 0) + 1
        if policy is None and attempt["job"].is_file():
            policy = _load(attempt["job"]).get("policy")
        outcomes.append(
            product_outcomes.attempt_outcome(
                attempt,
                result,
                final_source=source,
                refit_status=refit["status"] if refit else None,
                final_flights=flights,
                point_end=point_end,
                gates=gates.get(attempt["clip"]),
                fit_job=product_outcomes.fit_job_record(files, attempt, args.out),
            )
        )
        if terminal_record is not None:
            # Measurement only: the S6 complete_point above is unchanged.
            outcomes[-1]["terminal_evidence"] = terminal_record
        else:
            # Every attempt carries a strict reason (measurement only, nothing tallied).
            outcomes[-1]["terminal_evidence"] = _no_terminal_record(attempt, stage, terminal_arms)
        if any(_demoted(f) for f in flights):
            # A point whose flight the rules or checks demoted is not complete in the
            # validated tier.
            outcomes[-1]["complete_point"] = False
        ledger = attempt.get("ledger_row") or {}
        rows.append(
            {
                "key": attempt["key"],
                "clip": attempt["clip"],
                "ledger": ledger,
                "first_fit_status": attempt["status"],
                "held_reason": attempt.get("reason"),
                "cascade_edited": refit is not None,
                "cascade_refit_status": refit["status"] if refit else None,
                "event_beam_contacts": moved["contacts"] if moved else [],
                "final_source": source,
                "result": provenance.file_record(stage / "result.json") if stage else None,
                "accepted_flights": flights,
                "point_end_call": point_end,
            }
        )
        if best_effort:
            demoting = (
                trim
                or rules_on
                or checks_on
                or "demote" in (split_guard, ground_guard)
                or bool(hold_decision and hold_decision["held"])
            )
            confirmed = [f for f in flights if f["confirmed"]] if demoting else flights
            slots = best_effort_tier.attempt_rows(result, confirmed, row) if result else []
            if demoting:
                rejected = {
                    round(float(f["start_frame"]), 1): f["validation"]["reasons"]
                    for f in flights
                    if not f["confirmed"] and f.get("validation")
                }
                for slot in slots:
                    reasons = rejected.get(round(float(slot["start_frame"]), 1))
                    if reasons:
                        slot["validation_rejected"] = reasons
            rows[-1]["best_effort_flights"] = slots
            best_effort_slots.append(slots)
            demoted = any(_demoted(f) for f in flights)
            s6_complete.append(
                bool(((result or {}).get("verdict") or {}).get("complete_point")) and not demoted
            )
    consensus_tally = (
        bounce_consensus.apply(
            [f for r in rows for f in r["accepted_flights"]], publish=consensus_mode == "publish"
        )
        if consensus_mode != "off"
        else {}
    )
    # Point ending (TENNIS_POINT_ENDING=record|events): per-attempt ending record after the
    # flights are final; events mode also reads the event decoder's bounce proposals.
    ending_mode = point_ending.mode()
    ending_tally = (
        point_ending.annotate(
            rows,
            _load(args.out / "upstream" / "event_emissions.json")
            if ending_mode in ("events", "events_serve")
            else [],
            ending_mode,
        )
        if ending_mode != "off"
        else {}
    )
    steps = {step: _load(args.out / "steps" / f"{step}.json") for step in FIT_STEPS}
    document = {
        "schema": SCHEMA,
        "match_id": args.match_id,
        "source_video": provenance.file_record(args.video),
        **source_resolution.match_result_fields(args.out),
        "code": provenance.git_record(REPO),
        "observation_origin": "automatic",
        "evaluation_labels_read": False,
        # Present only with TENNIS_POST_END_TAIL_S: where the saved tail is (no flight reads it).
        **post_end_tail.match_result_field(args.out),
        # The law the fitting steps ran under; a step marker without one predates the switch.
        "court_bounce_law": {
            **bounce_reference.law_record(),
            "fit_steps": {
                step: (steps[step].get("detail") or {}).get("court_bounce_law")
                for step in ("fit", "refit")
            },
        },
        "counts": {
            "ledger_attempts": len(summary["attempts"]),
            "attempts_including_split_children": len(attempts),
            "first_fit_completed": sum(a["status"] == "completed" for a in attempts),
            "held_or_failed_before_fit": sum(a["status"] != "completed" for a in attempts),
            "attempts_with_flights": sum(bool(r["accepted_flights"]) for r in rows),
            "accepted_flights": sum(len(r["accepted_flights"]) for r in rows),
            "accepted_flights_after_point_end": sum(
                f["after_point_end"] for r in rows for f in r["accepted_flights"]
            ),
            "confirmed_flights": sum(f["confirmed"] for r in rows for f in r["accepted_flights"]),
            "event_beam_changed_attempts": len(beam.get("changed") or {}),
            "event_adjudication": (decisions.get("settings") or {}).get("adjudication", "paid"),
            "cascade_candidates": decisions["candidates"],
            "cascade_actions": decisions["actions"],
            "cascade_edited_attempts": len(refits),
        },
        "cost": {
            "paid_usd": decisions["receipt_usd"],
            "by_model": decisions["by_model"],
            "paid_calls": sum(
                m["calls"] for k, m in decisions["by_model"].items() if "qwen" not in k.lower()
            ),
            "note": "Dollars actually spent on this match; each receipt is in cascade/adjudicate.",
        },
        "time": {
            "wall_seconds": round(sum(s["wall_seconds"] for s in steps.values()), 1),
            "cpu_seconds": round(sum(s["cpu_seconds"] for s in steps.values()), 1),
            "gpu_seconds": round(sum(s["gpu_seconds"] for s in steps.values()), 1),
            # Shared fit-server launch time for this match's requests (not in gpu_seconds).
            "fit_server_gpu_seconds": round(
                sum(s.get("fit_server_gpu_seconds") or 0 for s in steps.values()), 1
            ),
            "by_step": {
                name: {k: s[k] for k in ("wall_seconds", "cpu_seconds", "gpu_seconds")}
                for name, s in steps.items()
            },
            # Every attempt of FIT_STEPS only (upstream, fit, cascade, refit, beam; retries included):
            # MATCH_RESULT is written at assemble, before portal, pose, racket and compact run.
            # RECEIPT.totals.all_attempts (product_queue) covers every step, pose and racket too.
            "all_attempts_fit_steps": all_attempt_totals(steps.values()),
            "qwen_gpu_seconds_in_calls": cost.get("qwen_gpu_seconds_new"),
        },
        "event_beam": {
            "switch": getattr(args, "event_beam", "on"),
            "schema": beam.get("schema"),
            "candidates": beam.get("candidates"),
            "fits": beam.get("fits"),
            "attempts_changed": beam.get("attempts_changed"),
        },
        # Per-match audio/video delay (label-free); None when the beam is off.
        "audio_delay_calibration": beam.get("calibration"),
        "flight_validation": {
            "switch": validation,
            "schema": "flight_validation_v1" if validation == "on" else None,
            **({"plausibility": "on"} if plausibility else {}),
            **({"trim": "on"} if trim else {}),
            "failing_by_reason": failing,
            "note": "Flights failing validation stay listed with reasons; not confirmed.",
        },
        **(
            {
                "fit_only_bounce_rules": {
                    "switch": "on",
                    "rules_version": fit_only_bounce_rules.RULES_VERSION,
                    "tally": rules_tally,
                    "note": "Flights demoted by the fit-only bounce rules stay listed with "
                    "confirmed False and their evidence; fitted states past a flight's verdict "
                    "end (modelled continuation) are cut from the records.",
                }
            }
            if rules_on
            else {}
        ),
        **(
            {
                "terminal_net_prefix": {
                    "switch": "on",
                    "schema": terminal_net_prefix.SCHEMA,
                    "retained": rules_tally.get("terminal_net_prefix_retained", 0),
                    "note": "Only the witnessed terminal net approach is retained; "
                    "post-net modelled bounces are not validated. Existing gates still apply.",
                }
            }
            if prefix_on
            else {}
        ),
        **(
            {
                "point_end_guard": {
                    "switch": guard_mode,
                    "tail_switch": "cut" if tail_cut else "off",
                    "schema": point_end_guard.SCHEMA,
                    "model_sha256": guard_model["sha256"],
                    "threshold": guard_model["threshold"],
                    "tally": guard_tally,
                    "note": "Each flight carries non_play (classifier score and flag) and "
                    "non_play_tail (the published path after the ball is dead). Consumers drop "
                    "flagged flights and cut paths at non_play_tail.from_frame when flagged; "
                    "demote also moves flagged flights to the best-effort tier.",
                }
            }
            if guard_model is not None
            else {}
        ),
        **(
            {
                "catastrophic_catcher": {
                    "switch": catcher_mode,
                    "schema": catastrophic_catcher.SCHEMA,
                    "checks": {k: list(v) for k, v in catastrophic_catcher.CHECKS.items()},
                    "checks_sha256": catastrophic_catcher.CHECKS_SHA256,
                    "tally": catcher_tally,
                    "note": "Each flight carries catastrophic_catcher (fired checks and the "
                    "measures they read). Consumers may drop flagged flights; demote also moves "
                    "flagged flights to the best-effort tier.",
                }
            }
            if catcher_mode != "off"
            else {}
        ),
        **(
            {
                "terminal_evidence": {
                    "switch": ",".join(sorted(terminal_arms)),
                    "schema": terminal_evidence.SCHEMA,
                    "params": terminal_evidence.params(),
                    "post_read_schema": terminal_post_read.SCHEMA,
                    "post_read_params": terminal_post_read.params(),
                    "strict_schema": complete_point_strict.SCHEMA,
                    "tally": terminal_tally,
                    "note": "Each attempt carries terminal_evidence: the strict owner-rule "
                    "reading of its last flight's ending (receipt with schema and params, the "
                    "strict verdict and reasons). Measurement only; complete_point unchanged.",
                }
            }
            if terminal_arms
            else {}
        ),
        **(
            {
                "flight_support": {
                    "switch": support_mode,
                    "schema": flight_support.SCHEMA,
                    "params": flight_support.params_document(),
                    "tally": support_tally,
                    "note": "Each flight carries flight_support (its reprojection against the raw "
                    "candidates of both ball detectors: support, rival, origin continuation). "
                    "Consumers may drop rejected flights; demote also moves them to the "
                    "best-effort tier.",
                }
            }
            if support_mode != "off"
            else {}
        ),
        **(
            {
                "camera_fallback_hold": {
                    **hold_decision,
                    "tally": hold_tally,
                    "note": "When held, every flight of the match carries camera_fallback_hold "
                    "(demote) with confirmed False and stays listed (best-effort tier); no "
                    "attempt is complete. Not a camera correction: nothing was refitted.",
                }
            }
            if hold_decision is not None
            else {}
        ),
        **(
            {
                "post_fit_checks": {
                    "switch": "on",
                    "checks_version": post_fit_checks.CHECKS_VERSION,
                    "active": list(post_fit_checks.ACTIVE),
                    "tally": checks_tally,
                    "note": "Flights failing an active post-fit check stay listed with "
                    "confirmed False, their reasons and the evidence in post_fit_checks "
                    "(best-effort tier, not repaired).",
                }
            }
            if checks_on
            else {}
        ),
        **(
            origin_guards.document_block(split_guard, ground_guard, guards_tally, latent_guard)
            if split_guard != "off" or ground_guard != "off" or latent_guard != "off"
            else {}
        ),
        **(
            {"bounce_consensus": bounce_consensus.document_block(consensus_mode, consensus_tally)}
            if consensus_mode != "off"
            else {}
        ),
        **(point_ending.document_block(ending_mode, ending_tally) if ending_mode != "off" else {}),
        "yield": None,
        "yield_note": "No labels exist for this broadcast; no reference-flight yield is claimed.",
        "attempts": rows,
    }
    extra = None
    if best_effort:
        layer = best_effort_tier.summary(best_effort_slots, len(attempts), s6_complete)
        document = {
            **{k: v for k, v in document.items() if k != "attempts"},
            "best_effort": layer,
            "attempts": rows,
        }
        extra = {"best_effort": layer}
    wrong_accept_risk.annotate(document)
    _save(args.out / "MATCH_RESULT.json", document)
    extra = {**(extra or {}), **failure_records(args, outcomes, document)} or None
    product_outcomes.write(
        args.out,
        args.match_id,
        attempts=outcomes,
        video=str(args.video),
        policy=policy,
        code=document["code"],
        extra=extra,
    )
    return document["counts"]


def failure_records(args, outcomes: list[dict] | None, match_result: dict | None) -> dict:
    """``FAILED_FLIGHTS.json`` and ``MISSED_PLAY.json`` (``TENNIS_FAILURE_INDEX``, default on).

    Review artifacts only: flights and every other output are unchanged, and an error here is
    recorded in ``OUTCOMES.json`` instead of failing the match.
    """
    if not failure_index.enabled():
        return {}
    records = {}
    try:
        document = failure_index.write(
            args.out, args.match_id, attempts=outcomes or [], match_result=match_result
        )
        records["failed_flights"] = failure_index.summary(document)
    except Exception as error:  # noqa: BLE001 - review artifact; never fails a match
        records["failed_flights"] = {"error": f"{type(error).__name__}: {error}"}
    try:
        records["missed_play"] = missed_play.summary(missed_play.write(args.out, args.match_id))
    except Exception as error:  # noqa: BLE001 - review artifact; never fails a match
        records["missed_play"] = {"error": f"{type(error).__name__}: {error}"}
    return records


def stitch_portal(out: Path, staging: Path, index: dict, root: Path, repo: Path, label: str):
    """``TENNIS_S6_STITCH=on``: each attempt whose final fit is a stitch (``_final_stage``) is
    shown as that one stitched fit. Its document replaces the attempt's index entry (keyed by
    the attempt, ``stitch_key`` the child), and the replaced entry's documents and frame
    folders (source overview and independent components) are removed, so the portal shows
    exactly what ``OUTCOMES.json`` counts."""
    from cv.viz import export_local_s6 as shared

    exported, failed = [], []
    data = staging / "data"
    for key, chosen in sorted(_stitch_records(out).items()):
        if chosen is None:
            continue
        manifest_path = Path(chosen["manifest_path"])
        row = _load(manifest_path)["rows"][0]
        try:
            entry = shared.export_case(
                row, Path(chosen["result_path"]), manifest_path, staging, root, repo, label
            )
        except Exception as error:  # noqa: BLE001 - recorded; the component fits stay shown
            failed.append({"attempt": key, "error": f"{type(error).__name__}: {error}"})
            continue
        # Every earlier document and frame folder of this attempt goes, including those of a
        # first fit an earlier replacement (refit, beam) left unindexed.
        stem = f"automatic_s6_{key}"
        for path in [data / f"{stem}.json", *data.glob(f"{stem}__*.json")]:
            if path.name != entry.get("file"):
                path.unlink(missing_ok=True)
        frames = staging / "frames"
        for path in [frames / stem, *frames.glob(f"{stem}__*")]:
            if path.name != entry.get("clip") and path.is_dir():
                shutil.rmtree(path)
        entry.update(
            stitch_key=entry["key"],
            key=key,
            parent_source_key=key,
            product_final_source="stitch",
            stitch_members=chosen["members"],
        )
        index["points"] = [p for p in index["points"] if p.get("key") != key] + [entry]
        exported.append(key)
    return {"exported": exported, "failed": failed}


def step_portal(args) -> dict:
    """Stage the final flights for the 3D portal (never the live portal directly).

    First fits go through the automatic exporter; each cascade refit then replaces its
    attempt's entry, exported from the edited packet and its own producer provenance.
    """
    from cv.pipeline import player_names
    from cv.viz import export_automatic_s6
    from cv.viz import export_connected_3d as legacy
    from cv.viz import export_local_s6 as shared
    from scripts.shared_data import repository_root, resolve_shared_root

    staging = args.out / "portal" / "3d"
    label = f"Product runner · {args.match_id}"
    report = export_automatic_s6.export_run(
        args.out / "fit", staging, merge=staging.exists(), run_label=f"{label} · first fit"
    )
    repo = repository_root()
    root = resolve_shared_root(repo, None)
    wave = _load(args.out / "cascade" / "CASCADE_WAVE.json")
    adjudicated = "fitter adjudication" if wave.get("adjudication") == "fitter" else "event cascade"
    replaced, failed = [], []
    index_path = staging / "data" / "index.json"
    index = legacy._read_json(index_path)
    finals = [
        (
            job["attempt"],
            args.out / "refit" / job["attempt"] / "stage" / "result.json",
            in_match(job["manifest"], args.out),
            "cascade_refit",
            f"after {adjudicated}",
        )
        for job in wave["jobs"]
    ]
    beam_path = args.out / "beam" / "BEAM.json"
    changed = (_load(beam_path).get("changed") or {}) if beam_path.is_file() else {}
    # A beam fit supersedes its attempt's refit (it was rebound on the same decisions).
    finals = [f for f in finals if f[0] not in changed] + [
        (
            key,
            in_match(c["result"], args.out),
            in_match(c["manifest"], args.out),
            "event_beam",
            "after the event beam",
        )
        for key, c in changed.items()
    ]
    beamed = []
    for attempt, result_path, manifest_path, source, suffix in finals:
        if not result_path.is_file():
            continue
        row = _load(manifest_path)["rows"][0]
        try:
            entry = shared.export_case(
                row, result_path, manifest_path, staging, root, repo, f"{label} · {suffix}"
            )
        except Exception as error:  # noqa: BLE001 - recorded; the earlier fit stays shown
            failed.append({"attempt": attempt, "error": f"{type(error).__name__}: {error}"})
            continue
        entry["product_final_source"] = source
        index["points"] = [p for p in index["points"] if p.get("key") != entry.get("key")] + [entry]
        (beamed if source == "event_beam" else replaced).append(attempt)
    stitched = (
        stitch_portal(args.out, staging, index, root, repo, f"{label} · after the component stitch")
        if s6_component_stitch.mode() == "on"
        else None
    )
    index["count"] = len(index["points"])
    legacy._write_json(index_path, index, pretty=True)
    if best_effort_tier.enabled():
        layer = best_effort_tier.portal_layer(_load(args.out / "MATCH_RESULT.json"))
        legacy._write_json(staging / "data" / "best_effort.json", layer, pretty=False)
    names = {"skipped": f"{player_names.ENV}=off"}
    if player_names.enabled():
        try:
            # Identity per attempt into PLAYER_IDENTITY.json, MATCH_RESULT and the documents.
            names = player_names.run(args.out, args.match_id, root / player_names.METADATA, staging)
        except Exception as error:  # noqa: BLE001 - recorded; the viewer falls back to near/far
            names = {"error": f"{type(error).__name__}: {error}"}
    # TENNIS_POINT_ENDING=events_serve: the serve evidence needs the identity just stamped.
    ending_tally = point_ending.reannotate_result(args.out)
    return {
        "staging": str(staging),
        "player_names": names,
        **({"point_ending_reannotated": ending_tally} if ending_tally is not None else {}),
        "exported_attempts": report["exported_attempts"],
        "held_before_fitting": len(report["held_before_fitting"]),
        "native_clock_holds": report.get("native_clock_holds", []),
        "cascade_refits_replaced": replaced,
        "event_beam_replaced": beamed,
        "cascade_refit_export_failures": failed,
        **(
            {"stitch_replaced": stitched["exported"], "stitch_export_failures": stitched["failed"]}
            if stitched is not None
            else {}
        ),
    }


def step_pose(args) -> dict:
    """3D player pose for every staged attempt window (``player_pose_3d``), before ``compact``.

    Reads the native frame folders ``compact`` deletes, writes ``OUT/pose`` and the portal's
    per-clip pose layers bound into each document (``player_pose_portal``). ``TENNIS_PLAYER_POSE_3D=off`` skips it
    (rollback). It runs under :mod:`cv.pipeline.pose_gpu`: one pose step at a time per box, after
    the card has the pose's free memory, a CUDA out-of-memory attempt retried. When every attempt
    ran out of memory the step fails (the match is not published without pose); any other
    failure is recorded and does not fail the match: flights stay published.
    """
    from cv.pipeline import player_pose_3d

    if not player_pose_3d.enabled():
        return {"skipped": f"{player_pose_3d.ENV}=off"}
    staging = args.out / "portal" / "3d"
    if not (staging / "data").is_dir():
        return {"skipped": "no staged portal"}
    if not (args.out / "upstream" / args.match_id / "audit_frames_native_1080").is_dir():
        # Already compacted (a rerun of a finished match): no native pictures to pose.
        return {"skipped": "native frames already compacted"}
    command = [
        sys.executable,
        "-m",
        "cv.pipeline.player_pose_3d",
        "--match-out",
        str(args.out / "upstream" / args.match_id),
        "--portal",
        str(staging),
        "--out",
        str(args.out / "pose"),
        "--match-id",
        args.match_id,
        "--device",
        "0",
    ]
    log = args.out / "logs" / "pose.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)}
    saved = {key: os.environ.get(key) for key in (gpu_lease.ENV_SPEC, gpu_lease.ENV_LOG)}
    if getattr(args, "gpu_lease", None):
        # gpu_lease.run reads the specification from this process's environment.
        os.environ[gpu_lease.ENV_SPEC] = args.gpu_lease
        os.environ[gpu_lease.ENV_LOG] = str(args.out / "logs" / "gpu_leases.jsonl")
        env.pop(gpu_lease.ENV_HELD, None)
    leased = bool(getattr(args, "gpu_lease", None))
    guard = pose_gpu.settings()

    def attempt() -> tuple[int, str]:
        with log.open("a") as handle:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            offset = handle.tell()
            completed = gpu_lease.run(
                command,
                stage="player_pose",
                # A leased card is chosen by the lease, with the pose need as its memory check.
                need_gb=guard["free_gb"] if leased else None,
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        with log.open("rb") as handle:
            handle.seek(offset)
            return completed.returncode, handle.read().decode(errors="replace")

    try:
        # At most one pose step per box, free memory first, OOM retried (cv.pipeline.pose_gpu).
        returncode, attempts, guard = pose_gpu.guarded_run(
            attempt,
            gpu=None if leased else int(args.gpu),
            config=guard,
            record=args.out / "logs" / "pose_attempts.jsonl",
        )
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    guarded = {"gpu_guard": guard, "attempts": attempts}
    receipt = args.out / "pose" / player_pose_3d.RECEIPT_NAME
    if returncode != 0 or not receipt.is_file():
        return {
            "status": "failed",
            "returncode": returncode,
            "error": _last_error(log),
            **guarded,
        }
    document = _load(receipt)
    return {
        "status": "done",
        **guarded,
        "receipt": provenance.file_record(receipt),
        "counts": document.get("counts"),
        "documents": document.get("documents"),
        "timing": document.get("timing"),
        "npz_bytes": (args.out / "pose" / player_pose_3d.NPZ_NAME).stat().st_size,
    }


def step_racket(args) -> dict:
    """Racket path around every shot (``racket_path``, TENNIS_RACKET_PATH=on), after the pose
    and before ``compact`` (it reads the native frames, the fitter's cameras and the pose). The
    detectors run on one leased card (``gpu_lease`` stage ``racket_path``); a failure is recorded
    and does not fail the match."""
    from cv.pipeline import racket_path

    if not racket_path.enabled():
        return {"skipped": f"{racket_path.ENV}=off"}
    if not (args.out / "upstream" / args.match_id / "audit_frames_native_1080").is_dir():
        return {"skipped": "native frames already compacted"}
    if not (args.out / "pose" / "player_pose_3d_v1.npz").is_file():
        return {"skipped": "no pose"}
    command = [sys.executable, "-m", "cv.pipeline.racket_path", "run", "--out", str(args.out)]
    command += ["--device", "0"]
    log = args.out / "logs" / "racket.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu)}
    saved = {key: os.environ.get(key) for key in (gpu_lease.ENV_SPEC, gpu_lease.ENV_LOG)}
    if getattr(args, "gpu_lease", None):
        os.environ[gpu_lease.ENV_SPEC] = args.gpu_lease
        os.environ[gpu_lease.ENV_LOG] = str(args.out / "logs" / "gpu_leases.jsonl")
        env[gpu_lease.ENV_SPEC] = os.environ[gpu_lease.ENV_SPEC]
        env[gpu_lease.ENV_LOG] = os.environ[gpu_lease.ENV_LOG]
        env.pop(gpu_lease.ENV_HELD, None)
        # The leases choose the card (racket_path sets the mask before CUDA starts); a mask
        # of the runner's default card here would pin the detectors to card 0.
        env.pop("CUDA_VISIBLE_DEVICES", None)
    started = time.time()
    try:
        with log.open("a") as handle:
            handle.write(f"$ {' '.join(command)}\n")
            handle.flush()
            # the step leases a card only around its detectors (racket_path.run_contacts)
            completed = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    receipt = args.out / "racket" / "racket_path_v1.json"
    if completed.returncode != 0 or not receipt.is_file():
        return {"status": "failed", "returncode": completed.returncode, "error": _last_error(log)}
    document = _load(receipt)
    return {
        "status": "done",
        "receipt": provenance.file_record(receipt),
        "status_counts": document.get("status_counts"),
        "timing": document.get("timing"),
        "wall_seconds": round(time.time() - started, 1),
    }


def step_compact(args) -> dict:
    """Overlay layer, then bounded per-match disk: portal clips, archives, bulk deleted."""
    from cv.pipeline import product_artifacts

    overlay = step_flight_overlay(args)
    fit_only_documents = step_fit_only_documents(args)
    document = product_artifacts.compact(
        args.out,
        args.match_id,
        frames=args.portal_frames,
        frame_attempts=args.portal_frame_attempts,
        keep=args.keep,
        workers=args.workers,
    )
    if failure_index.enabled():
        # The bundle and the archives exist now: the index's readiness follows them.
        try:
            index = failure_index.refresh(args.out, args.match_id)
            if index is not None:
                product_outcomes.write(
                    args.out, args.match_id, extra={"failed_flights": failure_index.summary(index)}
                )
        except Exception as error:  # noqa: BLE001 - review artifact; never fails a match
            product_outcomes.write(
                args.out,
                args.match_id,
                extra={"failed_flights": {"error": f"{type(error).__name__}: {error}"}},
            )
    return {
        "keep": args.keep,
        "total_before": document["total_before"],
        "total_after": document["total_after"],
        "flight_overlay": overlay,
        **({"fit_only_bounce_documents": fit_only_documents} if fit_only_documents else {}),
    }


def step_fit_only_documents(args) -> dict | None:
    """``TENNIS_FIT_ONLY_BOUNCE_RULES=on``: the point documents follow the assembled decisions
    (``fit_only_bounce_documents.label_document``: continuation past each validated end
    labelled, demoted flights best-effort). Runs inside ``compact`` after the overlay layer, so
    the overlay's fitted paths are cut too. A failure is recorded and does not fail the match.
    """
    from cv.pipeline import fit_only_bounce_documents
    from cv.viz import export_connected_3d as legacy

    tail_cut = point_end_guard.mode() != "off" and point_end_guard.tail_mode() == "cut"
    hold_on = camera_fallback_hold.threshold() is not None
    if not (fit_only_bounce_rules.enabled() or post_fit_checks.enabled() or tail_cut or hold_on):
        return None
    data = args.out / "portal" / "3d" / "data"
    if not data.is_dir() or not (args.out / "MATCH_RESULT.json").is_file():
        return {"skipped": "no staged portal or match result"}
    try:
        tally = {"documents": 0, "changed": 0, "demoted_flights": 0, "continuation_frames": 0}
        index = portal_documents.load_index(data)
        for attempt in _load(args.out / "MATCH_RESULT.json").get("attempts") or []:
            validated_ends = {
                round(float(f["start_frame"]), 4): float(f["end_frame"])
                for f in attempt.get("accepted_flights") or []
                if f.get("confirmed") and (f.get("terminal_net_prefix") or {}).get("eligible")
            }
            if tail_cut:
                # A cut dead tail (TENNIS_POINT_END_GUARD_TAIL=cut): the viewer path past the
                # dead frame is shown as modelled continuation, in either tier.
                for f in attempt.get("accepted_flights") or []:
                    if f.get("dead_tail_cut"):
                        key = round(float(f["start_frame"]), 4)
                        cut = float(f["dead_tail_cut"]["from_frame"])
                        validated_ends[key] = min(validated_ends.get(key, cut), cut)
            demoted = {
                round(float(f["start_frame"]), 4): _demotion_reasons(f)
                for f in attempt.get("accepted_flights") or []
                if _demoted(f)
            }
            # Only the documents the index names: a refit or beam replacement leaves the first
            # fit's component documents on disk, unindexed (``portal_documents``).
            paths = portal_documents.attempt_paths(data, attempt["key"], index)
            loaded = {path: _load(path) for path in paths}
            # The overlay lives in the attempt document, so every document of a pieced point is
            # labelled with the states of all its pieces (as the post-hoc retier does).
            states: dict = {}
            for document in loaded.values():
                states.update(fit_only_bounce_documents.flight_states(document))
            for path, document in loaded.items():
                document, summary = fit_only_bounce_documents.label_document(
                    document,
                    demoted,
                    states,
                    **({"validated_ends": validated_ends} if validated_ends else {}),
                )
                tally["documents"] += 1
                if summary.get("changed"):
                    legacy._write_json(path, document)
                    tally["changed"] += 1
                    tally["demoted_flights"] += len(summary["demoted_flights"])
                    tally["continuation_frames"] += summary["continuation_frames"]
        return {"status": "done", "rules_version": fit_only_bounce_rules.RULES_VERSION, **tally}
    except Exception as error:  # noqa: BLE001 - display layer; never fails a match
        return {"status": "failed", "error": f"{type(error).__name__}: {error}"}


def step_flight_overlay(args) -> dict:
    """Court, boxes, 2D skeletons and fits on the overlay video (``portal_flight_overlay``).

    Runs inside ``compact`` before the fitter cameras are archived. A failure is recorded and
    does not fail the match: the documents keep the ball-only overlay.
    """
    from cv.pipeline import portal_flight_overlay

    if not portal_flight_overlay.enabled():
        return {"skipped": f"{portal_flight_overlay.ENV}=off"}
    staging = args.out / "portal" / "3d"
    if not (staging / "data").is_dir():
        return {"skipped": "no staged portal"}
    if not (args.out / "fit" / "attempts").is_dir():
        return {"skipped": "fitter inputs already compacted"}
    try:
        summary = portal_flight_overlay.fill(
            staging, portal_flight_overlay.MatchInputs(args.out, args.match_id)
        )
    except Exception as error:  # noqa: BLE001 - display layer; never fails a match
        return {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    summary.pop("rows")
    return {"status": "done", **summary}


def _racket_steps() -> tuple[str, ...]:
    """``racket`` runs only with TENNIS_RACKET_PATH=on (off: no step, no marker)."""
    from cv.pipeline import racket_path

    return ("racket",) if racket_path.enabled() else ()


STEPS = (
    "upstream",
    "fit",
    "cascade",
    "refit",
    "beam",
    "assemble",
    "portal",
    "pose",
    *_racket_steps(),
    "compact",
)
#: The steps whose time ``MATCH_RESULT.json`` reports (it is written by ``assemble``).
FIT_STEPS = STEPS[:5]


#: Steps that still run for a match whose upstream declared no processable attempts.
DECLARED_EMPTY_RUNS = ("upstream", "compact")


def declared_no_attempts(args) -> Path | None:
    """Upstream's declared record when the automatic point ledger is empty."""
    from cv.pipeline.broadcast_runner import NO_PROCESSABLE_ATTEMPTS_NAME

    path = args.out / "upstream" / args.match_id / NO_PROCESSABLE_ATTEMPTS_NAME
    return path if path.is_file() else None


def step_declared_empty(args, step: str, declared: Path) -> dict:
    """A step with nothing to do: no attempts were found, so nothing is fitted or exported.

    ``assemble`` still writes ``MATCH_RESULT.json`` and ``OUTCOMES.json`` (0 attempts, 0
    flights, the declared reason), so the match ends ``done`` with a reason instead of failed.
    """
    record = _load(declared)
    detail = {
        "skipped": "no_processable_attempts",
        "reason": record.get("reason"),
        "declared": provenance.file_record(declared),
    }
    if step != "assemble":
        return detail
    counts = {
        "ledger_attempts": 0,
        "attempts_including_split_children": 0,
        "first_fit_completed": 0,
        "held_or_failed_before_fit": 0,
        "attempts_with_flights": 0,
        "accepted_flights": 0,
        "accepted_flights_after_point_end": 0,
        "confirmed_flights": 0,
    }
    steps = {step: _load(args.out / "steps" / f"{step}.json") for step in FIT_STEPS}
    document = {
        "schema": SCHEMA,
        "match_id": args.match_id,
        "source_video": provenance.file_record(args.video),
        **source_resolution.match_result_fields(args.out),
        "code": provenance.git_record(REPO),
        "observation_origin": "automatic",
        "evaluation_labels_read": False,
        **post_end_tail.match_result_field(args.out),
        "no_processable_attempts": record,
        "counts": counts,
        "cost": {"paid_usd": 0.0, "by_model": {}, "paid_calls": 0},
        "time": {
            "wall_seconds": round(sum(s.get("wall_seconds") or 0 for s in steps.values()), 1),
            "cpu_seconds": round(sum(s.get("cpu_seconds") or 0 for s in steps.values()), 1),
            "gpu_seconds": round(sum(s.get("gpu_seconds") or 0 for s in steps.values()), 1),
        },
        "yield": None,
        "yield_note": "No processable attempts were found; nothing was fitted.",
        "attempts": [],
    }
    wrong_accept_risk.annotate(document)
    _save(args.out / "MATCH_RESULT.json", document)
    product_outcomes.write(
        args.out,
        args.match_id,
        attempts=[],
        video=str(args.video),
        code=document["code"],
        extra={
            "no_processable_attempts": {"reason": record.get("reason"), **detail},
            # A match without attempts is exactly what the missed-play flags are for.
            **failure_records(args, [], document),
        },
    )
    return {**detail, **counts}


def run(args) -> dict:
    """Every step in order; ``OUTCOMES.json`` is refreshed after each and on failure."""
    _bind_event_detector_v3(args)
    _bind_event_spotter_union(args)
    args.out.mkdir(parents=True, exist_ok=True)
    records = {}
    for step in STEPS:
        declared = declared_no_attempts(args) if step not in DECLARED_EMPTY_RUNS else None

        def body(step=step, declared=declared):
            if declared is not None:
                return step_declared_empty(args, step, declared)
            return globals()[f"step_{step}"](args)

        try:
            records[step] = metered(step, args.out, body)
        finally:
            product_outcomes.refresh(args.out, args.match_id)
        if step == args.until:
            break
    return records


def _bind_event_detector_v3(args) -> None:
    """Bind an opt-in before completed step markers can bypass configuration checks."""
    binding_path = args.out / "EVENT_DETECTOR_V3.json"
    candidate = getattr(args, "event_detector_v3_model", None)
    threshold = getattr(args, "event_detector_v3_threshold", None)
    if candidate is None and threshold is None:
        if binding_path.exists():
            raise ValueError(
                "this output belongs to event detector v3; resume with its original flags"
            )
        return
    # This validates paired flags, the threshold and the export sidecar/checkpoint SHA.
    command = upstream_command(args)
    binding = {
        "schema": "event_detector_v3_run_v1",
        "checkpoint": provenance.file_record(command[command.index("--event-model") + 1]),
        "marginal_threshold": float(threshold),
    }
    if binding_path.exists():
        if _load(binding_path) != binding:
            raise ValueError(
                "event detector v3 configuration changed; use a fresh output directory"
            )
        return
    if (args.out / "upstream").exists() or any((args.out / "steps").glob("*.json")):
        raise ValueError(
            "event detector v3 needs a fresh output directory; prior upstream may be cached"
        )
    _save(binding_path, binding)


def _bind_event_spotter_union(args) -> None:
    """A spotter-union output resumes only with the switch on, and the reverse."""
    binding_path = args.out / "EVENT_SPOTTER_UNION.json"
    if not getattr(args, "event_spotter_union", False):
        if binding_path.exists():
            raise ValueError(
                "this output belongs to the event spotter union; resume with --event-spotter-union"
            )
        return
    from cv.pipeline import event_spotter_union

    binding = {
        "schema": "event_spotter_union_run_v1",
        "model": event_spotter_union.SOURCE,
        "rule": event_spotter_union.RULE,
        "pin": {name: digest for name, digest in event_spotter_union.PIN.items()},
    }
    if binding_path.exists():
        if _load(binding_path) != binding:
            raise ValueError("event spotter union changed; use a fresh output directory")
        return
    if (args.out / "upstream").exists() or any((args.out / "steps").glob("*.json")):
        raise ValueError("the event spotter union needs a fresh output directory")
    _save(binding_path, binding)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--match-id", required=True)
    p.add_argument("--surface", choices=("hard", "clay", "grass"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--best-of", type=int, choices=(3, 5), default=3)
    p.add_argument("--deciding-tiebreak-target", type=int, choices=(7, 10), default=7)
    p.add_argument("--gpu", type=int, default=0, help="physical GPU for the upstream models")
    p.add_argument(
        "--score-gpu", type=int, default=3, help="physical GPU for the scoreboard VLM (phase A)"
    )
    p.add_argument(
        "--max-points", type=int, help="fit only the first N ledger attempts (smoke runs)"
    )
    p.add_argument("--workers", type=int, default=6, help="parallel S6 attempt processes")
    p.add_argument(
        "--qwen-gpus",
        type=lambda text: tuple(int(x) for x in text.split(",") if x.strip()),
        default=(2, 3),
        help="physical GPUs for the local Qwen servers of the event cascade",
    )
    p.add_argument("--cap-usd", type=float, default=10.0, help="hard cap on paid model calls")
    p.add_argument(
        "--score-vlm-url",
        help="an already-running scoreboard VLM (same model) instead of starting one",
    )
    p.add_argument(
        "--qwen-ports",
        type=lambda text: tuple(int(x) for x in text.split(",") if x.strip()),
        default=(),
        help="already-running local cascade Qwen servers instead of starting them",
    )
    p.add_argument(
        "--portal-frames",
        choices=("video", "native", "none"),
        default="video",
        help="compact: portal pictures as one H.264 clip per attempt, as-is, or none",
    )
    p.add_argument(
        "--portal-frame-attempts",
        choices=("accepted", "all"),
        default="accepted",
        help="compact: keep pictures for attempts with accepted flights, or every fitted one",
    )
    p.add_argument(
        "--keep",
        choices=("standard", "lean", "full"),
        default="standard",
        help="compact: archive S6 stages (standard), delete them (lean), delete nothing (full)",
    )
    p.add_argument(
        "--gpu-lease",
        help="upstream: JSON lease spec (cv.pipeline.gpu_lease); GPU stages lease a GPU of "
        "this machine while they run instead of holding --gpu for the whole step "
        "(throughput only)",
    )
    p.add_argument(
        "--concurrent-tracking",
        action="store_true",
        help="upstream: run each tracking stage's passes concurrently from one decode per "
        "frame, co-resident on --gpu (throughput only; outputs identical)",
    )
    p.add_argument(
        "--long-shot-view-windows",
        action="store_true",
        help="upstream: in a continuous feed (a shot over 20 min), classify shots longer than "
        "3 min in ~20 s windows (default off)",
    )
    p.add_argument(
        "--scoreboard-map-agreement",
        action="store_true",
        help="upstream: locate the scoreboard on a component both overlay stability maps "
        "find (fixed-camera feeds; default off)",
    )
    p.add_argument(
        "--event-spotter-union",
        action="store_true",
        help="upstream: add secondary event rows from the whole-frame E2E-Spot tennis spotter "
        "(cv.pipeline.event_spotter_union; default off; S6 reads them with "
        "TENNIS_S6_SAME_TYPE_MERGE_MS and TENNIS_S6_SECONDARY_GROUND_GUARD)",
    )
    p.add_argument(
        "--event-detector-v3-model",
        type=Path,
        help="upstream: opt in to a compatible exported R3D16 v3 checkpoint and its SHA-bound JSON sidecar (default off); requires --event-detector-v3-threshold",
    )
    p.add_argument(
        "--event-detector-v3-threshold",
        type=float,
        help="upstream: explicit decoder marginal threshold calibrated on development data; requires --event-detector-v3-model",
    )
    p.add_argument(
        "--event-adjudication",
        choices=("fitter", "paid"),
        default=None,
        help=(
            "fitter: confirm every uncertain event, no model, the refit decides ($0); "
            "paid: the model cascade (rollback). Default: event_cascade.DEFAULT_ADJUDICATION"
        ),
    )
    p.add_argument(
        "--cascade-first-tier",
        choices=("qwen", "gemini", "none"),
        default=None,
        help=(
            "paid cascade first tier: local Qwen (FREEZE v2) or Gemini Flash (no Qwen servers); "
            "none: no paid model named, refused unless adjudication is fitter. "
            "Default: event_cascade.DEFAULT_SETTINGS"
        ),
    )
    p.add_argument(
        "--event-beam",
        choices=("on", "off"),
        default="on",
        help="time-witness contact beam after the refit (off: rollback, no beam fits)",
    )
    p.add_argument(
        "--event-beam-prune",
        choices=("off", "time_witness"),  # event_beam.PRUNE_MODES
        default="off",
        help="drop ranked beam branches without an audio/S5-peak time witness (default off)",
    )
    p.add_argument(
        "--flight-validation",
        choices=("on", "off"),
        default="on",
        help="post-validation of accepted flights at assemble (off: every accepted flight confirmed)",
    )
    p.add_argument(
        "--sub1080-ingest",
        choices=source_resolution.INGEST_MODES,
        default="refuse",
        help=(
            "sub-1080 sources: refuse (default, the pin's rule), upscale_screened (only a source "
            "whose manifest records a screened_720 court-screen pass), or upscale "
            "(any 720p+, recorded as unscreened_720); see cv/pipeline/source_resolution.py"
        ),
    )
    p.add_argument("--until", choices=STEPS, help="stop after this step")
    return p


def main() -> None:
    from cv.pipeline import math_threads, numeric_profile

    math_threads.apply()
    numeric_profile.apply()  # children (stages, S6 fits) start on the pinned paths
    from cv.pipeline import gpu_mps

    gpu_mps.apply()  # TENNIS_GPU_MPS=on: children are MPS clients (default off)
    args = parser().parse_args()
    args.video = args.video.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # Sub-1080 sources: the tier record and, when switched on, the upscaled file every step reads.
    args.video, tier = source_resolution.resolve_ingest(args.video, args.out, args.sub1080_ingest)
    _save(args.out / source_resolution.RECORD, tier)
    print(json.dumps(run(args), indent=2, default=str))


if __name__ == "__main__":
    main()
