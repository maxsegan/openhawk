"""Stage-level GPU leases shared by every match on one machine (throughput only).

A match's upstream holds a GPU only while one of its GPU stages runs (player detection,
tracking, event inference, ...), not through its CPU stages (court calibration, point gates,
audio, frame extraction). Leases are ``flock`` locks on unit files in one directory per
machine, so they are shared across processes, need no server, and are released by the
kernel when a holder dies.

The queue (``cv.pipeline.product_queue --gpu-leasing``) passes the lease specification to
``product_runner --gpu-lease SPEC``, which exports it as ``PRODUCT_GPU_LEASE``; code that
runs a GPU stage wraps it in :func:`environment` or :func:`run`. Without the variable both
are no-ops and the stage uses the process's own ``CUDA_VISIBLE_DEVICES`` (behaviour before
leasing). Commands keep ``--device 0``; the lease maps device 0 to the leased physical GPU
through ``CUDA_VISIBLE_DEVICES``, so stage commands and their resume fingerprints are the
same with and without leasing.

Specification (JSON)::

    {"dir": ".../_gpu_leases", "gpus": {"1": 4, "2": 4, "3": 4},
     "stage_units": {"tracking": 2}, "default_units": 1,
     "hot_c": 83, "min_free_gb_per_unit": 22, "log": ".../gpu_leases.jsonl"}

``gpus`` is each GPU's capacity in units; a stage takes ``stage_units.get(stage,
default_units)`` units (capped at the card's capacity) of ONE GPU. Choice among GPUs with
enough free units: skip a GPU without ``min_free_gb_per_unit * units`` of free memory
(other lanes' jobs count) or, when the spec has ``stage_free_gb`` (per-box measured needs,
``product_boxes.STAGE_FREE_GB``), without ``stage_free_gb.get(stage, default_free_gb)``
capped at the card's size less ``reserve_gb`` (a small card then waits until it is all but
empty), prefer cool over hot (above ``hot_c`` or thermally throttled; a
hot GPU takes a lease only when none of its units is held), then fewest held units, lowest
utilisation, lowest temperature. A spec with ``gate`` (a path) gets no lease while that file
is absent (``--cohorts``: GPU priority by cohort, ``cv.pipeline.queue_cohorts``). A lease held by this process tree is not taken twice
(``PRODUCT_GPU_LEASE_HELD``).

Light cards (``light``, lane C 2026-10-03; off without it): a card listed there, e.g. GPU 0
beside the scoreboard VLM, takes only its listed ``stages``, only when no ordinary card can,
and never while it is hot (above its own ``hot_c`` or thermally throttled, held units or
not), while its free memory less its ``reserve_gb`` is below the stage's need, or while its
``guard`` file (written by the queue's VLM health probe, ``cv.pipeline.queue_feed``) is
missing, older than ``guard_max_age_s`` or not ``ok``::

    "light": {"0": {"stages": ["event_inference", ...], "hot_c": 80, "reserve_gb": 4,
                    "guard": ".../gpu0.guard.json", "guard_max_age_s": 180}}

Admission is atomic per card (``TENNIS_GPU_LEASE_ATOMIC``, on unless ``off``): a caller
holds ``<dir>/gpuN.admit.lock`` from the card's memory check (re-run under the lock with the
pending needs of fresh leases, on light cards too) through locking its units and recording
its own need, so two callers cannot both pass the check and take disjoint units of one card.

A process waiting for a lease holds a lock on ``<dir>/waiting/<pid>.<stage>.lock`` (see
:func:`waiters`; the queue's ``--admission feed`` admits no match while one waits). With
``sample_seconds`` in the spec each lease samples its card while held and logs the peak
temperature, the lowest SM clock and whether it thermally throttled.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

ENV_SPEC = "PRODUCT_GPU_LEASE"
ENV_HELD = "PRODUCT_GPU_LEASE_HELD"
ENV_LOG = "PRODUCT_GPU_LEASE_LOG"

#: nvidia-smi ``clocks_throttle_reasons.active`` bits that mean heat, not the power cap
#: every loaded card sits at (0x4): SW thermal (0x20), HW slowdown (0x8), HW thermal (0x40),
#: HW power brake (0x80).
THERMAL_THROTTLE_BITS = 0x08 | 0x20 | 0x40 | 0x80
GPU_QUERY = (
    "index,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.sm,"
    "clocks_throttle_reasons.active"
)


def probe_gpus(timeout: float = 20.0) -> dict[int, dict]:
    """This machine's GPUs now: temperature, utilisation, memory, SM clock, throttle bits.

    ``{}`` when nvidia-smi is unavailable (callers then fall back to plain rotation).
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    gpus = {}
    for line in out.splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 7:
            continue
        try:
            index, temp, util, used, total, sm = (int(float(f)) for f in fields[:6])
            throttle = int(fields[6], 16)
        except ValueError:
            continue
        gpus[index] = {
            "temp_c": temp,
            "util_percent": util,
            "mem_used_mib": used,
            "mem_total_mib": total,
            "sm_mhz": sm,
            "throttle": throttle,
        }
    return gpus


def gpu_hot(status: dict, hot_c: float) -> bool:
    return status["temp_c"] > hot_c or bool(status["throttle"] & THERMAL_THROTTLE_BITS)


def spec_from_env() -> dict | None:
    text = os.environ.get(ENV_SPEC)
    return json.loads(text) if text else None


RESERVE_ENV = "TENNIS_GPU_LEASE_RESERVE_AFTER_S"
PENDING_ENV = "TENNIS_GPU_LEASE_PENDING_S"
ATOMIC_ENV = "TENNIS_GPU_LEASE_ATOMIC"


def atomic_admission() -> bool:
    """Per-card admission lock around check, grant and need record (``off`` rolls back)."""
    return os.environ.get(ATOMIC_ENV, "on").strip().lower() not in ("off", "0", "false", "no")


def _spec_seconds(spec: dict, key: str, variable: str) -> float | None:
    """A rule's seconds from the spec, else the environment; None (off) when neither sets it."""
    value = spec.get(key)
    if value is None:
        value = os.environ.get(variable)
    if value in (None, "", "off"):
        return None
    return float(value)


class Lease:
    """Held unit locks on one GPU; :meth:`release` (or process exit) frees them."""

    def __init__(self, gpu: str, units: int, handles: list) -> None:
        self.gpu, self.units, self._handles = gpu, units, handles

    def record_need(self, need_mib: float, stage: str) -> None:
        """Write the stage's memory need into the first held unit file (``pending_need_s``)."""
        if not self._handles:
            return
        handle = self._handles[0]
        with contextlib.suppress(OSError):
            handle.seek(0)
            handle.truncate()
            handle.write(
                json.dumps(
                    {
                        "need_mib": float(need_mib),
                        "since": time.time(),
                        "stage": stage,
                        "pid": os.getpid(),
                    }  # fmt: skip
                )
            )
            handle.flush()

    def release(self) -> None:
        if self._handles:  # clear the need record: a concurrent probe may see the unit held
            with contextlib.suppress(OSError):
                self._handles[0].truncate(0)
        for handle in self._handles:
            with contextlib.suppress(OSError):
                fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
        self._handles = []


def _unit_path(directory: Path, gpu: str, unit: int) -> Path:
    return directory / f"gpu{gpu}.unit{unit}.lock"


def _try_lock(path: Path):
    handle = path.open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


@contextlib.contextmanager
def _admission(directory: Path, gpu: str) -> Iterator[None]:
    """Hold ``<dir>/gpu<gpu>.admit.lock`` (blocking; released by the kernel if we die)."""
    with (directory / f"gpu{gpu}.admit.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def held_units(directory: Path, gpu: str, capacity: int) -> int:
    """Units of ``gpu`` held by some process now (probe-locks each free one briefly)."""
    held = 0
    for unit in range(capacity):
        handle = _try_lock(_unit_path(directory, gpu, unit))
        if handle is None:
            held += 1
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
    return held


def pending_need_mib(directory: Path, gpu: str, capacity: int, window_s: float, now=None) -> float:
    """Memory needs (MiB) of leases held on ``gpu`` that were granted within ``window_s``."""
    now = time.time() if now is None else now
    total = 0.0
    for unit in range(capacity):
        path = _unit_path(directory, gpu, unit)
        if not path.exists():
            continue
        handle = _try_lock(path)
        if handle is not None:  # free unit: its recorded need (if any) is stale
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
            continue
        try:
            record = json.loads(path.read_text() or "{}")
        except (OSError, ValueError):
            continue
        if now - float(record.get("since", 0.0)) <= window_s:
            total += float(record.get("need_mib", 0.0))
    return total


def aged_waiters(directory: Path | str, older_than_s: float, now=None) -> list[dict]:
    """Live waiters (their marker lock held) that have waited at least ``older_than_s``, with
    the request their marker records (markers without one are skipped)."""
    folder = Path(directory) / "waiting"
    now = time.time() if now is None else now
    out = []
    for path in folder.glob("*.lock") if folder.is_dir() else ():
        handle = _try_lock(path)
        if handle is not None:  # its waiter is gone
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()
            continue
        try:
            record = json.loads(path.read_text() or "{}")
        except (OSError, ValueError):
            continue
        if "units" in record and now - float(record.get("since", now)) >= older_than_s:
            out.append(record | {"marker": path.name})
    return out


def _reserved(waiters_now: list[dict], gpu: str, free: int, want: int, me: str) -> bool:
    """True when granting ``want`` units of ``gpu`` would leave an aged larger waiter unable to
    fit there (it reserves the card until its units drain)."""
    for waiter in waiters_now:
        if waiter.get("who") == me:
            continue
        need = int(waiter["units"])
        capacity = int((waiter.get("gpus") or {}).get(gpu, 0))
        if need > want and capacity >= need and free - want < need:
            return True
    return False


def _requester() -> str:
    return f"{os.getpid()}.{threading.get_ident()}"


def stage_need_mib(spec: dict, stage: str, total_mib: float, need_gb: float | None = None) -> float:
    """Free MiB ``stage`` needs on a card of ``total_mib`` (0 without ``stage_free_gb``).

    ``need_gb``: the caller's own measured need (court geometry: per worker times workers),
    checked on every box whether or not its spec has ``stage_free_gb``.
    """
    needs = spec.get("stage_free_gb")
    if need_gb is None and not needs:
        return 0.0
    if need_gb is None:
        need_gb = float(needs.get(stage, spec.get("default_free_gb", 0.0)))
    return min(float(need_gb) * 1024, total_mib - float(spec.get("reserve_gb", 0.0)) * 1024)


def light_blocked(
    light: dict, stage: str, status: dict | None, need_mib: float, now: float | None = None
) -> str | None:
    """Why a light card (``spec["light"][gpu]``) takes no lease for ``stage`` now, or None."""
    if stage not in light.get("stages", ()):
        return "light_stage"
    guard = light.get("guard")
    if guard:
        try:
            state = json.loads(open(guard).read())
        except (OSError, ValueError):
            return "light_guard_missing"
        age = (now or time.time()) - float(state.get("at", 0.0))
        if age > float(light.get("guard_max_age_s", 180.0)):
            return "light_guard_stale"
        if not state.get("ok"):
            return "light_guard_vlm"
    if status is None:
        return "light_no_probe"  # never load a light card blind
    if gpu_hot(status, float(light.get("hot_c", 80.0))):
        return "light_hot"
    free_mib = status["mem_total_mib"] - status["mem_used_mib"]
    if free_mib - float(light.get("reserve_gb", 4.0)) * 1024 < need_mib:
        return "light_full"
    return None


def waiters(directory: Path | str) -> int:
    """Processes waiting for a lease in ``directory`` now (their marker locks are held)."""
    folder = Path(directory) / "waiting"
    count = 0
    for path in folder.glob("*.lock") if folder.is_dir() else ():
        handle = _try_lock(path)
        if handle is None:
            count += 1
            continue
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()
        with contextlib.suppress(OSError):
            path.unlink()  # its waiter is gone
    return count


def free_units(spec: dict) -> dict[str, int]:
    """Unheld units per ordinary (not light) card of ``spec`` now."""
    directory = Path(spec["dir"])
    directory.mkdir(parents=True, exist_ok=True)
    light = spec.get("light") or {}
    return {
        str(g): int(n) - held_units(directory, str(g), int(n))
        for g, n in spec["gpus"].items()
        if str(g) not in light
    }


def try_acquire(
    spec: dict,
    stage: str,
    probe: Callable[[], dict[int, dict]] = probe_gpus,
    need_gb: float | None = None,
) -> tuple[Lease | None, str]:
    """One attempt: a :class:`Lease` or ``(None, reason)``."""
    if spec.get("gate") and not os.path.exists(spec["gate"]):
        return None, "cohort_wait"  # an older cohort's GPU work goes first (queue_cohorts)
    directory = Path(spec["dir"])
    directory.mkdir(parents=True, exist_ok=True)
    capacity = {str(g): int(n) for g, n in spec["gpus"].items()}
    want = int(spec.get("stage_units", {}).get(stage, spec.get("default_units", 1)))
    held = {g: held_units(directory, g, n) for g, n in capacity.items()}
    free = {g: capacity[g] - held[g] for g in capacity}
    fits = [g for g in capacity if free[g] >= min(want, capacity[g])]
    if not fits:
        return None, "no_free_units"
    reserve_s = _spec_seconds(spec, "reserve_after_s", RESERVE_ENV)
    if reserve_s is not None:
        aged = aged_waiters(directory, reserve_s)
        open_cards = [
            g for g in fits if not _reserved(aged, g, free[g], min(want, capacity[g]), _requester())
        ]
        if not open_cards:
            return None, "reserved_for_waiter"
        fits = open_cards
    pending_s = _spec_seconds(spec, "pending_need_s", PENDING_ENV)
    atomic = atomic_admission()
    status = probe() or {}
    hot_c = float(spec.get("hot_c", 83.0))
    per_unit_mib = float(spec.get("min_free_gb_per_unit", 0.0)) * 1024
    light = spec.get("light") or {}

    def pending(g: str) -> float:
        return 0.0 if pending_s is None else pending_need_mib(directory, g, capacity[g], pending_s)

    def blocked(g: str) -> str | None:
        """Why card ``g`` lacks memory (or, light, is otherwise closed) for this stage now."""
        s = status.get(int(g))
        if g in light:
            need = max(
                per_unit_mib * min(want, capacity[g]),
                stage_need_mib(spec, stage, s["mem_total_mib"], need_gb) if s else 0.0,
            )
            # Off (rollback): light cards ignore the pending needs of fresh leases.
            return light_blocked(light[g], stage, s, need + (pending(g) if atomic and s else 0.0))
        if s is None:
            return None
        free_mib = s["mem_total_mib"] - s["mem_used_mib"] - pending(g)
        if free_mib < per_unit_mib * min(want, capacity[g]):
            return "full"
        if free_mib < stage_need_mib(spec, stage, s["mem_total_mib"], need_gb):
            return "full"
        return None

    cool, hot, lights, light_reasons = [], [], [], []
    for g in fits:
        s = status.get(int(g))
        why = blocked(g)
        if g in light:
            if why is None:
                lights.append((held[g], s["util_percent"], s["temp_c"], g))
            else:
                light_reasons.append(why)
            continue
        if s is None:
            cool.append((held[g], 0, 0, g))
            continue
        if why is not None:
            continue
        entry = (held[g], s["util_percent"], s["temp_c"], g)
        (hot if gpu_hot(s, hot_c) else cool).append(entry)
    ranked = sorted(cool) or sorted(e for e in hot if e[0] == 0) or sorted(lights)
    if not ranked:
        ordinary = [g for g in fits if g not in light]
        reasons = [r for r in light_reasons if r != "light_stage"]
        if ordinary or not light_reasons:
            return None, "gpu_hot_or_full"
        return None, reasons[0] if reasons else "no_free_units"
    reason = "raced"
    for *_, g in ranked:
        n = min(want, capacity[g])
        with _admission(directory, g) if atomic else contextlib.nullcontext():
            if atomic and blocked(g) is not None:  # a lease granted since our first check
                reason = "admission_full"
                continue
            handles = []
            for unit in range(capacity[g]):
                handle = _try_lock(_unit_path(directory, g, unit))
                if handle is not None:
                    handles.append(handle)
                    if len(handles) == n:
                        granted = Lease(g, n, handles)
                        if pending_s is not None:
                            total = (status.get(int(g)) or {}).get("mem_total_mib", 0.0)
                            need = max(
                                per_unit_mib * n,
                                stage_need_mib(spec, stage, total, need_gb) if total else 0.0,
                            )
                            granted.record_need(need, stage)
                        return granted, "ok"
            Lease(g, 0, handles).release()  # another process took units in between
    return None, reason


def acquire(
    spec: dict,
    stage: str,
    *,
    probe: Callable[[], dict[int, dict]] = probe_gpus,
    poll_seconds: float = 10.0,
    sleep: Callable[[float], None] = time.sleep,
    need_gb: float | None = None,
) -> tuple[Lease, dict]:
    """Block until a lease is granted; returns it with a record of the wait."""
    started = time.time()
    reasons: dict[str, int] = {}
    marker = None
    try:
        while True:
            lease, reason = try_acquire(spec, stage, probe, need_gb)
            if lease is not None:
                return lease, {"waited_seconds": round(time.time() - started, 1), "blocks": reasons}
            reasons[reason] = reasons.get(reason, 0) + 1
            if marker is None and reason != "cohort_wait":
                want = int(spec.get("stage_units", {}).get(stage, spec.get("default_units", 1)))
                request = {
                    "who": _requester(),
                    "stage": stage,
                    "units": want,
                    "gpus": {str(g): int(n) for g, n in spec["gpus"].items()},
                    "since": started,
                }
                marker = _wait_marker(Path(spec["dir"]), stage, request)
            sleep(poll_seconds)
    finally:
        if marker is not None:
            path, handle = marker
            with contextlib.suppress(OSError):
                path.unlink()
            handle.close()


def _wait_marker(directory: Path, stage: str, request: dict | None = None):
    """Hold ``<dir>/waiting/<pid>.<stage>.lock`` while waiting (released if the waiter dies);
    it records the request (stage, units, cards, since) for ``reserve_after_s``."""
    folder = directory / "waiting"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{os.getpid()}.{threading.get_ident()}.{stage}.lock"
        handle = _try_lock(path)
        if handle is not None and request is not None:
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps(request))
            handle.flush()
    except OSError:
        return None
    return (path, handle) if handle is not None else None


class _CardSampler:
    """Samples one card while a lease is held: peak temperature, lowest SM clock, throttling."""

    def __init__(self, gpu: int, every: float, probe: Callable[[], dict[int, dict]]) -> None:
        self.gpu, self.every, self.probe = gpu, every, probe
        self.peak: int | None = None
        self.min_sm: int | None = None
        self.throttled = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.every):
            s = (self.probe() or {}).get(self.gpu)
            if s:
                self.peak = max(self.peak or s["temp_c"], s["temp_c"])
                self.min_sm = min(self.min_sm or s["sm_mhz"], s["sm_mhz"])
                self.throttled |= bool(s["throttle"] & THERMAL_THROTTLE_BITS)

    def __enter__(self) -> "_CardSampler":
        self._thread.start()
        return self

    def __exit__(self, *_) -> None:
        self._stop.set()

    def record(self) -> dict:
        return {
            "temp_c_peak": self.peak,
            "sm_mhz_min": self.min_sm,
            "thermal_throttle": self.throttled,
        }


def _log(spec: dict, record: dict) -> None:
    path = os.environ.get(ENV_LOG) or spec.get("log")
    if not path:
        return
    with contextlib.suppress(OSError):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as handle:
            handle.write(json.dumps(record) + "\n")


#: Leases held by this process, per thread (F9, pin-fix 2026-11-12). A lease taken in one
#: thread is invisible to its siblings, so a concurrent stage never mistakes a sibling's lease
#: for its own. ``_ENVIRON_HOLDERS`` counts :func:`environment` holders that wrote the held
#: marker into this process's ``os.environ``; while one is active, the marker there is this
#: process's own and is not a parent's lease to inherit.
_local = threading.local()
_ENVIRON_LOCK = threading.Lock()
_ENVIRON_HOLDERS = 0


def _thread_held() -> tuple[dict, bool] | None:
    return getattr(_local, "held", None)


def inherited_from_parent() -> bool:
    """True when ``os.environ`` carries a held marker that a parent process set (this process
    tree already holds a lease), not one written by an :func:`environment` in this process."""
    if not os.environ.get(ENV_HELD):
        return False
    with _ENVIRON_LOCK:
        return _ENVIRON_HOLDERS == 0


class Grant:
    """What :func:`lease_grant` gave a stage: ``override`` for its processes and ``kind``.

    ``kind``: ``off`` (no spec), ``held`` (its own lease), ``nested`` (inside a lease this
    thread holds), ``inherited`` (a parent process's lease)."""

    def __init__(self, override: dict, kind: str) -> None:
        self.override, self.kind = override, kind

    def env(self, base: dict | None = None) -> dict | None:
        """``env`` for ``subprocess`` (``None``: inherit this process's environment)."""
        return (
            {**(os.environ if base is None else base), **self.override} if self.override else base
        )


@contextlib.contextmanager
def lease_grant(
    stage: str,
    probe: Callable[[], dict[int, dict]] | None = None,
    need_gb: float | None = None,
    *,
    _apply_to_environ: bool = False,
) -> Iterator[Grant]:
    """Hold a GPU for ``stage`` (thread-safe); see :func:`lease`."""
    probe = probe or probe_gpus
    spec = spec_from_env()
    if spec is None:
        yield Grant({}, "off")
        return
    outer = _thread_held()
    if outer is not None:
        override, applied = outer
        # Inside this thread's own lease: its children use that card. An environment()
        # holder already exported it, so callers get {} (unchanged behaviour).
        yield Grant({} if applied else dict(override), "nested")
        return
    if inherited_from_parent():
        yield Grant({}, "inherited")
        return
    held, wait = acquire(spec, stage, probe=probe, need_gb=need_gb)
    status = (probe() or {}).get(int(held.gpu), {})
    started = time.time()
    every = spec.get("sample_seconds")
    sampler = _CardSampler(int(held.gpu), float(every), probe) if every else None
    override = {"CUDA_VISIBLE_DEVICES": held.gpu, ENV_HELD: held.gpu}
    _local.held = (override, _apply_to_environ)
    try:
        with sampler or contextlib.nullcontext():
            yield Grant(dict(override), "held")
    finally:
        _local.held = None
        end = (probe() or {}).get(int(held.gpu), {})
        held.release()
        _log(
            spec,
            {
                "stage": stage,
                "gpu": held.gpu,
                "units": held.units,
                "pid": os.getpid(),
                "started": round(started, 1),
                "held_seconds": round(time.time() - started, 1),
                **wait,
                **({"need_gb": need_gb} if need_gb is not None else {}),
                "temp_c_start": status.get("temp_c"),
                "temp_c_end": end.get("temp_c"),
                "sm_mhz_start": status.get("sm_mhz"),
                "sm_mhz_end": end.get("sm_mhz"),
                **(sampler.record() if sampler else {}),
                **({"light": True} if held.gpu in (spec.get("light") or {}) else {}),
            },
        )


@contextlib.contextmanager
def lease(
    stage: str,
    probe: Callable[[], dict[int, dict]] | None = None,
    need_gb: float | None = None,
) -> Iterator[dict]:
    """Hold a GPU for ``stage``; yields the environment overrides for its processes.

    ``{}`` when leasing is off, when a parent process already holds a lease for this process
    tree, or inside an :func:`environment` this thread holds. Thread-safe: a lease held by a
    sibling thread is never inherited (F9). ``need_gb`` overrides the spec's free-memory need
    for this stage (see :func:`stage_need_mib`).
    """
    with lease_grant(stage, probe, need_gb) as grant:
        yield grant.override


def stage_env(base: dict | None = None) -> dict | None:
    """``env`` for a subprocess started inside a lease this thread holds (``None`` outside
    one, or when the holder already exported it): in-process callbacks pass this instead of
    relying on ``os.environ`` (F9)."""
    outer = _thread_held()
    if outer is None or outer[1]:
        return base
    return {**(os.environ if base is None else base), **outer[0]}


def log_unleased(stage: str, kind: str) -> None:
    """Record a GPU stage that ran with leasing on but without a lease of its own (``kind`` as
    :class:`Grant`); ``product_queue.gpu_lease_summary`` counts these rows for the receipt."""
    spec = spec_from_env()
    if spec is None:
        return
    _log(
        spec,
        {
            "stage": stage,
            "unleased": True,
            "kind": kind,
            "pid": os.getpid(),
            "at": round(time.time(), 1),
        },
    )


@contextlib.contextmanager
def environment(stage: str) -> Iterator[Grant]:
    """Hold a lease and point this process's ``os.environ`` at it (yields the :class:`Grant`).

    SINGLE-THREADED callers only (it edits the process-global environment): concurrent stages
    use :func:`lease_grant` with a per-call ``env`` and :func:`stage_env` (F9)."""
    global _ENVIRON_HOLDERS
    with lease_grant(stage, _apply_to_environ=True) as grant:
        override = grant.override
        saved = {key: os.environ.get(key) for key in override}
        if override:
            with _ENVIRON_LOCK:
                _ENVIRON_HOLDERS += 1
        os.environ.update(override)
        try:
            yield grant
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            if override:
                with _ENVIRON_LOCK:
                    _ENVIRON_HOLDERS -= 1


def run(
    command: list[str], *, stage: str, need_gb: float | None = None, **kwargs
) -> subprocess.CompletedProcess:
    """``subprocess.run`` under a lease (thread-safe: passes ``env`` rather than editing
    ``os.environ``)."""
    with lease(stage, need_gb=need_gb) as override:
        if override:
            kwargs["env"] = {**(kwargs.get("env") or os.environ), **override}
        return subprocess.run(command, **kwargs)
