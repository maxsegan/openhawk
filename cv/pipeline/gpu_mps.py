"""CUDA MPS for this box's GPU processes (``TENNIS_GPU_MPS=on``; default off).

Why (flops-audit 2026-10-27): without MPS every process is its own CUDA context and a card
time-slices between contexts, one at a time. The S6 fit server's launches are latency-bound
and occupy a few of the card's 188 SMs, yet hold the whole card for their slice, and stages
with small or sync-heavy kernels do the same. Measured on refine fixtures: the same fit work
from 4 processes ran 2.1-4.5x slower than from one process with 4 threads, and under MPS the
4 processes recovered 2.0-2.5x (``cv/experiments/flops_audit/REPORT.md``). MPS runs the
clients' kernels concurrently on one shared server context; kernels and their results are
unchanged (each kernel computes the same thing on whichever SMs it gets).

With the switch on, :func:`apply` (called by ``product_runner`` and ``product_queue`` at
start) makes sure one MPS control daemon of this user serves the box's cards and exports
``CUDA_MPS_PIPE_DIRECTORY`` / ``CUDA_MPS_LOG_DIRECTORY`` into ``os.environ``, so every child
(stage commands, leased stages, the fit server) is an MPS client. Processes started outside
(the scoreboard VLM, other users) stay ordinary contexts and still time-slice with the MPS
server. The daemon is started with ``CUDA_VISIBLE_DEVICES=0..N`` (N the highest card in
``TENNIS_GPU_MPS_CARDS``, default ``0,1``) so a client's ``CUDA_VISIBLE_DEVICES=k`` keeps
meaning physical card k (MPS indexes clients' devices within its own visible set).

Caveats: a fatal fault in one client (illegal address) takes the MPS server and every client
down with it; per-process accounting (nvidia-smi pmon, ``TENNIS_GPU_METER_CARD``) then sees
the MPS server, not the stage. Rollback: unset the switch; ``stop()`` (or
``echo quit | nvidia-cuda-mps-control`` with the pipe directory set) ends the daemon.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
from pathlib import Path

SWITCH = "TENNIS_GPU_MPS"
CARDS = "TENNIS_GPU_MPS_CARDS"
CONTROL = "nvidia-cuda-mps-control"


def enabled() -> bool:
    return os.environ.get(SWITCH, "off") == "on"


def cards() -> list[int]:
    return sorted({int(c) for c in os.environ.get(CARDS, "0,1").split(",") if c.strip()})


def directories(card_list: list[int] | None = None) -> tuple[Path, Path]:
    card_list = cards() if card_list is None else card_list
    tag = f"{os.getuid()}-{'_'.join(map(str, card_list))}"
    root = Path(os.environ.get("TENNIS_GPU_MPS_DIR", "/tmp")) / f"tennis-mps-{tag}"
    return root / "pipe", root / "log"


def _running(pipe: Path) -> bool:
    if not (pipe / "control").exists():
        return False
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(pipe)}
    try:
        out = subprocess.run(
            [CONTROL],
            input="get_server_list\n",
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0


def ensure(card_list: list[int] | None = None) -> dict[str, str]:
    """Start (once, locked) this user's MPS control daemon for the cards; return its env."""
    card_list = cards() if card_list is None else card_list
    pipe, log = directories(card_list)
    pipe.mkdir(parents=True, exist_ok=True)
    log.mkdir(parents=True, exist_ok=True)
    env = {"CUDA_MPS_PIPE_DIRECTORY": str(pipe), "CUDA_MPS_LOG_DIRECTORY": str(log)}
    with open(pipe.parent / "start.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _running(pipe):
            visible = ",".join(str(i) for i in range(max(card_list) + 1))
            subprocess.run(
                [CONTROL, "-d"],
                env={**os.environ, **env, "CUDA_VISIBLE_DEVICES": visible},
                check=True,
            )
    return env


def apply() -> dict[str, str]:
    """With the switch on: ensure the daemon and export its env for this process's children."""
    if not enabled():
        return {}
    env = ensure()
    os.environ.update(env)
    return env


def stop(card_list: list[int] | None = None) -> None:
    pipe, _ = directories(card_list)
    if _running(pipe):
        subprocess.run(
            [CONTROL], input="quit\n", text=True,
            env={**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(pipe)}, check=False,
        )  # fmt: skip
