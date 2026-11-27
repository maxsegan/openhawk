"""Fit-server launch capture (efficiency-r3 lane, default off: ``TENNIS_S6_GPU_FIT_SERVER_CAPTURE``).

Question: what does the S6 fit server's real request stream look like (kinds, sizes, kernel time,
repeats of the same problem), and how would a changed kernel or server policy handle exactly that
stream? With the variable set to DIR the server appends one JSON line per launch to
``DIR/launches.jsonl`` (kind, enqueue/start/end times, kernel ms, per request: problem hash,
payload hash, items, P, M) and stores each distinct problem once (``DIR/problems/<hash>.npy.z``)
and each request's payload (seeds or points) in ``DIR/payloads/<hash>.npz``, so
``cv.experiments.efficiency_r3.replay`` can replay the stream offline. Capture only; no answer
changes.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from pathlib import Path

import zlib

import numpy as np


def problem_hash(problem) -> str:
    return hashlib.sha1(np.ascontiguousarray(problem).tobytes()).hexdigest()[:20]


def payload_hash(*arrays) -> str:
    digest = hashlib.sha1()
    for array in arrays:
        digest.update(np.ascontiguousarray(np.asarray(array, float)).tobytes())
    return digest.hexdigest()[:20]


class Capture:
    def __init__(self, folder):
        self.folder = Path(folder)
        (self.folder / "problems").mkdir(parents=True, exist_ok=True)
        (self.folder / "payloads").mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.seen: set[str] = set()
        self.stream = (self.folder / "launches.jsonl").open("a")

    def _store_problem(self, problem) -> str:
        key = problem_hash(problem)
        if key not in self.seen:
            self.seen.add(key)
            path = self.folder / "problems" / f"{key}.npy.z"
            if not path.exists():
                buffer = io.BytesIO()
                np.save(buffer, np.ascontiguousarray(problem))
                path.write_bytes(zlib.compress(buffer.getvalue(), 3))
        return key

    def _store_payload(self, key: str, **arrays) -> None:
        path = self.folder / "payloads" / f"{key}.npz"
        if not path.exists():
            np.savez_compressed(path, **arrays)

    def record(self, kind, group, started, finished, kernel_ms) -> None:
        try:
            rows = []
            with self.lock:
                for message, _, enqueued in group:
                    if kind == "solve":
                        problems = list(message["problems"])
                        keys = [self._store_problem(p) for p in problems]
                        seeds = np.array([np.asarray(s, float) for s in message["seeds"]])
                        index = np.asarray(message["index"], np.int32)
                        payload = payload_hash(seeds, index)
                        self._store_payload(payload, seeds=seeds, index=index)
                        rows.append(
                            {
                                "problems": keys,
                                "payload": payload,
                                "items": int(len(index)),
                                "P": [int(p["P"]) for p in problems],
                                "M": [int(p["M"]) for p in problems],
                                "options": message["options"],
                                "enqueued": enqueued,
                            }
                        )
                    else:
                        problem = np.atleast_1d(message["problem"])[0]
                        key = self._store_problem(problem)
                        qs = np.atleast_2d(np.asarray(message["qs"], float))
                        payload = payload_hash(qs)
                        self._store_payload(payload, qs=qs)
                        rows.append(
                            {
                                "problems": [key],
                                "payload": payload,
                                "items": int(len(qs)),
                                "P": [int(problem["P"])],
                                "M": [int(problem["M"])],
                                "precision": int(message["precision"]),
                                "raw": bool(message["raw"]),
                                "enqueued": enqueued,
                            }
                        )
                line = {
                    "at": time.time(),
                    "kind": kind,
                    "started": started,
                    "finished": finished,
                    "kernel_ms": kernel_ms,
                    "requests": rows,
                }
                self.stream.write(json.dumps(line) + "\n")
                self.stream.flush()
        except Exception as error:  # noqa: BLE001 - a capture never fails a launch
            print(f"WARNING capture failed: {error!r}", flush=True)
