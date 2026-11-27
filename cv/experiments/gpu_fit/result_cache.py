"""Fit-server result cache (efficiency-r3 lane, default off: ``TENNIS_S6_GPU_FIT_SERVER_CACHE``).

Question: the cascade, refit, beam and adjudication steps re-run attempts whose S6 problems the
first fit already solved. Does the fit server see the same (problem, start, options) solve rows
and (problem, point, precision) evaluation rows again, and can it answer those from memory?

Every kernel block (a solve row) and every evaluation thread (a point) computes from its own
problem and start only, with no atomics: a row's answer does not depend on the launch it is in
or on the rows beside it, so a cached row is the row a new launch would return, bit for bit
(``test_result_cache.py`` checks this on the card). The solve rows' ``cycles`` field (clock64
timings, never read by the fit) is the one exception: it keeps the first launch's timings.

``TENNIS_S6_GPU_FIT_SERVER_CACHE=N`` keeps up to N rows of each kind (least recently used out);
off or unset: no cache (rollback).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict

import numpy as np

CACHE_ENV = "TENNIS_S6_GPU_FIT_SERVER_CACHE"


def from_env() -> ResultCache | None:
    value = os.environ.get(CACHE_ENV, "off")
    if value in ("", "off", "0"):
        return None
    return ResultCache(int(value))


def _digest(*parts: bytes) -> bytes:
    digest = hashlib.blake2b(digest_size=20)
    for part in parts:
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    return digest.digest()


def problem_key(problem) -> bytes:
    return _digest(np.ascontiguousarray(problem).tobytes())


class _Store:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.rows: OrderedDict[bytes, object] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        row = self.rows.get(key)
        if row is None:
            self.misses += 1
            return None
        self.rows.move_to_end(key)
        self.hits += 1
        return row

    def put(self, key, row) -> None:
        self.rows[key] = row
        self.rows.move_to_end(key)
        while len(self.rows) > self.capacity:
            self.rows.popitem(last=False)


class ResultCache:
    def __init__(self, capacity: int):
        self.lock = threading.Lock()
        self.solve = _Store(capacity)
        self.evaluate = _Store(capacity)

    # ----------------------------------------------------------------- solve rows
    @staticmethod
    def solve_keys(message: dict) -> list[bytes]:
        problems = [problem_key(p) for p in message["problems"]]
        options = json.dumps(message["options"], sort_keys=True).encode()
        return [
            _digest(problems[int(i)], np.asarray(seed, float).tobytes(), options)
            for i, seed in zip(message["index"], message["seeds"], strict=True)
        ]

    def lookup_solve(self, keys: list[bytes]) -> list:
        with self.lock:
            return [self.solve.get(key) for key in keys]

    def store_solve(self, keys: list[bytes], rows) -> None:
        with self.lock:
            for key, row in zip(keys, rows, strict=True):
                self.solve.put(key, row.copy())

    # ------------------------------------------------------------ evaluation rows
    @staticmethod
    def evaluate_keys(message: dict) -> list[bytes]:
        problem = problem_key(np.atleast_1d(message["problem"])[:1])
        mode = f"{int(message['precision'])}/{bool(message['raw'])}".encode()
        qs = np.atleast_2d(np.asarray(message["qs"], float))
        return [_digest(problem, q.tobytes(), mode) for q in qs]

    def lookup_evaluate(self, keys: list[bytes]) -> list:
        with self.lock:
            return [self.evaluate.get(key) for key in keys]

    def store_evaluate(self, keys: list[bytes], rows: list) -> None:
        with self.lock:
            for key, row in zip(keys, rows, strict=True):
                self.evaluate.put(key, row)

    def snapshot(self) -> dict:
        with self.lock:
            return {
                kind: {"hits": store.hits, "misses": store.misses, "rows": len(store.rows)}
                for kind, store in (("solve", self.solve), ("evaluate", self.evaluate))
            }
