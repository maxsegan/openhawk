"""TENNIS_HASH_SHARED_CACHE: worker processes share settled large-file digests (same bytes)."""

import hashlib
import os
import time

from cv.pipeline import provenance


def _settled(path, payload):
    path.write_bytes(payload)
    old = time.time() - 10
    os.utime(path, (old, old))


def test_second_process_reuses_the_digest_and_a_changed_file_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "_SHARED_MIN_BYTES", 8)
    monkeypatch.setenv(provenance.HASH_SHARED_CACHE_SWITCH, str(tmp_path / "cache"))
    video = tmp_path / "video.mp4"
    _settled(video, b"a" * 64)
    reads = []
    real = provenance._read_sha256
    monkeypatch.setattr(provenance, "_read_sha256", lambda p, i: reads.append(p) or real(p, i))
    # ctime is now; the settle window applies to it, so wait it out
    time.sleep(provenance._HASH_SETTLE_NS / 1e9 + 0.1)
    provenance._reset_hash_cache_after_fork()
    first = provenance.file_sha256(video)
    assert first == hashlib.sha256(b"a" * 64).hexdigest() and len(reads) == 1
    provenance._HASH_CACHE.clear()  # a new worker process
    assert provenance.file_sha256(video) == first and len(reads) == 1
    _settled(video, b"b" * 64)  # rewritten: new mtime/ctime, so a new identity
    time.sleep(provenance._HASH_SETTLE_NS / 1e9 + 0.1)
    provenance._HASH_CACHE.clear()
    assert provenance.file_sha256(video) == hashlib.sha256(b"b" * 64).hexdigest()
    assert len(reads) == 2


def test_off_or_small_files_never_touch_the_folder(tmp_path, monkeypatch):
    small = tmp_path / "small.json"
    _settled(small, b"{}")
    monkeypatch.setenv(provenance.HASH_SHARED_CACHE_SWITCH, str(tmp_path / "cache"))
    provenance._HASH_CACHE.clear()
    provenance.file_sha256(small)
    assert not (tmp_path / "cache").exists()
    monkeypatch.delenv(provenance.HASH_SHARED_CACHE_SWITCH)
    assert provenance._shared_entry(("x", 0, 0, 1 << 30, 0, 1, 0)) is None
