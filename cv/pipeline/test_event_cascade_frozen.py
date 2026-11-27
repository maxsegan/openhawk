"""The vendored cascade evidence and prompt modules are the frozen originals."""

import hashlib
import json
import os
from pathlib import Path

import subprocess
from collections import Counter

import pytest

FROZEN = Path(__file__).resolve().parent / "event_cascade_frozen"
REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("TENNIS_DATA_ROOT", "data"))
SOURCES = {
    "fairlib.py": REPO / "cv/experiments/labeller_fair_evidence/fairlib.py",
    "render_evidence.py": REPO / "cv/experiments/labeller_fair_evidence/render_evidence.py",
    "run_label.py": REPO / "cv/experiments/labeller_fair_evidence/run_label.py",
    "guided_procedure.py": REPO / "cv/experiments/labeller_fair_evidence/guided_procedure.py",
    "or_call.py": REPO / "cv/experiments/vlm_labeller_axis/or_call.py",
    "trace.py": DATA / "processed/vlm_event_benchmark_v1/scripts/trace.py",
    "trace_from_track.py": DATA / "processed/vlm_event_benchmark_v1/scripts/trace_from_track.py",
}
# Experiment-only edits per source: labeller-benchmark (8b98ce43, d7b5a814; 2026-10-21) made the
# fair-evidence harness root-configurable and added experiment-only knobs (FAIR_HARD_STOP, cost
# logging) to these two sources, and the footage check (5f30fa7b; 2026-10-27) routed the harness's
# Gemini calls over the Google key; the product keeps the FREEZE v2 logic. Every other change (e.g.
# 776622f3, the OpenRouter key read per request) was made to source and copy alike. So a copy must
# equal its current source with exactly those commits' added lines taken out and removed lines put
# back (compared as line multisets); the other sources are compared as they stand.
EXPERIMENT_ONLY = {
    "fairlib.py": ("8b98ce438", "d7b5a814b"),
    "run_label.py": ("8b98ce438", "d7b5a814b", "5f30fa7b1"),
}


def _source_text(name: str) -> str | None:
    source = SOURCES[name]
    return source.read_text() if source.is_file() else None


def _commit_lines(commit: str, path: str) -> tuple[Counter, Counter]:
    """Lines one commit added to and removed from ``path`` (diff without context)."""
    shown = subprocess.run(
        ["git", "-C", str(REPO), "show", "--format=", "-U0", commit, "--", path],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    added = Counter(
        line[1:] for line in shown if line.startswith("+") and not line.startswith("+++")
    )
    removed = Counter(
        line[1:] for line in shown if line.startswith("-") and not line.startswith("---")
    )
    return added, removed


def _logic(text: str) -> list[str]:
    """Lines other than the import plumbing the copy was allowed to change."""
    return [
        line
        for line in text.splitlines()
        if "sys.path.insert" not in line
        and not line.startswith(("import trace", "from fairlib", "from guided_procedure"))
        and not line.startswith(("from or_call", "from .", "from . import"))
    ]


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_copy_differs_from_its_source_only_in_imports(name):
    text = _source_text(name)
    if text is None:
        pytest.skip(f"source {SOURCES[name]} not present")
    # Signed net change of the experiment-only commits (a later one may remove what an earlier
    # one added), then the copy equals the source with that net change undone.
    net: dict[str, int] = {}
    path = SOURCES[name].relative_to(REPO).as_posix() if name in EXPERIMENT_ONLY else None
    for commit in EXPERIMENT_ONLY.get(name, ()):
        added, removed = _commit_lines(commit, path)
        for line, n in Counter(_logic("\n".join(added.elements()))).items():
            net[line] = net.get(line, 0) + n
        for line, n in Counter(_logic("\n".join(removed.elements()))).items():
            net[line] = net.get(line, 0) - n
    expected = Counter(_logic(text))
    for line, n in net.items():
        expected[line] -= n
    expected = +expected
    if name in EXPERIMENT_ONLY:
        assert Counter(_logic((FROZEN / name).read_text())) == expected
    else:
        assert _logic((FROZEN / name).read_text()) == _logic(text)


RECORDED = DATA / "processed/cascade-mainline-20260927/live_panel_d"


@pytest.mark.skipif(not RECORDED.is_dir(), reason="recorded cascade evidence not present")
def test_rendered_evidence_is_byte_identical_to_the_recorded_run(tmp_path):
    from cv.pipeline import event_cascade_models as models

    row = json.loads((RECORDED / "candidates.json").read_text())["rows"][0]
    recorded = json.loads(
        (RECORDED / "adjudicate/evidence/one/pergrid" / row["clip"] / "manifest.json").read_text()
    )
    old = next(item for item in recorded["nominations"] if item["id"] == row["id"])
    new = models.render(row, tmp_path)
    for fresh, saved in zip(new["images"], old["images"], strict=True):
        assert (
            hashlib.sha256(Path(fresh["path"]).read_bytes()).hexdigest()
            == hashlib.sha256(Path(saved["path"]).read_bytes()).hexdigest()
        )


def test_importing_the_cascade_needs_no_openrouter_key(monkeypatch):
    """The key is read per request from the environment; a missing key never exits the
    importer, and a banned model is refused before any request is built."""
    import importlib
    import urllib.request

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from cv.pipeline.event_cascade_frozen import or_call, run_label

    importlib.reload(or_call)
    importlib.reload(run_label)
    with pytest.raises(RuntimeError):
        or_call.key()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert or_call.key() == "sk-test"

    def no_network(*_, **__):
        raise AssertionError("a request was sent")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    for model in ("anthropic/claude-opus-5.5", "google/gemini-3.8-flash", "openai/gpt-6-astra"):
        with pytest.raises(PermissionError):
            run_label.openrouter(model, [], 100, None, None)
        with pytest.raises(PermissionError):
            or_call.call(model, "prompt", [])
