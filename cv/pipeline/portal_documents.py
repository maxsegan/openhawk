"""An attempt's portal documents, as the portal index names them (never found by file name).

``step_portal`` replaces an attempt's first-fit export with its refit, event-beam or stitch
export and rewrites the index entry, but the first fit's ``__component_N`` documents stay on
disk, unindexed (complete-points-stitch census: 234 of 2,490 fresh documents). A reader that
globs ``automatic_s6_<key>__component_*.json`` therefore mixes an obsolete fit into the
published one. Readers resolve documents here instead: the index entry's own ``file`` and the
``file`` of each of its ``component_entries`` (component scenes and split-fallback children).
An attempt without an index entry has no published document.
"""

from __future__ import annotations

import json
from pathlib import Path


def load_index(data: Path) -> dict[str, dict]:
    """``portal/3d/data/index.json`` as key -> entry (empty without an index)."""
    path = Path(data) / "index.json"
    if not path.is_file():
        return {}
    return {p["key"]: p for p in json.loads(path.read_text()).get("points") or [] if p.get("key")}


def entry_paths(data: Path, entry: dict | None) -> tuple[Path | None, list[Path]]:
    """(the entry's own document, its component documents in index order); missing files are
    left out."""
    if not entry:
        return None, []
    data = Path(data)
    main = data / entry["file"] if entry.get("file") else None
    parts = [data / c["file"] for c in entry.get("component_entries") or [] if c.get("file")]
    return (main if main is not None and main.is_file() else None), [
        p for p in parts if p.is_file()
    ]


def attempt_paths(data: Path, key: str, index: dict[str, dict] | None = None) -> list[Path]:
    """Every indexed document of attempt ``key``: its own document first, then components."""
    entries = load_index(data) if index is None else index
    main, parts = entry_paths(data, entries.get(key))
    return ([main] if main is not None else []) + parts
