"""Evaluation-broadcast exclusion for the physics-label training set (public stub).

The research version reads the private evaluation rosters (held-out panels, sealed benchmarks)
to keep every evaluation broadcast out of the event-model training set. Those rosters are not
part of this release, so building a new training set from published matches is not supported
here; the inference path (``cv.pipeline.racket_path``) only uses ``crops._extract_clip``.
"""

from __future__ import annotations


def eligible(matches: list[str]) -> list[str]:
    """Not available in the public release (needs the private evaluation rosters)."""
    raise NotImplementedError(
        "training-set exclusions need the private evaluation rosters; not in this release"
    )
