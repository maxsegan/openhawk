"""Court-surface observation region for court-line extraction in tight broadcast views.

``court.line_mask`` keeps a fixed observation window: it erases the top band (crowd), 6% of the
width at each side (stand margins) and the bottom-left scoreboard corner. A tight or panned
main camera (seen 2026-10-29 in the production court-abstention census: 26 of 48 sampled
abstained attempts) puts the court's sidelines and baseline ends exactly in those side
margins, and the crowd and sponsor boards above the court out-rank the court lines in the
cross-court line family, so no proposal contains the court.

While :func:`active` (set by the tight-view envelope, ``court_topology.TIGHT_VIEW_ENVELOPE``)
the extractor instead observes the court surface: the dominant colours of the lower part of
the picture, closed, its large components, their convex hull, slightly dilated. Crowd, boards
and sky drop out wherever they sit in the frame, and court lines at the frame edges are kept.
The scoreboard corner stays erased. Outside the context nothing changes.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator

import cv2
import numpy as np

_ACTIVE = contextvars.ContextVar("court_surface_region_active", default=False)
# The region of the last picture ``court.line_mask`` extracted while active, so that callers
# asking only for an observation mask of the same shape (topology witnesses) get the same one.
_LAST = contextvars.ContextVar("court_surface_region_last", default=None)

WORK_SIZE = (480, 270)
#: Rows below this share of the height sample the surface colours.
SAMPLE_FROM = 0.40
CLUSTERS = 4
#: Least share of the sampled rows a colour cluster needs to count as surface.
MINIMUM_CLUSTER_SHARE = 0.15
#: Clusters brighter than this (LAB L, 0..255) are paint or glare, not surface.
MAXIMUM_SURFACE_LIGHTNESS = 215
#: LAB distance a pixel may sit from a surface colour.
COLOUR_DISTANCE = 18.0
#: Least component area (share of the picture) kept in the region.
MINIMUM_COMPONENT_SHARE = 0.04


def active() -> bool:
    return _ACTIVE.get()


@contextlib.contextmanager
def observing_surface() -> Iterator[None]:
    """Extract court lines over the court-surface region instead of the fixed window."""
    token = _ACTIVE.set(True)
    last = _LAST.set(None)
    try:
        yield
    finally:
        _LAST.reset(last)
        _ACTIVE.reset(token)


def surface_region(image: np.ndarray) -> np.ndarray:
    """Boolean court-surface region of ``image`` (same height and width)."""
    height, width = image.shape[:2]
    small = cv2.resize(image, WORK_SIZE, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    sample = lab[int(WORK_SIZE[1] * SAMPLE_FROM) :].reshape(-1, 3)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(20261029)
    _, labels, centres = cv2.kmeans(sample, CLUSTERS, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(labels.ravel(), minlength=CLUSTERS) / len(labels)
    region = np.zeros(WORK_SIZE[::-1], np.uint8)
    for index in range(CLUSTERS):
        if share[index] < MINIMUM_CLUSTER_SHARE or centres[index][0] >= MAXIMUM_SURFACE_LIGHTNESS:
            continue
        region |= (np.linalg.norm(lab - centres[index], axis=2) < COLOUR_DISTANCE).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(region)
    kept = np.zeros_like(region)
    for component in range(1, count):
        if stats[component, cv2.CC_STAT_AREA] >= MINIMUM_COMPONENT_SHARE * region.size:
            kept[components == component] = 1
    if kept.any():
        cv2.fillConvexPoly(kept, cv2.convexHull(cv2.findNonZero(kept)), 1)
    kept = cv2.dilate(kept, np.ones((5, 5), np.uint8))
    full = cv2.resize(kept, (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    # The scoreboard corner of ``court.line_mask_observation_mask`` stays erased.
    full[int(height * 0.84) :, : int(width * 0.45)] = False
    return full


def observe(image: np.ndarray) -> np.ndarray:
    """Region for ``image``, remembered for same-shaped observation-mask requests."""
    region = surface_region(image)
    _LAST.set(region)
    return region


def last_region(shape: tuple[int, ...]) -> np.ndarray | None:
    """The remembered region resized to ``shape`` (``None`` before any picture)."""
    region = _LAST.get()
    if region is None:
        return None
    height, width = shape[:2]
    if region.shape == (height, width):
        return region
    return cv2.resize(
        region.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
    ).astype(bool)
