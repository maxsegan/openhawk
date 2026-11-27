"""Canonical per-point court calibration from automatic line-topology witnesses.

One anchor frame carries the point's court geometry, as before. Each clip is then
registered frame by frame onto that anchor with ``court_topology.transfer_court_homography``
so the camera follows within-point pans instead of freezing on one frame, and
``court_H_per_frame_v1.npz`` carries the resulting per-frame homography, its reliability
and its provenance. Registration fails closed: a frame with no supporting registration
keeps the anchor homography and is marked unreliable, so the artifact is never worse than
the previous point-static behaviour. ``--anchor-mode best_of_n`` scores all ten candidate
frames instead of keeping the first that solves; it is not the default (see
``select_anchor``). When those established candidates all fail, five additional
quantiles are tried before the point abstains.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cv.pipeline import cuda_blocking_sync
from cv.pipeline import court
from cv.pipeline import court_gpu
from cv.pipeline import switch_fallbacks
from cv.pipeline.court_far_baseline_refinement import refine_far_baseline
from cv.pipeline.court_topology import (
    PIPELINE_SURFACE_WITNESS_POLICY,
    SURFACE_WITNESS_OFF,
    REGISTRATION_MASK_POLICIES,
    INTERPOLATED_CAMERA_POLICIES,
    SHADE_LINES_POLICY,
    SHADE_LINES_ROUTE,
    SURFACE_WITNESS_POLICIES,
    ALT_CAMERA_ENVELOPE,
    ALT_CAMERA_POLICY,
    OUTER_COURT_ENVELOPE,
    STANDARD_VIEW_ENVELOPE,
    TIGHT_VIEW_ENVELOPE,
    WIDE_VIEW_ENVELOPE,
    WIDE_VIEW_POLICY,
    _view_envelope,
    broadcast_view_envelope,
    wide_view_witness,
    assess_court_image_support,
    EDGE_CONVENTIONS,
    NO_TOPOLOGY_SOLUTION,
    _standard_broadcast_view,
    court_line_masks,
    court_surface_consistency,
    edge_convention_world_transform,
    solve_court_h_topology_native,
    topology_score,
    transfer_court_homography,
)
from cv.pipeline import camera_continuation, court_band_repair
from cv.pipeline.court_topology_frame_track import interpolate_track_H

ANCHOR_QUANTILES = (0.30, 0.70, 0.50, 0.25, 0.90)
FALLBACK_ANCHOR_QUANTILES = (0.10, 0.20, 0.40, 0.60, 0.80)
MATCH_PRIOR_QUANTILES = tuple(float(value) for value in np.linspace(0.10, 0.90, 9))
MATCH_PRIOR_MAXIMUM_REFERENCES = 24
MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE = 0.92
MATCH_PRIOR_MINIMUM_SUPPORT_FRACTION = 0.55
# The solve scores a candidate by distance from the painted-line mask, so it settles on the
# centre of the paint, and that is what the emitted homography means. Every label set and
# benchmark CSV here *declares* ``itf_outside_edge_v1``, half a published ITF line width
# away: 5 cm at a baseline, 2.5 cm elsewhere. Moving the emitted homography onto that
# declared convention (``court_topology.to_edge_convention``, published widths only) halves
# the near-baseline bias against the agent landmark set but regresses the owner
# ``court_geometry_v1`` benchmark, whose clicks sit nearer the paint centre than its own
# declared convention. The two truth sets therefore disagree about the convention, so the
# artifact keeps the frame it is actually solved in and the transform stays opt-in until the
# owner settles which one the artifact should declare. See SCOREBOARD.md.
ARTIFACT_EDGE_CONVENTION = "paint_centre"
ANCHOR_MODES = ("first_success", "best_of_n", "first_metric_success")
#: A wide- or alternate-camera-envelope anchor that ``court_topology.wide_view_witness``
#: turned away.
WIDE_VIEW_REJECTED = "wide view anchor rejected by the uniqueness and near-line witness"
#: Retry envelopes by name, and the ones each policy runs (in order) for a point every
#: standard pass left without an anchor.
RETRY_ENVELOPES = {
    envelope.name: envelope
    for envelope in (
        WIDE_VIEW_ENVELOPE,
        OUTER_COURT_ENVELOPE,
        ALT_CAMERA_ENVELOPE,
        TIGHT_VIEW_ENVELOPE,
    )
}
POLICY_RETRY_ENVELOPES = {
    WIDE_VIEW_POLICY: (WIDE_VIEW_ENVELOPE,),
    ALT_CAMERA_POLICY: (WIDE_VIEW_ENVELOPE, ALT_CAMERA_ENVELOPE),
}
#: Outer-court retry (``TENNIS_COURT_OFFAXIS_PROPOSALS=on``, default off). For a policy that
#: already retries in other envelopes, a point every one of them left without an anchor before
#: the alternate camera is solved once more under ``OUTER_COURT_ENVELOPE`` (an elevated
#: outer-court camera whose whole court is small in the picture; see its comment). Off, the
#: retry envelopes are exactly ``POLICY_RETRY_ENVELOPES``.
OFFAXIS_PROPOSALS = "TENNIS_COURT_OFFAXIS_PROPOSALS"
#: ``TENNIS_COURT_TIGHT_VIEW=on`` (default off) appends ``TIGHT_VIEW_ENVELOPE`` to a policy's
#: retry envelopes: a point every other envelope left without an anchor is solved once more
#: for a tight or low main camera (``court_topology.TIGHT_VIEW_ENVELOPE``). Points that
#: anchor today keep exactly the same anchor.
TIGHT_VIEW_SWITCH = "TENNIS_COURT_TIGHT_VIEW"


def offaxis_proposals_on() -> bool:
    value = os.environ.get(OFFAXIS_PROPOSALS, "off")
    if value not in ("off", "on"):
        raise ValueError(f"{OFFAXIS_PROPOSALS} must be off or on, not {value!r}")
    return value == "on"


def tight_view_on() -> bool:
    return os.environ.get(TIGHT_VIEW_SWITCH, "off") == "on"


def retry_envelopes_for(surface_witness_policy: str) -> tuple:
    """The retry envelopes ``surface_witness_policy`` runs, in order, under the switches."""
    envelopes = POLICY_RETRY_ENVELOPES.get(surface_witness_policy, ())
    if not envelopes:
        return envelopes
    if offaxis_proposals_on():
        position = envelopes.index(WIDE_VIEW_ENVELOPE) + 1 if WIDE_VIEW_ENVELOPE in envelopes else 0
        envelopes = (*envelopes[:position], OUTER_COURT_ENVELOPE, *envelopes[position:])
    if tight_view_on():
        envelopes = (*envelopes, TIGHT_VIEW_ENVELOPE)
    return envelopes


def envelope_context(name: str):
    """The view envelope an anchor named ``name`` was found in (standard: no change)."""
    if name == STANDARD_VIEW_ENVELOPE.name:
        return nullcontext()
    return broadcast_view_envelope(RETRY_ENVELOPES[name])


DEFAULT_ANCHOR_MODE = "first_success"
DEFAULT_REGISTRATION_STRIDE = 5
# A registered frame further than this many frames from an accepted registration keeps
# the anchor homography and is reported unreliable.
MAXIMUM_RELIABLE_SAMPLE_GAP = 2


@dataclass(frozen=True)
class AnchorSolution:
    """The frame chosen to carry the point's court geometry."""

    index: int
    frame: str
    homography: np.ndarray
    source: str
    topology_score: float
    surface_score: float
    player_score: float | None
    refinement_evidence: dict
    far_evidence: dict
    metric_evidence: dict | None = None
    acceptance_route: str = "strict_surface"
    illumination_surface_score: float | None = None
    view_envelope: str = "standard"

    @property
    def rank(self) -> float:
        # Deliberately the single-median surface score even for an illumination-split
        # acceptance: that route is only reached after every ordinary acceptance has failed
        # for every candidate frame, so ranking it low can never displace an ordinary anchor.
        return (
            0.70 * self.topology_score
            + 0.25 * self.surface_score
            + 0.05 * (self.player_score if self.player_score is not None else 1.0)
        )


#: Line-identity contest (``TENNIS_COURT_IDENTITY_CONTEST=on``, default off). The solver keeps
#: only the ``proposal_pool`` best line pairings by corner support before scoring whole courts,
#: so a court whose corners are hidden (a score graphic over a near-baseline corner) can be
#: dropped while a wrong reading of the same paint survives: Swiatek-Kenin RG 2020 pt0132 put
#: the far baseline on the far service line (topology 0.863) although the true court scores
#: 0.899 and appears with a 384 pool. On, every accepted anchor is solved once more with the
#: expanded pool, and the expanded court replaces it only if it is a different line reading
#: (median landmark move above ``IDENTITY_CONTEST_MINIMUM_MOVE_PX540``) with a higher topology
#: score. A 0.01 margin was tried first: the only readings it kept were two Swiatek-Kenin
#: anchors (margins 0.002 and 0.005) on which the original was the wrong court by eye.
IDENTITY_CONTEST = "TENNIS_COURT_IDENTITY_CONTEST"
IDENTITY_CONTEST_POOL = 384
IDENTITY_CONTEST_MINIMUM_MOVE_PX540 = 6.0
IDENTITY_CONTEST_MINIMUM_MARGIN = 0.0


def identity_contest_on() -> bool:
    value = os.environ.get(IDENTITY_CONTEST, "off")
    if value not in ("off", "on"):
        raise ValueError(f"{IDENTITY_CONTEST} must be off or on, not {value!r}")
    return value == "on"


def _landmark_move_px540(first: np.ndarray, second: np.ndarray, width: int) -> float:
    from cv.pipeline.court_topology import LANDMARKS, _project_court_points

    landmarks = np.asarray(LANDMARKS)
    moved = _project_court_points(first, landmarks) - _project_court_points(second, landmarks)
    return float(np.median(np.linalg.norm(moved, axis=1)) * 960.0 / width)


def _identity_contest(image: np.ndarray, solution, surface_witness_policy: str):
    """The expanded-pool court if it is a different, better-supported line reading."""
    try:
        expanded = solve_court_h_topology_native(
            image,
            surface_witness_policy=surface_witness_policy,
            proposal_pool=IDENTITY_CONTEST_POOL,
        )
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        return solution, {"replaced": False, "reason": "expanded_solve_failed", "error": str(exc)}
    move = _landmark_move_px540(expanded.homography, solution.homography, image.shape[1])
    margin = float(expanded.topology_score) - float(solution.topology_score)
    replaced = (
        move > IDENTITY_CONTEST_MINIMUM_MOVE_PX540 and margin > IDENTITY_CONTEST_MINIMUM_MARGIN
    )
    evidence = {
        "replaced": replaced,
        "pool": IDENTITY_CONTEST_POOL,
        "median_landmark_move_px540": round(move, 3),
        "topology_margin": round(margin, 6),
        "original_topology_score": float(solution.topology_score),
        "expanded_topology_score": float(expanded.topology_score),
        "expanded_source": expanded.source,
        "expanded_homography": np.asarray(expanded.homography).tolist(),
    }
    return (expanded if replaced else solution), evidence


def _solve_anchor_frame(
    index: int,
    frame_path: Path,
    *,
    proposal_pool: int = 48,
    surface_witness_policy: str = SURFACE_WITNESS_OFF,
) -> AnchorSolution | dict:
    image = cv2.imread(str(frame_path))
    if image is None:
        return {"frame": frame_path.name, "error": "unreadable_frame"}
    contest = None
    try:
        solution = solve_court_h_topology_native(
            image,
            surface_witness_policy=surface_witness_policy,
            **({"proposal_pool": proposal_pool} if proposal_pool != 48 else {}),
        )
        if identity_contest_on() and proposal_pool < IDENTITY_CONTEST_POOL:
            solution, contest = _identity_contest(image, solution, surface_witness_policy)
        far_refinement = refine_far_baseline(image, solution.homography)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        return {"frame": frame_path.name, "error": str(exc)}
    far_evidence = far_refinement.evidence
    homography = far_refinement.homography
    wide_evidence = None
    envelope = _view_envelope.get()
    if envelope.name != STANDARD_VIEW_ENVELOPE.name:
        wide_evidence = wide_view_witness(image, homography)
        if (
            not wide_evidence["accepted"]
            and envelope.unrefined_witness_fallback
            and far_evidence["accepted"]
        ):
            unrefined = wide_view_witness(image, solution.homography)
            if unrefined["accepted"]:
                homography = solution.homography
                far_evidence = {
                    **far_evidence,
                    "accepted": False,
                    "reason": "unrefined_witness_fallback",
                    "refined_wide_view_witness": wide_evidence,
                }
                wide_evidence = unrefined
        if not wide_evidence["accepted"]:
            return {
                "frame": frame_path.name,
                "error": WIDE_VIEW_REJECTED,
                "wide_view_witness": wide_evidence,
                "view_envelope": _view_envelope.get().name,
            }
    return AnchorSolution(
        index=index,
        frame=frame_path.name,
        homography=homography,
        source=(
            f"graded_far_refine:{solution.source}" if far_evidence["accepted"] else solution.source
        ),
        topology_score=float(solution.topology_score),
        surface_score=float(solution.surface_score),
        player_score=solution.player_score,
        refinement_evidence={
            **solution.refinement_evidence,
            **({} if wide_evidence is None else {"wide_view_witness": wide_evidence}),
            **({} if contest is None else {"identity_contest": contest}),
        },
        far_evidence=far_evidence,
        acceptance_route=solution.acceptance_route,
        illumination_surface_score=(
            None
            if solution.illumination_surface_score is None
            else float(solution.illumination_surface_score)
        ),
    )


def qualify_metric_anchor(
    anchor: AnchorSolution,
    frame_path: Path,
    *,
    edge_convention: str = ARTIFACT_EDGE_CONVENTION,
) -> dict:
    """Measure the candidate's own native net with ordinary camera defaults."""
    from cv.pipeline.camera_cal import NET_SUPPORT, direct_projection_from_net, measure_point_net

    image = cv2.imread(str(frame_path))
    if image is None:
        return {"reliable": False, "reason": "unreadable_frame"}
    height, width = image.shape[:2]
    convention, _ = edge_convention_world_transform(edge_convention)
    try:
        ground_to_image = np.linalg.inv(convention @ anchor.homography)
        _, reference, observed, focal, source = measure_point_net(
            (0, ground_to_image, str(frame_path), width, height, NET_SUPPORT)
        )
        _, evidence = direct_projection_from_net(
            ground_to_image, observed, focal, w=width, h=height, support=NET_SUPPORT
        )
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        return {"reliable": False, "reason": "calibration_error", "error": str(exc)}
    return {
        **evidence,
        "reference_frame": reference,
        "net_observation_source": source,
        "tape_measurement": "hough_top",
        "net_support": NET_SUPPORT,
        "edge_convention": edge_convention,
    }


def _anchor_pass(
    frames: list[Path],
    indices,
    attempts: list[dict],
    mode: str,
    edge_convention: str,
    *,
    proposal_pool: int = 48,
    surface_witness_policy: str = SURFACE_WITNESS_OFF,
    failures: list[int] | None = None,
) -> AnchorSolution | None:
    """Walk candidate frames in the source-defined order under one solver setting."""
    settings = {}
    if proposal_pool != 48:
        settings["proposal_pool"] = proposal_pool
    if surface_witness_policy != SURFACE_WITNESS_OFF:
        settings["surface_witness_policy"] = surface_witness_policy
    best: AnchorSolution | None = None
    for index in indices:
        outcome = _solve_anchor_frame(index, frames[index], **settings)
        if isinstance(outcome, dict):
            attempts.append({**outcome, **settings})
            if failures is not None and outcome.get("error") == NO_TOPOLOGY_SOLUTION:
                failures.append(index)
            continue
        if mode == "first_metric_success":
            metric = qualify_metric_anchor(outcome, frames[index], edge_convention=edge_convention)
            if not metric["reliable"]:
                attempts.append(
                    {
                        "frame": outcome.frame,
                        "error": "metric_calibration_rejected",
                        "metric": metric,
                        **settings,
                    }
                )
                continue
            outcome = replace(outcome, metric_evidence=metric)
        if best is None or outcome.rank > best.rank:
            best = outcome
        if mode in {"first_success", "first_metric_success"}:
            break
    return best


def select_anchor(
    frames: list[Path],
    mode: str = DEFAULT_ANCHOR_MODE,
    *,
    edge_convention: str = ARTIFACT_EDGE_CONVENTION,
    surface_witness_policy: str = PIPELINE_SURFACE_WITNESS_POLICY,
) -> tuple[AnchorSolution | None, list[dict]]:
    """Choose the frame that carries the point's court geometry.

    ``first_success`` walks the quantiles in order and keeps the first frame that solves;
    ``best_of_n`` solves all ten candidates and keeps the strongest witness.
    ``first_metric_success`` is opt-in: continue the same source-defined order after
    ordinary direct net-camera qualification rejects a topology candidate. It uses the
    camera producer's default singles-stick/hough-top convention, with no fallback promotion.
    ``best_of_n`` scored worse on the untouched transfer cohort (view medians at most 3 px 27/33 against
    31/33) because that truth was clicked on the frame ``first_success`` selects, so it is
    not the default.

    ``surface_witness_policy="illumination_split"`` adds one further pass over the same
    candidate frames in the same order, and only after both established passes have left the
    point with no anchor at all. A point that currently gets an anchor therefore gets exactly
    the same anchor, from the same frame, whatever this policy says.

    ``surface_witness_policy="illumination_split_shade_lines_wide_view"`` runs the
    ``illumination_split_shade_lines`` passes and then, only if they left the point with no
    anchor, the same three passes once more under ``WIDE_VIEW_ENVELOPE``; such an anchor says
    ``view_envelope="wide"``. ``..._wide_view_alt_camera`` then, only if the point still has no
    anchor, runs them once more under ``ALT_CAMERA_ENVELOPE`` (``view_envelope="alt_camera"``).
    """
    if mode not in ANCHOR_MODES:
        raise ValueError(f"unknown anchor mode {mode!r}")
    if surface_witness_policy not in SURFACE_WITNESS_POLICIES:
        raise ValueError(f"unknown surface witness policy {surface_witness_policy!r}")
    retry_envelopes = retry_envelopes_for(surface_witness_policy)
    if retry_envelopes:
        surface_witness_policy = SHADE_LINES_POLICY
    indices = dict.fromkeys(
        round((len(frames) - 1) * quantile)
        for quantile in (*ANCHOR_QUANTILES, *FALLBACK_ANCHOR_QUANTILES)
    )
    attempts: list[dict] = []
    retry_indices: list[int] = []
    # Exhaust the original anchor policy before expanding any rejected proposal beam.
    # This prevents an expanded early frame preempting a later original success.
    best = _anchor_pass(frames, indices, attempts, mode, edge_convention, failures=retry_indices)
    if best is None:
        best = _anchor_pass(
            frames, retry_indices, attempts, mode, edge_convention, proposal_pool=384
        )
    # The illumination witness only ever answers NO_TOPOLOGY_SOLUTION -- a court the surface
    # witness rejected under a sun/shadow split.  ``retry_indices`` holds exactly those frames,
    # so gating on it keeps the extra pass off every other way an anchor can fail: an unreadable
    # frame, a non-broadcast view, or a topology that solved and then failed metric
    # qualification.  Those would otherwise pay for a full second pass that cannot help them.
    if best is None and retry_indices and surface_witness_policy != SURFACE_WITNESS_OFF:
        best = _anchor_pass(
            frames,
            retry_indices,
            attempts,
            mode,
            edge_convention,
            surface_witness_policy=surface_witness_policy,
        )
    for envelope in retry_envelopes:
        if best is not None or not retry_indices:
            break
        envelope_attempts: list[dict] = []
        envelope_failures: list[int] = []
        with broadcast_view_envelope(envelope):
            best = _anchor_pass(
                frames,
                retry_indices,
                envelope_attempts,
                mode,
                edge_convention,
                failures=envelope_failures,
            )
            if best is None:
                best = _anchor_pass(
                    frames,
                    envelope_failures,
                    envelope_attempts,
                    mode,
                    edge_convention,
                    proposal_pool=384,
                )
            if best is None and envelope_failures:
                best = _anchor_pass(
                    frames,
                    envelope_failures,
                    envelope_attempts,
                    mode,
                    edge_convention,
                    surface_witness_policy=surface_witness_policy,
                )
        attempts.extend({**row, "view_envelope": envelope.name} for row in envelope_attempts)
        if best is not None:
            best = replace(best, view_envelope=envelope.name)
    return best, attempts


def _maximum_topology_score(
    image: np.ndarray, homography: np.ndarray, support: tuple | None = None
) -> float:
    """Best painted-line support over both masks; ``support`` = precomputed (masks, distances)."""
    observation_mask = court.line_mask_observation_mask(image.shape, top_fraction=0.12)
    masks, distances = support if support is not None else (court_line_masks(image), None)
    return max(
        topology_score(
            homography,
            mask,
            observation_mask=observation_mask,
            distance=None if distances is None else distances[k],
        )
        for k, (_, mask) in enumerate(masks)
    )


def _maximum_mask_score(masks: tuple[tuple[str, np.ndarray], ...], homography: np.ndarray) -> float:
    return max(topology_score(homography, mask) for _, mask in masks)


def recover_anchor_from_match_prior(
    frames: list[Path],
    point: int,
    references: list[tuple[int, np.ndarray]],
) -> AnchorSolution | None:
    """Recover a static standard view from automatic match geometry and repeated lines.

    A match homography is only a proposal.  Acceptance is based on a stricter version of
    the ordinary target topology witness: at least 0.92 on a nine-frame temporal median
    and on a majority of the sampled real frames.  This rejects cuts, replay cameras and
    aerials even when one frame happens to alias a few painted lines.
    """
    if not frames or not references:
        return None
    indices = list(
        dict.fromkeys(round((len(frames) - 1) * quantile) for quantile in MATCH_PRIOR_QUANTILES)
    )
    samples = [(index, cv2.imread(os.fspath(frames[index]))) for index in indices]
    samples = [(index, image) for index, image in samples if image is not None]
    if len(samples) < 3:
        return None
    shapes = {image.shape for _, image in samples}
    if len(shapes) != 1:
        return None
    consensus = np.median(np.stack([image for _, image in samples]), axis=0).astype(np.uint8)
    consensus_masks = court_line_masks(consensus)
    sample_masks = [(index, image, court_line_masks(image)) for index, image in samples]
    width, height = consensus.shape[1], consensus.shape[0]
    candidates = []
    for reference_point, homography in sorted(references, key=lambda row: abs(row[0] - point))[
        :MATCH_PRIOR_MAXIMUM_REFERENCES
    ]:
        candidate = np.asarray(homography, dtype=float)
        if not np.isfinite(candidate).all() or not _standard_broadcast_view(
            candidate, width, height
        ):
            continue
        consensus_score = _maximum_mask_score(consensus_masks, candidate)
        if consensus_score < MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE:
            continue
        frame_scores = [
            (index, _maximum_mask_score(masks, candidate)) for index, _, masks in sample_masks
        ]
        minimum_support = max(
            3, math.ceil(MATCH_PRIOR_MINIMUM_SUPPORT_FRACTION * len(frame_scores))
        )
        supported = [row for row in frame_scores if row[1] >= MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE]
        if len(supported) < minimum_support:
            continue
        best_index, best_score = max(frame_scores, key=lambda row: row[1])
        candidates.append(
            (
                min(consensus_score, float(np.median([score for _, score in supported]))),
                -abs(reference_point - point),
                reference_point,
                best_index,
                best_score,
                consensus_score,
                len(supported),
                candidate,
            )
        )
    if not candidates:
        return None
    (
        _,
        _,
        reference_point,
        best_index,
        best_score,
        consensus_score,
        support_frames,
        homography,
    ) = max(candidates, key=lambda row: (row[0], row[1]))
    selected_image = next(image for index, image in samples if index == best_index)
    return AnchorSolution(
        index=best_index,
        frame=frames[best_index].name,
        homography=homography,
        source=f"match_prior_consensus:pt{reference_point:04d}",
        topology_score=float(best_score),
        surface_score=float(court_surface_consistency(selected_image, homography)),
        player_score=None,
        refinement_evidence={
            "automatic_match_prior": True,
            "reference_point": reference_point,
            "consensus_topology_score": float(consensus_score),
            "support_frames": support_frames,
            "sampled_frames": len(samples),
            "minimum_topology_score": MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE,
        },
        far_evidence={"accepted": False, "reason": "match_prior_consensus"},
    )


#: Match-consensus recovery (``TENNIS_COURT_MATCH_CONSENSUS=on``, default off). A point every
#: other route left without an anchor is often the main camera under a sun/shadow split: the
#: shade-line mask with an expanded pool proposes the right court, but its topology (about 0.85-
#: 0.91 on Swiatek-Kenin RG 2020) sits under the 0.92 shade-line bar. Such a court is accepted
#: only if at least ``MATCH_CONSENSUS_MINIMUM_AGREEING`` accepted standard anchors of the same
#: match put the court landmarks within ``MATCH_CONSENSUS_MAXIMUM_MEDIAN_PX540`` of it: the main
#: camera barely moves between points, while courts proposed on low end, side and close views
#: agree with none (0 of 26 there; 17 main-camera points recovered, all right by eye).
MATCH_CONSENSUS = "TENNIS_COURT_MATCH_CONSENSUS"
MATCH_CONSENSUS_POOL = 384
MATCH_CONSENSUS_MINIMUM_TOPOLOGY = 0.80
MATCH_CONSENSUS_MINIMUM_AGREEING = 3
MATCH_CONSENSUS_MAXIMUM_MEDIAN_PX540 = 8.0


def match_consensus_on() -> bool:
    value = os.environ.get(MATCH_CONSENSUS, "off")
    if value not in ("off", "on"):
        raise ValueError(f"{MATCH_CONSENSUS} must be off or on, not {value!r}")
    return value == "on"


def recover_anchor_from_match_consensus(
    frames: list[Path],
    point: int,
    references: list[tuple[int, np.ndarray]],
) -> AnchorSolution | None:
    """A shade-line court on the anchor candidate frames that the match's own anchors repeat."""
    from cv.pipeline import resolution as res
    from cv.pipeline.court_topology import (
        LANDMARKS,
        SHADE_LINE_MINIMUM_COVERAGE,
        STRONG_TOPOLOGY_MINIMUM_SURFACE_SCORE,
        _project_court_points,
        court_surface_illumination_consistency,
        court_topology_hypotheses,
        shade_line_coverage,
        shade_line_mask,
    )

    if not frames or len(references) < MATCH_CONSENSUS_MINIMUM_AGREEING:
        return None
    landmarks = np.asarray(LANDMARKS)
    indices = list(
        dict.fromkeys(
            round((len(frames) - 1) * quantile)
            for quantile in (*ANCHOR_QUANTILES, *FALLBACK_ANCHOR_QUANTILES)
        )
    )
    best = None
    for index in indices:
        image = cv2.imread(os.fspath(frames[index]))
        if image is None:
            continue
        width = image.shape[1]
        reference_marks = [
            (reference_point, _project_court_points(np.asarray(h, float), landmarks))
            for reference_point, h in references
        ]
        small = cv2.resize(image, (960, 540), interpolation=cv2.INTER_AREA)
        mask = shade_line_mask(small)
        try:
            hypotheses = court_topology_hypotheses(
                small,
                mask=mask,
                spatially_balanced=True,
                limit=3,
                proposal_pool=MATCH_CONSENSUS_POOL,
            )
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
        for hypothesis in hypotheses:
            if hypothesis.score < MATCH_CONSENSUS_MINIMUM_TOPOLOGY:
                continue
            illumination = court_surface_illumination_consistency(small, hypothesis.homography)
            coverage = shade_line_coverage(hypothesis.homography, mask)
            if illumination < STRONG_TOPOLOGY_MINIMUM_SURFACE_SCORE:
                continue
            if coverage < SHADE_LINE_MINIMUM_COVERAGE:
                continue
            native = res.image_to_world_homography(
                hypothesis.homography,
                res.CANONICAL_SIZE,
                res.FrameSize(image.shape[1], image.shape[0]),
            )
            marks = _project_court_points(native, landmarks)
            distances = sorted(
                (float(np.median(np.linalg.norm(marks - other, axis=1))) * 960.0 / width, ref)
                for ref, other in reference_marks
            )
            agreeing = [d for d in distances if d[0] <= MATCH_CONSENSUS_MAXIMUM_MEDIAN_PX540]
            if len(agreeing) < MATCH_CONSENSUS_MINIMUM_AGREEING:
                continue
            key = (len(agreeing), float(hypothesis.score))
            if best is None or key > best[0]:
                best = (key, index, native, hypothesis.score, illumination, coverage, agreeing)
    if best is None:
        return None
    _, index, native, score, illumination, coverage, agreeing = best
    image = cv2.imread(os.fspath(frames[index]))
    return AnchorSolution(
        index=index,
        frame=frames[index].name,
        homography=native,
        source=f"match_consensus_shade_lines:pt{agreeing[0][1]:04d}",
        topology_score=float(score),
        surface_score=float(court_surface_consistency(image, native)),
        player_score=None,
        refinement_evidence={
            "automatic_match_consensus": True,
            "reference_point": int(agreeing[0][1]),
            "agreeing_references": len(agreeing),
            "nearest_reference_px540": round(agreeing[0][0], 3),
            "shade_topology_score": float(score),
            "illumination_surface_score": float(illumination),
            "shade_line_coverage": float(coverage),
            "pool": MATCH_CONSENSUS_POOL,
        },
        far_evidence={"accepted": False, "reason": "match_consensus"},
        acceptance_route="match_consensus_shade_lines",
        illumination_surface_score=float(illumination),
    )


def _image_support(image: np.ndarray, homography: np.ndarray) -> float:
    witness = assess_court_image_support(image, homography, minimum_target_score=1.1)
    return max((witness.get("target_support") or {"none": 0.0}).values())


def contest_weak_anchor(
    clip: Path,
    row: dict,
    references: list[tuple[int, np.ndarray, Path]],
    *,
    registration_mask: str,
) -> AnchorSolution | None:
    """A strong main-camera anchor of the same match, transferred onto a weak anchor's frame.

    Step 2 of the band repair policy (``court_band_repair``, ``TENNIS_COURT_BAND_REPAIR=on``):
    a point can keep a direct anchor that reads the paint one zone off (far baseline on the far
    service line) with a weak topology score; every frame-track sample then fails target
    support, the whole point becomes a held static fallback and the clip-level re-assignment
    has no registered frame to score. A close-up or other shot registers to no main-camera
    reference, so it keeps its anchor.
    """
    from cv.pipeline.court_topology import LANDMARKS, _project_court_points

    policy = court_band_repair
    frames = sorted(clip.glob("f_*.jpg"))
    names = [frame.name for frame in frames]
    if row.get("frame") not in names:
        return None
    index = names.index(row["frame"])
    image = cv2.imread(os.fspath(frames[index]))
    if image is None:
        return None
    point = int(row["point"])
    landmarks = np.asarray(LANDMARKS)
    accepted = []
    for reference_point, homography, reference_path in sorted(
        references, key=lambda item: abs(item[0] - point)
    )[: policy.ANCHOR_CONTEST_MAXIMUM_REFERENCES]:
        reference = cv2.imread(os.fspath(reference_path))
        if reference is None or reference.shape != image.shape:
            continue
        try:
            candidate, evidence = transfer_court_homography(
                image,
                reference,
                homography,
                minimum_target_score=MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE,
                minimum_relaxed_target_score=MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE,
                registration_mask=registration_mask,
            )
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
        accepted.append(
            (
                float(evidence["target_topology_score"]),
                reference_point,
                candidate,
                evidence,
                _project_court_points(candidate, landmarks),
            )
        )
    if not accepted:
        return None
    width = image.shape[1]
    paint = policy.paint_criterion()
    best = None
    for score, reference_point, candidate, evidence, marks in accepted:
        agreeing = [
            other_point
            for _, other_point, _, _, other in accepted
            if float(np.median(np.linalg.norm(marks - other, axis=1))) * 960.0 / width
            <= policy.ANCHOR_CONTEST_MAXIMUM_MEDIAN_PX540
        ]
        if len(agreeing) < policy.ANCHOR_CONTEST_MINIMUM_AGREEING:
            continue
        cost = policy.paint_cost(image, candidate)[0] if paint else 0.0
        # ``paint``: the agreeing transfer closest to the paint (support breaks ties).
        rank = (-cost, score) if paint else (score,)
        if best is None or rank > best[0]:
            best = (rank, score, reference_point, candidate, evidence, agreeing, cost)
    if best is None:
        return None
    _, score, reference_point, candidate, evidence, agreeing, cost = best
    own = None
    weak = row.get("_native_homography")
    if weak is not None and np.isfinite(weak).all():
        own = _image_support(image, weak)
    paint_evidence = {}
    if own is not None and score < own + policy.ANCHOR_CONTEST_MINIMUM_MARGIN:
        if not paint:
            return None
        own_cost = policy.paint_cost(image, weak)[0]
        paint_evidence = {
            "contested_paint_cost_px": round(own_cost, 1),
            "replacement_paint_cost_px": round(cost, 1),
        }
        if score < own or cost > own_cost - policy.PAINT_MINIMUM_GAIN_PX:
            return None
    return AnchorSolution(
        index=index,
        frame=frames[index].name,
        homography=candidate,
        source=f"match_anchor_contest:pt{reference_point:04d}",
        topology_score=score,
        surface_score=float(court_surface_consistency(image, candidate)),
        player_score=None,
        refinement_evidence={
            "automatic_match_anchor_contest": True,
            "reference_point": int(reference_point),
            "agreeing_references": [int(p) for p in agreeing],
            "contested_topology_score": row.get("topology_score"),
            "contested_source": row.get("source"),
            "contested_own_support": own,
            "contested_band_repaired": policy.repaired(row),
            **({"accepted_on": "paint", **paint_evidence} if paint_evidence else {}),
            "registration": evidence,
        },
        far_evidence={"accepted": False, "reason": "match_anchor_contest"},
        acceptance_route="match_anchor_contest",
    )


def contest_weak_anchors(
    results: list[tuple[int, dict, np.ndarray, dict]],
    clip_dir: Path,
    *,
    edge_convention: str,
    registration_mask: str,
    calibrate,
) -> tuple[list[tuple[int, dict, np.ndarray, dict]], int]:
    """Step 2 of the band repair policy over a match's first-pass results.

    ``calibrate(clip, point, anchor, attempts, fallback_ancestry)`` re-calibrates a point from
    its replacement anchor (so step 1 runs on the new track). A weak anchor is contested exactly
    as committed in c4bec367: against its own anchor reading, even where step 1 re-assigned the
    clip, and a replacement takes precedence over that re-assignment. On development the two
    agree within 8 px540 on 447 of 450 clips both change; where they disagreed (7 clips, 3 L2
    development + 4 Hawk-Eye matches) the main-camera reading was on the paint by eye and the
    re-assignment was not. A clip step 1 re-assigned is never a reference: its anchor's own
    reading was refused.
    """
    policy = court_band_repair
    convention, _ = edge_convention_world_transform(edge_convention)

    def standard_direct(row: dict, homography: np.ndarray) -> bool:
        return (
            row["status"] == "direct"
            and np.isfinite(homography).all()
            and row.get("view_envelope", STANDARD_VIEW_ENVELOPE.name) == STANDARD_VIEW_ENVELOPE.name
        )

    strong = [
        (
            point,
            np.linalg.inv(convention) @ homography,
            clip_dir / f"pt{point:04d}" / row["frame"],
        )
        for point, row, homography, _ in results
        if standard_direct(row, homography)
        and not policy.repaired(row)
        and float(row.get("topology_score") or 0.0) >= policy.ANCHOR_CONTEST_STRONG
    ]
    contested = []
    replaced = 0
    for point, row, homography, track in results:
        if (
            not standard_direct(row, homography)
            or float(row.get("topology_score") or 0.0) >= policy.contest_below()
        ):
            contested.append((point, row, homography, track))
            continue
        clip = clip_dir / f"pt{point:04d}"
        own = np.linalg.inv(convention) @ homography
        if policy.repaired(row):
            # The anchor's own reading, before step 1's court re-assignment ``A @ H``.
            own = np.linalg.inv(np.asarray(row["band_repair"]["remap"], dtype=float)) @ own
        anchor = contest_weak_anchor(
            clip,
            {**row, "_native_homography": own},
            [item for item in strong if item[0] != point],
            registration_mask=registration_mask,
        )
        if anchor is None:
            contested.append((point, row, homography, track))
            continue
        replaced += 1
        contested.append(
            calibrate(
                clip,
                point,
                anchor,
                [
                    *row.get("anchor_failures", []),
                    {
                        "frame": row.get("frame"),
                        "error": "match_anchor_contest_replaced",
                        "topology_score": row.get("topology_score"),
                        "source": row.get("source"),
                    },
                ],
                [
                    {
                        "source": "automatic_match_anchor_contest",
                        "reference_point": int(anchor.refinement_evidence["reference_point"]),
                    }
                ],
            )
        )
    return contested, replaced


def recover_anchor_from_registered_match_prior(
    frames: list[Path],
    point: int,
    references: list[tuple[int, np.ndarray, Path]],
    *,
    edge_convention: str = ARTIFACT_EDGE_CONVENTION,
    attempts: list[dict] | None = None,
) -> AnchorSolution | None:
    """Register automatic standard-view anchors, retaining the strong prior witnesses.

    Reference homographies use native image pixels and nominal court coordinates, as
    ``AnchorSolution`` does. Registration only proposes geometry: the unchanged match-prior
    median/majority checks must accept it, followed by its own native net-camera check.
    Only original direct anchors belong in ``references``; recoveries never seed others.
    """
    if not frames or not references:
        return None
    indices = dict.fromkeys(
        round((len(frames) - 1) * quantile) for quantile in MATCH_PRIOR_QUANTILES
    )
    images = [cv2.imread(os.fspath(frames[index])) for index in indices]
    images = [image for image in images if image is not None]
    if len(images) < 3 or len({image.shape for image in images}) != 1:
        return None
    consensus = np.median(np.stack(images), axis=0).astype(np.uint8)
    candidates = []
    evidence_by_point = {}
    for reference_point, homography, reference_path in sorted(
        references, key=lambda row: abs(row[0] - point)
    )[:MATCH_PRIOR_MAXIMUM_REFERENCES]:
        reference = cv2.imread(os.fspath(reference_path))
        if reference is None or reference.shape != consensus.shape:
            continue
        try:
            candidate, evidence = transfer_court_homography(
                consensus,
                reference,
                homography,
                minimum_target_score=MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE,
                minimum_relaxed_target_score=MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE,
                registration_mask="court_observation",
            )
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
        candidates.append((reference_point, candidate))
        evidence_by_point[reference_point] = {
            "reference_frame": reference_path.name,
            "registration": evidence,
        }
    while candidates:
        anchor = recover_anchor_from_match_prior(frames, point, candidates)
        if anchor is None:
            return None
        reference_point = int(anchor.refinement_evidence["reference_point"])
        metric = qualify_metric_anchor(
            anchor, frames[anchor.index], edge_convention=edge_convention
        )
        if metric["reliable"]:
            return replace(
                anchor,
                source=f"registered_match_prior_consensus:pt{reference_point:04d}",
                refinement_evidence={
                    **anchor.refinement_evidence,
                    "registered_match_prior": True,
                    **evidence_by_point[reference_point],
                },
                metric_evidence=metric,
            )
        if attempts is not None:
            attempts.append(
                {
                    "frame": anchor.frame,
                    "reference_point": reference_point,
                    "error": "registered_match_prior_metric_rejected",
                    "metric": metric,
                }
            )
        candidates = [row for row in candidates if row[0] != reference_point]
    return None


#: ``TENNIS_COURT_SUPPORT=gpu``: read frames in chunks and compute their painted-line masks and
#: distance transforms on the GPU in one batch (``cv.experiments.gpu_court.torch_masks``).
#: Masks are byte-identical, distances within ~1e-5 px. Default ``cpu``. Out-of-memory is retried
#: on the GPU; any other GPU error sends the whole match's court step to the CPU (``court_gpu``).
SUPPORT_BACKEND = "TENNIS_COURT_SUPPORT"
SUPPORT_CHUNK = 16


#: ``TENNIS_COURT_DECODE=nvjpeg``: decode those chunks with nvJPEG plus libjpeg-turbo's own
#: upsampling and colour conversion on the GPU (``cv.experiments.gpu_decode.gpu_jpeg``). The
#: pictures are byte-identical to ``cv2.imread``, and any picture it cannot reproduce falls back
#: to cv2. Default ``cv2``.
DECODE_BACKEND = "TENNIS_COURT_DECODE"
_DECODER: list = []


def _read_chunk(paths: list[Path]) -> list:
    if os.environ.get(DECODE_BACKEND, "cv2") == "nvjpeg":
        if not _DECODER:
            try:
                from cv.experiments.gpu_decode import gpu_jpeg

                device = int(os.environ.get("TENNIS_COURT_SIFT_DEVICE", "0"))
                _DECODER.append(gpu_jpeg.open_decoder(device))
                if _DECODER[0] is None:
                    switch_fallbacks.record(
                        DECODE_BACKEND, "nvjpeg_unavailable", f"no nvJPEG decoder on cuda:{device}"
                    )
            except ImportError as error:
                _DECODER.append(None)
                switch_fallbacks.record(
                    DECODE_BACKEND, "module_missing", switch_fallbacks.error_text(error)
                )
        if _DECODER[0] is not None:
            try:
                return court_gpu.retry_on_oom(
                    DECODE_BACKEND,
                    lambda: list(_DECODER[0].decode_paths([str(path) for path in paths])),
                )
            except (OSError, RuntimeError, ValueError) as error:  # same pictures from cv2
                switch_fallbacks.record(
                    DECODE_BACKEND, "decode_failed", switch_fallbacks.error_text(error)
                )
    return [cv2.imread(str(path)) for path in paths]


def _frames_with_support(frames: list[Path], indices: list[int]):
    """Yield ``(index, image, support)`` in order; ``support`` is None on the CPU path."""
    if os.environ.get(SUPPORT_BACKEND, "cpu") != "gpu":
        for start in range(0, len(indices), SUPPORT_CHUNK):
            chunk = indices[start : start + SUPPORT_CHUNK]
            images = _read_chunk([frames[index] for index in chunk])
            for index, image in zip(chunk, images, strict=True):
                yield index, image, None
        return
    for start in range(0, len(indices), SUPPORT_CHUNK):
        chunk = indices[start : start + SUPPORT_CHUNK]
        images = _read_chunk([frames[index] for index in chunk])
        readable = [k for k, image in enumerate(images) if image is not None]
        supports: list = [None] * len(chunk)
        try:
            from cv.experiments.gpu_court import torch_masks

            computed = court_gpu.retry_on_oom(
                SUPPORT_BACKEND,
                lambda: torch_masks.frame_support([images[k] for k in readable]),
            )
            for k, value in zip(readable, computed, strict=True):
                supports[k] = value
        except court_gpu.CourtGpuUnavailable:
            raise
        except (
            ImportError,
            RuntimeError,
            ValueError,
            OSError,
            subprocess.SubprocessError,
        ) as error:
            # OSError/SubprocessError: no prebuilt chamfer kernel and no nvcc (boxes).
            raise court_gpu.CourtGpuUnavailable(
                SUPPORT_BACKEND, "gpu_support_unavailable", switch_fallbacks.error_text(error)
            ) from error
        yield from zip(chunk, images, supports, strict=True)


def register_clip(
    frames: list[Path],
    anchor: AnchorSolution,
    stride: int,
    *,
    registration_mask: str = "off",
    interpolated_camera_policy: str = "off",
) -> tuple[dict[int, np.ndarray], dict[int, bool], dict[int, str], dict]:
    """Register samples and interpolate only across gaps with no rejected sample."""
    if registration_mask not in REGISTRATION_MASK_POLICIES:
        raise ValueError(f"unknown court registration mask {registration_mask!r}")
    if interpolated_camera_policy not in INTERPOLATED_CAMERA_POLICIES:
        raise ValueError(f"unknown interpolated camera policy {interpolated_camera_policy!r}")
    sample_indices = sorted(
        {0, len(frames) - 1, anchor.index, *range(0, len(frames), max(1, stride))}
    )
    anchor_image = cv2.imread(str(frames[anchor.index]))
    accepted_indices: list[int] = []
    accepted_homographies: list[np.ndarray] = []
    accepted_sources: list[str] = []
    inlier_ratios: list[float] = []
    target_scores: list[float] = []
    failures = 0
    failed_indices: list[int] = []
    # Per-sample witnesses. A registered frame's own line support is the only label-free
    # evidence that its camera still fits that picture, so it is retained rather than
    # collapsed into a median.
    sample_evidence: dict[int, dict] = {}
    loaded = _frames_with_support(frames, [i for i in sample_indices if i != anchor.index])
    for index in sample_indices:
        if index == anchor.index:
            accepted_indices.append(index)
            accepted_homographies.append(anchor.homography)
            accepted_sources.append("registered")
            inlier_ratios.append(1.0)
            target_scores.append(anchor.topology_score)
            continue
        _, image, support = next(loaded)
        if image is None:
            failures += 1
            failed_indices.append(index)
            sample_evidence[index] = {"status": "held", "reason": "unreadable_frame"}
            continue
        try:
            homography, evidence = transfer_court_homography(
                image,
                anchor_image,
                anchor.homography,
                **({"registration_mask": registration_mask} if registration_mask != "off" else {}),
                **({"support": support} if support is not None else {}),
            )
        except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
            failures += 1
            failed_indices.append(index)
            sample_evidence[index] = {"status": "held", "reason": str(exc)}
            continue
        accepted_indices.append(index)
        accepted_homographies.append(homography)
        # Feature selection does not change the registered-camera lineage contract.
        # The source mask is recorded in sample evidence and the producer policy.
        accepted_sources.append("registered")
        inlier_ratios.append(float(evidence["inlier_ratio"]))
        target_scores.append(float(evidence["target_topology_score"]))
        sample_evidence[index] = {
            "status": "registered",
            "inlier_ratio": round(float(evidence["inlier_ratio"]), 4),
            "target_topology_score": round(float(evidence["target_topology_score"]), 4),
            "target_support_mask": evidence.get("target_support_mask", "standard"),
            **(
                {
                    key: evidence[key]
                    for key in (
                        "registration_feature_mask",
                        "registration_mask_top_fraction",
                        "original_transfer_failure",
                        "matches",
                        "inliers",
                    )
                    if key in evidence
                }
                if evidence.get("registration_feature_mask")
                else {}
            ),
        }
    # Texture registration is brittle on compression, sun/shadow changes and players.
    # Propose the current track (or the static rig view when only the anchor exists), but
    # accept a failed sample only when its own line mask clears the stricter 0.92 witness.
    line_model_recoveries = 0
    for index, image, support in _frames_with_support(frames, failed_indices):
        if image is None:
            continue
        accepted_order = np.argsort(accepted_indices)
        registered = np.asarray(accepted_indices, dtype=np.int32)[accepted_order]
        registered_h = np.stack([accepted_homographies[i] for i in accepted_order])
        candidate = (
            interpolate_track_H(registered, registered_h, index)
            if len(registered) > 1
            else anchor.homography
        )
        if not _standard_broadcast_view(candidate, image.shape[1], image.shape[0]):
            continue
        score = (
            _maximum_topology_score(image, candidate, support)
            if support is not None
            else _maximum_topology_score(image, candidate)
        )
        if score < MATCH_PRIOR_MINIMUM_TOPOLOGY_SCORE:
            continue
        accepted_indices.append(index)
        accepted_homographies.append(candidate)
        accepted_sources.append("line_model_registered")
        inlier_ratios.append(0.0)
        target_scores.append(score)
        sample_evidence[index] = {
            "status": "line_model_registered",
            "inlier_ratio": 0.0,
            "target_topology_score": round(float(score), 4),
            "target_support_mask": "maximum_of_court_line_masks",
            "held_reason": sample_evidence.get(index, {}).get("reason"),
        }
        line_model_recoveries += 1
    order = np.argsort(accepted_indices)
    sampled = np.asarray(accepted_indices, dtype=np.int32)[order]
    sampled_homographies = np.stack([accepted_homographies[i] for i in order])
    sampled_sources = np.asarray(accepted_sources, dtype=str)[order]
    unsupported = sorted(set(failed_indices) - set(accepted_indices))
    # A failed sample is counter-evidence, not an unobserved gap. A close-up or
    # unreadable picture between valid court views must not become "reliable"
    # merely because the neighbouring transforms can be interpolated numerically.
    blocked_intervals = [
        (int(left), int(right))
        for left, right in zip(sampled, sampled[1:])
        if any(left < failed < right for failed in unsupported)
    ]
    per_frame: dict[int, np.ndarray] = {}
    reliable: dict[int, bool] = {}
    source: dict[int, str] = {}
    for index in range(len(frames)):
        gap = int(np.min(np.abs(sampled - index)))
        blocked_gap = any(left < index < right for left, right in blocked_intervals)
        if gap == 0:
            nearest = int(np.argmin(np.abs(sampled - index)))
            per_frame[index] = sampled_homographies[nearest]
            reliable[index] = True
            source[index] = str(sampled_sources[nearest])
        elif (
            sampled[0] < index < sampled[-1]
            and gap <= max(1, stride) * MAXIMUM_RELIABLE_SAMPLE_GAP
            and len(sampled) > 1
            and not blocked_gap
        ):
            per_frame[index] = interpolate_track_H(sampled, sampled_homographies, index)
            reliable[index] = True
            source[index] = "registered_interpolated"
        else:
            per_frame[index] = anchor.homography
            reliable[index] = False
            source[index] = (
                "registration_gap_abstention" if blocked_gap else "anchor_static_fallback"
            )
    interpolation_validation = None
    if interpolated_camera_policy == "qualify_retry":
        interpolation_validation = qualify_interpolated_cameras(
            frames, anchor, anchor_image, per_frame, reliable, source
        )
    evidence = {
        "registration_mask": registration_mask,
        "interpolated_camera_policy": interpolated_camera_policy,
        **(
            {"interpolation_validation": interpolation_validation}
            if interpolation_validation is not None
            else {}
        ),
        "stride": stride,
        "sampled": len(sample_indices),
        "registered": len(sampled),
        "registration_failures": failures,
        "line_model_recoveries": line_model_recoveries,
        "unsupported_sample_frames": [frames[index].name for index in unsupported],
        "blocked_interpolation_intervals": len(blocked_intervals),
        "reliable_frames": int(sum(reliable.values())),
        "frames": len(frames),
        "median_inlier_ratio": round(float(np.median(inlier_ratios)), 4),
        "median_target_topology_score": round(float(np.median(target_scores)), 4),
        "samples": {int(index): row for index, row in sorted(sample_evidence.items())},
    }
    return per_frame, reliable, source, evidence


def qualify_interpolated_cameras(
    frames: list[Path],
    anchor: AnchorSolution,
    anchor_image: np.ndarray,
    per_frame: dict[int, np.ndarray],
    reliable: dict[int, bool],
    source: dict[int, str],
) -> dict:
    """Qualify each original interpolation independently on its native picture.

    Retries use the original point anchor and do not become interpolation anchors.
    Failed source witnesses must not retain the recoverable interpolated lineage.
    """
    rows = {}
    counts = {"checked": 0, "passed": 0, "retried": 0, "recovered": 0, "held": 0}
    todo = [
        index
        for index in range(len(frames))
        if source[index] == "registered_interpolated" and reliable[index]
    ]
    for index, image, support in _frames_with_support(frames, todo):
        counts["checked"] += 1
        row = {"frame": frames[index].name, "origin": "interpolated", "anchor_frame": anchor.frame}
        if image is None:
            witness = {"accepted": False, "reason": "unreadable_frame"}
        else:
            try:
                witness = assess_court_image_support(
                    image, per_frame[index], **({"support": support} if support else {})
                )
            except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                witness = {"accepted": False, "reason": str(exc)}
        row["interpolation_witness"] = witness
        if witness["accepted"]:
            row["status"] = "passed_interpolation"
            counts["passed"] += 1
        else:
            # A held own-picture witness must survive camera expansion. Keeping the
            # registered_interpolated tag would allow legacy algebraic rehabilitation.
            reliable[index] = False
            source[index] = "interpolation_evidence_hold"
            row["status"] = "held"
            if image is not None and anchor_image is not None:
                counts["retried"] += 1
                try:
                    homography, evidence = transfer_court_homography(
                        image,
                        anchor_image,
                        anchor.homography,
                        registration_mask="court_observation",
                        **({"support": support} if support else {}),
                    )
                except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
                    row["retry"] = {"accepted": False, "reason": str(exc)}
                else:
                    per_frame[index] = homography
                    reliable[index] = True
                    source[index] = "registered"
                    row.update(status="registered_retry", origin="interpolation_retry")
                    row["retry"] = {"accepted": True, **evidence}
                    counts["recovered"] += 1
            if not reliable[index]:
                counts["held"] += 1
        rows[index] = row
    return {**counts, "retry_policy": "same_original_anchor_court_observation", "frames": rows}


def _clip_fps(clip: Path, default: float = 50.0) -> float:
    """Native fps from the frames' coordinate manifest next to the clip directory, if any."""
    manifest = clip.parent.parent / f"{clip.parent.name}.coordinates.json"
    try:
        return float(json.loads(manifest.read_text())["fps"])
    except (OSError, ValueError, KeyError, TypeError):
        return default


def _calibrated_result(
    clip: Path, point: int, anchor: AnchorSolution, **options
) -> tuple[int, dict, np.ndarray, dict]:
    """Calibrate the point from its anchor, under the view envelope the anchor was found in."""
    if anchor.view_envelope == STANDARD_VIEW_ENVELOPE.name:
        return _calibrated_result_in_view(clip, point, anchor, **options)
    with envelope_context(anchor.view_envelope):
        result = _calibrated_result_in_view(clip, point, anchor, **options)
    result[1]["view_envelope"] = anchor.view_envelope
    return result


def _calibrated_result_in_view(
    clip: Path,
    point: int,
    anchor: AnchorSolution,
    *,
    stride: int,
    frame_track: bool,
    anchor_mode: str,
    attempts: list[dict],
    fallback_ancestry: list,
    edge_convention: str = ARTIFACT_EDGE_CONVENTION,
    registration_mask: str = "off",
    interpolated_camera_policy: str = "off",
) -> tuple[int, dict, np.ndarray, dict]:
    frames = sorted(clip.glob("f_*.jpg"))
    convention, convention_evidence = edge_convention_world_transform(edge_convention)
    row = {
        "point": point,
        "status": "direct",
        "frame": anchor.frame,
        "source": anchor.source,
        "topology_score": anchor.topology_score,
        "surface_score": anchor.surface_score,
        "acceptance_route": anchor.acceptance_route,
        "illumination_surface_score": anchor.illumination_surface_score,
        "player_score": anchor.player_score,
        "visible_edge_refinement": anchor.refinement_evidence,
        "graded_band_climb": anchor.far_evidence,
        "anchor_mode": anchor_mode,
        "anchor_failures": attempts,
        "frame_scope": [anchor.frame],
        "fallback_ancestry": fallback_ancestry,
        "edge_convention": convention_evidence,
    }
    if anchor.metric_evidence is not None:
        row["metric_anchor_qualification"] = anchor.metric_evidence
    track: dict = {}
    if frame_track:
        per_frame, reliable, source, evidence = register_clip(
            frames,
            anchor,
            stride,
            registration_mask=registration_mask,
            interpolated_camera_policy=interpolated_camera_policy,
        )
        if court_band_repair.enabled():
            # Band repair step 1: a band-shifted anchor maps the whole clip a line band off;
            # re-register the clip from the re-assigned anchor so the witness re-qualifies
            # every frame against it.
            repair = court_band_repair.decide_track(frames, per_frame, reliable, source)
            row["band_repair"] = {k: v for k, v in repair.items() if k != "remap"}
            if repair["decision"] == "repair":
                anchor = replace(anchor, homography=np.asarray(repair["remap"]) @ anchor.homography)
                row["band_repair"]["remap"] = repair["remap"]
                per_frame, reliable, source, evidence = register_clip(
                    frames,
                    anchor,
                    stride,
                    registration_mask=registration_mask,
                    interpolated_camera_policy=interpolated_camera_policy,
                )
        if camera_continuation.enabled():
            row["camera_continuation"] = camera_continuation.continue_track(
                frames, per_frame, reliable, source, fps=_clip_fps(clip)
            )
        row["frame_scope"] = "frame_track"
        row["frame_track"] = evidence
        track = {
            "frames": np.asarray(
                [int(path.stem.removeprefix("f_")) for path in frames], dtype=np.int32
            ),
            "H": np.stack([convention @ per_frame[index] for index in range(len(frames))]),
            "reliable": np.asarray([reliable[index] for index in range(len(frames))], dtype=bool),
            "source": np.asarray([source[index] for index in range(len(frames))], dtype=str),
        }
    return point, row, convention @ anchor.homography, track


def calibrate_clip(
    clip: Path,
    *,
    stride: int = DEFAULT_REGISTRATION_STRIDE,
    frame_track: bool = True,
    anchor_mode: str = DEFAULT_ANCHOR_MODE,
    edge_convention: str = ARTIFACT_EDGE_CONVENTION,
    registration_mask: str = "off",
    interpolated_camera_policy: str = "off",
    surface_witness_policy: str = PIPELINE_SURFACE_WITNESS_POLICY,
) -> tuple[int, dict, np.ndarray, dict] | None:
    frames = sorted(clip.glob("f_*.jpg"))
    if not frames:
        return None
    point = int(clip.name[2:])
    anchor, attempts = select_anchor(
        frames,
        anchor_mode,
        surface_witness_policy=surface_witness_policy,
        **({"edge_convention": edge_convention} if anchor_mode == "first_metric_success" else {}),
    )
    if anchor is None:
        return (
            point,
            {
                "point": point,
                "status": "abstained",
                "attempts": attempts,
                "fallback_ancestry": [],
            },
            np.full((3, 3), np.nan, dtype=float),
            {},
        )
    return _calibrated_result(
        clip,
        point,
        anchor,
        stride=stride,
        frame_track=frame_track,
        anchor_mode=anchor_mode,
        attempts=attempts,
        fallback_ancestry=[],
        edge_convention=edge_convention,
        registration_mask=registration_mask,
        interpolated_camera_policy=interpolated_camera_policy,
    )


def _limit_worker_threads(environment: dict[str, str] | None = None) -> None:
    """One OpenCV thread per pool worker, with the step's court switches.

    Each worker already has a whole clip to itself, so OpenCV's default of one thread per
    core multiplies the pool by the core count and the machine thrashes. GPU waits of the
    optional GPU court paths sleep instead of spinning (``TENNIS_CUDA_BLOCKING_SYNC=1``).
    ``environment`` carries the switches explicitly: forkserver workers do not see later
    changes to the parent's ``os.environ`` (the whole-match CPU rerun).
    """
    os.environ.update(environment or {})
    cv2.setNumThreads(1)
    cuda_blocking_sync.enable()


#: Court workers start from a fresh forkserver, never by fork(): a child forked after the parent
#: initialised CUDA (``cuda_blocking_sync.enable`` in ``main``) cannot initialise it again
#: (cuInit returns 3), which sent every GPU court call on the 5090 (Python 3.12, default fork)
#: to the CPU. Python 3.14 here already defaulted to forkserver.
WORKER_START_METHOD = "forkserver"


def _court_switches() -> dict[str, str]:
    return {
        name: os.environ[name]
        for name in (
            *court_gpu.CPU_SWITCHES,
            court_gpu.DEVICE,
            OFFAXIS_PROPOSALS,
            court_band_repair.SWITCH,
            camera_continuation.SWITCH,
            TIGHT_VIEW_SWITCH,
        )
        if name in os.environ
    }


def calibrate_points(
    out_dir: Path,
    frames_dir: str,
    jobs: int = 4,
    *,
    stride: int = DEFAULT_REGISTRATION_STRIDE,
    frame_track: bool = True,
    anchor_mode: str = DEFAULT_ANCHOR_MODE,
    edge_convention: str = ARTIFACT_EDGE_CONVENTION,
    registration_mask: str = "off",
    interpolated_camera_policy: str = "off",
    surface_witness_policy: str = PIPELINE_SURFACE_WITNESS_POLICY,
    registered_match_prior: bool = False,
) -> dict:
    """Calibrate every clip; with the court GPU package on, all on the GPU or all on the CPU.

    A GPU failure that waiting and retrying cannot clear (``court_gpu.CourtGpuUnavailable``,
    in any worker or in this process) discards the GPU attempt and reruns the whole step with
    ``court_gpu.CPU_SWITCHES``, recorded once per switch as ``whole_match_cpu``.
    """
    options = dict(
        stride=stride,
        frame_track=frame_track,
        anchor_mode=anchor_mode,
        edge_convention=edge_convention,
        registration_mask=registration_mask,
        interpolated_camera_policy=interpolated_camera_policy,
        surface_witness_policy=surface_witness_policy,
        registered_match_prior=registered_match_prior,
    )
    if not court_gpu.on():
        return _calibrate_points(out_dir, frames_dir, jobs, court_path="cpu", **options)
    workers = court_gpu.gpu_workers(jobs, court_gpu.card_total_gb())
    if workers < jobs:
        print(f"court GPU: {workers} workers instead of {jobs} (card memory)", flush=True)
    try:
        return _calibrate_points(out_dir, frames_dir, workers, court_path="gpu", **options)
    except court_gpu.CourtGpuUnavailable as failure:
        reason = f"court step rerun on the CPU for the whole match after {failure}"
        for switch, value in court_gpu.CPU_SWITCHES.items():
            if os.environ.get(switch, value) != value:
                switch_fallbacks.record(switch, "whole_match_cpu", reason, where="court_geometry")
        os.environ.update(court_gpu.CPU_SWITCHES)
        return _calibrate_points(
            out_dir,
            frames_dir,
            jobs,
            court_path="cpu_fallback",
            court_fallback={
                "switch": failure.switch,
                "kind": failure.kind,
                "detail": failure.detail,
            },
            **options,
        )


def _calibrate_points(
    out_dir: Path,
    frames_dir: str,
    jobs: int,
    *,
    stride: int,
    frame_track: bool,
    anchor_mode: str,
    edge_convention: str,
    registration_mask: str,
    interpolated_camera_policy: str,
    surface_witness_policy: str,
    registered_match_prior: bool,
    court_path: str,
    court_fallback: dict | None = None,
) -> dict:
    clips = sorted((out_dir / frames_dir).glob("pt*"))
    with ProcessPoolExecutor(
        max_workers=max(1, jobs),
        mp_context=multiprocessing.get_context(WORKER_START_METHOD),
        initializer=_limit_worker_threads,
        initargs=(_court_switches(),),
    ) as pool:
        futures = [
            pool.submit(
                calibrate_clip,
                clip,
                stride=stride,
                frame_track=frame_track,
                anchor_mode=anchor_mode,
                edge_convention=edge_convention,
                registration_mask=registration_mask,
                interpolated_camera_policy=interpolated_camera_policy,
                surface_witness_policy=surface_witness_policy,
            )
            for clip in clips
        ]
        results = []
        for completed, future in enumerate(as_completed(futures), start=1):
            try:
                result = future.result()
            except court_gpu.CourtGpuUnavailable:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            if result is not None:
                results.append(result)
            if completed == len(futures) or completed % 10 == 0:
                print(f"court clips {completed}/{len(futures)}", flush=True)
    results.sort(key=lambda result: result[0])
    references = [
        (point, homography)
        for point, row, homography, _ in results
        if row["status"] == "direct"
        and np.isfinite(homography).all()
        and row.get("view_envelope", STANDARD_VIEW_ENVELOPE.name) == STANDARD_VIEW_ENVELOPE.name
    ]
    retry_envelopes = retry_envelopes_for(surface_witness_policy)
    envelope_references = {
        envelope.name: [
            (point, homography)
            for point, row, homography, _ in results
            if row["status"] == "direct"
            and np.isfinite(homography).all()
            and row.get("view_envelope") == envelope.name
        ]
        for envelope in retry_envelopes
    }
    band_repair_on = court_band_repair.enabled()
    anchor_contest_replaced = 0
    if band_repair_on:
        results, anchor_contest_replaced = contest_weak_anchors(
            results,
            out_dir / frames_dir,
            edge_convention=edge_convention,
            registration_mask=registration_mask,
            calibrate=lambda clip, point, anchor, attempts, ancestry: _calibrated_result(
                clip,
                point,
                anchor,
                stride=stride,
                frame_track=frame_track,
                anchor_mode=anchor_mode,
                edge_convention=edge_convention,
                registration_mask=registration_mask,
                interpolated_camera_policy=interpolated_camera_policy,
                attempts=attempts,
                fallback_ancestry=ancestry,
            ),
        )
    recovered_results = []
    match_prior_recovered = 0
    registered_match_prior_recovered = 0
    match_consensus_recovered = 0
    for point, row, homography, track in results:
        if row["status"] != "abstained":
            recovered_results.append((point, row, homography, track))
            continue
        clip = out_dir / frames_dir / f"pt{point:04d}"
        frames = sorted(clip.glob("f_*.jpg"))
        recovered = recover_anchor_from_match_prior(frames, point, references)
        for envelope in retry_envelopes:
            if recovered is not None or not envelope_references[envelope.name]:
                continue
            with broadcast_view_envelope(envelope):
                recovered = recover_anchor_from_match_prior(
                    frames, point, envelope_references[envelope.name]
                )
                witness = (
                    None
                    if recovered is None
                    else wide_view_witness(
                        cv2.imread(os.fspath(frames[recovered.index])), recovered.homography
                    )
                )
            if recovered is not None:
                if witness["accepted"]:
                    recovered = replace(
                        recovered,
                        view_envelope=envelope.name,
                        refinement_evidence={
                            **recovered.refinement_evidence,
                            "wide_view_witness": witness,
                        },
                    )
                else:
                    row.setdefault("attempts", []).append(
                        {
                            "frame": recovered.frame,
                            "error": WIDE_VIEW_REJECTED,
                            "wide_view_witness": witness,
                            "view_envelope": envelope.name,
                        }
                    )
                    recovered = None
        if recovered is None and registered_match_prior:
            convention, _ = edge_convention_world_transform(edge_convention)
            registered_references = [
                (
                    reference_point,
                    np.linalg.inv(convention) @ reference_homography,
                    out_dir / frames_dir / f"pt{reference_point:04d}" / reference_row["frame"],
                )
                for reference_point, reference_row, reference_homography, _ in results
                if reference_row["status"] == "direct"
                and np.isfinite(reference_homography).all()
                and reference_row.get("view_envelope", "standard") == "standard"
            ]
            recovered = recover_anchor_from_registered_match_prior(
                frames,
                point,
                registered_references,
                edge_convention=edge_convention,
                attempts=row.setdefault("attempts", []),
            )
        if recovered is None and match_consensus_on():
            recovered = recover_anchor_from_match_consensus(frames, point, references)
            match_consensus_recovered += recovered is not None
        if recovered is None:
            recovered_results.append((point, row, homography, track))
            continue
        if anchor_mode == "first_metric_success":
            with envelope_context(recovered.view_envelope):
                metric = qualify_metric_anchor(
                    recovered, frames[recovered.index], edge_convention=edge_convention
                )
            if not metric["reliable"]:
                row.setdefault("attempts", []).append(
                    {
                        "frame": recovered.frame,
                        "error": "match_prior_metric_rejected",
                        "metric": metric,
                    }
                )
                recovered_results.append((point, row, homography, track))
                continue
            recovered = replace(recovered, metric_evidence=metric)
        reference_point = int(recovered.refinement_evidence["reference_point"])
        recovered_results.append(
            _calibrated_result(
                clip,
                point,
                recovered,
                stride=stride,
                frame_track=frame_track,
                anchor_mode=anchor_mode,
                edge_convention=edge_convention,
                registration_mask=registration_mask,
                interpolated_camera_policy=interpolated_camera_policy,
                attempts=list(row.get("attempts", [])),
                fallback_ancestry=[
                    {
                        "source": (
                            "automatic_registered_match_prior_consensus"
                            if recovered.refinement_evidence.get("registered_match_prior")
                            else "automatic_match_consensus_shade_lines"
                            if recovered.refinement_evidence.get("automatic_match_consensus")
                            else "automatic_match_prior_consensus"
                        ),
                        "reference_point": reference_point,
                    }
                ],
            )
        )
        match_prior_recovered += not recovered.refinement_evidence.get(
            "automatic_match_consensus", False
        )
        registered_match_prior_recovered += bool(
            recovered.refinement_evidence.get("registered_match_prior")
        )
    results = sorted(recovered_results, key=lambda result: result[0])
    rows = [result[1] for result in results]
    homographies = {point: homography for point, _, homography, _ in results}
    tracks = {point: track for point, _, _, track in results if track}

    ordered = sorted(homographies)
    output = out_dir / "court_H_per_point.npz"
    np.savez_compressed(
        output,
        pts=np.asarray(ordered, dtype=np.int32),
        H=np.stack([homographies[point] for point in ordered]),
        source=np.asarray(
            [
                next(row for row in rows if row["point"] == point).get("source", "abstained")
                for point in ordered
            ]
        ),
        topology_score=np.asarray(
            [
                next(row for row in rows if row["point"] == point).get("topology_score", np.nan)
                for point in ordered
            ],
            dtype=float,
        ),
        surface_score=np.asarray(
            [
                next(row for row in rows if row["point"] == point).get("surface_score", np.nan)
                for point in ordered
            ],
            dtype=float,
        ),
    )
    frame_track_path = write_frame_track(out_dir, tracks, write_empty=frame_track)
    evidence_path = out_dir / "court_topology_evidence_v1.json"
    evidence_path.write_text(
        json.dumps(
            {
                "schema": "court_topology_evidence_v1",
                "automatic": True,
                "points": len(rows),
                "direct": sum(row["status"] == "direct" for row in rows),
                "abstained": sum(row["status"] == "abstained" for row in rows),
                "match_prior_recovered": match_prior_recovered,
                **(
                    {"match_consensus_recovered": match_consensus_recovered}
                    if match_consensus_on()
                    else {}
                ),
                **(
                    {
                        "band_repair": {
                            "schema": court_band_repair.SCHEMA,
                            "clips_repaired": sum(court_band_repair.repaired(row) for row in rows),
                            "anchor_contest_replaced": anchor_contest_replaced,
                        }
                    }
                    if band_repair_on
                    else {}
                ),
                **(
                    {
                        "registered_match_prior": True,
                        "registered_match_prior_recovered": registered_match_prior_recovered,
                    }
                    if registered_match_prior
                    else {}
                ),
                "frame_track": bool(tracks),
                "registration_mask": registration_mask,
                "interpolated_camera_policy": interpolated_camera_policy,
                "surface_witness_policy": surface_witness_policy,
                "court_path": court_path,
                **({"court_gpu_fallback": court_fallback} if court_fallback else {}),
                "illumination_split_recovered": sum(
                    row.get("acceptance_route") == "strong_topology_illumination_split"
                    for row in rows
                ),
                **(
                    {
                        "shade_lines_recovered": sum(
                            row.get("acceptance_route") == SHADE_LINES_ROUTE for row in rows
                        )
                    }
                    if surface_witness_policy in (SHADE_LINES_POLICY, *POLICY_RETRY_ENVELOPES)
                    else {}
                ),
                **{
                    f"{'wide_view' if envelope is WIDE_VIEW_ENVELOPE else envelope.name}"
                    "_recovered": sum(row.get("view_envelope") == envelope.name for row in rows)
                    for envelope in retry_envelopes
                },
                "rows": rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    direct = [row for row in rows if row["status"] == "direct"]
    if direct:
        row = direct[len(direct) // 2]
        frame = cv2.imread(os.fspath(out_dir / frames_dir / f"pt{row['point']:04d}" / row["frame"]))
        court.draw_validation(
            frame,
            homographies[row["point"]],
            os.fspath(out_dir / "court_validation.jpg"),
        )
    return {
        "points": len(rows),
        "direct": len(direct),
        "abstained": len(rows) - len(direct),
        "match_prior_recovered": match_prior_recovered,
        **(
            {"registered_match_prior_recovered": registered_match_prior_recovered}
            if registered_match_prior
            else {}
        ),
        "court_path": court_path,
        "npz": os.fspath(output),
        "frame_track_npz": os.fspath(frame_track_path) if frame_track_path else None,
        "evidence": os.fspath(evidence_path),
    }


def write_frame_track(
    out_dir: Path, tracks: dict[int, dict], *, write_empty: bool = False
) -> Path | None:
    """Flatten per-point frame tracks into one per-frame court homography artifact.

    With no track at all (every point abstained) the artifact is written empty when
    ``write_empty``, so a match without any court ends with a declared, empty frame track
    instead of a missing stage output (2026-10-03: Paris Masters 2024 crashed the runner).
    """
    if not tracks:
        if not write_empty:
            return None
        output = out_dir / "court_H_per_frame_v1.npz"
        np.savez_compressed(
            output,
            clips=np.asarray([], dtype=str),
            frames=np.zeros(0, dtype=np.int32),
            H=np.zeros((0, 3, 3)),
            reliable=np.zeros(0, dtype=bool),
            source=np.asarray([], dtype=str),
        )
        return output
    clips, frames, matrices, reliable, sources = [], [], [], [], []
    for point in sorted(tracks):
        track = tracks[point]
        clip = f"pt{point:04d}"
        for index in range(len(track["frames"])):
            clips.append(clip)
            frames.append(int(track["frames"][index]))
            matrices.append(track["H"][index])
            reliable.append(bool(track["reliable"][index]))
            sources.append(str(track["source"][index]))
    output = out_dir / "court_H_per_frame_v1.npz"
    np.savez_compressed(
        output,
        clips=np.asarray(clips),
        frames=np.asarray(frames, dtype=np.int32),
        H=np.stack(matrices),
        reliable=np.asarray(reliable, dtype=bool),
        source=np.asarray(sources, dtype=str),
    )
    return output


def load_frame_track(path: Path) -> dict[str, dict[int, tuple[np.ndarray, bool, str]]]:
    """Read ``court_H_per_frame_v1.npz`` into {clip: {frame: (H, reliable, source)}}."""
    track: dict[str, dict[int, tuple[np.ndarray, bool, str]]] = {}
    with np.load(path) as data:
        for clip, frame, homography, reliable, source in zip(
            data["clips"],
            data["frames"],
            data["H"],
            data["reliable"],
            data["source"],
            strict=True,
        ):
            track.setdefault(str(clip), {})[int(frame)] = (
                np.asarray(homography, dtype=float),
                bool(reliable),
                str(source),
            )
    return track


def main() -> int:
    cuda_blocking_sync.enable()  # before any CUDA context (TENNIS_CUDA_BLOCKING_SYNC=1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames-dir", default="rally_frames")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--registration-stride", type=int, default=DEFAULT_REGISTRATION_STRIDE)
    parser.add_argument("--anchor-mode", choices=ANCHOR_MODES, default=DEFAULT_ANCHOR_MODE)
    parser.add_argument(
        "--registered-match-prior",
        action="store_true",
        help="retry still-abstained standard views from registered automatic match anchors; require repeated target lines and native metric qualification (default: off)",
    )
    parser.add_argument(
        "--edge-convention",
        choices=EDGE_CONVENTIONS,
        default=ARTIFACT_EDGE_CONVENTION,
        help="painted-line convention the emitted homographies are expressed in",
    )
    parser.add_argument(
        "--no-frame-track",
        action="store_true",
        help="keep the legacy one-homography-per-point behaviour",
    )
    parser.add_argument(
        "--court-registration-mask",
        choices=REGISTRATION_MASK_POLICIES,
        default="off",
        help="exclude existing court observation margins from registration features, always or only after rejection",
    )
    parser.add_argument(
        "--interpolated-camera-policy",
        choices=INTERPOLATED_CAMERA_POLICIES,
        default="off",
        help="qualify each interpolation on its native picture and retry unsupported rows from the original anchor (default: off)",
    )
    parser.add_argument(
        "--court-surface-witness",
        choices=SURFACE_WITNESS_POLICIES,
        default=PIPELINE_SURFACE_WITNESS_POLICY,
        help="reconsider a strong-topology candidate on a two-lightness-cluster surface witness, only for a point the established passes left without an anchor (default: off)",
    )
    args = parser.parse_args()
    report = calibrate_points(
        args.out,
        args.frames_dir,
        args.jobs,
        stride=args.registration_stride,
        frame_track=not args.no_frame_track,
        anchor_mode=args.anchor_mode,
        edge_convention=args.edge_convention,
        registration_mask=args.court_registration_mask,
        interpolated_camera_policy=args.interpolated_camera_policy,
        surface_witness_policy=args.court_surface_witness,
        registered_match_prior=args.registered_match_prior,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
