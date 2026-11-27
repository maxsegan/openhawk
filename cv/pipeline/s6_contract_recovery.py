"""Default-off recovery of whole S6 attempts that die of an input contract before any fit.

s6-contract-recovery 2026-10-27: 2,950 of 206,417 production attempts (1.4%) raise before a
candidate exists, and the whole attempt is lost although most of its flights have support.
``TENNIS_S6_CONTRACT_RECOVERY`` is a comma list of classes (``all`` = every class, ``off`` or
unset = none). Each class only acts on an attempt whose worker already failed with its message,
so attempts that fit today are unchanged by construction.

Component route (the existing whole-point seed-failure fallback, ``whole_point_seed_fallback``
must be ``on``): the attempt is re-run as the unresolved-ending component partition, so a span
whose contract fails is held as its own component (and split further by the failed-component
split fallback) while the supported components fit. Nothing is invented and no check is
relaxed: every component runs the unchanged preparation and gates.

- ``coverage``: ``flight N lacks fixed train/check coverage`` (no supported camera row, or too
  few ball rows, in one flight window);
- ``pre_bounce``: ``image initializer needs four pre-bounce training pictures``;
- ``bounce_cap``: a bare ``measured dynamics bounce cap reached`` (more ground impacts than one
  flight's model allows; the partition owns multi-bounce spans as unsupported);
- ``contract``: one of the named input contracts in ``CONTRACT_MARKERS`` (topology, bracket,
  exposure and seed contracts of the 2026-10-27 census). Numerical seed death
  (``candidate_attempts.NUMERICAL_SEED_DEATH_MARKERS``, e.g. ``ValueError: no finite full-point
  candidate``) is never a contract class: it keeps the unchanged seed-failure fallback, with no
  contract inventory field, receipt or hold (reopen 2026-10-28; the earlier "any ValueError"
  rule tagged 53 production fallbacks of that kind);
- ``pose_components``: a required player still unplaced (after ``pose`` when that is on, which
  runs first): the components without that contact fit, the component holding it dies alone.

A contract-recovery inventory treats a resolved point ending in its labels as a declared source
boundary (``s6_contact_components.CONTRACT_RECOVERY_FIELD``) instead of refusing the partition.

Player rows:

- ``pose``: an attempt that died because a required player pose is absent at a contact is run
  once more with ``missing_player_position=abstain``, the existing no-pose path: the contact
  keeps its associated side, its court root is explicitly absent and root-dependent soft
  evidence abstains. A pose that is still missing (no side to associate) stays fatal.
- ``pose_row``: a chosen automatic player row with no court coordinates (``court_x`` empty,
  e.g. no supported camera at that picture) is treated as absent instead of crashing on
  ``float('')``; another row of the required side with coordinates is used when one exists.

Missing camera markers (``candidate_attempts.FATAL_ATTEMPT_MARKERS``) never take the component
route; missing pose markers take it only under ``pose_components``. Receipts: ``contract_recovery`` on the attempt result.
"""

from __future__ import annotations

import os

ENV = "TENNIS_S6_CONTRACT_RECOVERY"
COMPONENT_CLASSES = ("coverage", "pre_bounce", "bounce_cap", "contract", "pose_components")
CLASSES = (*COMPONENT_CLASSES, "pose", "pose_row")
#: Ordered message markers of the component-route classes (first match wins).
MARKERS = (
    ("coverage", "lacks fixed train/check coverage"),
    ("pre_bounce", "pre-bounce training pictures"),
    ("bounce_cap", "measured dynamics bounce cap reached"),
)
#: The ``contract`` class: named input contracts (census 2026-10-27, "other" messages).
CONTRACT_MARKERS = (
    "unique in-flight native observations and finite cameras required",
    "zero/one bounce before a volley contact, or one/two terminal bounces required",
    "bounce interval has no visible native ground ray",
    "connected topology ending at its first or second terminal bounce required",
    "terminal rebound has no labeled post-bounce exposure",
    "unidentified or nonascending outgoing gravity seed",
    "distinct ordered net and ground impact brackets required",
    "no launch-feasible post-bounce initialization found",
    "at most one finite interior net transition per flight",
    "no finite scaled post-bounce-derived incoming seed",
    "post-bounce initializer needs four outgoing training pictures",
)
POSE_ABSENT_MARKERS = (
    "player pose is absent at contact",
    "automatic player pose is absent at first post-contact picture",
)
#: A required player that is still unplaced after the no-pose path (``pose_components``).
UNPLACED_PLAYER_MARKERS = (
    *POSE_ABSENT_MARKERS,
    "automatic row within the fallback radius of the serve",
)


def enabled(environ=None) -> frozenset[str]:
    value = (environ if environ is not None else os.environ).get(ENV, "off").strip()
    if value in {"", "off"}:
        return frozenset()
    names = {part.strip() for part in value.split(",") if part.strip()}
    if names == {"all"}:
        return frozenset(CLASSES)
    unknown = names - set(CLASSES)
    if unknown:
        raise ValueError(f"{ENV} classes must be among {', '.join(CLASSES)} or all: {unknown}")
    return frozenset(names)


def component_class(reason: str, environ=None) -> str | None:
    """The enabled component-route class of this worker failure, else None."""
    from cv.experiments.connected_shooting import candidate_attempts as attempts

    active = enabled(environ) & set(COMPONENT_CLASSES)
    text = str(reason or "")
    if "pose_components" in active and any(m in text for m in UNPLACED_PLAYER_MARKERS):
        return "pose_components"
    if not active or not text or attempts.is_fatal_attempt_failure(text):
        return None
    # Numerical seed death (net-stop seed cap included) keeps its unchanged route.
    if any(marker in text for marker in attempts.NUMERICAL_SEED_DEATH_MARKERS):
        return None
    for name, marker in MARKERS:
        if marker in text:
            return name if name in active else None
    if "contract" in active and any(marker in text for marker in CONTRACT_MARKERS):
        return "contract"
    return None


def component_receipt(first_reason: str, environ=None) -> dict:
    """``{"contract_recovery": ...}`` when a component-route class re-ran this attempt."""
    name = component_class(first_reason, environ)
    if name is None:
        return {}
    return {
        "contract_recovery": {
            "class": name,
            "route": "unresolved_ending_components",
            "first_reason": str(first_reason),
        }
    }


UNKNOWN_ORIGIN_ROLE = "unknown_origin_flight"
HOLD_REASON = "contract_recovery_unknown_origin_held"


def hold_unknown_origin(result: dict) -> dict:
    """A component-routed recovery publishes no flight whose origin the source left unknown.

    The route binds the origin of the span it could not use (an unplaced player, a failed
    contract) as unknown; that flight launches from evidence the attempt was missing. The one
    catastrophic recovered flight of the blind check (2026-10-27) was such a flight. Held flights
    stay in the verdict with ``accepted`` false and this module's reason; the count follows.
    """
    verdict = result.get("verdict") or {}
    flights = verdict.get("flights") or []
    held = [
        i
        for i, f in enumerate(flights)
        if f.get("accepted") and f.get("role") == UNKNOWN_ORIGIN_ROLE
    ]
    if not held:
        return result
    for i in held:
        flights[i]["accepted"] = False
        flights[i]["contract_recovery_hold"] = HOLD_REASON
    accepted = [i for i, f in enumerate(flights) if f.get("accepted")]
    verdict["accepted_flight_count"] = len(accepted)
    if "accepted_flight_indices" in verdict:
        verdict["accepted_flight_indices"] = [
            j for j in verdict["accepted_flight_indices"] if j not in held
        ]
    verdict["complete_point"] = bool(verdict.get("complete_point")) and not held
    receipt = result.setdefault("contract_recovery", {})
    receipt["unknown_origin_flights_held"] = len(held)
    return result


def pose_retry(reason: str, policy: dict, environ=None) -> bool:
    """True when this failed worker should be re-run on the existing no-pose path."""
    if "pose" not in enabled(environ):
        return False
    from cv.pipeline.s6_labeled_stage import shared_settings

    if shared_settings(policy or {}).get("missing_player_position", "off") != "off":
        return False
    text = str(reason or "")
    return any(marker in text for marker in POSE_ABSENT_MARKERS)


def pose_row_recovery(environ=None) -> bool:
    return "pose_row" in enabled(environ)


def has_court_root(row: dict) -> bool:
    try:
        return all(float(row[k]) == float(row[k]) for k in ("court_x", "court_y"))
    except (KeyError, TypeError, ValueError):
        return False
