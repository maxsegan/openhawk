"""The fitted dense state behind each emitted S6 verdict flight.

A component-split attempt's verdict takes each slot from the scene that emitted it: the
component scene, or (``failed_component_split_fallback``) the split child that refit a flight
the component rejected. The child's fitted state lives in
``result.split_fallback.records[*].result.measurement``, not in the component's measurement;
the component's state at the same start frame is the rejected joint fit. Readers must pair a
verdict flight with the state of the scene that emitted it, never the parent's rejected one.

``dense_states`` keys every state by ``(component index, flight index, split)``;
``state_key`` gives a verdict flight's key; ``emitted_state`` resolves one flight (None when
the emitting scene has no state at that start frame).
"""

from __future__ import annotations

START_TOLERANCE_FRAMES = 1.0


def dense_states(result: dict) -> dict[tuple, dict]:
    """Fitted dense states of one S6 result keyed by (component, flight index, split)."""
    found: dict[tuple, dict] = {}
    for component in result.get("component_results") or []:
        measurement = (component.get("result") or {}).get("measurement") or {}
        for index, flight in enumerate(measurement.get("dense_flights") or []):
            found[(component["component_index"], index, False)] = flight
    for record in (result.get("split_fallback") or {}).get("records") or []:
        measurement = (record.get("result") or {}).get("measurement") or {}
        dense = measurement.get("dense_flights") or []
        if dense:
            found[(record["component_index"], record["local_flight_index"], True)] = dense[0]
    for index, flight in enumerate((result.get("measurement") or {}).get("dense_flights") or []):
        found[(None, index, False)] = flight
    return found


def state_key(flight: dict) -> tuple:
    """``dense_states`` key of the scene that emitted a verdict flight."""
    if flight.get("split_fallback"):
        return (flight.get("component_index"), flight.get("local_flight_index"), True)
    return (flight.get("component_index"), flight.get("flight_index"), False)


def emitted_state(flight: dict, states: dict[tuple, dict]) -> dict | None:
    """The emitting scene's dense state of ``flight`` (start frame within one frame)."""
    state = states.get(state_key(flight))
    if state is None:
        return None
    if abs(float(state["start_frame"]) - float(flight["start_frame"])) > START_TOLERANCE_FRAMES:
        return None
    return state


def emitted_by_start(result: dict) -> dict[int, dict]:
    """Emitted dense states keyed by rounded start frame: every verdict flight's own state
    first, then any other state at an unclaimed start (component order, as before)."""
    states = dense_states(result)
    found: dict[int, dict] = {}
    for flight in (result.get("verdict") or {}).get("flights") or []:
        state = emitted_state(flight, states)
        if state is not None:
            found.setdefault(round(float(flight["start_frame"])), state)
    for key, state in states.items():
        if not key[2]:
            found.setdefault(round(float(state["start_frame"])), state)
    return found
