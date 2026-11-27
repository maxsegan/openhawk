"""Display-only retained prefixes preserve acceptance and hide unsupported tails."""

import copy

import pytest

from cv.pipeline import fit_only_bounce_documents as documents
from cv.pipeline import fit_only_bounce_rules as rules


def _document():
    frames = list(range(60, 131))
    return {
        "per_flight": {
            "complete_point": False,
            "accepted_flight_count": 1,
            "accepted_flight_indices": [0],
            "flights": [
                {"flight_index": 0, "start_frame": 60.0, "end_frame": 100.0, "accepted": True}
            ],
        },
        "frames": {
            "frame": frames,
            "segment": ["flight_00"] * len(frames),
            "x": [float(frame) for frame in frames],
            "acceptance": ["accepted"] * len(frames),
        },
        "bounces": [{"segment": "flight_00", "frame": frame} for frame in (85.0, 98.0, 120.0)],
        "flight_overlay": {
            "flights": [{"start_frame": 60.0, "end_frame": 100.0, "accepted": True}],
            "frames": [
                {"frame": frame, "fit": [frame, 1], "fit_path": [[i, i] for i in range(32)]}
                for frame in (70, 90, 100)
            ],
        },
    }


def test_retained_prefix_cuts_real_states_bounces_and_overlay_without_changing_acceptance():
    original = _document()
    before = copy.deepcopy(original)
    doc, summary = documents.label_document(original, {}, validated_ends={60.0: 90.0})
    assert original == before
    row = doc["per_flight"]["flights"][0]
    assert row["accepted"] and row["end_frame"] == 90
    assert row["validated_prefix"]["end_frame_before"] == 100
    assert doc["per_flight"]["accepted_flight_count"] == 1
    assert doc["frames"]["acceptance"][:31] == ["accepted"] * 31
    assert doc["frames"]["acceptance"][31:] == [rules.CONTINUATION] * 40
    assert rules.CONTINUATION not in doc["bounces"][0]
    assert all(bounce[rules.CONTINUATION] for bounce in doc["bounces"][1:])
    overlay = doc["flight_overlay"]
    assert overlay["flights"][0]["accepted"] and overlay["flights"][0]["end_frame"] == 90
    assert overlay["flights"][0]["validated_prefix"]["end_frame_before"] == 100
    for record in overlay["frames"][:2]:
        assert len(record["fit_path"]) < 32
        assert "fit" in record
    assert "fit" not in overlay["frames"][2] and "fit_path" not in overlay["frames"][2]
    assert rules.CONTINUATION in overlay["frames"][2]
    assert summary["validated_prefix_rows"] == 1
    assert summary["overlay_continuation_markers"] == 1
    again, second = documents.label_document(doc, {}, validated_ends={60.0: 90.0})
    assert again is doc and not second["changed"] and second["already"]


def test_existing_rules_block_cannot_bypass_a_new_shorter_prefix():
    first, _ = documents.label_document(_document(), {})
    before_paths = len(first["flight_overlay"]["frames"][0]["fit_path"])
    assert before_paths < 32
    doc, summary = documents.label_document(first, {}, validated_ends={60.0: 90.0})
    assert summary["changed"]
    assert len(doc["flight_overlay"]["frames"][0]["fit_path"]) < before_paths
    assert doc["frames"]["acceptance"][30:32] == ["accepted", rules.CONTINUATION]
    assert doc["fit_only_bounce_rules"]["continuation_frames"] == 40
    tighter, _ = documents.label_document(doc, {}, validated_ends={60.0: 80.0})
    assert len(tighter["flight_overlay"]["frames"][0]["fit_path"]) < len(
        doc["flight_overlay"]["frames"][0]["fit_path"]
    )
    assert tighter["per_flight"]["flights"][0]["validated_prefix"]["end_frame_before"] == 100


def test_display_end_never_restores_a_previously_demoted_flight():
    first, _ = documents.label_document(_document(), {60.0: [rules.UNWITNESSED]})
    doc, _ = documents.label_document(first, {}, validated_ends={60.0: 90.0})
    assert doc["per_flight"]["flights"][0]["accepted"] is False
    assert doc["per_flight"]["accepted_flight_indices"] == []
    assert doc["frames"]["acceptance"][:31] == [documents.BEST_EFFORT] * 31
    assert doc["frames"]["acceptance"][31:] == [rules.CONTINUATION] * 40
    assert len(doc["fit_only_bounce_rules"]["demoted_flights"]) == 1
    assert "rejected" not in doc["flight_overlay"]["frames"][2]
    assert rules.CONTINUATION in doc["flight_overlay"]["frames"][2]


def test_unmappable_prefix_overlay_path_is_hidden_and_external_states_cut_attempt_overlay():
    doc = _document()
    states = documents.flight_states(doc)
    doc.pop("per_flight")
    doc["frames"] = {}
    doc["bounces"] = []
    doc["flight_overlay"]["frames"][0]["fit_path"] = [[1, 1], [2, 2], [3, 3]]
    output, _ = documents.label_document(doc, {}, states, validated_ends={60.0: 90.0})
    assert "fit_path" not in output["flight_overlay"]["frames"][0]
    assert "fit_path" in output["flight_overlay"]["frames"][1]
    assert output["flight_overlay"]["flights"][0]["accepted"]


@pytest.mark.parametrize("end", [60, float("nan"), float("inf")])
def test_invalid_prefix_endpoint_is_rejected(end):
    with pytest.raises(ValueError, match="finite validated end"):
        documents.label_document(_document(), {}, validated_ends={60.0: end})


def test_no_map_preserves_existing_block_identity_and_longer_end_never_extends_scope():
    first, _ = documents.label_document(_document(), {})
    same, summary = documents.label_document(first, {})
    assert same is first and summary == {"changed": False, "already": True}
    longer, _ = documents.label_document(first, {}, validated_ends={60.0: 110.0})
    assert longer["per_flight"]["flights"][0]["end_frame"] == 100
    assert longer["flight_overlay"]["flights"][0]["end_frame"] == 100
