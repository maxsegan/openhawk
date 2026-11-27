import json

import pytest

from cv.pipeline import catastrophic_catcher as catcher


def _flight(start=10.0, end=40.0, start_xyz=(4.0, 1.0, 1.0), bounce=(5.0, 18.0, 0.0325)):
    return {
        "start_frame": start,
        "end_frame": end,
        "role": "rally",
        "start_xyz_m": list(start_xyz),
        "end_xyz_m": [5.0, 23.0, 1.0],
        "bounces_xyz_m": [list(bounce)],
        "positions_m": [list(start_xyz), [4.5, 10.0, 1.5], [5.0, 23.0, 1.0]],
        "confirmed": True,
    }


def _verdict_row(start=10.0, accepted=True, failures=(), witness=(5.0, 18.0)):
    return {
        "start_frame": start,
        "end_frame": 40.0,
        "accepted": accepted,
        "failures": list(failures),
        "checks": {},
        "bounce_witness": [
            {"supplied_frame": 25.0, "witness_xyz_m": [witness[0], witness[1], 0.0325]}
        ],
        "contacts": [],
    }


def _result(rows, bounce_frame=25.0, bounce_xy=(5.0, 18.0), components=True):
    dense = {"bounces": [{"frame": bounce_frame, "x": [*bounce_xy, 0.0325]}]}
    if components:
        return {
            "component_results": [
                {
                    "component_index": 0,
                    "result": {
                        "verdict": {"flights": rows},
                        "measurement": {"dense_flights": [dense]},
                    },
                }
            ],
            "verdict": {"flights": [dict(r, accepted=True, failures=[]) for r in rows]},
        }
    return {"verdict": {"flights": rows}, "measurement": {"dense_flights": [dense]}}


def test_mode_default_off_and_rejects_unknown():
    assert catcher.mode({}) == "off"
    assert catcher.mode({catcher.SWITCH: "Demote"}) == "demote"
    with pytest.raises(ValueError):
        catcher.mode({catcher.SWITCH: "on"})


def test_checks_hash_matches_frozen_values():
    import hashlib

    blob = json.dumps({k: list(v) for k, v in catcher.CHECKS.items()}, sort_keys=True)
    assert hashlib.sha256(blob.encode()).hexdigest() == catcher.CHECKS_SHA256


def test_clean_flight_not_flagged():
    doc = catcher.result_document(_result([_verdict_row()]))
    block = catcher.judge(_flight(), (None, None), doc, 25.0)
    assert block["flagged"] is False and block["checks"] == []


def test_component_failures_use_component_verdict_not_attempt_verdict():
    rows = [_verdict_row(accepted=False, failures=["bounce_rays_agree", "bounce_count_timing"])]
    doc = catcher.result_document(_result(rows))
    block = catcher.judge(_flight(), (None, None), doc, 25.0)
    assert "component_failures" in block["checks"]
    # Without components the attempt verdict is the per-flight row.
    plain = catcher.result_document(_result([_verdict_row()], components=False))
    assert "component_failures" not in catcher.judge(_flight(), (None, None), plain, 25.0)["checks"]


def test_bounce_witness_checks_and_ground_origin():
    far = catcher.result_document(_result([_verdict_row(witness=(5.0, 21.0))]))
    assert catcher.judge(_flight(), (None, None), far, 25.0)["checks"] == ["bounce_witness_offset"]
    late = catcher.result_document(_result([_verdict_row()], bounce_frame=33.0))
    assert catcher.judge(_flight(), (None, None), late, 25.0)["checks"] == ["bounce_unwitnessed"]
    ground = _flight(start_xyz=(4.0, 1.0, 0.0325))
    clean = catcher.result_document(_result([_verdict_row()]))
    assert catcher.judge(ground, (None, None), clean, 25.0)["checks"] == ["contact_on_ground"]


def test_annotate_demotes_only_with_demote():
    rows = [_verdict_row(witness=(5.0, 21.0))]
    flights = [_flight()]
    tally = catcher.annotate(flights, catcher.result_document(_result(rows)), 25.0)
    assert tally == {"scored": 1, "flagged": 1, "demoted": 0}
    assert flights[0]["confirmed"] is True and flights[0]["catastrophic_catcher"]["flagged"]
    tally = catcher.annotate(flights, catcher.result_document(_result(rows)), 25.0, demote=True)
    assert tally["demoted"] == 1 and flights[0]["confirmed"] is False
    assert flights[0]["validation"]["reasons"] == ["catastrophic_catcher"]


def _index(data, key, components):
    """The portal index entry naming the attempt's documents (``portal_documents``)."""
    entry = {
        "key": key,
        "file": f"automatic_s6_{key}.json",
        "component_entries": [{"file": f"automatic_s6_{key}__{c}.json"} for c in components],
    }
    (data / "index.json").write_text(json.dumps({"points": [entry]}))


def test_published_document_merges_components_in_numeric_order(tmp_path):
    data = tmp_path / "portal" / "3d" / "data"
    data.mkdir(parents=True)
    key = "m__pt0001"
    (data / f"automatic_s6_{key}.json").write_text(json.dumps({"fps": 25.0, "per_flight": None}))
    first = _verdict_row(accepted=False, failures=["a", "b"])
    later = _verdict_row(accepted=True)
    (data / f"automatic_s6_{key}__component_2.json").write_text(
        json.dumps(
            {"per_flight": {"flights": [first]}, "bounces": [{"frame": 25.0, "x": 5, "y": 18}]}
        )
    )
    (data / f"automatic_s6_{key}__component_10.json").write_text(
        json.dumps({"per_flight": {"flights": [later]}})
    )
    _index(data, key, ["component_10", "component_2"])
    doc = catcher.published_document(tmp_path, key)
    assert doc["fps"] == 25.0
    assert doc["per_flight"]["flights"] == [first]
    assert len(doc["bounces"]) == 1


def test_published_document_drops_bounces_of_a_replaced_joint_fit(tmp_path):
    data = tmp_path / "portal" / "3d" / "data"
    data.mkdir(parents=True)
    key = "m__pt0001"
    joint = _verdict_row(accepted=False, failures=["a"]) | {"flight_index": 0, "start_frame": 10.0}
    child = _verdict_row(accepted=True) | {"flight_index": 0, "start_frame": 10.2}
    other = _verdict_row(accepted=True) | {"flight_index": 1, "start_frame": 40.0}
    (data / f"automatic_s6_{key}__component_0.json").write_text(
        json.dumps(
            {
                "per_flight": {"flights": [joint, other]},
                "bounces": [
                    {"frame": 25.0, "segment": "flight_00", "x": 5, "y": 23},
                    {"frame": 50.0, "segment": "flight_01", "x": 4, "y": 2},
                ],
            }
        )
    )
    (data / f"automatic_s6_{key}__component_0__split_0.json").write_text(
        json.dumps(
            {
                "per_flight": {"flights": [child]},
                "bounces": [{"frame": 24.0, "segment": "flight_00", "x": 5, "y": 20}],
            }
        )
    )
    _index(data, key, ["component_0", "component_0__split_0"])
    doc = catcher.published_document(tmp_path, key)
    assert [b["frame"] for b in doc["bounces"]] == [24.0, 50.0]


def test_published_document_ignores_an_orphan_component_document(tmp_path):
    """A refit replaced the first fit's two components with one; the first fit's
    ``__component_1`` stays on disk, unindexed, and must not be read."""
    data = tmp_path / "portal" / "3d" / "data"
    data.mkdir(parents=True)
    key = "m__pt0001"
    published = _verdict_row(accepted=True) | {"flight_index": 0, "start_frame": 10.0}
    stale = _verdict_row(accepted=False, failures=["old"]) | {
        "flight_index": 0,
        "start_frame": 60.0,
    }
    (data / f"automatic_s6_{key}.json").write_text(json.dumps({"fps": 25.0}))
    (data / f"automatic_s6_{key}__component_0.json").write_text(
        json.dumps({"per_flight": {"flights": [published]}})
    )
    (data / f"automatic_s6_{key}__component_1.json").write_text(
        json.dumps(
            {
                "per_flight": {"flights": [stale]},
                "bounces": [{"frame": 70.0, "segment": "flight_00", "x": 4, "y": 2}],
            }
        )
    )
    _index(data, key, ["component_0"])
    doc = catcher.published_document(tmp_path, key)
    assert doc["per_flight"]["flights"] == [published]
    assert doc["bounces"] == []
    assert catcher.published_document(tmp_path, "m__pt0002") is None  # not in the index
