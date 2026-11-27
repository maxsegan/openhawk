import numpy as np
import pytest

from cv.pipeline import flight_support as fs

FPS = 50.0
# Simple pinhole looking down the court from behind the near baseline.
K = np.array([[1500.0, 0, 960], [0, 1500.0, 540], [0, 0, 1]])
R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # world y forward, z up
T = -R @ np.array([5.5, -15.0, 6.0])
P = K @ np.hstack([R, T[:, None]])


def camera(frame):
    return P


def flight(start=100.0, n=61, v=(0.0, 30.0, 3.0), x0=(5.5, 0.0, 2.5)):
    t = np.arange(n) / fs.SAMPLES_PER_S
    xyz = np.asarray(x0) + np.outer(t, v) + np.outer(0.5 * t * t, [0, 0, -9.81])
    return {
        "start_frame": start,
        "end_frame": start + (n - 1) * FPS / fs.SAMPLES_PER_S,
        "positions_m": xyz.tolist(),
        "confirmed": True,
    }


def on_ball(f, offset=(0.0, 0.0), extra=()):
    frames, path = fs.flight_states(f, FPS)
    cands = {}
    for fr in range(int(np.ceil(frames[0])), int(frames[-1]) + 1):
        xyz = [np.interp(fr, frames, path[:, a]) for a in range(3)]
        u, v = fs.project(P, xyz)
        cands[fr] = [(u + offset[0], v + offset[1], 0.9, "wasb")]
    for fr, row in extra:
        cands.setdefault(fr, []).append(row)
    return cands


def test_on_ball_flight_is_supported():
    f = flight()
    w = fs.witness(f, FPS, camera, on_ball(f))
    assert w["supported"] and w["support"] == 1.0 and w["origin_run"] == 0


def test_displaced_track_is_rejected_and_rival_seen():
    f = flight()
    cands = on_ball(f, offset=(0.0, -150.0))
    w = fs.witness(f, FPS, camera, cands)
    assert not w["supported"]
    assert "path_unsupported" in w["failures"] and "ball_elsewhere" in w["failures"]


def test_ball_already_on_backward_path_flags_late_origin():
    lateral = (12.0, 25.0, 3.0)  # crosses the picture: a visible pre-history
    early = flight(start=90.0, n=73, v=lateral)  # the same path, starting 10 frames earlier
    late = {**flight(v=lateral), "positions_m": None}
    frames, path = fs.flight_states(early, FPS)
    keep = frames >= 100.0
    late["start_frame"] = float(frames[keep][0])
    late["positions_m"] = path[keep].tolist()
    late["end_frame"] = float(frames[-1])
    w = fs.witness(late, FPS, camera, on_ball(early))
    assert w["origin_run"] >= 3 and "origin_continuation" in w["failures"]


def test_annotate_demotes_only_rejected():
    good, bad = flight(), flight(start=300.0)
    cands = {**on_ball(good), **on_ball(bad, offset=(200.0, 0.0))}
    tally = fs.annotate([good, bad], FPS, camera, cands, demote=True)
    assert tally["demoted"] == 1 and good["confirmed"] and not bad["confirmed"]
    assert bad["validation"]["reasons"] == ["flight_support"]


def test_no_camera_abstains():
    f = flight()
    w = fs.witness(f, FPS, lambda frame: None, {})
    assert w["supported"] is None


def test_mode():
    assert fs.mode({}) == "off"
    assert fs.mode({fs.SWITCH: "demote"}) == "demote"
    with pytest.raises(ValueError):
        fs.mode({fs.SWITCH: "on"})


def test_steady_offset_still_follows_the_ball():
    f = flight()
    w = fs.witness(f, FPS, camera, on_ball(f, offset=(32.0, 24.0)))
    assert w["supported"] and w["support"] == 1.0 and w["support_raw"] < 0.1
    assert 35 < w["median_offset_px"] < 45 and w["median_offset_m"] < 1.0
    far = fs.witness(f, FPS, camera, on_ball(f, offset=(60.0, 45.0)))
    assert "path_offset" in far["failures"]


def test_stationary_toss_before_start_is_not_a_continuation():
    f = flight()
    frames, path = fs.flight_states(f, FPS)
    early = flight(start=90.0, n=73)
    back = on_ball(early)
    # Keep one pre-start candidate position and repeat it (a ball hanging at the toss apex).
    pre = [fr for fr in back if fr < 100]
    hold = back[pre[len(pre) // 2]][0]
    cands = on_ball(f)
    for fr in pre:
        cands[fr] = [hold]
    w = fs.witness(f, FPS, camera, cands)
    assert w["origin_run"] < 3 and w["supported"]
