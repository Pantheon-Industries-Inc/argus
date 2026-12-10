"""A LeRobot state whose value names say no joint, gripper or pose axis (lerobot/koch_pick_place_5_lego names its six
motor_0 to motor_5) had no state check at all: the reader left it out of the kinematic checks, rightly, and every
check that reads only the values was skipped with it. Those checks now read it from its signal (label/episode.py
unread_state): missing values, a state that stops while the camera moves, one-frame leaps against each value's own
range, and its lag behind an action of the same width. The gripper and angle checks stay off, and the note
says so."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prepare import formats as f
from test_formats import _episode_ctx, _lerobot

MOTORS = [f"motor_{i}" for i in range(6)]


def _koch(n: int, rng) -> np.ndarray:
    """n frames of six values that sweep as a Koch arm's motors read (tens of degrees, each at its own phase), with
    the dither its encoders read at."""
    t = np.arange(n) / 30
    centre = np.array([0.0, 120.0, 90.0, 60.0, -10.0, 30.0])
    swing = np.array([60.0, 30.0, 50.0, 40.0, 80.0, 10.0])
    return centre + swing * np.sin(t[:, None] * 2 * np.pi / 6 + np.arange(6)) + rng.normal(0, 0.05, (n, 6))


def _convert(tmp: Path, state: np.ndarray, action: np.ndarray | None) -> tuple[dict, Path]:
    """The context and folder of a LeRobot v2.1 episode of six motor_N values (and an action of the same names), on a
    scene camera whose every frame differs from the one before."""
    root = tmp / "ds"
    cols = {"observation.state": list(state.astype(np.float32))}
    feats = {"observation.state": {"dtype": "float32", "shape": [6], "names": MOTORS}}
    if action is not None:
        cols["action"] = list(action.astype(np.float32))
        feats["action"] = {"dtype": "float32", "shape": [6], "names": MOTORS}
    _lerobot(root, {0: cols}, feats=feats, n_video=len(state))
    rep = f.convert(root, "teleop_arms", tmp / "eps", "t", 900)
    ctx = _episode_ctx(tmp / "eps", rep, "000000")
    ep = next(d for d in (tmp / "eps").iterdir() if (d / "context.json").exists())
    return ctx, ep


def test_checks_that_need_no_names_run_on_a_state_named_motor_0_to_5(tmp_path):
    """On 95c4d7e the episode below had no recorded_jumps, no state_values and its structure checks were not
    assessed. A planted leap of motor_2 is found against motor_2's own range, a NaN frame is reported, a
    4s stretch where every value repeats its reading while the camera keeps changing is flagged, and the state trails
    its action by the 3 frames it was recorded with."""
    from checks import capture_qc, stream_pairing
    from label import episode as me
    rng = np.random.default_rng(0)
    n = 300
    action = _koch(n + 3, rng)
    state = action[:-3].copy()                    # the follower trails the leader's command by 3 frames
    action = action[3:]
    span = np.percentile(state[:, 2], 99) - np.percentile(state[:, 2], 1)
    state[60:, 2] += 0.5 * span                   # at frame 60 motor_2 leaps half its range and stays there
    state[200:320] = state[200]                   # from 6.7s every value repeats its reading: the recorder stopped
    state[30, 4] = np.nan                         # one frame with a missing value
    ctx, ep = _convert(tmp_path, state, action)
    assert ctx["state_kind"] == "none" and ctx["state_why"] == "layout"
    assert ctx["unread_state"] == {"signal": "observation.state", "action": "action"}
    assert "motor_0 to motor_5" in ctx["state_note"] and ctx["state_note"].endswith(f.NAME_FREE_NOTE)
    e = me.load(ep)
    values, act = me.unread_state(e)
    assert values.shape == (n, 6) and act.shape == (n, 6)

    jumps = stream_pairing.jumps(ep)
    leap = max(jumps["events"], key=lambda ev: ev["step"])
    assert leap["value"] == "motor_2" and leap["unit"] == "% of range" and leap["t_s"] == pytest.approx(2.0, abs=0.04)
    # measured against motor_2's own observed range, which the leap widens
    share = 100 * (values[60, 2] - values[59, 2]) / stream_pairing.value_ranges(values)[2]
    assert share > 25 and leap["step"] == pytest.approx(share, rel=0.02) and leap["camera"] == me.anchor(e)
    # the camera changes as much at the leap as at every other frame, so nothing it shows leapt: flagged
    assert leap["visual_jump"] is False and jumps["flagged"], jumps

    sv = stream_pairing.state_values(ep)
    assert sv["values"] == 6 and not sv["stuck"] and sv["constant_values"] == []
    assert sv["still_run"]["seconds"] == pytest.approx(100 / 30, abs=0.05), sv
    assert sv["still_run"]["camera_moving"] and sv["flagged"]
    assert sv["follower_lag_frames"] == pytest.approx(3.0, abs=0.3), sv
    # the stretch is a still span for choosing frames, found on the state alone while the action keeps moving (every
    # signal together, as before, gave none)
    assert any(a <= 201 and b >= n - 2 for a, b in me.plan(e)["quiet_spans"]), me.plan(e).get("quiet_spans")

    checks = capture_qc.assess(capture_qc.extract(ep))["checks"]
    assert checks["nonfinite_signal"]["status"] == "fired", checks["nonfinite_signal"]
    assert checks["nonfinite_signal"]["events"][0]["t_s"] == pytest.approx(1.0, abs=0.04)
    assert checks["missing_canonical_signal"]["status"] == "clear"
    assert checks["invalid_state_shape"]["status"] == "not_assessed"
    # nothing reads a value as a gripper or an angle
    assert stream_pairing.grippers(ep) is None and stream_pairing.pairing(ep) is None
    for c in capture_qc.GRIPPER_CHECKS:
        assert checks[c]["status"] == "not_assessed", (c, checks[c])


def test_a_clean_state_with_no_names_passes_and_a_frozen_one_is_flagged(tmp_path):
    """A smooth recording with no leap, gap or stop is clear on every one of these checks, and one whose every value
    reads the same at every frame is flagged as stuck."""
    from checks import stream_pairing
    rng = np.random.default_rng(1)
    state = _koch(240, rng)
    ctx, ep = _convert(tmp_path / "clean", state, None)
    assert ctx["unread_state"]["signal"] == "observation.state"
    jumps = stream_pairing.jumps(ep)
    assert not jumps["flagged"] and not [e for e in jumps["events"] if e["step"] >= 10], jumps
    sv = stream_pairing.state_values(ep)
    assert not sv["flagged"] and "still_run" not in sv and sv["follower_lag_frames"] is None, sv
    ctx, ep = _convert(tmp_path / "frozen", np.tile(state[:1], (240, 1)), None)
    sv = stream_pairing.state_values(ep)
    assert sv["stuck"] and sv["flagged"] and sv["constant_values"] == MOTORS, sv


def test_a_state_the_checks_read_by_name_is_not_read_again(tmp_path):
    """An arm of named joints and a gripper keeps its own checks: no unread_state, and state_values does not run."""
    from checks import stream_pairing
    from test_prepare import joint_names
    rng = np.random.default_rng(2)
    root = tmp_path / "ds"
    state = np.cumsum(rng.normal(0, 0.01, (60, 14)), axis=0)
    _lerobot(root, {0: {"observation.state": list(state.astype(np.float32))}},
             feats={"observation.state": {"dtype": "float32", "shape": [14], "names": joint_names()}}, n_video=60)
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "t", 900)
    ctx = _episode_ctx(tmp_path / "eps", rep, "000000")
    assert ctx["state_kind"] == "joints" and "unread_state" not in ctx, ctx.get("state_note")
    ep = next(d for d in (tmp_path / "eps").iterdir() if (d / "context.json").exists())
    assert stream_pairing.state_values(ep) is None


def test_the_page_words_a_named_arm_in_motor_range_as_an_arm():
    """A named SO-101 arm in motor range reports its leaps in "% of range" too, so the page tells an unnamed state's
    leap by its actor ("recorded state"), never by the unit (tests/jump_rows.js)."""
    import shutil
    import subprocess
    r = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("jump_rows.js"))], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_a_still_state_beside_a_frozen_camera_is_not_flagged(tmp_path, monkeypatch):
    """A camera whose picture never changes (duplicated or frozen frames) has no motion to compare with, so a still
    stretch of the state beside it is not "the camera keeps changing" (a median change of 0 against 0)."""
    from checks import stream_pairing
    rng = np.random.default_rng(3)
    state = _koch(300, rng)
    state[150:300] = state[150]
    ctx, ep = _convert(tmp_path, state, None)
    monkeypatch.setattr(stream_pairing, "stream_motion", lambda e, cam: np.zeros(300))
    sv = stream_pairing.state_values(ep)
    assert sv["still_run"]["camera_moving"] is False and not sv["flagged"], sv


def test_a_named_state_left_out_for_its_units_is_not_read_as_unnamed(tmp_path):
    """Two named arms whose joints read in degrees under a radian unit are left out of the kinematic checks for their
    units, not their layout: their values have names, so no unread_state, no state_values and no name-free note."""
    from checks import stream_pairing
    from test_prepare import joint_names
    n = 90
    t = np.arange(n) / 30
    state = 40 * np.sin(t[:, None] * 2 + np.arange(14)) + 50
    state[:, 6] = state[:, 13] = 0.5
    root = tmp_path / "ds"
    _lerobot(root, {0: {"observation.state": list(state.astype(np.float32))}},
             feats={"observation.state": {"dtype": "float32", "shape": [14], "names": joint_names()}}, n_video=n)
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "t", 900)
    ctx = _episode_ctx(tmp_path / "eps", rep, "000000")
    assert ctx["state_kind"] == "none" and "degrees" in ctx["state_note"], ctx.get("state_note")
    assert "unread_state" not in ctx and not ctx["state_note"].endswith(f.NAME_FREE_NOTE), ctx["state_note"]
    ep = next(d for d in (tmp_path / "eps").iterdir() if (d / "context.json").exists())
    assert stream_pairing.state_values(ep) is None
