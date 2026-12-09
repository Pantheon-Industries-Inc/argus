"""The kinematic checks read each arm as its joints and then its gripper. They used to need exactly six joints and a
gripper per arm, so a Franka in DROID (joint_0 .. joint_6 and gripper, 8 values per frame) read "Kinematic checks
unavailable: the recorded state has 8 values per frame, and our checks expect 7 per arm", and ALOHA, whose names give
two arms of six joints and a gripper but whose dataset declares no unit, read "physical state units are undeclared".
Now the value names settle each arm's joints and gripper whatever the count, the arm's width is recorded in the state
contract and read by every check, and joint readings with no declared unit are read as radians only when they leave
no other unit. A layout the names do not settle keeps the checks off with a note that says what is missing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from prepare import formats as f
from test_formats import _lerobot

DROID = [f"joint_{i}" for i in range(7)] + ["gripper"]
FRANKA_PAIR = [f"left_joint{i}" for i in range(1, 8)] + ["left_gripper"] + \
              [f"right_joint{i}" for i in range(1, 8)] + ["right_gripper"]
ALOHA = [f"{side}_{j}" for side in ("left", "right") for j in ("waist", "shoulder", "elbow", "forearm_roll",
                                                                 "wrist_angle", "wrist_rotate", "gripper")]


def _franka_rows(n: int, arms: int, scale: float = 1.0) -> np.ndarray:
    """n frames of arms of seven joints in radians as a Franka records them (joint 4 near -2.4, joint 6 near 2.2, so
    an arm reaching through a task reads beyond 1.05 rad) and a gripper from 0 to 0.8, times scale."""
    t = np.arange(n) / 15
    cols = []
    for a in range(arms):
        rest = (0.0, 0.2, 0.0, -2.2, 0.0, 2.2, 0.8)
        cols += [rest[j] + 0.3 * np.sin(t + j + a) for j in range(7)] + [0.4 + 0.4 * np.sin(2 * t + a)]
    return np.stack(cols, axis=1) * scale


def _prepared(tmp: Path, names, rows: np.ndarray, *, units=None, action: bool = False):
    root = tmp / "ds"
    cols = {"observation.state": list(rows.astype(np.float32))}
    feat = {"dtype": "float32", "shape": [rows.shape[1]]}
    if names is not None:
        feat["names"] = names
    if units is not None:
        feat["units"] = units
    feats = {"observation.state": feat}
    if action:
        cols["action"] = list((rows + 0.01).astype(np.float32))
        feats["action"] = dict(feat)
    _lerobot(root, {0: cols}, feats=feats)
    rep = f.convert(root, "teleop_arms", tmp / "eps", "t", 900)
    ep = tmp / "eps" / rep["episodes"][0]["episode_id"]
    from label import episode as me
    return ep, me.load(ep)


@pytest.mark.parametrize("names,arms", [(DROID, 1), (FRANKA_PAIR, 2)])
def test_an_arm_of_seven_named_joints_and_a_gripper_joins_the_checks(tmp_path, names, arms):
    """DROID's Franka (and two of them) joins the kinematic checks with eight values per arm, recorded as the
    contract's arm_width, and every reader of the prepared state steps through the arms by it."""
    rows = _franka_rows(30, arms)
    ep, e = _prepared(tmp_path, {"axes": names} if arms == 1 else names, rows, action=True)
    ctx = e["context"]
    assert ctx["state_kind"] == "joints", ctx.get("state_note")
    assert "state_note" not in ctx
    proof = ctx["state_contract"]
    assert proof["arm_width"] == 8
    # the joints read as radians from their readings, unchanged, and the gripper keeps its own unit
    assert [proof["units"][c] for c in range(len(names)) if c % 8 != 7] == ["rad"] * 7 * arms
    assert proof["unit_conversion"]["from"] == "undeclared" and proof["unit_conversion"]["basis"] == "readings"
    st = np.asarray(e["state"], dtype=np.float64)
    assert st.shape == (30, 8 * arms) and np.allclose(st, rows, atol=1e-5)
    from prepare.state_contract import prepared_state_problem
    assert prepared_state_problem(ctx, st.shape[1]) is None
    from label import episode as me
    assert me.arm_width(e) == 8 and len(me.actors(e)) == arms
    from label.state import still_tolerance
    tol = still_tolerance("joints", st.shape[1], width=me.arm_width(e))
    assert tol.shape == (8 * arms,) and tol[7] != tol[6]          # the gripper's tolerance sits eighth
    from checks import capture_qc
    out = capture_qc.canonical_states(e)
    # the canonical layout holds each arm's gripper seventh, read from the arm's eighth value
    assert out["shape_ok"] and out["kind"] == "joints"
    for g in range(arms):
        assert np.allclose(out["states"][:, 7 * g + 6], rows[:, 8 * g + 7], atol=1e-5)
        assert out["valid"][:, 7 * g + 6].all()
    from checks import stream_pairing
    speed = stream_pairing.actor_speed(e, 0)
    expect = np.degrees(np.abs(np.diff(rows[:, :7], axis=0)).sum(axis=1))
    assert np.allclose(speed, expect, rtol=1e-4)
    # the gripper check reads the eighth value, which moves, so no arm's gripper is flat
    channels = stream_pairing.grippers(ep)
    assert not any(v.get("flat") for v in channels.values() if isinstance(v, dict))


def test_a_contract_whose_arm_width_disagrees_with_its_names_is_rebuilt(tmp_path):
    rows = _franka_rows(30, 1)
    _, e = _prepared(tmp_path, {"axes": DROID}, rows)
    from prepare.state_contract import REBUILD, prepared_state_problem
    ctx = json.loads(json.dumps(e["context"]))
    assert prepared_state_problem(ctx, 8) is None
    ctx["state_contract"].pop("arm_width")
    assert prepared_state_problem(ctx, 8) == REBUILD
    ctx["state_contract"]["arm_width"] = 4
    assert prepared_state_problem(ctx, 8) == REBUILD


def test_alohas_undeclared_radians_join_the_checks(tmp_path):
    """ALOHA names two arms of six joints and a gripper but declares no unit; its joints reach 1.2 to 1.5 rad and
    never one turn, which only radians explain, so it joins the checks at seven values per arm as before."""
    t = np.arange(60) / 50
    rows = np.stack([0.6 * np.sin(t + j) + (1.0 if j % 7 == 2 else 0) for j in range(14)], axis=1)
    _, e = _prepared(tmp_path, ALOHA, rows)
    ctx = e["context"]
    assert ctx["state_kind"] == "joints", ctx.get("state_note")
    assert "arm_width" not in ctx["state_contract"]
    from label import episode as me
    assert me.arm_width(e) == 7


@pytest.mark.parametrize("scale,why", [
    (1 / 2.5, "a value normalised to -1 to 1 never reaches 1.05"),
    (180 / np.pi, "degrees: joints reach past one turn"),
])
def test_undeclared_joint_readings_that_leave_another_unit_keep_the_checks_off(tmp_path, scale, why):
    rows = _franka_rows(30, 1, scale)
    rows[:, 7] = np.clip(rows[:, 7], 0, 1)
    _, e = _prepared(tmp_path, {"axes": DROID}, rows)
    ctx = e["context"]
    if scale > 1 and ctx["state_kind"] == "joints":
        # degrees proven by the readings are converted, as before (degree_evidence)
        assert ctx["state_contract"]["unit_conversion"]["from"] == "deg"
        return
    assert ctx["state_kind"] == "none", why
    assert "no unit is declared for the joint positions" in ctx["state_note"], ctx["state_note"]


def test_declared_degrees_on_a_seven_joint_arm_are_converted(tmp_path):
    rows = _franka_rows(30, 1)
    deg = rows.copy()
    deg[:, :7] = np.degrees(rows[:, :7])
    _, e = _prepared(tmp_path, {"axes": DROID}, deg, units=["deg"] * 7 + [None])
    ctx = e["context"]
    assert ctx["state_kind"] == "joints", ctx.get("state_note")
    assert np.allclose(np.asarray(e["state"])[:, :7], rows[:, :7], atol=1e-4)


@pytest.mark.parametrize("names,missing", [
    (None, "names none of them"),
    ([f"motor_{i}" for i in range(7)], "name no joint, gripper or pose axis"),
    ([f"joint_{i}" for i in range(8)], "8 joints and no gripper"),
    ([f"left_joint{i}" for i in range(1, 8)] + ["left_gripper"] + [f"right_joint{i}" for i in range(1, 7)]
     + ["right_gripper"], "do not give the same named joints and then one gripper for each"),
    (["x", "y", "z", "rx", "ry", "rz", "rw", "gripper"], "quaternion"),
])
def test_a_layout_the_names_do_not_settle_says_what_is_missing(names, missing):
    dims = len(names) if names else 7
    kind, note = f.physical_state_layout(dims, "teleop_arms", names)
    assert kind == "none" and missing in note, note
    assert "values per frame" in note


def test_joint_arms_reads_only_named_joints_and_a_gripper():
    assert f.joint_arms(8, "teleop_arms", DROID) == 1
    assert f.joint_arms(16, "teleop_arms", FRANKA_PAIR) == 2
    assert f.arm_groups(8, "teleop_arms", DROID) == ("joints", None, 8)
    assert f.arm_groups(14, "teleop_arms", ALOHA)[::2] == ("joints", 7)
    # velocities, positions on axes, a gripper first, a hand rig and repeated names are no arm
    assert f.joint_arms(8, "teleop_arms", [f"joint_{i}_vel" for i in range(7)] + ["gripper"]) is None
    assert f.joint_arms(8, "teleop_arms", ["gripper"] + [f"joint_{i}" for i in range(7)]) is None
    assert f.joint_arms(8, "handheld_gripper", DROID) is None
    assert f.joint_arms(8, "teleop_arms", ["joint_0"] * 7 + ["gripper"]) is None
    assert f.joint_arms(2, "teleop_arms", ["joint_0", "gripper"]) is None


def test_radian_evidence():
    franka = _franka_rows(30, 1)
    cols = list(range(7))
    assert f.radian_evidence(franka, cols) == pytest.approx(np.abs(franka[:, :7]).max(), abs=1e-3)
    assert f.radian_evidence(franka / 2.5, cols) is None                   # normalised -1 to 1
    assert f.radian_evidence(np.degrees(franka), cols) is None             # degrees
    assert f.radian_evidence(franka * 100 / np.pi, cols) is None           # LeRobot's -100 to 100
    two = np.concatenate([franka, franka / 3], axis=1)
    assert f.radian_evidence(two, cols + list(range(8, 15))) is None       # each arm must show it


def test_an_mcap_franka_arm_with_its_gripper_is_read_as_the_state():
    """sensor_msgs/JointState names its values: a Franka arm's seven joints and its gripper on one channel is an arm
    the checks read, eight values wide; the same joints with no gripper still is not."""
    q = np.arange(0, 3, 1 / 30)
    t = np.arange(-0.1, 3.1, 0.01)
    pos = np.stack([np.sin(t + j) * 0.5 + (j == 3) * -2.0 for j in range(7)] + [0.04 + 0.03 * np.sin(t)], axis=1)
    streams = {"/joint_states": {"t": t, "pos": pos, "names": [f"fr3_joint{j}" for j in range(1, 8)]
                                 + ["fr3_finger_joint1_gripper"]}}
    state, action, note = f.joint_state(streams, q)
    assert note is None and state.shape == (len(q), 8)
    ctx = {"state_kind": "joints"}
    f.record_joint_state_identity(ctx, streams)
    assert ctx["state_contract"]["arm_width"] == 8 and f.state_arm_width(ctx) == 8
    bare = {"/joint_states": {"t": t, "pos": pos[:, :7], "names": [f"fr3_joint{j}" for j in range(1, 8)]}}
    state, _, note = f.joint_state(bare, q)
    assert state is None and "7 joints and no gripper" in note
