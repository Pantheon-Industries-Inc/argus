"""SO-100, SO-101 and Koch arms record five joints and a gripper (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex,
wrist_roll, gripper), the most common LeRobot arms. Their episodes read "Kinematic checks unavailable: the recorded state
has 6 values per frame, and our checks expect 7 per arm", because the checks read six joints and a gripper per arm. Now
the value names settle the joint count: an arm of five named joints and a gripper joins the checks with a sixth joint
held still at 0 after its fifth, which the state contract names and records, while every other layout keeps its own
reading (ALOHA's two arms of six joints and a gripper, a pose, unnamed or jointless values)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from prepare import formats as f
from test_formats import _lerobot

SO101 = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
KOCH = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex", "main_wrist_flex", "main_wrist_roll",
        "main_gripper"]
BIMANUAL = [f"{side}_{name}" for side in ("left", "right") for name in SO101]
ALOHA = [f"{side}_{j}" for side in ("left", "right") for j in ("waist", "shoulder", "elbow", "forearm_roll",
                                                                 "wrist_angle", "wrist_rotate", "gripper")]


def _arm_rows(n: int, arms: int, rng) -> np.ndarray:
    """n frames of arms of five joints in degrees (a reach well past one turn, as LeRobot's SO-101 records them) and a
    gripper opening from 0 to 100."""
    t = np.arange(n) / 30
    cols = []
    for a in range(arms):
        joints = [40 * np.sin(t + j + a) + (-100, -90, 85, 70, 0)[j] for j in range(5)]
        cols += joints + [50 + 45 * np.sin(2 * t + a)]
    return np.stack(cols, axis=1) + rng.normal(0, 0.01, (n, 6 * arms))


def _prepared(tmp: Path, names: list[str], rows: np.ndarray):
    root = tmp / "ds"
    _lerobot(root, {0: {"observation.state": list(rows.astype(np.float32))}},
             feats={"observation.state": {"dtype": "float32", "shape": [len(names)], "names": names}})
    rep = f.convert(root, "teleop_arms", tmp / "eps", "t", 900)
    ep = tmp / "eps" / rep["episodes"][0]["episode_id"]
    from label import episode as me
    return ep, me.load(ep)


@pytest.mark.parametrize("names,arms", [(SO101, 1), (KOCH, 1), (BIMANUAL, 2)])
def test_an_episode_of_five_joint_arms_joins_the_kinematic_checks(tmp_path, names, arms):
    rows = _arm_rows(30, arms, np.random.default_rng(0))
    ep, e = _prepared(tmp_path, names, rows)
    ctx = e["context"]
    assert ctx["state_kind"] == "joints", ctx.get("state_note")
    assert "state_note" not in ctx and "state_why" not in ctx
    st = np.asarray(e["state"], dtype=np.float64)
    assert st.shape == (30, 7 * arms)
    for g in range(arms):
        # the five joints, converted from the degrees their readings prove, then the held joint, then the gripper
        assert np.allclose(st[:, 7 * g:7 * g + 5], np.deg2rad(rows[:, 6 * g:6 * g + 5]), atol=1e-5)
        assert (st[:, 7 * g + 5] == 0).all()
        assert np.allclose(st[:, 7 * g + 6], rows[:, 6 * g + 5], atol=1e-4)
    proof = ctx["state_contract"]
    assert proof["absent_joints"]["columns"] == [7 * g + 5 for g in range(arms)]
    assert len(proof["names"]) == 7 * arms and sum(f.ABSENT_JOINT in n for n in proof["names"]) == arms
    assert [n for n in proof["names"] if f.ABSENT_JOINT not in n] == names
    # the prepared state passes the contract check every later computation runs first
    from prepare.state_contract import prepared_state_problem
    assert prepared_state_problem(ctx, st.shape[1]) is None
    # and the checks read it: the grippers' still spans and motion use the held joint's range of 0
    from label.state import still_tolerance
    assert still_tolerance("joints", st.shape[1]).shape == (7 * arms,)
    from checks import capture_qc
    out = capture_qc.canonical_states(e)
    assert out["shape_ok"] and out["kind"] == "joints" and out["valid"][:, 6].all()


def test_other_layouts_keep_their_own_reading():
    assert f.five_joint_arms(14, "teleop_arms", ALOHA) is None
    assert f.state_layout(14, "teleop_arms", ALOHA)[0] == "joints"
    for names in (["x", "y", "z", "roll", "pitch", "yaw"],                      # a pose with no gripper
                  [f"joint{i}" for i in range(1, 7)],                          # six joints and no gripper
                  ["gripper.pos"] + SO101[:5],                                  # the gripper first
                  [f"position_{i}" for i in range(6)],                          # indexed values
                  ["shoulder_pan.vel", "shoulder_lift.vel", "elbow_flex.vel", "wrist_flex.vel", "wrist_roll.vel",
                   "gripper.vel"]):                                            # velocities, not positions
        assert f.five_joint_arms(6, "teleop_arms", names) is None, names
    assert f.five_joint_arms(6, "handheld_gripper", SO101) is None
    assert f.five_joint_arms(6, "teleop_arms", None) is None


def test_unnamed_six_values_still_say_why_they_are_not_read(tmp_path):
    rows = _arm_rows(30, 1, np.random.default_rng(1))
    root = tmp_path / "ds"
    _lerobot(root, {0: {"observation.state": list(rows.astype(np.float32))}},
             feats={"observation.state": {"dtype": "float32", "shape": [6]}})
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "t", 900)
    ctx = json.loads((tmp_path / "eps" / rep["episodes"][0]["episode_id"] / "context.json").read_text())
    assert ctx["state_kind"] == "none" and "6 values per frame" in ctx["state_note"]
