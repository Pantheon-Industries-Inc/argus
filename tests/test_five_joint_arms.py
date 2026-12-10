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


def _prepared(tmp: Path, names: list[str], rows: np.ndarray, action: bool = False):
    root = tmp / "ds"
    cols = {"observation.state": list(rows.astype(np.float32))}
    feats = {"observation.state": {"dtype": "float32", "shape": [len(names)], "names": names}}
    if action:
        cols["action"] = list((rows + 0.5).astype(np.float32))
        feats["action"] = {"dtype": "float32", "shape": [len(names)], "names": names}
    _lerobot(root, {0: cols}, feats=feats)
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


@pytest.mark.parametrize("names,arms", [(SO101, 1), (BIMANUAL, 2)])
def test_no_reader_sees_the_held_joint(tmp_path, names, arms):
    """The held joint exists for the checks alone. The data dictionary (a download, and the dictionary every label
    carries) and the fields and context the labelling model inspects describe each arm as recorded, five joints and a
    gripper, with no held column, name or record, while the prepared state the checks read keeps it."""
    rows = _arm_rows(30, arms, np.random.default_rng(2))
    ep, e = _prepared(tmp_path, names, rows, action=True)
    ctx = e["context"]
    padded = np.asarray(e["state"])
    assert padded.shape[1] == 7 * arms and f.absent_columns(ctx["state_contract"]) == [7 * g + 5 for g in range(arms)]
    assert f.absent_columns(ctx["state_contract"], "action") == [7 * g + 5 for g in range(arms)]
    recorded = padded[:, [c for c in range(7 * arms) if c % 7 != 5]]
    from label import dictionary
    inv = dictionary.inventory([ep])
    assert f.ABSENT_JOINT not in json.dumps(inv)
    fields = {x["kind"]: x for x in inv["fields"] if x["kind"] in ("state", "action")}
    assert fields["state"]["shape"] == [6 * arms] and fields["state"]["names"] == names
    assert fields["action"]["shape"] == [6 * arms]
    # the summary is of the recorded values alone: a column of zeros would pull the mean and spread
    assert fields["state"]["summary"]["mean"] == pytest.approx(float(recorded.mean()), rel=1e-6)
    assert fields["state"]["summary"]["standard_deviation"] == pytest.approx(float(recorded.std()), rel=1e-6)
    view = f.recorded_context(ctx)
    assert view["state_contract"]["names"] == names and "absent_joints" not in view["state_contract"]
    assert view["state_contract"]["action"]["names"] == names
    assert view["state_contract"]["unit_conversion"]["columns"] == [c for g in range(arms) for c in range(6 * g, 6 * g + 5)]
    assert all(len(view["state_contract"][k]) == 6 * arms for k in ("units", "value_roles"))
    identities = [view["state_identity"]] if "state_identity" in view else view["state_identities"]
    assert [n for item in identities for n in item["names"]] == names and f.ABSENT_JOINT not in json.dumps(view)
    from label import evidence_access as ea
    access = ea.Access(e)
    assert f.ABSENT_JOINT not in json.dumps([x["public"] for x in access.fields.values()], default=str)
    inspectable = {x["public"]["name"]: x["value"] for x in access.fields.values()
                   if x["public"]["kind"] in ("context", "metadata")}
    assert "state_contract" in inspectable and f.ABSENT_JOINT not in json.dumps(inspectable, default=str)
    state = next(x["value"] for x in access.fields.values() if x["public"]["name"] == "state")
    assert np.array_equal(state, recorded)
    action = next(x["value"] for x in access.fields.values() if x["public"]["name"] == "action")
    assert action.shape == (30, 6 * arms)
    # the prepared arrays, which the checks read, are unchanged
    assert np.asarray(e["state"]).shape[1] == 7 * arms


def test_a_contract_with_no_held_joint_is_read_as_it_is():
    contract = {"names": ["a", "b"], "units": ["rad", None], "unit_conversion": {"columns": [0]}}
    ctx = {"state_contract": contract, "state_identity": {"names": ["a", "b"]}}
    assert f.absent_columns(contract) == [] and f.recorded_contract(contract) is contract
    assert f.recorded_context(ctx) is ctx


SO100_TWO_ARMS = [f"{side}_{name}" for side in ("left", "right") for name in
                  ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")]


@pytest.mark.parametrize("names,arms", [(SO101, 1), (KOCH, 1), (SO100_TWO_ARMS, 2), (ALOHA, None)])
def test_state_layout_reads_the_arm_as_convert_does(tmp_path, names, arms):
    """The data site writes a quote's checks note and the board header note from state_layout before any episode is
    prepared, and it said "Kinematic checks unavailable: the recorded state has 6 values per frame" for an SO-101 that
    convert then read as joints. Both now take the layout from arm_layout: SO-101, Koch and a two-arm SO-100 read as
    joints with no note, ALOHA's two arms of six joints and a gripper as before, and a prepared episode reads the same."""
    assert f.state_layout(len(names), "teleop_arms", names) == ("joints", None)
    assert f.arm_layout(len(names), "teleop_arms", names)[2] == arms
    if arms is None:
        return
    # the seven-value rule alone still refuses the recorded width, so only the shared reading admits it
    assert f.seven_value_layout(len(names), "teleop_arms", names)[0] == "none"
    rows = _arm_rows(30, arms, np.random.default_rng(3))
    _, e = _prepared(tmp_path, names, rows)
    assert e["context"]["state_kind"] == "joints"


def test_state_layout_still_explains_what_it_cannot_read():
    for names in (["x", "y", "z", "roll", "pitch", "yaw"], [f"joint{i}" for i in range(1, 7)], None):
        kind, note = f.state_layout(6, "teleop_arms", names)
        assert kind == "none" and note and note.startswith("Kinematic checks unavailable"), names
    assert f.state_layout(6, "handheld_gripper", SO101)[0] == "none"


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
