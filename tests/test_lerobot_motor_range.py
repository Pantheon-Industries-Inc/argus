"""LeRobot's motor bus records SO-100, SO-101 and Koch joints ("<motor>.pos") as -100 to 100 across the arm's
calibrated range, clamped at both ends, by default until February 2026 (#298). Those readings pass the degree evidence
(three joints past one turn, none past 720), so lerobot/svla_so101_pickplace and every dataset like it was read as
degrees and converted to radians. Now a joint reading exactly 100 with none past it, or motor names in the v2.x format,
read as that range, and motor names whose readings neither decides stay out of the checks as undecided, each with a
note saying so. Readings past 100, a declared unit and the old API's names (main_shoulder_pan) keep their reading."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from prepare import formats as f
from test_formats import _episode_ctx, _lerobot

SO101 = ["shoulder_pan.pos", "shoulder_lift.pos", "elbow_flex.pos", "wrist_flex.pos", "wrist_roll.pos", "gripper.pos"]
OLD_API = ["main_shoulder_pan", "main_shoulder_lift", "main_elbow_flex", "main_wrist_flex", "main_wrist_roll",
           "main_gripper"]


def _rows(n: int, rng, reach: float = 95.0) -> np.ndarray:
    """n frames of one SO-101 in LeRobot's -100 to 100 range, shaped as lerobot/svla_so101_pickplace's episode 0 reads
    (shoulder_lift near -99, elbow_flex near 99, wrist_roll near -90), with joints peaking at reach, and a gripper
    opening of 0 to 33."""
    t = np.arange(n) / 30
    centre = np.array([0, -60, 60, 65, -55])
    swing = np.array([reach, reach - 60, reach - 60, reach - 65, reach - 55])
    joints = centre + swing * np.sin(t[:, None] * 2 * np.pi / max(t[-1], 1e-9) + np.arange(5))
    return np.column_stack([joints, 16 + 16 * np.sin(t)]) + rng.normal(0, 0.01, (n, 6))


def _convert(tmp: Path, names, state, action=None, stats=None, units=None, more=()) -> dict:
    """The context of episode 0 of a LeRobot v2.1 dataset of state (and action), with more episodes of state after it
    and stats as its meta/episodes_stats.jsonl rows."""
    root = tmp / "ds"
    cols = {"observation.state": list(state.astype(np.float32))}
    feats = {"observation.state": {"dtype": "float32", "shape": [6], "names": names, **(units or {})}}
    if action is not None:
        cols["action"] = list(action.astype(np.float32))
        feats["action"] = {"dtype": "float32", "shape": [6], "names": names}
    _lerobot(root, {0: cols, **{i + 1: {"observation.state": list(m.astype(np.float32))} for i, m in enumerate(more)}},
             feats=feats)
    if stats is not None:
        (root / "meta" / "episodes_stats.jsonl").write_text(
            "".join(json.dumps({"episode_index": i, "stats": s}) + "\n" for i, s in enumerate(stats)))
    rep = f.convert(root, "teleop_arms", tmp / "eps", "t", 900)
    return _episode_ctx(tmp / "eps", rep, "000000")


def test_a_command_clamped_at_100_reads_as_the_motor_range_not_degrees(tmp_path):
    """svla_so101_pickplace's state stays within 99.4, while its action reaches exactly -100 (shoulder_lift) and 100
    (elbow_flex). The old code read the joints as degrees from their reach; now the clamp decides the range."""
    state = _rows(30, np.random.default_rng(0))
    action = state + 0.5
    action[3, 1], action[7, 2] = -100.0, 100.0
    ctx = _convert(tmp_path, SO101, state, action)
    assert ctx["state_kind"] == "none", ctx.get("state_contract")
    note = ctx["state_note"]
    assert "LeRobot's -100 to 100 motor range, not degrees" in note
    assert "shoulder_lift.pos, elbow_flex.pos read exactly -100 or 100" in note
    assert "5 joints and then a gripper per arm" in note and "calibration" in note
    assert "state_contract" not in ctx


def test_a_clamp_in_another_episode_decides_the_dataset(tmp_path):
    """An episode whose own readings never reach the clamp is read with the dataset's recorded per-episode extremes
    (meta/episodes_stats.jsonl), so every episode of one dataset gets one reading."""
    state = _rows(30, np.random.default_rng(1), reach=90.0)
    other = _rows(30, np.random.default_rng(5), reach=90.0)
    other[4, 1] = -100.0
    recorded = [{"observation.state": {"min": m.min(0).tolist(), "max": m.max(0).tolist()}} for m in (state, other)]
    ctx = _convert(tmp_path, SO101, state, stats=recorded, more=[other])
    assert ctx["state_kind"] == "none" and "shoulder_lift.pos reads exactly -100 or 100" in ctx["state_note"]


def test_motor_names_in_the_v21_format_read_as_the_range(tmp_path):
    """LeRobot wrote v2.1 datasets before its arms recorded degrees by default: of 175 well formed SO-100/SO-101
    datasets in that format on the Hub, none reads past 101.2."""
    ctx = _convert(tmp_path, SO101, _rows(30, np.random.default_rng(2), reach=97.0))
    assert ctx["state_kind"] == "none"
    assert "LeRobot writes its v2.1 format with motor-named joints in that range by default" in ctx["state_note"]


def test_motor_names_that_nothing_decides_stay_out_as_undecided():
    state = _rows(30, np.random.default_rng(3), reach=97.0)
    roles = [None] * 6
    found = f.lerobot_motor_range(state, SO101, roles, [None] * 6, "teleop_arms", version="v3.0")
    assert found["basis"] == "undecided" and found["clamped_joints"] == []
    note = f.motor_range_note(found)
    assert "fits both degrees and LeRobot's -100 to 100 motor range" in note and "units" in note
    # a command with the same names that reaches the clamp decides it
    action = state.copy()
    action[0, 0] = 100.0
    assert f.lerobot_motor_range(state, SO101, roles, [None] * 6, "teleop_arms", action=action, action_names=SO101,
                                 version="v3.0")["basis"] == "clamped"
    # a command past 100 (a policy's output is not clamped) leaves the state's reading as it was
    action[1, 2] = 140.0
    assert f.lerobot_motor_range(state, SO101, roles, [None] * 6, "teleop_arms", action=action, action_names=SO101,
                                 version="v3.0")["basis"] == "clamped"
    # a command named otherwise is not read against the state's joints
    assert f.lerobot_motor_range(state, SO101, roles, [None] * 6, "teleop_arms", action=action,
                                 action_names=OLD_API, version="v3.0")["basis"] == "undecided"


@pytest.mark.parametrize("case", ["past_100", "declared_degrees", "old_api_names"])
def test_readings_the_range_cannot_explain_keep_their_reading(tmp_path, case):
    """A reading past 100 rules the clamped range out even beside an exact 100, a declared unit is read as declared,
    and the API before the motor bus (main_shoulder_pan) recorded degrees only, so each is still converted."""
    state = _rows(30, np.random.default_rng(4))
    names, units = SO101, None
    if case == "past_100":
        state[5, 1], state[9, 2] = -100.0, 104.0
    elif case == "declared_degrees":
        state[5, 1] = -100.0
        units = {"units": ["deg"] * 5 + [None]}
    else:
        names = OLD_API
    ctx = _convert(tmp_path, names, state, units=units)
    assert ctx["state_kind"] == "joints", ctx.get("state_note")
    assert ctx["state_contract"]["unit_conversion"]["from"] == "deg"
