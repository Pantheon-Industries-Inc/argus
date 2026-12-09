"""LeRobot's motor bus records SO-100, SO-101 and Koch joints ("<motor>.pos") as -100 to 100 across the arm's
calibrated range, clamped at both ends, by default until February 2026 (#298). Those readings pass the degree evidence
(three joints past one turn, none past 720), so lerobot/svla_so101_pickplace and every dataset like it was read as
degrees and converted to radians. Now a joint reading exactly 100 with none past it, or motor names in the v2.x format,
read as that range, and so do motor names whose readings neither decides. Those joints join the checks as recorded,
and every joint check reads them as a share of the range, with a reader issue saying so. Readings past 100, a declared
unit and the old API's names (main_shoulder_pan) keep their reading."""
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


def _issue(ctx: dict) -> str:
    """The reader issue's text on joints read as LeRobot's motor range (one per episode)."""
    found = [i["what"] for i in ctx.get("reader_issues") or [] if i["kind"] == f.JOINT_RANGE_ISSUE]
    assert len(found) == 1, ctx.get("reader_issues")
    return found[0]


def _range_joints(ctx: dict, basis: str) -> None:
    """The episode's joints read as recorded in LeRobot's range: kind joints, each arm's held sixth joint added, the
    contract recording the range on every joint column, and a span of 200 for the checks."""
    assert ctx["state_kind"] == "joints" and "state_note" not in ctx, ctx.get("state_note")
    proof = ctx["state_contract"]
    assert proof["unit_conversion"]["from"] == f.MOTOR_RANGE_UNIT and proof["unit_conversion"]["basis"] == basis
    assert proof["unit_conversion"]["columns"] == [0, 1, 2, 3, 4, 5]
    assert proof["units"][:6] == [f.MOTOR_RANGE_UNIT] * 6 and proof["absent_joints"]["columns"] == [5]
    assert f.state_joint_span(ctx) == 200.0


def _convert(tmp: Path, names, state, action=None, stats=None, units=None, more=(), n_video: int = 30) -> dict:
    """The context of episode 0 of a LeRobot v2.1 dataset of state (and action), with more episodes of state after it
    and stats as its meta/episodes_stats.jsonl rows."""
    root = tmp / "ds"
    cols = {"observation.state": list(state.astype(np.float32))}
    feats = {"observation.state": {"dtype": "float32", "shape": [6], "names": names, **(units or {})}}
    if action is not None:
        cols["action"] = list(action.astype(np.float32))
        feats["action"] = {"dtype": "float32", "shape": [6], "names": names}
    _lerobot(root, {0: cols, **{i + 1: {"observation.state": list(m.astype(np.float32))} for i, m in enumerate(more)}},
             feats=feats, n_video=n_video)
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
    _range_joints(ctx, "clamped")
    assert ctx["state_contract"]["unit_conversion"]["clamped_joints"] == ["shoulder_lift.pos", "elbow_flex.pos"]
    # the command has the state's names and reads in the same range, so it joins the checks with it
    assert ctx["state_contract"]["action"]["unit_conversion"]["from"] == f.MOTOR_RANGE_UNIT
    note = _issue(ctx)
    assert "LeRobot's -100 to 100 motor range, not degrees" in note
    assert "shoulder_lift.pos, elbow_flex.pos read exactly -100 or 100" in note
    assert "calibration" in note and "share of that range" in note and "not computed" in note


def test_a_clamp_in_another_episode_decides_the_dataset(tmp_path):
    """An episode whose own readings never reach the clamp is read with the dataset's recorded per-episode extremes
    (meta/episodes_stats.jsonl), so every episode of one dataset gets one reading."""
    state = _rows(30, np.random.default_rng(1), reach=90.0)
    other = _rows(30, np.random.default_rng(5), reach=90.0)
    other[4, 1] = -100.0
    recorded = [{"observation.state": {"min": m.min(0).tolist(), "max": m.max(0).tolist()}} for m in (state, other)]
    ctx = _convert(tmp_path, SO101, state, stats=recorded, more=[other])
    _range_joints(ctx, "clamped")
    assert "shoulder_lift.pos reads exactly -100 or 100" in _issue(ctx)


def test_motor_names_in_the_v21_format_read_as_the_range(tmp_path):
    """LeRobot wrote v2.1 datasets before its arms recorded degrees by default: of 175 well formed SO-100/SO-101
    datasets in that format on the Hub, none reads past 101.2."""
    ctx = _convert(tmp_path, SO101, _rows(30, np.random.default_rng(2), reach=97.0))
    _range_joints(ctx, "format")
    assert "LeRobot writes its v2.1 format with motor-named joints in that range by default" in _issue(ctx)


def test_motor_names_that_nothing_decides_stay_out_as_undecided():
    state = _rows(30, np.random.default_rng(3), reach=97.0)
    roles = [None] * 6
    found = f.lerobot_motor_range(state, SO101, roles, [None] * 6, "teleop_arms", version="v3.0")
    assert found["basis"] == "undecided" and found["clamped_joints"] == []
    note = f.motor_range_note(found)
    assert "fits both degrees and LeRobot's -100 to 100 motor range" in note and "never as angles" in note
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


def test_scale_free_checks_run_on_joints_in_the_motor_range(tmp_path):
    """Until now (731837c) an SO-101 in the range had no state for any check. The checks that need no angle run on
    it: a gripper that never moves is flagged, a step of 30% of a joint's range in one frame is a recorded jump, a
    still stretch is found with a tolerance of the same encoder counts as 0.25 degrees (0.14 of the 200-unit range),
    and motion reads as a percent of the range, never degrees."""
    rng = np.random.default_rng(6)
    n = 240
    state = _rows(n, rng)
    state[:, 0] = 20 * np.sin(np.arange(n) / 40) + rng.normal(0, 0.01, n)
    state[45:, 0] += 60.0                                    # shoulder_pan steps 30% of its range in one frame
    state[:, 5] = 12.0                                       # a gripper that never moves
    state[120:, :5] = state[120, :5] + rng.normal(0, 0.01, (n - 120, 5))     # the arm holds still for 4s
    action = state + 0.5
    action[3, 1] = -100.0                                    # the command's clamp decides the range
    ctx = _convert(tmp_path, SO101, state, action, n_video=n)
    _range_joints(ctx, "clamped")
    from label import episode as me
    from label import state as ms
    from checks import stream_pairing
    ep = next(d for d in (tmp_path / "eps").iterdir() if (d / "context.json").exists())
    e = me.load(ep)
    assert me.joint_span(e) == 200.0 and me.state_kind(e) == "joints"
    st = np.asarray(e["state"], dtype=np.float64)
    # the joints are read as recorded, not converted to radians, with the held sixth joint at 0
    assert np.allclose(st[:, [0, 1, 2, 3, 4, 6]], state, atol=1e-3) and not st[:, 5].any()
    speed = stream_pairing.actor_speed(e, 0)
    assert speed[44] == pytest.approx(100 * np.abs(np.diff(st[44:46, :5], axis=0)).sum() / 200, rel=1e-3)
    channels = stream_pairing.grippers(ep)
    assert channels["flagged"] and any(v.get("flat") for v in channels["actors"].values()), channels
    jumps = stream_pairing.jumps(ep)
    leap = max(jumps["events"], key=lambda ev: ev["step"])
    assert leap["t_s"] == pytest.approx(1.5, abs=0.04), jumps
    assert leap["unit"] == "% of range" and leap["step"] == pytest.approx(30, abs=1)
    assert ms.still_tolerance("joints", 7, width=7, span=200.0)[0] == pytest.approx(0.25 / 360 * 200)
    spans = ms.still_spans(st, fps=30, kind="joints", width=7, span=me.joint_span(e))
    assert any(a <= 121 and b >= n - 2 for a, b in spans), spans
    # read as radians, the same 0.01 dither is far inside 0.25 degrees and moving joints never hold still: the span
    # is what makes the stretch, not the noise
    motion = ms.recorded_joint_motion(st, [40, 50], ["arm"], width=7, span=200.0)
    assert motion[0]["arms"]["arm"]["max_pct"] == pytest.approx(30, abs=3) and "max_deg" not in motion[0]["arms"]["arm"]
