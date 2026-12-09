"""Recorded state: which frames to send, still spans, and the recorded motion shown to the model.

State arrives per frame as 7 values per arm or handheld gripper: 6 joint angles (rad) + gripper for
kind "joints" (MolmoAct2, ABC-130k, Galaxea), or x y z (m), roll pitch yaw (rad) + opening for kind
"ee_pose" (FastUMI, RealOmin, HABIT). An arm of another number of joints (a Franka's seven) has that many joint
angles and then its gripper, as wide as its state contract records (label/episode.py arm_width). The episode's
context.json declares the kind.

State is used for three things, all deterministic:

1. Frame selection: one instant every N s for the whole episode (N per rig, label/policy.py PERIODS),
   plus the first and last frame.
2. Still spans: a span is reported only when, over the whole span, every channel stayed inside its
   tolerance. It is handed to the model as the RECORDING'S CLAIM, to check against the video: a
   recording that stopped updating looks exactly like a still span.
3. Recorded motion per sampled interval (joint or pose deltas, gripper values), also as a claim to
   check: mounted cameras are rigid on their gripper, so the video must agree.

State is never turned into claims about grasps, releases, or contact. A closed gripper on a thin
object and an empty closed gripper differ by a few hundredths, so no threshold on it can say
"holding"; the gripper cameras show the fingers in every frame we send.

The joint tolerances are measured on MolmoAct2: joint encoders step in 0.022 deg ticks and a resting
arm dithers within ~0.1 deg over 10 s; a resting gripper reading wanders within ~0.006 of its 0 to 1 range.
STILL_JOINT_DEG (0.25 deg) and STILL_GRIP_FRAC (1% of the gripper's full range, 0.01 there) sit just above that
noise. Grippers are recorded in different units (Galaxea 0 to 100, RealOmni metres, 0 to about 0.10), so the
gripper's tolerance is a share of its own range: the range the episode's context declares ("gripper_range", from
the dataset's adapter), or for an upload the range measured across all its episodes (prepare/formats.py
measure_gripper_range). An episode with neither is taken as a 0 to 1 opening. Measured on Galaxea, a resting
gripper wanders by 0.016 at the 90th percentile and 0.22 at the 99th, under its 1.0 tolerance; the old fixed 0.01
split its still spans.
"""
from __future__ import annotations

import numpy as np

FPS = 30
STILL_JOINT_DEG = 0.25
STILL_GRIP_FRAC = 0.01      # of the gripper's full range
MIN_STILL_S = 3.0          # shorter pauses are already covered by the 1 fps grid
MOVING_EVERY_S = 1.0       # sample period while an arm moves
STILL_EVERY_S = 5.0        # sample period inside a still span (scene can still change)


# State kind "ee_pose" (FastUMI, RealOmin, HABIT) records no joints: the state is each gripper's pose (x, y, z in
# m, roll, pitch, yaw in rad) plus its opening. A still span there means no gripper moved more than 3 mm or
# turned more than 1 degree, and no opening changed by more than 0.01, over the whole span.
STILL_POSE_M = 0.003
STILL_POSE_DEG = 1.0


# Joints in LeRobot's -100 to 100 motor range (prepare/formats.py state_joint_span) have no angle, so a threshold on a
# joint is read there as a share of the range. One encoder count measures about 0.05 of the range's units on three
# SO-101 datasets (lerobot/svla_so101_pickplace, puneetpanwar/so101-table_cleanup, hachimada/so101_pick_place_red_2,
# measured 2026-12-09), so the 200-unit range spans about 4,000 of the arm's 4,096 encoder counts per turn, and a
# threshold of d degrees becomes d/360 of the range: the same encoder counts.
RANGE_TURN_DEG = 360.0


def joint_threshold(deg: float, span: float | None = None) -> float:
    """A joint threshold of deg degrees in the state's own unit: radians, or a share of span for joints in a range of
    that span (deg / RANGE_TURN_DEG of it)."""
    return float(np.radians(deg)) if span is None else deg / RANGE_TURN_DEG * float(span)


def gripper_full_range(ctx: dict) -> float | None:
    """The gripper's full range (open minus shut) in its recorded unit, from the context's "gripper_range"
    [shut, open]; None when the context does not give one."""
    r = ctx.get("gripper_range")
    try:
        return abs(float(r[1]) - float(r[0]))
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def still_tolerance(kind: str, dims: int, grip_range: float | None = None, width: int = 7,
                    span: float | None = None) -> np.ndarray:
    """Per-channel range allowed over a still span. kind "joints": 6 joint angles (rad) + gripper per
    arm, or joints in a range of span (joint_threshold). kind "ee_pose": x y z (m), roll pitch yaw (rad) + gripper per
    gripper. The gripper's is STILL_GRIP_FRAC of grip_range, its full range in its own unit (None: a 0 to 1 opening)."""
    grip = STILL_GRIP_FRAC * (1.0 if grip_range is None else float(grip_range))
    if kind == "joints":
        per = [joint_threshold(STILL_JOINT_DEG, span)] * (width - 1) + [grip]
    elif kind == "ee_pose":
        if width != 7:
            raise ValueError(f"an end-effector pose has 7 values per gripper, not {width}")
        per = [STILL_POSE_M] * 3 + [np.radians(STILL_POSE_DEG)] * 3 + [grip]
    else:
        raise ValueError(f"unknown state kind {kind!r}")
    if width < 2 or dims % width:
        raise ValueError(f"state has {dims} values per frame, not a multiple of {width}")
    return np.asarray(per * (dims // width), dtype=np.float64)


def _span_ok(seg: np.ndarray, tol: np.ndarray | None = None) -> bool:
    rng = seg.max(axis=0) - seg.min(axis=0)
    tol = still_tolerance("joints", seg.shape[1]) if tol is None else tol
    return bool((rng <= tol + 1e-12).all())


def spans_within(s: np.ndarray, tol: np.ndarray, need: int) -> list[tuple[int, int]]:
    """Maximal frame intervals [a, b] (inclusive) of at least need frames over which every column's range stays within
    tol. Greedy left to right: grow a span while the range test holds; a span that cannot reach need frames advances
    the start by one frame. A column with missing readings (NaN) is tested where it has readings. still_spans' search,
    shared with the quiet spans of signals (label/signals.py)."""
    s = np.asarray(s)
    s = s if np.issubdtype(s.dtype, np.floating) else s.astype(np.float64)   # a float32 signal is read as stored
    T = len(s)
    if T < need:
        return []
    # cheap necessary condition: frame-to-frame motion within tolerance on every channel (a missing reading: none),
    # a few thousand rows at a time, each in float64
    calm = np.ones(T, dtype=bool)
    step = max(1, (1 << 21) // max(1, s.shape[1]))
    for r0 in range(0, T - 1, step):
        d = np.abs(np.diff(np.asarray(s[r0:r0 + step + 1], dtype=np.float64), axis=0))
        calm[r0 + 1:r0 + 1 + len(d)] = (~(d > tol + 1e-12)).all(1)
    spans, i = [], 0
    while i + need <= T:
        if not calm[i]:
            i += 1
            continue
        lo, hi = np.asarray(s[i], dtype=np.float64), np.asarray(s[i], dtype=np.float64).copy()
        j = i + 1
        while j < T:
            sj = np.asarray(s[j], dtype=np.float64)
            lo2, hi2 = np.fmin(lo, sj), np.fmax(hi, sj)  # fmin and fmax skip a missing reading
            if ((hi2 - lo2) > tol + 1e-12).any():
                break
            lo, hi = lo2, hi2
            j += 1
        if j - i >= need:
            spans.append((i, j - 1))
            i = j
        else:
            i += 1
    return spans


def still_spans(state: np.ndarray, min_s: float = MIN_STILL_S, fps: float = FPS,
                kind: str = "joints", grip_range: float | None = None, width: int = 7,
                span: float | None = None) -> list[tuple[int, int]]:
    """Maximal frame intervals [a, b] (inclusive) of at least min_s where every arm (or handheld
    gripper) is at rest, by the whole-span range test above (grip_range: the gripper's full range, see
    still_tolerance), found by spans_within."""
    s = np.asarray(state, dtype=np.float64)
    need = int(round(min_s * fps))
    if len(s) < need:
        return []
    tol = still_tolerance(kind, s.shape[1], grip_range, width, span)
    # Physical stillness requires a reading on every channel at every frame.
    # Keep the signal helper's missing-tolerant search separate from this claim.
    finite = np.isfinite(s).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False]))
    spans = [(int(start + a), int(start + b))
             for start, stop in zip(edges[::2], edges[1::2])
             for a, b in spans_within(s[start:stop], tol, need)]
    for a, b in spans:  # invariant, so a caller can state it as fact
        assert _span_ok(s[a:b + 1], tol), (a, b)
    return spans


def sample_frames(T: int, spans: list[tuple[int, int]], fps: float = FPS,
                  moving_every_s: float = MOVING_EVERY_S, still_every_s: float = STILL_EVERY_S,
                  times_s: np.ndarray | None = None) -> list[int]:
    """Frame indices to send. Every moving stretch is sampled from its first frame at
    moving_every_s; every still span from its first frame at still_every_s; the frame right after
    a still span is the first frame of the next moving stretch, so the instant motion resumes is
    always sent; frame 0 and frame T-1 are always sent. A variable presentation clock
    selects the nearest source frame at each elapsed-time target, with ties going to
    the earlier frame. Regular clocks and legacy tied label clocks keep the original
    frame-stride selection."""
    if T <= 0:
        return []
    clock = None
    if times_s is not None:
        clock = np.asarray(times_s, dtype=float)
        intervals = np.diff(clock)
        if (clock.shape != (T,) or not np.isfinite(clock).all()
                or not np.isfinite(intervals).all() or np.any(intervals < 0)):
            raise ValueError('sampling requires one finite ordered presentation time per frame')
        if any(not np.isfinite(period) or period <= 0 for period in (moving_every_s, still_every_s)):
            raise ValueError('sampling cadence must be finite and positive')
        tolerance = max(1e-9, float(np.spacing(np.abs(clock).max())) * 4)
        # Unmarked saved episodes may retain tied capture stamps as their label clock.
        # They cannot order distinct frames; only an explicit producer repair changes that clock.
        if np.any(intervals == 0) or np.allclose(intervals, 1 / fps, rtol=1e-6, atol=tolerance):
            clock = None
    mv, st = max(1, int(round(moving_every_s * fps))), max(1, int(round(still_every_s * fps)))

    def stretch(start, stop, period, stride):
        if clock is None:
            return range(start, stop, stride)
        if start >= stop:
            return []
        elapsed = clock[start:stop] - clock[start]
        midpoints = elapsed[:-1] + np.diff(elapsed) / 2
        # Each frame owns the cadence targets between its neighbouring time midpoints.
        # Work is bounded by frame count even when the source has a very long gap.
        edges = np.floor((midpoints + tolerance) / period)
        lower = np.r_[-1., edges]
        upper = np.r_[edges, np.floor((elapsed[-1] + tolerance) / period)]
        return start + np.flatnonzero(upper > lower)

    picks = {0, T - 1}
    cur = 0
    for a, b in sorted(spans):
        picks.update(stretch(cur, a, moving_every_s, mv))        # moving stretch [cur, a)
        picks.update(stretch(a, b + 1, still_every_s, st))       # still span [a, b]
        cur = b + 1                            # motion resumes here
    picks.update(stretch(cur, T, moving_every_s, mv))
    return sorted(int(p) for p in picks if 0 <= p < T)


# Mounted cameras are rigid on their gripper, so the recorded state is checkable against the video, and a
# broken recording (a jump the video does not show, a state that stops updating while the demonstrator keeps
# moving) is a main failure mode. The model gets the recorded motion between consecutive sampled instants
# as a claim to check: pose deltas for end-effector state, joint deltas for joint state.


def _rot_zyx(rpy: np.ndarray) -> np.ndarray:
    """Rotation matrices for roll, pitch, yaw (rad), R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    R = np.empty(rpy.shape[:-1] + (3, 3))
    R[..., 0, 0] = cy * cp; R[..., 0, 1] = cy * sp * sr - sy * cr; R[..., 0, 2] = cy * sp * cr + sy * sr
    R[..., 1, 0] = sy * cp; R[..., 1, 1] = sy * sp * sr + cy * cr; R[..., 1, 2] = sy * sp * cr - cy * sr
    R[..., 2, 0] = -sp;     R[..., 2, 1] = cp * sr;                R[..., 2, 2] = cp * cr
    return R


def _turn_deg(rpy_a: np.ndarray, rpy_b: np.ndarray) -> float:
    Ra, Rb = _rot_zyx(rpy_a), _rot_zyx(rpy_b)
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def recorded_motion(state: np.ndarray, ks: list[int], names: list[str], moved=None) -> list[dict]:
    """Per interval between consecutive sampled frames, per gripper (7 values each: x y z m, roll pitch
    yaw rad, opening): net move (cm), the largest single-frame step inside the interval (cm), net turn
    (deg), and the opening at both ends, all straight from the recorded state. moved ([frames, grippers] bool,
    label/episode.py map_change_frames) marks the frames where a gripper's map changes: an interval touching one
    claims no move (map_change), only the opening at both ends."""
    s = np.asarray(state, dtype=np.float64)
    out = []
    for a, b in zip(ks, ks[1:]):
        row = {"a": a, "b": b, "grippers": {}}
        for g, name in enumerate(names):
            o = 7 * g
            xyz = s[a:b + 1, o:o + 3]
            crossed = moved is not None and g < np.shape(moved)[1] and bool(moved[a:b + 1, g].any())
            lost = ~np.isfinite(s[a:b + 1, o:o + 7]).all(axis=1)
            if crossed:
                lost &= ~moved[a:b + 1, g]
            if crossed and not lost.any() and np.isfinite(s[[a, b], o + 6]).all():
                # positions on either side of a change of map cannot be compared: no move is claimed
                row["grippers"][name] = {"map_change": True, "open_a": float(s[a, o + 6]),
                                         "open_b": float(s[b, o + 6])}
                continue
            if not np.isfinite(s[a:b + 1, o:o + 7]).all():
                if crossed:
                    row["grippers"][name] = {"untracked": True, "map_change": True}
                    continue
                # an untracked stretch touches the interval (prepare/formats.py fill_tracked): no motion is claimed
                row["grippers"][name] = {"untracked": True}
                continue
            steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1) if b > a else np.zeros(1)
            row["grippers"][name] = {
                "move_cm": float(np.linalg.norm(xyz[-1] - xyz[0]) * 100),
                "max_step_cm": float(steps.max() * 100),
                "turn_deg": _turn_deg(s[a, o + 3:o + 6], s[b, o + 3:o + 6]),
                "open_a": float(s[a, o + 6]), "open_b": float(s[b, o + 6]),
            }
        out.append(row)
    return out


def recorded_joint_motion(state: np.ndarray, ks: list[int], names: list[str], width: int = 7,
                          span: float | None = None) -> list[dict]:
    """Per interval between consecutive sampled frames, per arm (7 values each: 6 joints rad, gripper):
    the largest net change of any joint (deg), the largest single-frame change of any joint (deg), and
    the gripper value at both ends, all straight from the recorded state. Joints in a range of span (no angle) give
    both changes in percent of that range instead (max_pct, max_step_pct)."""
    s = np.asarray(state, dtype=np.float64)
    out = []
    for a, b in zip(ks, ks[1:]):
        row = {"a": a, "b": b, "arms": {}}
        for g, name in enumerate(names):
            o = width * g
            j = s[a:b + 1, o:o + width - 1]
            if not np.isfinite(s[a:b + 1, o:o + width]).all():
                row["arms"][name] = {"untracked": True}
                continue
            steps = np.abs(np.diff(j, axis=0)).max() if b > a else 0.0
            net = float(np.abs(j[-1] - j[0]).max())
            moved = ({"max_deg": float(np.degrees(net)), "max_step_deg": float(np.degrees(steps))} if span is None else
                     {"max_pct": 100 * net / span, "max_step_pct": 100 * float(steps) / span})
            row["arms"][name] = {**moved, "grip_a": float(s[a, o + width - 1]), "grip_b": float(s[b, o + width - 1])}
        out.append(row)
    return out
