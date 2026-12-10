"""Three deterministic checks on the recorded state and the mounted cameras, one per mode:

    python -m checks.stream_pairing [--jobs N] [--force] EPISODES [EPISODES ...]              stream_pairing
    python -m checks.stream_pairing --jumps [--jobs N] [--force] EPISODES [EPISODES ...]      recorded_jumps
    python -m checks.stream_pairing --grippers [--jobs N] [--force] EPISODES [EPISODES ...]   gripper_channels
    python -m checks.stream_pairing --values [--jobs N] [--force] EPISODES [EPISODES ...]     state_values

EPISODES are folders of prepared episode_* folders. Each mode reads the episode's context.json, sources.json,
state.npz, its real-times file and kmap_*.npy files if the sources name them, and (stream_pairing, recorded_jumps)
the mounted cameras' videos, and writes its result into context.json under the key named above; an episode that
already has a current successful result is skipped unless --force. Errors and older algorithms are retried.
The command exits 3 when an episode's check could not run, with its error retained alongside usable results.
`python -m board build` copies all three into the episode's
dataset_checks on the board (the labelling harness also reports stream_pairing). None of it goes into the prompt.
`python -m checks EPISODES` runs all three and the capture checks.

stream_pairing: a camera mounted on a gripper moves with it, so each mounted stream's frame-to-frame image
change should follow its own gripper's recorded motion and not the other one's. For every episode with a left
and a right mounted stream and two recorded actors this correlates each stream's image change with each actor's
recorded speed (joint speed for teleop arms, translation plus rotation for handheld grippers) and reports all
four correlations. `crossed` is true when both streams follow the opposite actor better than their own. That
says the stream names and the state channels disagree; it does not say which one is mislabelled (a person
checks that from the pixels, for example where the other gripper appears).

recorded_jumps: single frames where an actor's recorded motion leaps far beyond its own typical step while that
actor's own mounted camera shows no matching jump (a real fast move shifts the camera rigidly mounted on it).
Candidates come from the state alone; only a window of the actor's camera around each one is decoded (3 frames
either side). Running it on every episode means finding such a leap never depends on a model noticing a number
in a table.

gripper_channels: a gripper whose recorded value is exactly the same at every frame of the episode. That is
either a gripper that was never used or a gripper whose sensor did not record; which one is decided on the
frames. It needs the state only.

A recorded state whose value names say no joint, gripper or pose axis (lerobot/koch_pick_place_5_lego's motor_0 to
motor_5) still gets the checks that need no names (label/episode.py unread_state). recorded_jumps measures each
value's step against the value's own observed range and compares it with the anchor camera, and state_values flags a
state that never changes or stops changing while the camera keeps changing, and measures its lag behind an action of
the same width. No gripper or angle check runs on it.
"""
from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from label import episode as me
from label import frames as mf
from label import state as ms
from label.atomic import write_atomic
from checks.camera_intervals import to_anchor
from checks import EXIT_PARTIAL
from checks import results
from checks.workers import run_each
from prepare.signal_alignment import recorder_arrival

SMALL_W = 64          # image change is measured on a 64-px-wide grey copy of each frame


def stream_motion(ep: dict, v: str) -> np.ndarray:
    """Mean absolute grey-level change between consecutive frames of this episode's own window of
    stream v, one value per anchor interval (len = anchor frames - 1). Frames are matched by exact
    pts like frames.extract_frames; a stream paired to the anchor by real time (kmap) is
    summed over its own frames between consecutive anchor frames."""
    s = ep["sources"][v]
    n = int(s["n_frames"])
    pts = ep["times"].get(f"{v}_pts") if ep.get("times") is not None else None
    fps = me.ep_fps(ep)
    own = np.full(max(n - 1, 0), np.nan)
    if n == 0:
        return own
    from label import remote_video
    with remote_video.open_av(s["packed"]) as c:
        st = c.streams.video[0]
        st.codec_context.thread_count = 1
        if pts is not None:
            targets = [int(p) for p in pts]
        else:
            b0, step = mf.base_frame(s["base_s"], fps), mf.frame_pts_step(st.time_base, fps)
            targets = [(b0 + k) * step for k in range(n)]
        index = {p: k for k, p in enumerate(targets)}
        c.seek(targets[0], stream=st, backward=True, any_frame=False)
        prev, prev_k = None, None
        for fr in c.decode(st):
            if fr.pts is None or fr.pts < targets[0]:
                continue
            k = index.get(fr.pts)
            if k is None:
                if fr.pts > targets[-1]:
                    break
                continue
            h = max(2, int(round(fr.height * SMALL_W / fr.width)))
            g = fr.reformat(width=SMALL_W, height=h, format="gray").to_ndarray().astype(np.int16)
            if prev is not None and k == prev_k + 1:
                own[prev_k] = np.abs(g - prev).mean()
            prev, prev_k = g, k
            if k == n - 1:
                break
    km = ep["kmap"].get(v)
    if km is None:
        return own
    return to_anchor(ep, v, own, len(km))


def actor_speed(ep: dict, g: int) -> np.ndarray:
    """Recorded speed of actor g per anchor interval: summed joint change (deg, or percent of the range for joints in
    LeRobot's motor range, joint_steps) for joints, or translation (cm) plus rotation (deg) for an end-effector pose."""
    s = np.asarray(ep["state"], dtype=np.float64)
    o = 7 * g
    if me.state_kind(ep) == "joints":
        return joint_steps(ep, g).sum(axis=1)
    tr = np.linalg.norm(np.diff(s[:, o:o + 3], axis=0), axis=1) * 100
    R = ms._rot_zyx(s[:, o + 3:o + 6])
    c = (np.einsum("tij,tij->t", R[:-1], R[1:]) - 1) / 2
    return tr + np.degrees(np.arccos(np.clip(c, -1, 1)))


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    """The correlation over the steps where both have a reading (a NaN state row has no speed on either side of it)."""
    n = min(len(a), len(b))
    ok = np.isfinite(a[:n]) & np.isfinite(b[:n])
    a, b = a[:n][ok], b[:n][ok]
    if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


# a check of the recorded state runs on the frames that have a reading; with readings at fewer than this share of the
# frames it measures too little to say anything, and says it was not assessed rather than clear
MIN_READ_SHARE = 0.5


def too_few(values: np.ndarray, what: str) -> str | None:
    """Why a check is not assessed on these values (one per frame or frame step) when fewer than MIN_READ_SHARE of them
    have a reading, else None."""
    n, ok = len(values), int(np.isfinite(values).sum())
    if n and ok >= MIN_READ_SHARE * n:
        return None
    return f"{what} has a reading at only {ok} of {n} frames, too few to check"


def unaligned(ep: dict) -> dict | None:
    """{"not_assessed": why} for an episode whose recorded state is not on its cameras' frames (context.json
    state_unaligned: the camera it was recorded on was taken out, board/clips.py drop_cameras), so a check that compares
    the state with the video is not run on it; None otherwise."""
    why = ep["context"].get("state_unaligned")
    if why:
        return {"not_assessed": f"The recorded state is not on these cameras' frames. {why}"}
    if not me.plan(ep)["checks"]["camera_windows_match_state"]:
        return {"not_assessed": "The recorded state does not match the anchor camera's frame window."}
    return None


def camera_alignment_reason(ep: dict, cam: str) -> str | None:
    """An assumed camera or anchor clock cannot place this camera against recorded state motion."""
    if recorder_arrival(ep['context']):
        return ('Camera and state use recorder arrival timing. Transport delays do not establish '
                'physical synchronization, so their motion was not compared.')
    clocks = ep["context"].get("camera_clock") or {}
    affected = [v for v in {cam, me.anchor(ep)} if v in clocks]
    return (f"Camera placement for {', '.join(sorted(affected))} uses assumed presentation timing."
            if affected else None)


def pairing(ep_dir: Path) -> dict | None:
    """context["stream_pairing"]: the four stream-vs-actor correlations and crossed (None when a correlation is
    undefined), or None for an episode without left and right mounted streams and two recorded actors. Measured over
    the frames the state covers (label/episode.py state_span), and not assessed when the state is not on the cameras'
    frames (unaligned)."""
    ep = me.load(ep_dir)
    if not {"left", "right"} <= set(me.views(ep)) or ep["state"].shape[1] < 14:
        return None
    if unaligned(ep):
        return unaligned(ep)
    reasons = [camera_alignment_reason(ep, v) for v in ("left", "right")]
    if any(reasons):
        return {"not_assessed": " ".join(dict.fromkeys(r for r in reasons if r))}
    mapped = me.actor_views(ep)
    if set(mapped) != {"left", "right"}:
        return {"not_assessed": "The recorded actor identities do not establish one actor for each mounted camera."}
    a, b = me.state_span(ep)
    left, right = mapped.index("left"), mapped.index("right")
    names = me.actors(ep)
    vL, vR = actor_speed(ep, left), actor_speed(ep, right)
    # measured over the frame steps with a reading on both sides; an arm with too few of them is not compared at all
    why = [w for w in (too_few(vL[a:b - 1], f"The recorded state of {names[left]}"),
                       too_few(vR[a:b - 1], f"The recorded state of {names[right]}")) if w]
    if why:
        return {"not_assessed": ". ".join(why)}
    mL, mR = stream_motion(ep, "left"), stream_motion(ep, "right")
    n = min(len(mL), len(mR), b - 1)
    span = slice(a, n)
    r = {"left_vs_left": _corr(mL[span], vL[span]), "right_vs_right": _corr(mR[span], vR[span]),
         "left_vs_right": _corr(mL[span], vR[span]), "right_vs_left": _corr(mR[span], vL[span])}
    if any(x is None for x in r.values()):
        r["crossed"] = None
    else:
        r["crossed"] = min(r["left_vs_right"], r["right_vs_left"]) > max(r["left_vs_left"], r["right_vs_right"])
    r["rule"] = "crossed: both streams follow the opposite actor's recorded speed better than either follows its own"
    return r


def joint_steps(ep: dict, g: int) -> np.ndarray:
    """Each joint's change per anchor interval for arm g: degrees, or percent of the range for joints recorded in
    LeRobot's -100 to 100 motor range (label/episode.py joint_span), which have no angle."""
    s = np.asarray(ep["state"], dtype=np.float64)
    w, span = me.arm_width(ep), me.joint_span(ep)
    steps = np.abs(np.diff(s[:, w * g:w * g + w - 1], axis=0))
    return np.degrees(steps) if span is None else 100 * steps / span


JUMP_FACTOR = 5.0          # a candidate step is this many times the actor's own 95th-percentile step
# and at least this big (cm, or deg of the largest joint), per typical frame interval
JUMP_FLOOR = {"ee_pose": 3.0, "joints": 5.0}
# and, for a recorded state whose values carry no names or units, at least this percentage of the value's own range
JUMP_FLOOR_SHARE = 10.0
VISUAL_JUMP = 2.0          # the camera's change at the step must exceed this many times its window median
ISOLATION = 3.0            # a leap, not fast motion: the step is at least this many times the steps on either side


def _steps(ep: dict, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame steps rescaled to one typical frame interval, and the raw intervals.

    A step across a recording gap (frames missing, e.g. 0.15 s between anchors at 30 fps) is the
    motion of several frames, not a leap, so each step is scaled by typical_dt / max(dt, typical_dt).
    """
    s = np.asarray(ep["state"], dtype=np.float64)
    o = 7 * g
    if me.state_kind(ep) == "joints":
        raw = joint_steps(ep, g).max(axis=1)
    else:
        raw = np.linalg.norm(np.diff(s[:, o:o + 3], axis=0), axis=1) * 100
    return _per_interval(ep, raw)


def _per_interval(ep: dict, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steps raw (one per pair of consecutive anchor frames) rescaled to one typical frame interval, and the raw
    intervals (_steps)."""
    ts = np.array([me.frame_time(ep, k) for k in range(len(raw) + 1)], dtype=np.float64)
    dt = np.diff(ts)
    pos = dt[dt > 1e-4]
    ref = float(np.median(pos)) if len(pos) else 1.0
    return raw * ref / np.maximum(dt, ref), dt


def value_ranges(values: np.ndarray) -> np.ndarray:
    """Each value's observed range over the frames with a reading: its 1st to 99th percentile, or its whole range when
    those two are equal (a value that rests at one reading for most of the episode); NaN for a value with no reading or
    one that never changes. A recorded state whose values carry no names says nothing about their units, so its checks
    measure each value against this range."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape[1], np.nan)
    for j in range(v.shape[1]):
        x = v[:, j][np.isfinite(v[:, j])]
        if len(x) < 2:
            continue
        lo, hi = np.percentile(x, [1, 99])
        r = hi - lo if hi > lo else float(x.max() - x.min())
        out[j] = r if r > 0 else np.nan
    return out


def share_steps(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(step, value) per pair of consecutive frames: the largest step of any value as a percentage of that value's
    observed range (value_ranges), and which value made it; NaN (and -1) where no value has a reading on both sides."""
    v = np.asarray(values, dtype=np.float64)
    rng = value_ranges(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        st = np.abs(np.diff(v, axis=0)) / rng * 100
    st = np.where(np.isfinite(st), st, -1.0)
    which = st.argmax(axis=1) if st.shape[1] else np.zeros(len(st), dtype=int)
    best = st[np.arange(len(st)), which] if st.shape[1] else np.full(len(st), -1.0)
    return np.where(best >= 0, best, np.nan), np.where(best >= 0, which, -1)


def jumps(ep_dir: Path) -> dict | None:
    """context["recorded_jumps"]: up to 3 candidate leaps per actor, each with its camera's image change when the
    actor has a mounted camera, and flagged when a leap has no matching image change; None on video-only rigs. Only
    the steps inside the frames the state covers count (label/episode.py state_span), and it is not assessed when the
    state is not on the cameras' frames (unaligned)."""
    ep = me.load(ep_dir)
    kind = me.state_kind(ep)
    unread = me.unread_state(ep)
    if kind == "none" and unread is None:
        return None                         # nothing recorded to jump
    if unaligned(ep):
        return unaligned(ep)
    if unread is not None:
        return _unread_jumps(ep, unread[0])
    sa, sb = me.state_span(ep)
    span = me.joint_span(ep) if kind == "joints" else None
    unit = "cm" if kind == "ee_pose" else "deg" if span is None else "% of range"
    # joints in LeRobot's motor range: the floor's degrees as the same share of the range (ms.joint_threshold)
    floor = JUMP_FLOOR[kind] if span is None else 100 * ms.joint_threshold(JUMP_FLOOR[kind], span) / span
    mapped = me.actor_views(ep)
    events = []
    for g, name in enumerate(me.actors(ep)):
        cam = mapped[g]
        st, dts = _steps(ep, g)
        inside = np.zeros(len(st), dtype=bool)
        inside[sa:max(sa, sb - 1)] = True
        st = np.where(inside & np.isfinite(st), st, 0.0)
        if inside.sum() < 10:
            continue
        p95 = float(np.percentile(st[inside], 95))
        thr = max(floor, JUMP_FACTOR * p95)

        def isolated(i: int) -> bool:
            nb = [st[j] for j in (i - 1, i + 1) if 0 <= j < len(st)]
            return not nb or st[i] >= ISOLATION * max(nb)
        cand = [int(i) for i in np.argsort(st)[::-1][:6] if st[i] >= thr and isolated(int(i))][:3]
        for i in cand:                        # step between anchor frames i and i+1
            ev = {"actor": name, "t_s": round(me.frame_time(ep, i + 1), 3), "step": round(float(st[i]), 2),
                  "unit": unit, "typical_p95": round(p95, 3), "dt_s": round(float(dts[i]), 3), "camera": cam}
            if cam is not None:
                reason = camera_alignment_reason(ep, cam)
                if reason:
                    ev["not_assessed"] = reason
                else:
                    ev.update(_camera_at(ep, cam, i))
            events.append(ev)
    flagged = [e for e in events if e.get("visual_jump") is False]
    return {"events": events, "flagged": len(flagged) > 0,
            "rule": f"a single-frame recorded step >= max({floor:.3g} {unit}, {JUMP_FACTOR:g} x the actor's "
                    f"95th-percentile step, every step rescaled to one typical frame interval so a recording gap is "
                    f"not a leap) and >= {ISOLATION:g} x the steps on either side (a leap, not fast motion), while "
                    f"the actor's own camera changes no more than {VISUAL_JUMP:g} x its median over the surrounding "
                    f"7 frames"}


def value_name(ep: dict, j: int) -> str:
    """The unread state's value j by the name its recording gives it, else by its position."""
    sig = (ep["context"].get("unread_state") or {}).get("signal")
    names = (ep.get("signal_meta") or {}).get(sig, {}).get("names")
    return str(names[j]) if isinstance(names, list) and len(names) > j >= 0 else f"value {j}"


def _unread_jumps(ep: dict, values: np.ndarray) -> dict:
    """recorded_jumps on a recorded state whose values carry no joint or gripper names (label/episode.py
    unread_state): one actor, the recorded state, whose step is its largest value's step as a percentage of that
    value's observed range (share_steps), compared with the anchor camera, which a real leap of the robot changes
    as it changes a mounted one. The same rule as an arm's, with JUMP_FLOOR_SHARE as its floor."""
    raw, which = share_steps(values)
    st, dts = _per_interval(ep, raw)
    st = np.where(np.isfinite(st), st, 0.0)
    rule = (f"a single-frame step of a recorded value >= max({JUMP_FLOOR_SHARE:g}% of its observed range, "
            f"{JUMP_FACTOR:g} x the state's 95th-percentile step), every step rescaled to one typical frame interval, "
            f"and >= {ISOLATION:g} x the steps on either side, while the anchor camera changes no more than "
            f"{VISUAL_JUMP:g} x its median over the surrounding 7 frames; a value's observed range is its 1st to 99th "
            f"percentile, as the values carry no units")
    if len(st) < 10:
        return {"events": [], "flagged": False, "rule": rule}
    p95 = float(np.percentile(st, 95))
    thr = max(JUMP_FLOOR_SHARE, JUMP_FACTOR * p95)

    def isolated(i: int) -> bool:
        nb = [st[j] for j in (i - 1, i + 1) if 0 <= j < len(st)]
        return not nb or st[i] >= ISOLATION * max(nb)
    cam = me.anchor(ep)
    events = []
    for i in [int(i) for i in np.argsort(st)[::-1][:6] if st[i] >= thr and isolated(int(i))][:3]:
        ev = {"actor": "recorded state", "value": value_name(ep, int(which[i])), "t_s": round(me.frame_time(ep, i + 1), 3),
              "step": round(float(st[i]), 2), "unit": "% of range", "typical_p95": round(p95, 3),
              "dt_s": round(float(dts[i]), 3), "camera": cam}
        reason = camera_alignment_reason(ep, cam)
        if reason:
            ev["not_assessed"] = reason
        else:
            ev.update(_camera_at(ep, cam, i))
        events.append(ev)
    return {"events": events, "flagged": any(e.get("visual_jump") is False for e in events), "rule": rule}


# A stretch where every value of a recorded state without names reads exactly what it read the frame before, for at
# least this long, while the anchor camera keeps changing, is a state that stopped recording (state_values). The
# longest such stretch on lerobot/koch_pick_place_5_lego's 50 episodes is 1.07s.
STUCK_RUN_S = 3.0
# the camera keeps changing when its median change over the stretch is at least this share of its median change over
# the frames where the state moves
CAMERA_MOVING = 0.5
# lag search on values in shares of their observed range: a state moves when its values move at least this share of
# their range per second (timebase.MOVING_RAD_S for joints in radians)
MOVING_SHARE_S = 0.15


def state_values(ep_dir: Path) -> dict | None:
    """context["state_values"]: the checks that need no value names on a recorded state whose values carry none
    (label/episode.py unread_state); None for any other episode. A state none of whose values ever changes, or that
    stops changing in every value for STUCK_RUN_S or longer while the anchor camera keeps changing, is flagged. The
    values that never change, and how many frames the state trails an action of the same width
    (checks/timebase.py follower_lag_frames on each value's share of its range), are reported."""
    ep = me.load(ep_dir)
    unread = me.unread_state(ep)
    if unread is None:
        return None
    if unaligned(ep):
        return unaligned(ep)
    values, action = unread
    fps = me.ep_fps(ep)
    w = values.shape[1]
    read = np.isfinite(values)
    flat = [j for j in range(w) if read[:, j].sum() >= 2 and np.nanmax(values[:, j]) == np.nanmin(values[:, j])]
    out = {"values": w, "frames": len(values), "constant_values": [value_name(ep, j) for j in flat]}
    out["stuck"] = bool(len(flat) == w and len(values) > 1)
    # the longest stretch of frames over which every value repeats its last reading exactly (a missing reading breaks it)
    with np.errstate(invalid="ignore"):
        same = np.all(np.diff(values, axis=0) == 0, axis=1) & read[1:].all(axis=1) & read[:-1].all(axis=1)
    best, start, run = 0, 0, 0
    for i, s in enumerate(same):
        run = run + 1 if s else 0
        if run > best:
            best, start = run, i - run + 1
    out["longest_still_s"] = round(best / fps, 2)
    if not out["stuck"] and best / fps >= STUCK_RUN_S:
        cam = me.anchor(ep)
        run = {"t_s": round(me.frame_time(ep, start), 3), "seconds": round(best / fps, 2), "camera": cam}
        reason = camera_alignment_reason(ep, cam)
        if reason:
            run["not_assessed"] = reason
        else:
            motion = stream_motion(ep, cam)
            n = min(len(motion), len(same))
            inside = np.zeros(n, dtype=bool)
            inside[start:start + best] = True
            moving = ~same[:n] & np.isfinite(motion[:n])
            during = motion[:n][inside & np.isfinite(motion[:n])]
            if len(during) and moving.any():
                ref = float(np.median(motion[:n][moving]))
                run.update(image_change_median=round(float(np.median(during)), 3), image_change_moving=round(ref, 3),
                           camera_moving=bool(ref > 0 and np.median(during) >= CAMERA_MOVING * ref))
        out["still_run"] = run
    out["follower_lag_frames"] = None
    if action is not None:
        from checks import timebase
        rng = value_ranges(values)
        cols = [j for j in range(w) if np.isfinite(rng[j])]
        if cols:
            out["follower_lag_frames"] = timebase.follower_lag_frames(
                values[:, cols] / rng[cols], action[:, cols] / rng[cols], fps, columns=list(range(len(cols))),
                moving=MOVING_SHARE_S)
    out["flagged"] = bool(out["stuck"] or (out.get("still_run") or {}).get("camera_moving"))
    out["rule"] = (f"a recorded state none of whose values ever changes, or whose every value repeats its reading "
                   f"exactly for {STUCK_RUN_S:g}s or more while the anchor camera's median image change stays at least "
                   f"{CAMERA_MOVING:g} x its median where the state moves; the values carry no names, so no gripper or "
                   f"angle check is run")
    return out


def _own_steps(ep: dict, cam: str, i: int, n: int) -> list[int]:
    """The steps of camera cam's own frames (j: from its frame j to j + 1) that can hold the anchor step between
    frames i and i + 1. A camera on the anchor's frames has that one step. A camera with its own clock has the steps
    from its last frame at or before anchor frame i to its first at or after frame i + 1. A camera paired by its frame
    for each anchor frame (kmap, nearest in time) has the steps between those two frames, and when both anchor frames
    show the same frame of it (a camera slower than the anchor) the step falls inside one of its intervals, the one
    before that frame or the one after it, so both are read: the leap shows in one of them."""
    km = ep["kmap"].get(cam)
    if km is None:
        steps = [i]
    else:
        times = ep.get("times")
        anchor = me.anchor(ep)
        if times is not None and cam in times and anchor in times:
            ta, tc = np.asarray(times[anchor], dtype=np.float64), np.asarray(times[cam], dtype=np.float64)[:n]
            a = int(np.searchsorted(tc, ta[i], side="right")) - 1
            b = int(np.searchsorted(tc, ta[i + 1], side="left"))
            steps = list(range(a, b))
        else:
            a, b = int(km[i]), int(km[i + 1])
            steps = list(range(a, b)) if b > a else [a - 1, a]
    return [j for j in steps if 0 <= j < n - 1] or [min(max(i, 0), max(n - 2, 0))]


def _camera_at(ep: dict, cam: str, i: int) -> dict:
    """Camera cam's largest image change over the steps of its own frames that hold the step between anchor frames i
    and i+1 (_own_steps), against its median change over 3 of its frames either side (decoded at their exact pts)."""
    s = ep["sources"][cam]
    n = int(s["n_frames"])
    steps = _own_steps(ep, cam, i, n)
    lo, hi = max(0, steps[0] - 3), min(n - 1, steps[-1] + 1 + 3)
    ks = list(range(lo, hi + 1))
    pts = ep["times"].get(f"{cam}_pts") if ep.get("times") is not None else None
    ims = mf.extract_frames(s["packed"], s["base_s"], n, ks, pts=pts, fps=me.ep_fps(ep))
    grey = {k: np.asarray(ims[k].convert("L").resize((SMALL_W, max(2, int(SMALL_W * ims[k].height / ims[k].width)))),
                          dtype=np.int16) for k in ks if k in ims}
    # a step whose two frames both decode; one the decoder could not give is no measurement, never a still picture
    ch = {k: float(np.abs(grey[k + 1] - grey[k]).mean()) for k in ks[:-1] if k in grey and k + 1 in grey}
    if not ch or not any(j in ch for j in steps):
        return {"not_assessed": f"camera {cam}'s frames around the step could not be decoded"}
    at = max(ch[j] for j in steps if j in ch)
    med = float(np.median(list(ch.values())))
    return {"image_change_at": round(at, 2), "image_change_window_median": round(med, 2),
            "visual_jump": bool(at > VISUAL_JUMP * max(med, 0.5))}


def grippers(ep_dir: Path) -> dict | None:
    """context["gripper_channels"]: each actor's gripper range and whether it is flat, and flagged when one is;
    None on video-only rigs. Read over the frames with a reading; a gripper with too few of them (too_few) is not
    assessed, with why, and the check says so unless another gripper is flat."""
    ep = me.load(ep_dir)
    if me.state_kind(ep) == "none":
        return None
    a, b = me.state_span(ep)                # the frames the state covers
    s = np.asarray(ep["state"], dtype=np.float64)[a:b]
    out, unread = {}, []
    w = me.arm_width(ep)
    for g, name in enumerate(me.actors(ep)):
        v = s[:, w * g + w - 1]
        why = too_few(v, f"The recorded {name} gripper")
        if why:
            out[name] = {"not_assessed": why}
            unread.append(why)
            continue
        gaps = int((~np.isfinite(v)).sum())
        v = v[np.isfinite(v)]
        out[name] = {"min": round(float(v.min()), 5), "max": round(float(v.max()), 5),
                     "flat": bool(np.ptp(v) <= 1e-9 * max(1.0, float(np.abs(v).max()))),
                     **({"frames_without_reading": gaps} if gaps else {})}
    flagged = any(x.get("flat") for x in out.values())
    return {"actors": out, "flagged": flagged,
            **({"not_assessed": ". ".join(unread)} if unread and not flagged else {}),
            "rule": "a gripper whose recorded value is exactly the same at every frame of the episode"}


# mode -> (context.json key, check, the result field that counts as a finding)
MODES = {"pairing": ("stream_pairing", pairing, "crossed"),
         "jumps": ("recorded_jumps", jumps, "flagged"),
         "grippers": ("gripper_channels", grippers, "flagged"),
         "values": ("state_values", state_values, "flagged")}

# Bump the affected mode when its measurement or decision rule changes.
ALGORITHM_VERSIONS = {"stream_pairing": 2, "recorded_jumps": 4, "gripper_channels": 1, "state_values": 1}


def needs_check(ctx: dict, mode: str) -> bool:
    key, _, field = MODES[mode]
    if results.stale_version(ctx, key, ALGORITHM_VERSIONS[key]):
        return True
    result = ctx[key]
    if result is None:
        return False
    if not isinstance(result, dict) or 'error' in result:
        return True
    if field not in result:
        return not isinstance(result.get('not_assessed'), str) or not result['not_assessed'].strip()
    return not (type(result[field]) is bool or (mode == 'pairing' and result[field] is None))


def errored_record(mode: str, e: Exception) -> dict:
    """The result of a check that could not run on an episode: {"error": why, its finding's field false}
    (checks/results.py)."""
    return {"error": results.error_text(e), MODES[mode][2]: False}


def _safe(mode: str, d: str) -> tuple[str, dict | None, str | None]:
    """One check's result on one episode. A check that crashes is that check's result (errored_record), which the
    board shows as an error, never a missing result; the other checks run on as usual."""
    return results.run_safely(d, MODES[mode][1], partial(errored_record, mode))


def main():
    ap = argparse.ArgumentParser(prog="python -m checks.stream_pairing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+", type=Path, metavar="EPISODES", help="folders of prepared episode_* folders")
    ap.add_argument("--jobs", type=int, default=8, help="episodes checked in parallel")
    ap.add_argument("--force", action="store_true", help="recompute episodes that already have a result")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--jumps", action="store_true", help="find recorded jumps instead of checking stream pairing")
    mode.add_argument("--grippers", action="store_true", help="find recorded gripper openings that never change instead")
    mode.add_argument("--values", action="store_true",
                      help="run the checks that need no value names on a recorded state whose values carry none")
    args = ap.parse_args()
    name = "values" if args.values else "grippers" if args.grippers else "jumps" if args.jumps else "pairing"
    key, _, field = MODES[name]
    eps = []
    for root in args.roots:
        for d in sorted(root.glob("episode_*")):
            if not (d / "context.json").exists():
                continue
            ctx = json.loads((d / "context.json").read_text())
            if args.force or needs_check(ctx, name):
                eps.append(str(d))
    print(f"episodes to scan: {len(eps)}", flush=True)
    done = found = failed = 0

    def record(res: tuple[str, dict | None, str | None]) -> None:
        nonlocal done, found, failed
        d, r, err = res
        done += 1
        if err:
            failed += 1
            print(f"FAILED {Path(d).name}: {err}", flush=True)
            return
        if r and r.get("error"):
            failed += 1
            print(f"ERRORED {Path(d).name}: {r['error']}", flush=True)
        p = Path(d) / "context.json"
        ctx = json.loads(p.read_text())
        ctx[key] = r
        versions = ctx.get('check_versions')
        ctx['check_versions'] = {**(versions if isinstance(versions, dict) else {}),
                                 key: ALGORITHM_VERSIONS[key]}
        write_atomic(p, ctx, indent=1)
        if r and r.get(field):
            found += 1
            print(f"{key.upper()} {Path(d).name} {r}", flush=True)
        if done % 50 == 0:
            print(f"progress {done}/{len(eps)} {field}={found} failed={failed}", flush=True)

    # A worker that dies (out of memory, killed) costs its own episode only, recorded as that check's error.
    run_each(partial(_safe, name), eps, args.jobs, record, lambda d, e: (d, errored_record(name, e), None))
    print(f"done {done} {field}={found} failed={failed}", flush=True)
    return EXIT_PARTIAL if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
