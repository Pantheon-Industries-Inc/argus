"""Label a long recording in pieces and stitch the labels back into one timeline.

A recording longer than its part limit (piece_max: the part_max_s that label/policy.py resolve gives, 450s at a
rig's default sampling and at most 330s at denser sampling) is one episode on the board, with one clip and one
timeline, but the model labels it in parts: the recording is cut at frame boundaries within the request limit, preferring the least motion near each evenly
spaced target (from recorded state when available and anchor-camera image change otherwise), each
part is labelled as its own request, and the parts' labels, the times written in their text included, are shifted
back onto the recording's clock and joined. Nothing about the recording's episode boundaries is invented: an unsplit recording stays one episode,
and only actual model-emitted activities become tasks on its one timeline. Request-local
goals, outcomes and progress remain attributed assessments, not recording-level judgments.

Neighbouring parts share a few seconds around each cut (OVERLAP_S), so an activity under way at a cut is seen by
both requests. The stitch keeps each step and key event of those seconds from one part only, the left part's before
the window's midpoint and the right part's from it, and then joins what both parts saw running across the cut by the
time they share there: their two tasks into one task (join_across_cuts), and the two steps of one arm into one step
(join_steps_across_cuts). A cut is then a step boundary only where a part saw the action change at it or the two parts
gave the action to different arms. A recording cut without them (labelled before they existed, or one whose cuts
leave no room for them, as its context's overlap_not_used says) has its tasks joined at a cut only on a seam check's
verdict (label/seam.py), and its steps end at the cut as each part wrote them. A task still under way at a cut that
no join reaches is unclear, and its cut_continuation says which cut ended its part's view; what the stitch did at a
cut is recorded in such fields (cut_joins, cut_continuation, the stitched record), never in the labels' text.

Each part is told it is one part of a continuous recording cut at a still moment, so activity carrying across
a cut is expected; an issue a part reports about being cut off at one of our cuts (a truncated start or end)
describes our cut, not the recording, and is set aside with that reason. The recording's task text describes
the whole recording, so a part is shown it as context, not as its goal.

    python -m label.pieces plan EP_DIR            # print the cuts

The path for your own data (python -m review) and the staged command (python -m label) both cut every episode that
needs it, label the parts and stitch them, and Data Review runs the same functions on uploads. No episode on the published board is longer than 450s,
so none of them is cut.
"""
from __future__ import annotations

import copy
import errno
import json
import math
import os
import re
import shutil
from pathlib import Path

import numpy as np

from board.label_projection import LABEL_SCHEMA, recording_completion
from label.atomic import write_atomic
from label import hand_visibility, policy, wording
from label.task_claims import claims as task_claims
from prepare.frame_rate import episode_seconds

# Not read here: the part limit is piece_max (policy part_max_s). Kept because Data Review's vendor check
# (upload/vendor_repo.py NEEDS in the Data repo) requires this name in this file.
PIECE_MAX_S = {"teleop_arms": 450.0, "handheld_gripper": 450.0, "ego_head": 450.0}
SEARCH = 0.3                # a cut is sought within +-30% of a part's length around its target
SMOOTH_S = 2.0              # motion is averaged over 2 s so a cut lands in a still stretch, not a still frame
CUT_GUARD_S = 10.0          # maximum distance for an explicitly described issue at its owning internal boundary
CUT_TAGS = ("truncat", "incomplete", "cut_off", "starts_mid", "ends_mid", "mid_task")
# Seconds of footage two neighbouring parts share around each cut, half before it and half after, so an activity that
# runs across the cut is seen by both requests and the stitch can match it by time (join_across_cuts). The shared
# seconds count toward each part's request limit. A window is used only when it fits: at most a quarter of the part
# limit, so at least half of every part is footage no other part shows, and at most half the stretch between two cuts;
# otherwise the recording is cut without one, and the recording's context says why (write_pieces). At the 330s to 450s
# limits real recordings are cut at, cuts fall well over 30s apart (2 of 1,279 stitched UMI takes have a part under
# 150s).
OVERLAP_S = 15.0
# The stitch's version, kept in every stitched record (stitched["version"]) so a reader can tell labels stitched with
# text times on the recording's clock, no cut sentences in text, each step's progress kept, no continues_past_cut
# outcome and every list in time order (2), and those whose steps our cuts split are joined again with their actions
# in one case (3), from labels stitched before those rules (no version), and never repairs a label twice.
STITCH_VERSION = 3
OVERLAP_FIT = 4


def piece_max(ctx: dict) -> float:
    return policy.effective(ctx)["part_max_s"]


def duration(ctx: dict, ep_dir: Path | None = None) -> float:
    return float(episode_seconds(ctx, ep_dir=ep_dir))


def needs_pieces(ep_dir: Path) -> bool:
    """Use the same surviving anchor span as request validation, without loading sensor arrays."""
    from label import episode as me
    from prepare.formats import clock_context
    from prepare.camera_clock import load_times
    ep_dir = Path(ep_dir)
    ctx = clock_context(json.loads((ep_dir / "context.json").read_text()))
    source_path = ep_dir / 'sources.json'
    if not source_path.is_file():
        return duration(ctx, ep_dir) > piece_max(ctx)
    sources = json.loads(source_path.read_text())
    times = load_times(ep_dir, ctx) if ctx.get('real_times') else None
    if times is not None:
        zero = float(ctx.get('clock_zero_s') or 0.0)
        times = {key: value if key.endswith('_pts') else value - zero for key, value in times.items()}
    ep = {'dir': ep_dir, 'context': ctx, 'sources': sources, 'times': times}
    return me.request_duration(ep) > piece_max(ctx)


def motion(ep: dict) -> tuple[np.ndarray, np.ndarray]:
    """(times of anchor frames, motion per frame). From the recorded state when the episode has one (joint or
    pose speed summed over actors), else the anchor camera's grey-level change between consecutive frames."""
    from label import episode as me
    n = int(ep["sources"][me.anchor(ep)]["n_frames"])
    t = np.array([me.frame_time(ep, k) for k in range(n)], dtype=np.float64)
    if not ep['context'].get('state_unaligned') and me.state_kind(ep) != "none" and len(ep["state"]) == n:
        s = np.asarray(ep["state"], dtype=np.float64)
        d = np.abs(np.diff(s, axis=0)).sum(axis=1)
        return t, np.concatenate([[0.0], d])
    return t, video_motion(ep, n)


def video_motion(ep: dict, n: int) -> np.ndarray:
    """The anchor camera's grey-level change between consecutive frames, per frame. A stretch of the video that does
    not decode has no change measured (0, as a still stretch); decoding goes on after it, seeking further ahead each
    time the decoder fails again, so one damaged stretch never stops the recording from being cut."""
    import av
    from label import episode as me
    from label import frames as mf
    v = me.anchor(ep)
    s = ep["sources"][v]
    pts = ep["times"].get(f"{v}_pts") if ep.get("times") is not None else None
    out = np.zeros(n)
    from label import remote_video
    with remote_video.open_av(s["packed"]) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        if pts is not None:
            targets = [int(p) for p in pts]
        else:
            b0, step = mf.base_frame(s["base_s"], me.ep_fps(ep)), mf.frame_pts_step(st.time_base, me.ep_fps(ep))
            targets = [(b0 + k) * step for k in range(n)]
        index = {p: k for k, p in enumerate(targets)}
        start, seen, skip = 0, -1, 1
        while start < n:
            prev = None
            try:
                c.seek(targets[start], stream=st, backward=True, any_frame=False)
                for fr in c.decode(st):
                    k = index.get(fr.pts)
                    if k is None:
                        if fr.pts is not None and fr.pts > targets[-1]:
                            break
                        continue
                    g = fr.reformat(width=64, height=max(2, int(round(fr.height * 64 / fr.width))),
                                    format="gray").to_ndarray().astype(np.int16)
                    if prev is not None and k > seen:
                        out[k] = np.abs(g - prev).mean()
                    prev, seen = g, max(seen, k)
                    if k == n - 1:
                        break
                break
            except av.error.FFmpegError as e:
                if isinstance(e, OSError):      # a file that is gone or cannot be opened is our fault, never data's
                    raise
                start, skip = max(start, seen + 1) + skip, skip * 2
    return out


def choose_cuts(t: np.ndarray, m: np.ndarray, max_s: float, end_s: float | None = None) -> list[dict]:
    """Choose still frame boundaries while reserving enough capacity for every remaining part, including the tail."""
    t, m = np.asarray(t, dtype=float), np.asarray(m, dtype=float)
    if not len(t) or len(t) != len(m) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Request pieces need finite, increasing presentation times")
    step = float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    end = float(t[-1] + step if end_s is None else end_s)
    if not math.isfinite(max_s) or max_s <= 0 or not math.isfinite(end) or end <= t[-1]:
        raise ValueError("Request pieces need a positive duration and part limit")
    boundaries = np.append(t, end)
    # The furthest reachable boundary minimizes the number of remaining parts. Keep this constraint during the
    # low-motion search, so choosing an early quiet frame cannot leave an oversized last window.
    reach = np.searchsorted(boundaries, t + max_s + 1e-8, side="right") - 1
    remaining = np.zeros(len(t) + 1, dtype=int)
    for k in range(len(t) - 1, -1, -1):
        if reach[k] <= k:
            raise ValueError("No frame boundary can keep this recording within the request part limit")
        remaining[k] = 1 + remaining[reach[k]]
    parts = int(remaining[0])
    if parts == 1:
        return []
    length = (end - t[0]) / parts
    w = min(len(m), max(1, int(round(SMOOTH_S / max(step, 1e-3)))))
    sm = np.convolve(np.where(np.isfinite(m), m, np.inf), np.ones(w) / w, mode="same")
    finite = sm[np.isfinite(sm)]
    still_level = float(np.percentile(finite, 25)) if len(finite) else -math.inf
    cuts, prev = [], 0
    for i in range(1, parts):
        target = float(t[0]) + i * length
        candidates = np.arange(prev + 1, min(int(reach[prev]), len(t) - 1) + 1)
        candidates = candidates[remaining[candidates] <= parts - i]
        if not len(candidates):
            raise ValueError("No frame boundary can keep this recording within the request part limit")
        near = candidates[np.abs(t[candidates] - target) <= SEARCH * length]
        candidates = near if len(near) else candidates
        # Equal-motion frames nearest the balanced target avoid arbitrary early cuts in a quiet recording.
        order = np.lexsort((np.abs(t[candidates] - target), sm[candidates]))
        k = int(candidates[order[0]])
        cuts.append({"frame": k, "t_s": round(float(t[k]), 3), "still": bool(sm[k] <= still_level),
                     "motion": round(float(sm[k]), 4) if math.isfinite(sm[k]) else None,
                     "target_s": round(target, 1)})
        prev = k
    return cuts


def overlap_for(max_s: float, overlap_s: float | None = None) -> float:
    """The window two neighbouring parts share at each cut: the asked seconds (OVERLAP_S by default) when they fit in
    the part limit (OVERLAP_FIT), else none."""
    want = OVERLAP_S if overlap_s is None else float(overlap_s)
    if not math.isfinite(want) or want < 0:
        raise ValueError("the shared window at a cut must be finite and not negative")
    return want if 0 < want and OVERLAP_FIT * want <= max_s else 0.0


def part_spans(t: np.ndarray, cuts: list[dict], n: int, overlap_s: float = 0.0) -> tuple[list, list]:
    """([(first frame, frame after the last) of each part], [the window each cut's two parts share, or None]). Without
    a window the parts touch at each cut frame. With one, part i ends at the last frame no later than overlap_s / 2
    after its cut and part i + 1 starts at the first frame no earlier than overlap_s / 2 before it, so the two parts
    share the frames in between; a window never reaches past the frame halfway to the next cut, so no frame is in
    three parts. Each window is {"cut_s", "t0_s", "t1_s"}: the cut, the right part's first frame time and the left
    part's end time, which is where the left part's footage stops."""
    t = np.asarray(t, dtype=float)
    ks = [int(c["frame"]) for c in cuts]
    if not overlap_s:
        bounds = [0] + ks + [n]
        return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)], [None] * len(ks)
    lo, hi, windows = [], [], []
    for i, k in enumerate(ks):
        a = int(np.searchsorted(t, t[k] - overlap_s / 2 - 1e-9, side="left"))
        b = int(np.searchsorted(t, t[k] + overlap_s / 2 + 1e-9, side="right")) - 1
        if i:
            a = max(a, (ks[i - 1] + k) // 2)
        if i + 1 < len(ks):
            b = min(b, (k + ks[i + 1]) // 2)
        a, b = min(a, k), max(b, k)
        lo.append(a)
        hi.append(b)
        windows.append({"cut_s": round(float(t[k]), 3), "t0_s": round(float(t[a]), 3), "t1_s": round(float(t[b]), 3)})
    starts, ends = [0] + lo, hi + [n]
    return list(zip(starts, ends)), windows


def fmt_clock(s: float) -> str:
    s = max(0, int(round(s)))
    return f"{s // 60}:{s % 60:02d}"


def _reuse_array(source: Path, target: Path) -> None:
    """Share immutable prepared arrays locally, copying only across filesystem boundaries."""
    try:
        os.link(source.resolve(), target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(source, target)


def write_pieces(ep_dir: Path, pieces_root: Path, overlap_s: float | None = None) -> list[Path]:
    """Write one sidecar folder per part under pieces_root (named <episode>__pNN) and record the cuts in the
    episode's context (context["pieces"]). Neighbouring parts share a window of overlap_s seconds around each cut
    (OVERLAP_S by default, none when it does not fit, overlap_for), planned within the part limit, and each part's
    context records the windows it shares (piece["windows"]). Returns the part folders."""
    from label import episode as me
    from prepare.formats import CLOCK_TIME_KEYS, shift_context_times
    ep_dir = Path(ep_dir)
    stored = json.loads((ep_dir / "context.json").read_text())
    ep = me.load(ep_dir)
    ctx = ep["context"]
    read = task_claims(ctx)
    t, m = motion(ep)
    n = len(t)
    # Cut the same actual source span that request admission validates, including the last frame interval.
    total = me.request_duration(ep)
    unaligned = bool(ctx.get('state_unaligned'))
    max_s = piece_max(ctx)
    # the shared seconds count toward each part's limit: a part between two cuts holds its own stretch plus half a
    # window at each end, so the cuts are planned at most max_s - window apart
    window = overlap_for(max_s, overlap_s)
    asked = OVERLAP_S if overlap_s is None else float(overlap_s)
    unused = None if window or not asked else (f"a {asked:g}s window at each cut does not fit in the {max_s:g}s "
                                               "part limit (it may be at most a quarter of it)")
    cuts = choose_cuts(t, m, max_s - window, total)
    stretches = np.diff([float(t[0])] + [float(t[c["frame"]]) for c in cuts] + [total])
    if window and cuts and stretches.min() < 2 * window:
        # each window reaches half its length into the stretch on either side of its cut, so a stretch shorter than
        # two windows would put a frame in three parts; such a recording is cut as it was before windows existed
        unused = f"a {window:g}s window at each cut does not fit between cuts {stretches.min():.1f}s apart"
        window, cuts = 0.0, choose_cuts(t, m, max_s, total)
    spans, windows = part_spans(t, cuts, n, window)
    for cut, shared in zip(cuts, windows):
        if shared is not None:
            cut["window"] = shared
    a = me.anchor(ep)
    fps = me.ep_fps(ep)
    src = ep["sources"]
    z = np.load(ep_dir / "state.npz") if (ep_dir / "state.npz").exists() else None
    zs = np.load(ep_dir / "signals.npz") if ctx.get("signals") else None
    tz = dict(np.load(ep_dir / ctx["real_times"])) if ctx.get("real_times") else None
    presentation = dict(np.load(ep_dir / ctx["presentation_times"])) if ctx.get("presentation_times") else None
    touch = {}
    if zs is not None and not unaligned:
        # touch is judged once, on the whole recording, and each part's signal entries carry the verdict
        # (label/episode.py touch_verdicts): a part that falls inside a long press has no rest of its own, so its slice
        # alone would not read as touch and the part would lose the contact the recording shows
        from label import signals as sg
        from label.dictionary_context import field_interpretation
        touch = {s["name"]: bool(sg.is_touch(s["name"], np.asarray(zs[s["key"]][:n], dtype=np.float64), s.get("rest"),
                                             s.get("swing"), role=field_interpretation(ctx, s["name"]).get("role")))
                 for s in ctx["signals"] if s["key"] in zs.files}
    # the recording's contacts, found once on the whole recording when its context has none (prepared before contacts
    # were measured, or measuring them failed), so no part's labelling finds contacts on its own slice; the recording's
    # context.json is not given them. They are found with the verdicts just made, so no signal is judged twice
    contacts = None
    if not unaligned and ("contacts" in ctx or ctx.get("signals")):
        from label import contacts as lc
        contacts = lc.of_episode(ep, frozenset(nm for nm, v in touch.items() if v))
    out = []
    count = len(spans)
    for i in range(count):
        k0, k1 = spans[i]
        shared = [w for w in (windows[i - 1] if i else None, windows[i] if i < len(windows) else None) if w]
        name = f"{ep_dir.name}__p{i + 1:02d}"
        d = pieces_root / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        t0, t1 = float(t[k0]), (float(t[k1]) if k1 < n else total)
        new_src, new_times, new_presentation = {}, {}, {}
        for v, s in src.items():
            s2 = {kk: vv for kk, vv in s.items() if kk != "kmap"}
            km = ep["kmap"].get(v)
            if v == a:
                j0, j1 = k0, k1
            elif km is None:
                # a camera not paired by time shares the anchor's frame index up to its own last frame, so a part past
                # that has none of it (label/episode.py _decode_view)
                own = int(s["n_frames"])
                j0, j1 = min(k0, own), min(k1, own)
            else:
                j0, j1 = int(km[k0]), int(km[k1 - 1]) + 1
                np.save(d / f"kmap_{v}.npy", (np.asarray(km[k0:k1]) - j0).astype(np.int32))
                s2["kmap"] = f"kmap_{v}.npy"
            s2["n_frames"] = int(j1 - j0)
            if s.get('last_frame_interval_s') is not None and tz is not None and v in tz and j1 < len(tz[v]) and j1 > j0:
                s2['last_frame_interval_s'] = float(tz[v][j1] - tz[v][j1 - 1])
            if tz is not None and f"{v}_pts" in tz:
                new_times[f"{v}_pts"] = tz[f"{v}_pts"][j0:j1]
            else:
                s2["base_s"] = round(float(s["base_s"]) + j0 / fps, 9)
            if tz is not None and v in tz:
                origin = float(presentation.get(a, tz[a])[k0]) if presentation else float(tz[a][k0])
                new_times[v] = tz[v][j0:j1] - origin
                if presentation and v in presentation:
                    new_presentation[v] = presentation[v][j0:j1] - origin
            new_src[v] = s2
        c2 = {kk: vv for kk, vv in ctx.items() if kk not in (
            "stream_pairing", "recorded_jumps", "gripper_channels", "state_values", "capture_qc", "stream_checks",
            "pieces",
            "real_times", "timebase_neighbour_lag_frames",
            "clock_zero_s")}  # a part's times start at its own first frame, never on the recording's clock zero
        held = {v: r for v, r in ((v, me.runs_within(r, k0, k1))
                                  for v, r in (ctx.get("placeholder_frames") or {}).items()) if r}
        c2.pop("placeholder_frames", None)
        if held:
            c2["placeholder_frames"] = held       # on the part's own frames
        c2.update(episode_id=name, n_state_frames=int(k1 - k0), duration_s=round(t1 - t0, 3),
                  piece={"of": ep_dir.name, "index": i + 1, "count": count, "t0_s": round(t0, 3), "t1_s": round(t1, 3), "max_s": max_s,
                         **({"windows": copy.deepcopy(shared)} if shared else {})})
        if ctx.get('recorded_mcap_fields') or ctx.get('recorded_table_fields') or ctx.get('recorded_sensor_fields'):
            c2['retained_evidence_root'] = str(Path(ctx.get('retained_evidence_root') or ep_dir).resolve())
        if ctx.get("recorded_camera_ns"):
            c2["recorded_camera_ns"] = str((ep_dir / ctx["recorded_camera_ns"]).resolve())
        if ctx.get("recorded_container_times"):
            c2["recorded_container_times"] = {**ctx["recorded_container_times"],
                "file": str((ep_dir / ctx["recorded_container_times"]["file"]).resolve())}
        if ctx.get("unshown_cameras"):
            from prepare.camera_clock import unshown_span
            c2["unshown_cameras"] = unshown_span(ep_dir, ctx["unshown_cameras"], t0, t1,
                                                float(ctx.get("clock_zero_s") or 0.0), shift=True)
        if unaligned:
            # Contacts on the lost anchor's clock cannot be rebased onto this part's camera clock.
            c2.pop('contacts', None)
        c2 = shift_context_times(c2, -t0)
        parent_notes = []
        if t0:
            for issue in c2.get("reader_issues") or []:
                if (isinstance(issue, dict) and isinstance(issue.get("what"), str) and issue["what"]
                        and any(isinstance(issue.get(key), (int, float)) and not isinstance(issue.get(key), bool)
                                for key in CLOCK_TIME_KEYS["reader_issues"])):
                    # The typed markers move to the part clock. Copied prose remains the recording's evidence.
                    issue["what"] = "Full recording clock note. " + issue["what"]
                    parent_notes.append(issue["what"])
        interval = (f"{fmt_clock(t0)} to {fmt_clock(t1)} on the full recording clock" if float(t[0]) else
                    f"{fmt_clock(t0)} to {fmt_clock(t1)} of it")
        note = (f"this clip is part {i + 1} of {count} of one continuous {fmt_clock(total - float(t[0]))} recording, from "
                f"{interval}. The labelling pipeline cut the recording into parts at "
                "frame boundaries, preferring moments of little motion, to label it; activity across a cut is expected, and a part "
                "that starts or ends in the middle of an activity is how we cut it, not a truncated or cut-off "
                "recording.")
        if shared:
            # the shared seconds are labelled by both parts, so the stitch can match an activity across the cut by time
            sides = [(f"its first {w['t1_s'] - w['t0_s']:.1f}s are also the end of part {i}"
                      if w["t0_s"] == round(t0, 3) else
                      f"its last {w['t1_s'] - w['t0_s']:.1f}s are also the start of part {i + 2}") for w in shared]
            note += (" Neighbouring parts share a few seconds around each cut: " + ", and ".join(sides) + ". Label "
                     "everything this clip shows, those seconds included.")
        if read["instruction"]:
            # the part is checked against the recording's instruction, on what the part shows
            note += (" The instruction given with this part describes the whole recording, not this part: check this "
                     "part against it only on what this part shows. Asked work that falls outside this part is not a "
                     "failure, a partial outcome or an instruction mismatch here, and when this part ends before the "
                     "asked end state could be reached, its outcome is unclear.")
        if ctx.get("collection_note"):
            note += " " + ctx["collection_note"].strip()
        if parent_notes:
            note += " " + " ".join(parent_notes)
        c2["collection_note"] = note
        if new_times:
            np.savez(d / "times.npz", **new_times)
            c2["real_times"] = "times.npz"
        if new_presentation:
            np.savez(d / ctx["presentation_times"], **new_presentation)
        if contacts is not None:
            # the recording's contacts that overlap the part, on its clock and clipped to it, keeping their ids so the
            # parts' answers join back into one list
            c2["contacts"] = [{**c, "start_s": round(max(c["start_s"], t0) - t0, 3),
                               "end_s": round(min(c["end_s"], t1) - t0, 3),
                               "peak_s": round(min(max(c["peak_s"], t0), t1) - t0, 3),
                               "from_start": c["from_start"] or c["start_s"] < t0,
                               "to_end": c["to_end"] or c["end_s"] > t1,
                               "dips_s": [round(x - t0, 3) for x in c.get("dips_s") or [] if t0 <= x <= t1]}
                              for c in contacts if c["end_s"] >= t0 and c["start_s"] < t1]
        if (ep_dir / "depth.json").exists():
            # each camera's depth frames for the part's anchor frames; the depth files and their times are the
            # recording's own pts; their scalar capture times move with the part's colour capture times
            dj = json.loads((ep_dir / "depth.json").read_text())
            for v, e in dj.items():
                np.save(d / e["kmap"], np.asarray(np.load(ep_dir / e["kmap"])[k0:k1]))
            write_atomic(d / "depth.json", dj, indent=1)
            origin = float(t[k0]) + float(ctx.get("clock_zero_s") or 0.0)
            if (ep_dir / "depth_times.npz").exists():
                with np.load(ep_dir / "depth_times.npz") as dt:
                    np.savez(d / "depth_times.npz", **{key: dt[key] if key.endswith("_pts") else dt[key] - origin
                                                      for key in dt.files})
            if ctx.get("depth_presentation_times"):
                with np.load(ep_dir / ctx["depth_presentation_times"]) as dt:
                    np.savez(d / ctx["depth_presentation_times"], **{key: dt[key] - origin for key in dt.files})
        if (ep_dir / "audio.json").exists():
            # each microphone's file is the recording's own; the part's clock starts at its first frame, so where that
            # falls in the file moves by the same origin as the depth times (prepare/formats.py write_audio)
            origin = float(t[k0]) + float(ctx.get("clock_zero_s") or 0.0)
            audio = json.loads((ep_dir / "audio.json").read_text())
            write_atomic(d / "audio.json", {k: {**e, "offset_s": float(e["offset_s"]) + origin}
                                            for k, e in audio.items()}, indent=1)
        if z is not None:
            if unaligned:
                # Original source rows remain untimed evidence; camera indices cannot select their rows.
                _reuse_array(ep_dir / 'state.npz', d / 'state.npz')
            else:
                np.savez(d / "state.npz", **{kk: z[kk][k0:k1] for kk in z.files})
        if zs is not None:
            if unaligned:
                _reuse_array(ep_dir / 'signals.npz', d / 'signals.npz')
            else:
                np.savez(d / "signals.npz", **{kk: zs[kk][k0:k1] for kk in zs.files})
            # copies, so the recording's own context.json keeps its entries as prepare wrote them
            c2["signals"] = [{**s, "touch": touch[s["name"]],
                              **({"touch_role": "touch"} if sg.touch_permission(
                                  s["name"], field_interpretation(ctx, s["name"]).get("role")) is True else {})}
                             if s["name"] in touch else s for s in ctx["signals"]]
        # the recording's task texts as label/task_claims.py reads them: a text held over the whole recording is the
        # instruction (when it has none) or the dataset's task for the whole episode in every part, never a step
        if read["instruction_from"] == "claim":
            c2["instruction"] = read["instruction"]
        if read["whole"]:
            c2["dataset_task_claims"] = read["whole"]
        if ctx.get("annotation_subtasks"):
            # Keep the publisher's full claim, even when its interval crosses a request boundary.
            # Its shifted interval may start before zero or end after this request. The separate
            # visible window describes what this request can check, never a new publisher deadline. Each step keeps
            # its number in the whole recording (step), the number a task judged against it names.
            subs = [(x, me.number(x.get("t0")),
                     me.number(x["t1"]) if x.get("t1") is not None else me.number(x.get("t0")))
                    for x in read["steps"]]
            c2["annotation_subtasks"] = [
                {**x, 'source_annotation': {k: copy.deepcopy(v) for k, v in x.items() if k not in ('step', 'joined_rows')}, "t0": None,
                 **({"t1": None} if "t1" in x else {})} if a is None else
                {**x, 'source_annotation': {k: copy.deepcopy(v) for k, v in x.items() if k not in ('step', 'joined_rows')}, "t0": round(a - t0, 3),
                 **({"t1": round(b - t0, 3) if b is not None else None} if "t1" in x else {}),
                 'request_window': {'source_start_s': a, 'source_end_s': b,
                    'visible_start_s': round(max(a, t0) - t0, 3),
                    'visible_end_s': round(min(a if b is None else b, t1) - t0, 3),
                    'continues_before': a < t0, 'continues_after': b is not None and b > t1}}
                for x, a, b in subs if a is None or ((a if b is None else b) >= t0 and a < t1)]
        write_atomic(d / "sources.json", new_src, indent=1)
        write_atomic(d / "context.json", c2, indent=1, default=str)
        (d / "instruction.txt").write_text("\n")
        out.append(d)
    stored["pieces"] = {"max_s": piece_max(ctx), "cuts": cuts, "parts": [p.name for p in out],
                        **({"overlap_s": window} if window and cuts else {}),
                        **({"overlap_not_used": unused} if unused and cuts else {})}
    write_atomic(ep_dir / "context.json", stored, indent=1, default=str)
    return out


def write_units(job: Path, eps: Path, *, refresh_unpaid_interpretation=False, overlap_s: float | None = None) -> dict:
    """The requests to send for a folder of prepared episodes: short episodes as they are, long recordings as their
    parts. job/units holds one link per request so one labelling run covers both, and job/pieces the parts.
    Returns {long episode: [its part folders' names]}."""
    units = Path(job) / "units"
    if units.exists():
        shutil.rmtree(units)
    units.mkdir()
    proot = Path(job) / "pieces"
    long_eps = {}
    for d in sorted(Path(eps).glob("episode_*")):
        if needs_pieces(d):
            parts = _write_or_reuse(d, proot, refresh_unpaid_interpretation=refresh_unpaid_interpretation,
                                    overlap_s=overlap_s)
            long_eps[d.name] = [p.name for p in parts]
            for p in parts:
                (units / p.name).symlink_to(p.resolve())
        else:
            (units / d.name).symlink_to(d.resolve())
    return long_eps


def _write_or_reuse(d: Path, proot: Path, *, refresh_unpaid_interpretation=False,
                    overlap_s: float | None = None) -> list[Path]:
    from label.evidence_access import same_source_proof, source_proof
    ctx = json.loads((d / "context.json").read_text())
    names = (ctx.get("pieces") or {}).get("parts") or []
    proof_path = proot / f".{d.name}.source_proof.json"
    if names and not proof_path.exists() and not any((proot / n).exists() for n in names):
        # A different job may have cut this source before. This job has no saved parts or paid replies to reuse.
        parts = write_pieces(d, proot, overlap_s)
        ctx = json.loads((d / "context.json").read_text())
        write_atomic(proof_path, source_proof(ctx, d))
        return parts
    if names:
        try:
            saved = json.loads(proof_path.read_text())
        except (OSError, ValueError) as error:
            raise RuntimeError(f"{d.name}: existing pieces have no verifiable source proof; use an explicit fresh job") \
                from error
        if not same_source_proof(saved, ctx, d):
            from label.harness import billing_record, has_dispatch_receipt
            from label.evidence_access import equivalent_source_proof
            current = source_proof(ctx, d)
            unchanged_sources = equivalent_source_proof(
                [row for row in saved if row['name'] != 'prepared:context.json'],
                [row for row in current if row['name'] != 'prepared:context.json'])
            out = proot.parent / 'run' / 'out'
            receipts = [billing_record(out, name + '.json') for name in names]
            if (refresh_unpaid_interpretation and unchanged_sources
                    and not any(receipt and has_dispatch_receipt(receipt[1]) for receipt in receipts)):
                # Review verified the preparation before applying dictionary overlays.
                # No request used these parts, so rebuild their derived interpretation.
                parts = write_pieces(d, proot, overlap_s)
                ctx = json.loads((d / 'context.json').read_text())
                write_atomic(proof_path, source_proof(ctx, d))
                return parts
            raise RuntimeError(f"{d.name}: prepared source changed since pieces were cut; use an explicit fresh job")
        if not all((proot / n / "context.json").exists() for n in names):
            raise RuntimeError(f"{d.name}: a saved piece is missing; use an explicit fresh job")
        for name in names:
            if needs_pieces(proot / name):
                raise RuntimeError(f"{name}: saved part exceeds the request duration limit; use an explicit fresh job")
        return [proot / n for n in names]
    parts = write_pieces(d, proot, overlap_s)
    ctx = json.loads((d / "context.json").read_text())
    write_atomic(proof_path, source_proof(ctx, d))
    return parts


def _read(p: Path) -> tuple[dict | None, str | None]:
    """(the output file's JSON, None), or (None, why) when it does not read."""
    try:
        r = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        return None, f"its output file does not read ({type(e).__name__}: {e})"[:300]
    return (r, None) if isinstance(r, dict) else (None, "its output file is not a JSON object")


def _part_reply(src: Path, name: str) -> tuple[dict | None, str | None]:
    """A part's reply from a run's out/ folder: (its result, None) when it is a complete annotation of the part's own
    request (label/harness.py annotation_problems) and its labels can be read (their fields of the wrong type left
    out, typed_labels), else (what came back, why it gave no labels): not parsing, lacking work the part's request
    asked for, cut off at the output limit (the harness's failed_<part>.json), an output file that does not read, or
    no reply at all, with why when the harness recorded it (noreply_<part>.json)."""
    from label.harness import typed_labels, annotation_problems, annotation_record, reply_truncated
    try:
        selected = annotation_record(src, name + '.json')
    except (OSError, ValueError, TypeError, AttributeError):
        present = [src / (prefix + name + '.json') for prefix in ('', 'failed_', 'noreply_')
                   if (src / (prefix + name + '.json')).exists()]
        if len(present) == 1:
            _, error = _read(present[0])
            if error:
                return None, error
        return None, 'saved billing receipts could not be verified'
    if selected is None:
        return None, 'the model gave no reply'
    _, record = selected
    if reply_truncated(record):
        return record, "the model's reply was cut off at the output limit"
    # each part is judged against its own request, as any unit is (label/completeness.py)
    problems = annotation_problems(record)
    if not problems:
        return {**record, 'labels': typed_labels(copy.deepcopy(record['labels']))}, None
    labels = record.get('labels')
    if record.get('parse_ok') and not isinstance(labels, dict):
        return record, 'its labels are not a JSON object'
    if record.get('no_reply'):
        return record, f"the model gave no reply ({record['no_reply']})"
    if record.get('parse_ok') or isinstance(labels, dict) and labels.get('_incomplete'):
        return record, "the model's reply is incomplete: " + '; '.join(problems)
    # the parser's own error says why, such as a JSON reply with no annotation in it, which the gap would otherwise
    # describe as JSON that did not read
    error = labels.get('_parse_error') if isinstance(labels, dict) else None
    return record, "the model's reply did not parse" + (f" ({error})" if isinstance(error, str) and error.strip() else "")


def _raw_head(r: dict | None) -> str:
    """The start of a part's reply that gave no labels, as the board keeps one (board/to_board.py RAW_HEAD)."""
    lab = (r or {}).get("labels") if isinstance((r or {}).get("labels"), dict) else {}
    raw = (lab.get("_raw") if lab.get("_raw") is not None else (r or {}).get("content_tail")
           or (r or {}).get("response_text") or "")
    return str(raw)[:3000]


def _part_dispatch(record: dict | None) -> dict:
    """Only dispatch states established by the part's own durable receipt."""
    from label.harness import client_timeout
    record = record or {}
    outcome = record.get('final_dispatch_outcome')
    reserve = record.get('final_reserved_usd')
    usage = record.get('usage') if isinstance(record.get('usage'), dict) else {}
    if outcome == 'not dispatched' and (type(reserve) not in (int, float) or reserve != 0
            or record.get('parse_ok') is not False or usage.get('est_cost_usd') not in (None, 0)
            or record.get('finish_reason') == 'length' or _raw_head(record)):
        outcome = None
    return {**({'final_dispatch_outcome': outcome}
               if outcome in ('claimed', 'unverified', 'not dispatched') else {}),
            **({'finish_reason': 'length'} if record.get('finish_reason') == 'length' else {}),
            **({'no_reply_kind': 'spend_cap'} if outcome == 'not dispatched'
               and record.get('no_reply_kind') == 'spend_cap'
               and record.get('parse_ok') is False and record.get('final_reserved_usd') == 0 else {}),
            **({'no_reply_kind': 'client_timeout'} if outcome in ('claimed', 'unverified')
               and client_timeout(record) else {})}


def _carry_part_billing(result: dict, parts: list) -> None:
    """Carry cumulative invoices separately from each part's current usage."""
    from label.harness import billing_view, _history_cost, auxiliary_cost
    if any(record and '_billing_receipt' in record for _, record in parts):
        # Annotation authority may predate a local refusal. Preserve the complete
        # financial ledgers as invoices instead of counting the old reply twice.
        final, auxiliary = [], []
        for context, annotation in parts:
            if not annotation:
                continue
            record = billing_view(annotation)
            part = (context.get('piece') or {}).get('index')
            final.extend({**copy.deepcopy(invoice), 'part': part} for invoice in record.get('final_cost_history', []))
            if record.get('final_dispatch_outcome') != 'not dispatched' and not record.get('dry_run'):
                _history_cost(record)
                final.append({**{key: copy.deepcopy(record[key]) for key in (
                    'usage', 'final_dispatch_outcome', 'final_reserved_usd', 'final_attempt_index',
                    'model', 'response', 'response_text') if key in record}, 'part': part})
            auxiliary.extend({**copy.deepcopy(invoice), 'part': part}
                             for invoice in record.get('auxiliary_cost_history', []))
            for kind, value in (('route', (record.get('config') or {}).get('resolution_route') or {}),
                                ('inspection', record.get('evidence_inspection') or {})):
                cost = auxiliary_cost(value, routing=kind == 'route')
                if cost:
                    auxiliary.append({**copy.deepcopy(value), 'kind': kind, 'part': part,
                                      'cost_usd': cost, 'previously_billed_usd': 0.0,
                                      'rounds_cost_offset_usd': float(value.get('rounds_cost_offset_usd') or 0)
                                          + max(0.0, float(value.get('cost_usd', 0)) - cost)})
                    auxiliary[-1].pop('previously_billed', None)
        result['final_cost_history'], result['auxiliary_cost_history'] = final, auxiliary
        result['usage']['est_cost_usd'] = 0.0
        for value in ((result.get('config') or {}).get('resolution_route') or {},
                      result.get('evidence_inspection') or {}):
            value.pop('previously_billed', None)
            value['previously_billed_usd'] = value.get('cost_usd', 0.0)
        return
    final, auxiliary, routes = [], [], []
    for context, record in parts:
        if not record:
            continue
        part = (context.get('piece') or {}).get('index')
        final.extend({**copy.deepcopy(invoice), 'part': part} for invoice in record.get('final_cost_history', []))
        auxiliary.extend({**copy.deepcopy(invoice), 'part': part} for invoice in record.get('auxiliary_cost_history', []))
        if record.get('final_dispatch_outcome') in ('claimed', 'unverified'):
            final.append({key: copy.deepcopy(record[key]) for key in (
                'model', 'generation_id', 'usage', 'final_dispatch_outcome', 'final_reserved_usd',
                'response_text', 'response') if key in record} | {'part': part})
        routes.append((record.get('config') or {}).get('resolution_route') or {})
    result['final_cost_history'], result['auxiliary_cost_history'] = final, auxiliary
    route = result['config']['resolution_route']
    route.pop('previously_billed', None)
    route['previously_billed_usd'] = math.fsum(float(item.get('cost_usd') or 0) if item.get('previously_billed')
        else float(item.get('previously_billed_usd') or 0) for item in routes)
    if any(item.get('cost_is_conservative_estimate') for item in routes):
        route['cost_is_conservative_estimate'] = True


def stitch_run(job: Path, eps: Path, long_eps: dict, out: Path, src: Path | None = None, *,
               allowance: float | None = None) -> dict:
    """out/: the short episodes' replies from src (job/run/out for a review, run/parts for python -m label) as they
    came, and one stitched result per long recording.

    A recording is stitched from the parts that parsed; a part that did not parse, was cut off or never came is a gap,
    named in the result's stitched["missing"] with its span and why (the board flags it at that span, board/build.py
    reader_issues), and the recording is listed under "incomplete". A recording none of whose parts parsed is still
    written, as a reply that gave no labels, so the board shows its footage, checks and sensors and says why; it is
    listed under "unlabelled". The seam verdicts a seam check wrote for this job (job/seams.json, python -m review seam
    --out JOB/seams.json) decide the joins at cuts without a shared window (join_across_cuts). The issues of each
    stitched recording that report one condition or one event several times (each part reporting a whole-take
    condition, or both parts reporting an event at a cut) are then grouped into one issue that keeps every report
    (label/issue_groups.py), with the answers kept in job/issue_groups.json; ARGUS_ISSUE_GROUPS=0 turns that off.
    allowance is what the run's --cap leaves for those calls after every earlier charge and open reservation; a call
    it cannot cover is not asked, its issues stay as they came, and res["grouping_skipped"] counts such calls."""
    src = Path(src) if src is not None else Path(job) / "run" / "out"
    seams = None
    if (Path(job) / "seams.json").is_file():
        seams = json.loads((Path(job) / "seams.json").read_text()).get("seams") or {}
    short_outputs = [p for p in [*src.glob("episode_*.json"), *src.glob("failed_episode_*.json"),
                                  *src.glob("noreply_episode_*.json")] if "__p" not in p.stem]
    # Upload resumes can skip the harness when every saved reply parsed. Verify
    # the active reply for each unit before any result reaches a new export.
    from label.harness import saved_input_problem
    units = {p.stem.removeprefix('failed_').removeprefix('noreply_'):
             Path(eps) / p.stem.removeprefix('failed_').removeprefix('noreply_') for p in short_outputs}
    units.update({name: Path(job) / 'pieces' / name for parts in long_eps.values() for name in parts})
    records = {}
    for name, directory in sorted(units.items()):
        record, _ = _part_reply(src, name)
        records[name] = record
        problem = saved_input_problem(record, directory) if record else None
        if problem:
            raise RuntimeError(f'{name}: {problem}; use an explicit fresh job to label changed inputs')
    for parent, parts in long_eps.items():
        proof_path = Path(job) / 'pieces' / f'.{parent}.source_proof.json'
        if not proof_path.exists() and not any((records.get(name) or {}).get('input_identity') for name in parts):
            continue
        from label.evidence_access import same_source_proof
        try:
            proof = json.loads(proof_path.read_text())
            directory = Path(eps) / parent
            context = json.loads((directory / 'context.json').read_text())
            current = same_source_proof(proof, context, directory)
        except (OSError, ValueError, KeyError, TypeError):
            current = False
        if not current:
            raise RuntimeError(f'{parent}: saved pieces have changed or missing input; '
                               'use an explicit fresh job to label changed inputs')
    out.mkdir(parents=True, exist_ok=True)
    res = {"stitched": 0, "incomplete": [], "unlabelled": []}
    from label import issue_groups
    grouping_budget = issue_groups.Budget(issue_groups.cap_usd(), allowance)
    # A short episode's files are published as the run holds them: each is copied, and one the run no longer holds
    # is removed, so a copy left from an earlier run never stands beside the label that replaced it. Readers choose
    # the active record from the same files in either folder (annotation_record), and a newer receipt beside an
    # older label carries billing that choosing one file would lose.
    held = {p.name for p in short_outputs}
    for name in sorted({p.stem.removeprefix('failed_').removeprefix('noreply_') for p in short_outputs}):
        for prefix in ('', 'failed_', 'noreply_'):
            target = out / f'{prefix}{name}.json'
            if target.name in held:
                _publish_reply(src / target.name, target)
            else:
                target.unlink(missing_ok=True)
    for ep, parts in long_eps.items():
        got, missing, failed = [], [], []
        for n in parts:
            pc = json.loads((Path(job) / "pieces" / n / "context.json").read_text())
            r, why = _part_reply(src, n)
            if why is None:
                got.append((pc, r))
                continue
            piece = pc["piece"]
            # with the start of what came back, so the board can show it (board/to_board.py label_failed)
            missing.append({"part": piece["index"], "t0_s": piece["t0_s"], "t1_s": piece["t1_s"], "why": why,
                            **({"windows": copy.deepcopy(piece["windows"])} if piece.get("windows") else {}),
                            **_part_dispatch(r),
                            **({"raw_head": _raw_head(r)} if _raw_head(r) else {})})
            failed.append((pc, r))
        if got:
            result = stitch(Path(eps) / ep, got, missing, seams=(seams or {}).get(ep))
            from label.evidence_access import merge as merge_inspection
            inspection = merge_inspection(got + [(pc, r) for pc, r in failed if r], Path(eps) / ep)
            if inspection['parts']:
                result['evidence_inspection'] = inspection
            jaw_evidence = merge_jaws(Path(eps) / ep, got + [(pc, r) for pc, r in failed if r], missing)
            if jaw_evidence:
                result['jaw_evidence'] = jaw_evidence
            for pc, r in failed:
                if not r:
                    continue
                u = r.get('usage') or {}
                for key in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'cached_tokens',
                            'cache_write_tokens', 'latency_s', 'est_cost_usd'):
                    total = result['usage'][key] + float(u.get(key) or 0)
                    result['usage'][key] = total if key == 'est_cost_usd' else round(total, 4)
                part_record = result['config']['pieces'][int(pc['piece']['index']) - 1]
                part_record.update(
                    episode_dir=r.get('episode_dir'), example_dir=r.get('example_dir'),
                    cost_usd=u.get('est_cost_usd'),
                    annotation_policy=r.get('annotation_policy'),
                    usage=u, provider=r.get('provider'), generation_id=r.get('generation_id'),
                    finish_reason=r.get('finish_reason'), resolution_route=(r.get('config') or {}).get('resolution_route'),
                    config=copy.deepcopy(r.get('config') or {}))
                part_record.update(_part_dispatch(r))
            _combine_request_config(result['config'])
            routes = [((r or {}).get('config') or {}).get('resolution_route') or {}
                      for _, r in sorted(got + failed, key=lambda item: item[0]['piece']['index'])]
            result['config']['resolution_route']['parts'] = routes
            result['config']['resolution_route']['cost_usd'] = math.fsum(
                float(route.get('cost_usd') or 0) for route in routes)
            result['decode_failed'] += [x for _, r in failed for x in (r or {}).get('decode_failed') or []]
            _carry_part_billing(result, got + failed)
            if issue_groups.enabled():
                # issues of one category that report one condition or one event, grouped with every report kept
                # (label/issue_groups.py); the answers are kept in job/issue_groups.json, so a later stitch reuses them
                issue_groups.apply_in_stitch(result, Path(job) / "issue_groups.json", grouping_budget)
            # the hands-out-of-frame figures over the whole recording, never a part's own (label/hand_visibility.py)
            hand_visibility.attach(result, hand_visibility.episode_length(Path(eps) / ep))
            # last, after every rule that reads what the parts wrote: no wording about the labelling (label/wording.py)
            write_atomic(out / f"{ep}.json", wording.normalize_result(result), indent=None)
            res["stitched"] += 1
            if missing:
                res["incomplete"].append(ep)
            continue
        write_atomic(out / f"{ep}.json", unlabelled(Path(eps) / ep, failed, missing), indent=None)
        res["unlabelled"].append(ep)
    if grouping_budget.refused:
        res["grouping_skipped"] = {"calls": grouping_budget.refused, "why": grouping_budget.refusal()}
        print(f"issue grouping skipped for {grouping_budget.refused} candidates: {grouping_budget.refusal()}",
              flush=True)
    return res


def _publish_reply(source: Path, target: Path) -> None:
    """A short episode's saved reply copied to the published folder, with its labels normalized (label/wording.py) when
    it has them; the saved reply under run/out is never changed. A file that is not a JSON object is copied as it is."""
    try:
        record = json.loads(source.read_text())
    except ValueError:
        record = None
    if isinstance(record, dict) and isinstance(record.get('labels'), dict):
        write_atomic(target, wording.normalize_result(record, whole=True), indent=None)
    else:
        shutil.copy(source, target)


def unlabelled(ep_dir: Path, failed: list[tuple[dict, dict | None]], missing: list[dict]) -> dict:
    """The result of a long recording none of whose parts gave labels: no labels, and stitched["missing"] with each
    part's span and why (board/to_board.py label_failed reads it as no_part, and the board says why for each part),
    with the first part's reply that came back, every part's undecodable stretches and cost, and the parts it was cut
    into."""
    first = next((r for _, r in failed if r), {}) or {}
    asked = {r.get('label_schema') for _, r in failed if r}
    raw = (first.get("labels") or {}).get("_raw") if isinstance(first.get("labels"), dict) else None
    raw = raw if raw is not None else first.get("content_tail") or ""
    whys = "; ".join(f"part {g['part']}: {g['why']}" for g in missing)
    usage = {key: (math.fsum(float(((r or {}).get('usage') or {}).get(key) or 0) for _, r in failed)
                   if key == 'est_cost_usd' else
                   round(sum(float(((r or {}).get('usage') or {}).get(key) or 0) for _, r in failed), 4))
             for key in ('prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'cached_tokens',
                         'cache_write_tokens', 'latency_s', 'est_cost_usd')}
    count = len(missing)
    from label.evidence_access import merge as merge_inspection
    inspection = merge_inspection([(pc, r) for pc, r in failed if r], ep_dir)
    from label.sensor_evidence import merge as merge_sensor
    ctx = json.loads((Path(ep_dir) / 'context.json').read_text())
    sensor = merge_sensor([(pc, r) for pc, r in failed if r], ctx, ep_dir=ep_dir)
    jaw_evidence = merge_jaws(ep_dir, [(pc, r) for pc, r in failed if r], missing)
    selected = policy.effective(ctx)
    cfg = dict(first.get('config') or {})
    routes = [((r or {}).get('config') or {}).get('resolution_route') or {} for _, r in failed]
    cfg['resolution_route'] = {'parts': routes,
                               'cost_usd': math.fsum(float(route.get('cost_usd') or 0) for route in routes)}
    cfg['pieces'] = [{**pc.get('piece', {}), 'episode_dir': (r or {}).get('episode_dir'),
                      'example_dir': (r or {}).get('example_dir'),
                      **_part_dispatch(r),
                      'annotation_policy': (r or {}).get('annotation_policy'),
                      'usage': (r or {}).get('usage') or {}, 'provider': (r or {}).get('provider'),
                      'generation_id': (r or {}).get('generation_id'), 'finish_reason': (r or {}).get('finish_reason'),
                      'resolution_route': ((r or {}).get('config') or {}).get('resolution_route'),
                      'config': copy.deepcopy((r or {}).get('config') or {})}
                     for pc, r in failed]
    _combine_request_config(cfg)
    result = {"episode_dir": str(ep_dir), "model": first.get("model"), "reasoning_effort": first.get("reasoning_effort"),
            'annotation_policy': selected,
            'prompt_mode': ('session' if selected.get('task_mode') == 'session' and not asked & {LABEL_SCHEMA}
                            else 'given' if task_claims(ctx)['instruction'] else 'inferred'),
            **({'label_schema': LABEL_SCHEMA} if asked == {LABEL_SCHEMA} else {}),
            **({'jaw_evidence': jaw_evidence} if jaw_evidence else {}),
            **({'evidence_inspection': inspection} if inspection['parts'] else {}),
            **({'sensor_evidence': sensor} if sensor['sensors'] else {}),
            "config": cfg, "parse_ok": False, "no_part": True, "usage": usage,
            "labels": {"_raw": raw, "_parse_error": f"no part of the recording returned labels that parse ({whys})"},
            "stitched": {"version": STITCH_VERSION, "parts": count, "cuts_s": [c["cut_s"] for c in cut_layout(missing)],
                         "missing": missing},
            "decode_failed": [x for _, r in failed for x in (r or {}).get("decode_failed") or []]}
    _carry_part_billing(result, failed)
    return result


# ---------------------------------------------------------------- stitching

def _combine_request_config(cfg: dict) -> None:
    """Aggregate available request receipts; unknown counts stay unknown, not zero.

    Per-part configs retain camera/layout differences and the original local clock.
    Top-level sampled/detail times use the recording clock, including failed replies
    whose request receipt is available. They describe supplied input, not label coverage.
    """
    parts = cfg['pieces']
    configs = [part.get('config') or {} for part in parts]
    for field in ('n_frames_sent', 'n_image_parts'):
        values = [config.get(field) for config in configs]
        cfg[field] = (sum(values) if all(isinstance(value, int) and not isinstance(value, bool)
                                       and value >= 0 for value in values) else None)
    for field in ('timesteps_s', 'contact_detail_s'):
        cfg[field] = [round(float(t) + float(part['t0_s']), 3)
                      for part, config in zip(parts, configs) for t in config.get(field) or []]
    cfg['n_timesteps'] = (len(cfg['timesteps_s']) if all('timesteps_s' in config for config in configs) else None)
    cfg['request_config_scope'] = 'available_part_records'
    from label.grids import joined_receipt
    receipt = joined_receipt(parts)
    cfg.pop('request_images', None)
    if receipt is not None:
        cfg['request_images'] = receipt

T_KEYS = ("t_s", "start_s", "end_s", "completed_at_s", "goal_reached_at_s", "undone_at_s", "failure_t_s",
          "recovered_at_s")
# a contact's strips and the answer that counts frames in each (label/episode.py contacts_block, checks/contacts.py)
STRIP_FIELDS = {"begin": "first_touch_frame", "end": "last_touch_frame"}


# A time quoted in a part's text. The model saw each frame's time printed with two decimals ("at 88.09 s",
# "77.08-81.08"), so a number with two or three decimals that is not followed by a unit is a time; an integer ("an 11 s
# pause") is left alone.
TEXT_TIME = re.compile(r'(?<![\w.])(\d{1,5}\.\d{2,3})(?![\d]|\.\d)(?!\s*(?:cm|mm|m\b|kg|g\b|%|x\b|times|deg|°))')
# text that names a time of the parent recording already quotes the recording's clock
PARENT_TIME = re.compile(r'\bparent\b', re.I)
# fields that name a thing rather than describe what happened, left as written: a task's name and an id
TEXT_NAMES = ("task", "id")


def _shift_text(text: str, dt: float, length_s: float) -> str:
    """The times quoted in one text of a part moved by dt seconds onto the recording's clock. Only a number that can be
    a time of the part (at most its length plus half a second) moves; a larger one is left as written, and so is a
    text that quotes the parent recording's times. Each time keeps the decimals it was written with."""
    if not dt or PARENT_TIME.search(text):
        return text

    def one(m):
        u = float(m.group(1))
        if u > length_s + 0.5:
            return m.group(0)
        return f"{u + dt:.{len(m.group(1).split('.')[1])}f}"
    return TEXT_TIME.sub(one, text)


def _shift(x, dt: float, length_s: float | None = None, key: str | None = None):
    """Every time field of a label structure shifted by dt seconds, one written as text that reads as a number
    (label/episode.py number) as well; one that reads as none is left as it is. Given the part's length, every time
    its text quotes moves with it (_shift_text): the part's model saw only the part, so every time it wrote, in a
    field or in prose, is on the part's clock, and this is the one place the stitch moves them."""
    from label.episode import number
    if isinstance(x, list):
        return [_shift(v, dt, length_s, key) for v in x]
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if k in T_KEYS and number(v) is not None:
                out[k] = round(number(v) + dt, 3)
            else:
                out[k] = _shift(v, dt, length_s, k)
        return out
    if isinstance(x, str) and length_s is not None and key not in T_KEYS and key not in TEXT_NAMES:
        return _shift_text(x, dt, length_s)
    return x


def outside_part(lab: dict, t0: float, t1: float) -> dict:
    """{"steps": n, "key_events": k} of one part's labels, already on the recording's clock: how many timeline steps
    start or end, and how many key events lie, more than STEP_SLACK_S outside the part's own footage (t0 to t1). The
    stitch keeps them where the model put them, in a neighbouring part's footage, so the board flags them
    (board/build.py steps_outside). Empty when every time lies within the part."""
    from label.episode import STEP_SLACK_S, number
    lo, hi = t0 - STEP_SLACK_S, t1 + STEP_SLACK_S

    def out(x) -> bool:
        return x is not None and not lo <= x <= hi
    n = sum(any(out(number(s.get(k))) for k in ("start_s", "end_s"))
            for s in lab.get("timeline") or [] if isinstance(s, dict))
    k = sum(out(number(e.get("t_s"))) for e in lab.get("key_events") or [] if isinstance(e, dict))
    return {**({"steps": n} if n else {}), **({"key_events": k} if k else {})}


JOIN_GUARD_S = 2.0
KEY_CUT_GUARD_S = 1.0
# a task joined across a cut takes how it ended from the half that saw the end, and what it set out to do from the half
# that saw it start: a goal inferred from the second part alone names only what was left (PR 107's rule). The one
# exception is a seam verdict with goal_from "after" (label/seam.py): the check saw frames on both sides and found that
# the goal written before the cut names a different end state than the work aims at, so the goal comes from the right
# half (GOAL_FIELDS, the goal and what it is judged against)
END_FIELDS = ("outcome", "completed_at_s", "goal_reached_at_s", "undone_at_s", "undone_by")
GOAL_FIELDS = ("task", "success_predicate", "judged_against", "subtask")


def _cut_sides(entry: dict) -> set[str]:
    """Only explicit start/end wording establishes which source edge a boundary claim describes."""
    text = " ".join(str(entry.get(k) or "") for k in ("category", "issue", "note", "reason", "label"))
    text = text.lower().replace("_", " ").replace("-", " ")
    sides = set()
    if re.search(r"\b(?:starts?|begins?) (?:in the middle|mid)\b|"
                 r"\bcontinues?\b.{0,60}\bfrom (?:the )?(?:previous|prior) (?:part|clip)\b|"
                 r"\balready (?:under way|underway|in progress) at (?:the )?(?:start|first frame)\b", text):
        sides.add("start")
    if re.search(r"\b(?:ends?|ending|ended) (?:in the middle|mid)\b|"
                 r"\b(?:clip|part|video|recording|episode) (?:ends?|ended|cuts? off|is cut off) (?:before|mid)\b|"
                 r"\b(?:clip|part|video|recording|episode) (?:ends?|ended) while\b[^.]*\bstill (?:under way|underway|in progress)\b|"
                 r"\bstill (?:under way|underway|in progress) at (?:the )?(?:end|last frame|cut)\b", text):
        sides.add("end")
    return sides


def _internal_boundary(source: dict, side: str, cuts_s: list[float]) -> float | None:
    from label.episode import number
    edge = number(source.get("t0_s" if side == "start" else "t1_s"))
    return next((cut for cut in cuts_s if edge is not None and abs(edge - cut) <= .001), None)


def _boundary_only_text(text) -> bool:
    """Require boundary assessments throughout the prose; mixed or unknown claims stay attributed."""
    clauses = [clause.strip().lower() for clause in re.split(r'[;\n]|\.(?=\s|$)', str(text or ''))
               if clause.strip()]
    subject = r'(?:(?:the|this) )?(?:clip|part|video|recording|episode)'
    activity = r'(?:(?:a|the|this) )?(?:task|activity|action|work|recovery)'
    underway = r'(?:under way|underway|in progress)'
    middle = r'(?:mid[- ](?:task|activity|action)|in the middle of ' + activity + r')'
    # Full clause matching deliberately permits only abstract temporal statements.
    # Extra causal, relative or physical-event clauses require keeping the source judgment.
    temporal = re.compile('|'.join([
        subject + r' (?:starts?|begins?|ends?|ended) ' + middle,
        subject + r' (?:ends?|ended|cuts? off|is cut off) before ' + activity +
        r' (?:can finish|finishes|is finished|is completed)',
        subject + r' (?:ends?|ended|cuts? off|is cut off) before (?:(?:a|the|this) )?[a-z]+ can finish',
        subject + r' (?:ends?|ended) while ' + activity + r' is still ' + underway,
        r'(?:starts?|begins?) ' + middle,
        r'already ' + underway + r' at (?:the )?(?:start|first frame)',
        r'still ' + underway + r' at (?:the )?(?:end|last frame|cut)',
        r'continues? (?:' + activity + r' )?from (?:the )?(?:previous|prior) (?:part|clip)',
        r'continues across the internal request cut at [0-9]+(?:\.[0-9]+)?s']))
    return bool(clauses) and all(temporal.fullmatch(clause) for clause in clauses)


def _observed_incident(entry: dict, labels: dict, cuts_s: list[float]) -> bool:
    """Structured failure or wasted-motion onset within this assessment is independent of its cut note."""
    from label.episode import number
    start = number(entry.get('start_s') if 'start_s' in entry else entry.get('t_s'))
    end = number(entry.get('end_s'))
    if start is None:
        return False
    end = start if end is None else end
    owner = entry.get('source_piece') or {}

    def within(row, key):
        instant = number(row.get(key))
        source = row.get('source_piece') or {}
        return (instant is not None and start - .001 <= instant <= end + .001
                and (not owner or not source or owner.get('index') == source.get('index')))

    return (any(event.get('outcome') == 'failure' and within(event, 't_s')
                and not is_cut_key_event(event, cuts_s) for event in labels.get('key_events') or [])
            or any(step.get('contribution') == 'wasteful' and within(step, 'start_s')
                   for step in labels.get('timeline') or [])
            or any(row.get('failure') and within(row, 'failure_t_s')
                   for row in labels.get('recovery') or []))


def is_cut_artifact(iss: dict, part: int, count: int, t0: float, t1: float, cuts_s: list[float],
                    labels: dict | None = None) -> bool:
    """Only a boundary-only assessment at an internal edge, never an observed incident or original edge."""
    from label.episode import number
    cat = str((iss or {}).get("category") or "").lower()
    text = str((iss or {}).get("issue") or "").lower()
    if not any(tag in cat for tag in CUT_TAGS) and not any(w in text for w in ("cut off", "truncat", "starts mid", "ends mid")):
        return False
    if not _boundary_only_text(iss.get('issue')) or _observed_incident(iss, labels or {}, cuts_s):
        return False
    ts = number(iss.get("t_s"))
    if ts is not None and not t0 - .001 <= ts <= t1 + .001:
        return False
    source = {"t0_s": t0, "t1_s": t1}
    for side in _cut_sides(iss):
        if (side == "start" and part == 1) or (side == "end" and part == count):
            continue
        edge = _internal_boundary(source, side, cuts_s)
        if edge is not None and (ts is None or abs(ts - edge) <= CUT_GUARD_S):
            return True
    return False


def _object_tokens(objects) -> list[frozenset]:
    """Full object-name token sets permit omitted modifiers; shared final nouns alone do not match two modifiers."""
    out = []
    for obj in objects if isinstance(objects, list) else []:
        words = re.findall(r"[a-z0-9]+", str(obj.get("name") if isinstance(obj, dict) else obj).lower())
        words = [word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word
                 for word in words if word not in ("a", "an", "the")]
        if words:
            out.append(frozenset(words))
    return out


def _last_task(task):
    return (task.get("joined_from") or [task])[-1]


OFF_GOAL =("unrelated", "different")      # a part's footage shows other work than asked, the more severe first
ON_GOAL = ("narrower", "aligned", "broader")  # it shows the asked work, alone or with more, or a share of it


def parts_goal_alignment(assessments: list[dict], count: int) -> dict | None:
    """The recording's goal_alignment from its parts' own (part_assessments), where the parts establish one, else None.
    Each part compared the instruction with its own window only. A part whose footage shows other work than asked
    (relation different or unrelated with matches_given false) shows the recording holds it, so the recording reads
    unrelated when any such part says unrelated, else different. Otherwise every one of the count parts must have
    compared its window with the instruction: a part with no labels or no comparison may hold other work, so then
    there is none. A part reading "broader" saw only a share of the asked work in its window, which a window of a
    longer recording usually does, so the recording reads narrower when any part saw the asked work and more, aligned
    when any part saw it whole, and broader only when no part did. The parts' notes are kept, each under its part."""
    readings = [(int((a.get("source_piece") or {}).get("index") or n), a.get("goal_alignment"))
                for n, a in enumerate(assessments, start=1)]
    readings = [(i, g) for i, g in readings if isinstance(g, dict) and isinstance(g.get("relation"), str)]
    rel = {i: g["relation"].strip().lower() for i, g in readings}
    off = [i for i, g in readings if rel[i] in OFF_GOAL and g.get("matches_given") is False]
    if off:
        relation, matches = next(r for r in OFF_GOAL if any(rel[i] == r for i in off)), False
    elif len(readings) == count and all(rel[i] in ON_GOAL and g.get("matches_given") is not False
                                        for i, g in readings):
        relation, matches = next(r for r in ON_GOAL if r in rel.values()), True
    else:
        return None
    notes = [f"Part {i}: {str(g.get('note')).strip()}" for i, g in readings if str(g.get("note") or "").strip()]
    return {"matches_given": matches, "relation": relation, "note": " ".join(notes), "basis": "parts",
            "parts": [{"part": i, "relation": rel[i], "matches_given": g.get("matches_given")} for i, g in readings]}


def parts_goal_outcome(assessments: list[dict], missing: list[dict] = ()) -> dict | None:
    """A head-camera recording's goal_outcome (label/prompts.py EGO_GOAL_OUTCOME) from its parts', or None when no part
    was asked it (a clip with no annotated goal, or parts labelled before the field existed). The goal names an end
    state, and only the last part sees the end of the recording, so its outcome is the recording's, with two
    exceptions that make it unclear: a part gave no reading (it has no labels, or its reply no outcome word), since the
    end state may have been reached or lost there; or an earlier part saw the end state reached (success) and the last
    part judges it not held at the end, since the parts cannot tell whether it was undone or judged wrongly. An
    earlier part that saw no end state (unclear, partial or failure in its own window) never contradicts the last
    part: it could not see the end. A success keeps the first time the end state was reached, from the earliest part
    of the run of successes that ends with the last part."""
    from board.label_projection import goal_outcome_word
    if not any("goal_outcome" in a for a in assessments):
        return None
    read = sorted(((int((a.get("source_piece") or {}).get("index") or n), a.get("goal_outcome"))
                   for n, a in enumerate(assessments, start=1)), key=lambda x: x[0])
    words = {i: goal_outcome_word(g) for i, g in read}
    last_part = max([i for i, _ in read] + [int(g["part"]) for g in missing])
    parts = [{"part": i, "outcome": words[i]} for i, _ in read]
    final = dict(read)[last_part] if last_part in words else None

    def unclear(note):
        return {"outcome": "unclear", "success_predicate": (final or {}).get("success_predicate"),
                "completed_at_s": None, "note": note, "basis": "parts", "parts": parts}
    if missing:
        return unclear("; ".join(f"part {g['part']} has no labels, as {g['why']}" for g in missing))
    silent = [i for i, w in words.items() if w is None]
    if silent:
        return unclear("; ".join(f"part {i} gave no outcome for the goal" for i in silent))
    outcome = words[last_part]
    reached = [i for i, w in words.items() if i != last_part and w in ("success", "success_then_undone")]
    if outcome not in ("success", "success_then_undone") and reached:
        return unclear(f"part {reached[0]} saw the goal's end state reached and the last part, part {last_part}, "
                       f"judges it {outcome} at the end")
    out = {**{k: copy.deepcopy(final.get(k)) for k in ("success_predicate", "completed_at_s", "note")},
           "outcome": outcome, "basis": "parts", "parts": parts}
    if outcome == "success":
        run = [last_part]
        for i in sorted(words, reverse=True)[1:]:
            if words[i] != "success":
                break
            run.append(i)
        from label.episode import number
        times = [number(dict(read)[i].get("completed_at_s")) for i in run]
        if any(t is not None for t in times):
            out["completed_at_s"] = min(t for t in times if t is not None)
    return out


def join_scene_objects(objects: list, tasks: list) -> list:
    """The recording's scene objects from its parts' [(part number, part object)], each part object carrying its own
    source_piece. Parts are labelled by separate requests, so a name proves nothing across them: two parts' "cup" can be
    two cups, and one cup can be named differently in each. Objects are joined only where the parts show they are one:
    a task joined across a cut (join_across_cuts) names the object in both halves, the name in each half answers to
    exactly one name in the other, and in each half's part exactly one listed object answers to that name. A join
    never holds two objects of one part: part 1's red cup and blue cup are two objects, so part 2's cup cannot join
    both of them into one. That holds because an object joins at most one object of the next part and one of the part
    before (two pairings of one object contradict each other and neither joins), so a joined object is a chain of one
    record per part. A joined object keeps its first part's record, with every later part's own record under
    "continues"; every other object stays its own entry."""
    parent = list(range(len(objects)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(x, y):
        parent[root(y)] = root(x)

    def listed(part, name_tokens):
        hits = [k for k, (n, obj) in enumerate(objects) if n == part
                and any(a <= name_tokens or name_tokens <= a for a in _object_tokens([obj]))]
        return hits[0] if len(hits) == 1 else None

    pairs = set()
    for task in tasks:
        halves = task.get("joined_from") or []
        for left, right in zip(halves, halves[1:]):
            a_part, b_part = (left.get("source_piece") or {}).get("index"), (right.get("source_piece") or {}).get("index")
            if not isinstance(a_part, int) or b_part != a_part + 1:
                continue
            # each half's distinct names: a half naming one object twice (cup and the cup, cups and cup) names it once
            names_a, names_b = (list(dict.fromkeys(_object_tokens(h.get("objects")))) for h in (left, right))
            fits = lambda a, b: a <= b or b <= a
            for a in names_a:
                for b in names_b:
                    if fits(a, b) and sum(fits(a, o) for o in names_b) == 1 and sum(fits(o, b) for o in names_a) == 1:
                        x, y = listed(a_part, a), listed(b_part, b)
                        if x is not None and y is not None:
                            pairs.add((x, y))
    # two tasks that pair one object with two different objects of the next part contradict each other: neither joins.
    # This alone keeps each joined object to one record per part (the docstring), in whatever order the tasks come.
    for x, y in sorted(pairs):
        if sum(p[0] == x for p in pairs) == 1 and sum(p[1] == y for p in pairs) == 1:
            join(x, y)
    out, entry = [], {}
    for k, (_, obj) in enumerate(objects):
        r = root(k)
        if r not in entry:
            entry[r] = copy.deepcopy(obj)
            out.append(entry[r])
        else:
            entry[r].setdefault("continues", []).append(copy.deepcopy(obj))
    return out


def _under_way_at_end(task: dict) -> bool:
    """The part saw no end to the task: no completion, no goal reached and no undo before its last frame, and no success
    judged (a success the part judged ended inside it, whether or not it gave the time)."""
    from label.episode import number
    return task.get("outcome") not in ("success", "success_then_undone") and \
        all(number(task.get(k)) is None for k in ("completed_at_s", "goal_reached_at_s", "undone_at_s"))


def _first_task(task):
    return (task.get("joined_from") or [task])[0]


def at_cut(table, cut: float):
    """The value a {cut time: value} table holds for this cut, its keys numbers or text that reads as one (a JSON
    file's keys are text), or None."""
    from label.episode import number
    for key, value in (table or {}).items():
        at = number(key)
        if at is not None and abs(at - cut) <= .001:
            return value
    return None


def cut_layout(pieces: list[dict]) -> list[dict]:
    """The cuts between a recording's parts in order, each {"cut_s", "window", "parts"}, from the parts' records
    ({"index" or "part", "t0_s", "t1_s", "windows"}, labelled or not). A part cut with a shared window records it
    (write_pieces), and the cut is the window's; a part cut without one starts at the cut, as every part did before
    windows existed, and its window is None."""
    from label.episode import number
    pieces = sorted(pieces, key=lambda p: float(p["t0_s"]))
    out = []
    for a, b in zip(pieces, pieces[1:]):
        window = next((w for w in (a.get("windows") or []) + (b.get("windows") or [])
                       if number(w.get("t1_s")) is not None and number(w.get("t0_s")) is not None
                       and abs(number(w["t1_s"]) - float(a["t1_s"])) <= .001
                       and abs(number(w["t0_s"]) - float(b["t0_s"])) <= .001), None)
        out.append({"cut_s": float(window["cut_s"]) if window else float(b["t0_s"]), "window": window,
                    "parts": [p.get("index") if p.get("index") is not None else p.get("part") for p in (a, b)]})
    return out


def _cut_pairs(tasks: list, cut: float) -> list[tuple[dict, dict]]:
    """The one (left task, right task) at a cut with no shared window where the halves of one task could meet, or none:
    exactly one task of the part before the cut still under way when that part ends there (its span ends within
    JOIN_GUARD_S of the cut and the part saw no completion, goal or undo, _under_way_at_end), and exactly one task of
    the next part starting there. With two open tasks on either side the halves cannot be paired from the spans."""
    from label.episode import number
    pairs = []
    for left in tasks:
        end = number(left.get("end_s"))
        tail = _last_task(left)
        source = tail.get("source_piece") or {}
        if end is None or end > cut + .001 or abs(end - cut) > JOIN_GUARD_S \
                or _internal_boundary(source, "end", [cut]) is None or not _under_way_at_end(tail):
            continue
        for right in tasks:
            start = number(right.get("start_s"))
            other = _first_task(right).get("source_piece") or {}
            if right is left or start is None or start < cut - .001 or abs(start - cut) > JOIN_GUARD_S:
                continue
            if _internal_boundary(other, "start", [cut]) is None or not isinstance(source.get("index"), int) \
                    or other.get("index") != source["index"] + 1:
                continue
            pairs.append((left, right))
    return [(a, b) for a, b in pairs if sum(x is a or y is b for x, y in pairs) == 1]


def seam_candidates(tasks: list, cuts_s: list[float]) -> list[tuple[float, dict, dict]]:
    """[(cut, left task, right task)] for every cut without a shared window whose two sides could be one task
    (_cut_pairs): the cuts a seam check asks about (label/seam.py)."""
    from label.episode import number
    tasks = sorted(tasks, key=lambda task: (number(task.get("start_s")) is None, number(task.get("start_s")) or 0))
    return [(cut, left, right) for cut in cuts_s for left, right in _cut_pairs(tasks, cut)]


def _in_window(task: dict, window: dict) -> tuple[float, float] | None:
    from label.episode import number
    start, end = number(task.get("start_s")), number(task.get("end_s"))
    if start is None or end is None:
        return None
    lo, hi = max(start, float(window["t0_s"])), min(end, float(window["t1_s"]))
    return (lo, hi) if hi - lo > 1e-6 else None


def _window_pairs(tasks: list, window: dict) -> list[tuple[dict, dict, dict]]:
    """[(left task, right task, how they were matched)] in a window two neighbouring parts both labelled. A task of the
    left part and one of the right part are one activity when the time their spans share inside the window is at least
    half of the shorter one's time inside it. Each task joins at most one: the pairs sharing the most time are taken
    first, and pairs tied for the most time that would give a task two partners are all left apart, since time alone
    cannot say which one is the same activity."""
    from label.episode import number
    w0, w1 = float(window["t0_s"]), float(window["t1_s"])

    def edge(task, side):
        source = (_last_task(task) if side == "end" else _first_task(task)).get("source_piece") or {}
        at = number(source.get("t1_s" if side == "end" else "t0_s"))
        return source.get("index") if at is not None and abs(at - (w1 if side == "end" else w0)) <= .001 else None

    pairs = []
    for left in tasks:
        a, part = _in_window(left, window), edge(left, "end")
        if a is None or not isinstance(part, int):
            continue
        for right in tasks:
            b = _in_window(right, window)
            if right is left or b is None or edge(right, "start") != part + 1:
                continue
            shared, shorter = min(a[1], b[1]) - max(a[0], b[0]), min(a[1] - a[0], b[1] - b[0])
            if shared > 1e-6 and shared >= shorter / 2 - 1e-9:
                pairs.append((left, right, shared, shorter))
    chosen = []
    while pairs:
        most = max(p[2] for p in pairs)
        top = [p for p in pairs if p[2] >= most - 1e-6]
        chosen += [p for p in top if sum(q[0] is p[0] or q[1] is p[1] for q in top) == 1]
        taken = [task for p in top for task in p[:2]]
        pairs = [p for p in pairs if not any(p[0] is task or p[1] is task for task in taken)]
    return [(left, right, {"by": "shared_window", "window_s": [w0, w1], "shared_s": round(shared, 3),
                           "shorter_s": round(shorter, 3)}) for left, right, shared, shorter in chosen]


def _join(tasks: list, left: dict, right: dict, cut: float, how: dict) -> list:
    """The tasks with left and right as one task: how it ended from the right half (END_FIELDS) and its note, what it
    set out to do (GOAL_FIELDS) from the left half unless the seam verdict that matched them says goal_from "after",
    both halves under joined_from and how they were matched under cut_joins. That it continues across the cut is
    recorded only in cut_joins, never written into its text."""
    from label.episode import number
    objects = []
    for obj in [*(left.get("objects") or []), *(right.get("objects") or [])]:
        if obj not in objects:
            objects.append(copy.deepcopy(obj))
    originals = copy.deepcopy((left.get("joined_from") or [left]) + (right.get("joined_from") or [right]))
    starts = [number(left.get("start_s")), number(right.get("start_s"))]
    ends = [number(left.get("end_s")), number(right.get("end_s"))]
    joined = {**left, "end_s": left.get("end_s") if None not in ends and ends[0] > ends[1] else right.get("end_s"),
              "objects": objects, **{key: right.get(key) for key in END_FIELDS},
              "source_piece": copy.deepcopy(right["source_piece"]), "joined_from": originals,
              "cut_joins": [*copy.deepcopy(left.get("cut_joins") or []), {"cut_s": cut, **copy.deepcopy(how)},
                            *copy.deepcopy(right.get("cut_joins") or [])],
              "note": right.get("note")}
    if None not in starts and starts[1] < starts[0]:
        joined["start_s"] = right.get("start_s")
    if how.get("by") == "seam_check" and how.get("goal_from") == "after":
        joined.update({key: copy.deepcopy(right.get(key)) for key in GOAL_FIELDS if key in left or key in right})
    return [joined if task is left else task for task in tasks if task is not right]


def join_across_cuts(tasks: list, cuts_s: list[float], seams: dict | None = None, windows: dict | None = None) -> list:
    """The tasks with each task the cuts split into halves joined back into one, keeping every source judgment under
    joined_from. Where the cuts are is known, and nothing the model wrote in a task (its note, its text, its object
    names) decides a join: the halves are matched by time, and where time cannot tell, by a check that looked at the
    seam.

    windows ({cut: window}, write_pieces) are the seconds the two parts of a cut both labelled: their tasks are matched
    inside the window by the time they share (_window_pairs). A cut without a window has a seam candidate when exactly
    one task is still under way where the part before it ends and exactly one task of the next part starts there
    (_cut_pairs). Position alone does not make them one task: in 40 such UMI pairs about 6 were a new task that began
    right at the cut. So a candidate joins only when its seam verdict (seams, {cut: {"same_task", "goal_from",
    "evidence", "request"}}, label/seam.py) says same_task true, and the joined task takes the right half's goal only
    when the verdict's goal_from says "after" (_join). A verdict of false or unclear leaves the halves apart with the
    verdict under cut_seams on both, and with no verdict they stay apart as they came."""
    from label.episode import number
    order = lambda task: (number(task.get("start_s")) is None, number(task.get("start_s")) or 0)
    tasks = sorted(tasks, key=order)
    for cut in cuts_s:
        window = at_cut(windows, cut)
        if window is not None:
            for left, right, how in _window_pairs(tasks, window):
                tasks = _join(tasks, left, right, cut, how)
            continue
        verdict = at_cut(seams, cut)
        if not isinstance(verdict, dict):
            continue
        for left, right in _cut_pairs(tasks, cut):
            seen = {"cut_s": cut, **copy.deepcopy(verdict)}
            if verdict.get("same_task") is True:
                tasks = _join(tasks, left, right, cut, {"by": "seam_check", **{k: v for k, v in seen.items()
                                                                                if k != "cut_s"}})
            else:
                tasks = [{**task, "cut_seams": [*(task.get("cut_seams") or []), seen]}
                         if task is left or task is right else task for task in tasks]
    return sorted(tasks, key=order)


def window_copies(items: list, windows: list[dict], key: str, origin: dict | None = None) -> tuple[list, list]:
    """(the items kept, the items left out) of one list, timeline steps by start_s to end_s or key events by t_s, where
    two parts both labelled a shared window: inside it the left part describes the moments before the window's
    midpoint and the right part those from the midpoint on, so each moment of the window is described once, never
    twice. An item wholly in the other part's half is left out; a step across the midpoint is clipped to its own
    part's half and kept, so what it describes past the window is never lost, and its part's own times are left out
    beside it with clipped_to. origin, when given, gets {id(clipped item): the part's own item} for every item
    clipped (join_steps_across_cuts reads what each part said of the whole window from it)."""
    from label.episode import number
    kept, dropped = [], []
    for item in items:
        t = number(item.get(key))
        if t is None:               # an untimed item is in no window
            kept.append(item)
            continue
        end = number(item.get("end_s")) if key == "start_s" else None
        end = end if end is not None and end > t else None
        source = item.get("source_piece") or {}
        lo, hi = number(source.get("t0_s")), number(source.get("t1_s"))
        a, b = t, end
        for window in windows:
            w0, w1 = float(window["t0_s"]), float(window["t1_s"])
            if a is None or not w0 - .001 <= t <= w1 + .001 and not (b is not None and w0 < b and t < w1):
                continue
            mid = (w0 + w1) / 2
            if hi is not None and abs(hi - w1) <= .001:          # the left part of this window: its half ends at mid
                if a >= mid:
                    a = None
                elif b is not None and b > mid:
                    b = mid
            elif lo is not None and abs(lo - w0) <= .001:        # the right part: its half starts at mid
                if (a < mid) if b is None else (b <= mid):
                    a = None
                elif a < mid:
                    a = mid
        if a is None:
            dropped.append(item)
        elif a == t and b == end:
            kept.append(item)
        else:
            kept.append({**item, key: round(a, 3), **({"end_s": round(b, 3)} if b is not None else {})})
            if origin is not None:
                origin[id(kept[-1])] = item
            dropped.append({**item, "clipped_to": [round(a, 3), round(b, 3) if b is not None else None]})
    return kept, dropped


# the fields of a timeline step that say what was done: a step joined across a cut takes all of them from one half
STEP_TEXT_FIELDS = ("action", "object", "destination", "spatial_relation", "contribution", "progress", "notes",
                    "hands_visible", "left_hand_visible", "right_hand_visible", "hands_wearing", "confidence", "source_piece",
                    "activity_scope")


def _step_match(left: dict, right: dict, window: dict) -> dict | None:
    """How the left part's step and the right part's step across a window's midpoint were matched, or None when they
    are not one action: as tasks are matched (_window_pairs), the time the two share inside the window must be at least
    half of the shorter one's time inside it. Each part's step across the cut is the action that part saw at the cut,
    so two that cover the same seconds are one action however differently each part worded it; two that share less
    are the two sides of a change both parts saw near the cut (one part's step ends just after it, or the other's
    starts just before it)."""
    if (left.get('activity_scope') == 'recording_control') != (right.get('activity_scope') == 'recording_control'):
        return None
    a, b = _in_window(left, window), _in_window(right, window)
    if a is None or b is None:
        return None
    shared, shorter = min(a[1], b[1]) - max(a[0], b[0]), min(a[1] - a[0], b[1] - b[0])
    if shared <= 1e-6 or shared < shorter / 2 - 1e-9:
        return None
    return {"by": "shared_window", "window_s": [float(window["t0_s"]), float(window["t1_s"])],
            "shared_s": round(shared, 3), "shorter_s": round(shorter, 3)}


def join_steps_across_cuts(steps: list, windows: dict, origin: dict | None = None) -> list:
    """The timeline with each step our cut split in two joined back into one. At a cut whose window both parts
    labelled, the stitch keeps the left part's steps up to the window's midpoint and the right part's from it
    (window_copies), so every arm under way at the cut has a step ending there and one starting there, whether or not
    the action changed. What each part wrote of the window decides (_step_match): the left part's own step of that arm
    across the midpoint and the right part's are one action when they share at least half of the shorter one's time
    inside the window. They then become one step from the left half's start to the right half's end. When a part put a
    step boundary close to the cut, its step across the cut is the other side of that change and shares too little,
    and the boundary stays. Steps of different arms never join, nor do steps whose arm is not given, nor two steps of
    one arm when either part has two there.

    The joined step says what was done in the words of the part whose own step covers more of it (STEP_TEXT_FIELDS,
    the step's progress and source_piece included, so its progress stays its part's), the earlier one on a tie. Both
    halves as the stitch clipped them are kept under joined_from and the join under cut_joins ({"cut_s", "by":
    "shared_window", "window_s", "shared_s", "shorter_s", "text_from": "before" or "after"}); nothing is written into
    the step's text. A cut without a window has no evidence of what either part saw past it, and its steps stay apart
    (a seam verdict, label/seam.py, judges a task's end state, not whether one action carries on). origin is
    {id(clipped step): the part's own step} (window_copies); a step not in it is the part's own."""
    from label.episode import number
    origin = origin or {}
    whole = lambda step: origin.get(id(step), step)
    steps = list(steps)
    for cut, window in sorted((windows or {}).items(), key=lambda kv: float(kv[0])):
        w0, w1 = float(window["t0_s"]), float(window["t1_s"])
        mid = (w0 + w1) / 2
        ends = [s for s in steps if number(s.get("end_s")) is not None and abs(number(s["end_s"]) - mid) <= .002
                and number(s.get("start_s")) is not None and number(s["start_s"]) < mid - .002]
        starts = [s for s in steps if number(s.get("start_s")) is not None and abs(number(s["start_s"]) - mid) <= .002
                  and number(s.get("end_s")) is not None and number(s["end_s"]) > mid + .002]
        for left in ends:
            arm = left.get("arm")
            right = [s for s in starts if s.get("arm") == arm]
            if not isinstance(arm, str) or len(right) != 1 or sum(s.get("arm") == arm for s in ends) != 1:
                continue
            right = right[0]
            # A visibility change is a real timeline boundary, even if the action continues.
            visibility = ('left_hand_visible', 'right_hand_visible')
            if any((key in left) != (key in right) or left.get(key) != right.get(key) for key in visibility):
                continue
            how = _step_match(whole(left), whole(right), window)
            if how is None:
                continue
            joined_span = (number(left["start_s"]), number(right["end_s"]))

            def covers(step):
                a, b = number(whole(step).get("start_s")), number(whole(step).get("end_s"))
                return max(0.0, min(b, joined_span[1]) - max(a, joined_span[0])) if None not in (a, b) else 0.0
            text_from = "after" if covers(right) > covers(left) + 1e-6 else "before"
            words = right if text_from == "after" else left
            joined = {**{k: v for k, v in left.items() if k not in STEP_TEXT_FIELDS},
                      **{k: copy.deepcopy(words[k]) for k in STEP_TEXT_FIELDS if k in words},
                      "start_s": left["start_s"], "end_s": right["end_s"],
                      "joined_from": copy.deepcopy((left.get("joined_from") or [left])
                                                   + (right.get("joined_from") or [right])),
                      "cut_joins": [*copy.deepcopy(left.get("cut_joins") or []),
                                    {"cut_s": float(cut), **how, "text_from": text_from},
                                    *copy.deepcopy(right.get("cut_joins") or [])]}
            steps = [joined if s is left else s for s in steps if s is not right]
    return steps


def one_case(steps: list) -> list:
    """The steps with every action starting in the case most of them start in: each part's request writes its own
    style ("pause looking at pillow" in one part, "Reposition to face the pillow" in the next), and a recording reads in
    one. Only the first letter of an action changes, and only a capital that starts an ordinary word (one capital then
    lower case: "Turn", never "UMI" or "X3"); a tie keeps lower case."""
    first = lambda text: re.match(r"([A-Za-z])([a-z]*)\b", text) if isinstance(text, str) else None
    upper = sum(1 for s in steps if (m := first(s.get("action"))) and m.group(1).isupper() and m.group(2))
    lower = sum(1 for s in steps if (m := first(s.get("action"))) and m.group(1).islower())
    out = []
    for step in steps:
        m = first(step.get("action"))
        text = step.get("action")
        if m and upper > lower and m.group(1).islower():
            text = text[0].upper() + text[1:]
        elif m and upper <= lower and m.group(1).isupper() and m.group(2):
            text = text[0].lower() + text[1:]
        out.append({**step, "action": text} if text != step.get("action") else step)
    return out


def stitch_steps(steps: list, windows: dict) -> tuple[list, list]:
    """(the timeline kept, the steps left out) of a recording's parts' steps on its clock, each with its source_piece:
    each moment of a window both parts labelled described by one part (window_copies), a step our cut split in two
    that both parts saw running across it one step again (join_steps_across_cuts), and every action in one case
    (one_case). windows is {cut: window} for the windows both of whose parts gave labels."""
    origin = {}
    kept, copies = window_copies(steps, list((windows or {}).values()), "start_s", origin)
    return one_case(join_steps_across_cuts(kept, windows, origin)), copies


OPEN_AT_CUT = ("still under way at a cut of the recording and not joined to a task of the next part, so no part saw "
               "how it ended")


def mark_cut_tasks(tasks: list, cuts_s: list[float], labels: dict | None = None, open_before=()) -> list:
    """Qualify an unfinished task at its owning internal end, retaining the part's original judgment. The task's own
    span establishes that our cut ended its view, so an unclear outcome there is qualified whatever its note says: it
    holds no judgment to lose, and an incident inside the task stays recorded as its own event or mistake. A partial or
    failure outcome is a judgment, so it is qualified only when the note attributes it to the cut alone and no incident
    is observed in the task, or when an earlier stitch of the same labels qualified it (open_before, {(part index,
    cut)}, label/seam.py rejoin).

    It runs after join_across_cuts, so a task qualified here is one no join reached: a joined task already took the
    later part's outcome there (_join). Its outcome is unclear, and cut_continuation records the cut, the part's
    note it was judged on and why (OPEN_AT_CUT), beside the part's own outcome and completion time (outcome_in_part,
    completed_at_s_in_part). Nothing is written into its note. Every reader leaves it out of a count of tasks done
    (board/label_projection.py open_at_cut)."""
    from label.episode import number
    out = []
    for task in tasks:
        tail = _last_task(task)
        end = number(task.get("end_s"))
        source = tail.get("source_piece") or {}
        cut = _internal_boundary(source, "end", cuts_s)
        at_cut = (cut is not None and end is not None and cut - JOIN_GUARD_S <= end <= cut + .001
                  and number(task.get("goal_reached_at_s")) is None and number(task.get("undone_at_s")) is None)
        before = any(source.get("index") == i and number(c) is not None and abs(number(c) - cut) <= .001
                     for i, c in open_before) if at_cut else False
        if at_cut and (task.get("outcome") == "unclear" or before or (
                task.get("outcome") in ("partial", "failure")
                and "end" in _cut_sides({"note": tail.get("note")})
                and _boundary_only_text(tail.get('note'))
                and not _observed_incident(tail, labels or {}, cuts_s))):
            task = {**task, "outcome": "unclear", "outcome_in_part": task.get("outcome"),
                    "completed_at_s_in_part": task.get("completed_at_s"), "completed_at_s": None,
                    "cut_continuation": {"side": "end", "t_s": cut, "evidence": tail.get("note"),
                                         "reason": OPEN_AT_CUT}}
        out.append(task)
    return out


START_KEYS = ("start_s", "t_s", "failure_t_s")
END_KEYS = ("end_s", "recovered_at_s")


def chronological(labels: dict) -> dict:
    """Every timed list of stitched labels (timeline, key_events, state_changes, scene_graph, recovery, data_issues,
    operator_mistakes, tasks) in time order, in place: by its first time (START_KEYS), ties by its end (END_KEYS). The
    sort is stable and an item with no time keeps its place after the timed ones. The parts' items are appended part
    after part, and a part's own list need not be in order: the DiverseUMI 1K release build b2 found 186 timelines,
    178 data_issues, 79 state_changes and 8 key_events lists of its stitched labels out of order."""
    from label.episode import number

    def first(item, keys):
        return next((number(item[k]) for k in keys if isinstance(item, dict) and number(item.get(k)) is not None),
                    None)

    def key(item):
        a = first(item, START_KEYS)
        b = first(item, END_KEYS)
        return (a is None, a if a is not None else 0.0, b is None, b if b is not None else 0.0)
    for k in ("timeline", "key_events", "state_changes", "scene_graph", "recovery", "data_issues",
              "operator_mistakes", "tasks", "recording_activities"):
        if isinstance(labels.get(k), list):
            labels[k] = sorted(labels[k], key=key)
    return labels


# a sentence about the labelling pipeline's own request cuts: what the stitch writes about a cut is in cut_joins and
# cut_continuation, and a part's model, told it is one request of a longer recording (label/prompts.py), echoes the
# words in its own text
CUT_NOTE = re.compile(r"\binternal request\b", re.I)
SENTENCE_END = re.compile(r"(?<=[.;!?])\s+")


def without_cut_notes(labels: dict) -> dict:
    """Stitched labels with every sentence that names an internal request cut taken out of every text, in place, at
    any depth (task notes and the halves under joined_from, cut_continuation's evidence, part_assessments, the
    performance review, issue evidence, and the items set aside under _excluded and _dropped). A text left empty
    becomes null. Run after every rule that reads the parts'
    notes (mark_cut_tasks, is_cut_artifact), since those read what the part wrote."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, list):
            return [clean(x) for x in v]
        if isinstance(v, str) and CUT_NOTE.search(v):
            return " ".join(s for s in SENTENCE_END.split(v) if not CUT_NOTE.search(s)).strip() or None
        return v
    for k in list(labels):
        labels[k] = clean(labels[k])
    return labels


FRAME_TIME_S = 0.01       # a reply writes a frame's time to two decimals: 310.74 for the frame at 310.744


def part_frames(pieces_cfg: list) -> dict:
    """{part number: ((first frame, within), (last frame, within))} for each part's request on the recording's clock,
    from the parts' records as the stitched config keeps them (config["pieces"], each {"part", "t0_s", "config":
    {"timesteps_s"}}). A time names that frame when it lies within FRAME_TIME_S of it and nearer to it than to the
    frame sent next to it, which is what "within" holds. A part whose record holds no sampled instants is left out."""
    from label.episode import number
    out = {}
    for part in pieces_cfg or []:
        times = [number(t) for t in ((part.get("config") or {}).get("timesteps_s") or [])]
        t0 = number(part.get("t0_s"))
        if not isinstance(part.get("part"), int) or t0 is None or not times or None in times:
            continue
        times = sorted(set(times))
        gap = lambda a, b: min(FRAME_TIME_S, abs(b - a) / 2) if a != b else FRAME_TIME_S
        out[part["part"]] = ((round(t0 + times[0], 3), gap(times[0], times[1 if len(times) > 1 else 0])),
                             (round(t0 + times[-1], 3), gap(times[-1], times[-2 if len(times) > 1 else -1])))
    return out


def is_cut_key_event(event: dict, cuts_s: list[float], frames: dict | None = None) -> bool:
    """A key event that describes the owning part's internal request edge, never a physical failure.

    Where the part's sent frames are known (frames, part_frames), the edge is decided by where the event sits, not by
    what it says. An event at the first frame of a part that opens at one of our cuts has no earlier frame in its
    request to see a change against, so whatever it says is the state the part opened on ("already under way"); one
    at the last frame of a part that ends at one of our cuts with outcome unclear is the part not seeing how the work
    went on after its last frame ("still under way at the boundary"). Both are set aside. A success at a part's last
    frame can be a change seen between its last two frames and is kept, as is every failure. Otherwise only a failure
    or unclear event whose label and note are wholly about the clip starting or ending is set aside."""
    from label.episode import number
    ts = number(event.get("t_s"))
    source = event.get("source_piece") or {}
    lo, hi = number(source.get("t0_s")), number(source.get("t1_s"))
    if ts is None or lo is None or hi is None or not lo - .001 <= ts <= hi + .001:
        return False
    edge = (frames or {}).get(source.get("index"))
    if edge is not None:
        (first, near_first), (last, near_last) = edge
        if event.get("outcome") in ("success", "unclear") and abs(ts - first) <= near_first + 1e-6 \
                and _internal_boundary(source, "start", cuts_s) is not None:
            return True
        if event.get("outcome") == "unclear" and abs(ts - last) <= near_last + 1e-6 \
                and _internal_boundary(source, "end", cuts_s) is not None:
            return True
    if event.get("outcome") not in ("failure", "unclear"):
        return False
    label = str(event.get("label") or "").strip().lower()
    # A real event with an incidental end-of-clip note keeps its label and outcome.
    if not _boundary_only_text(label):
        return False
    if any(value is not None and str(value).strip() and not _boundary_only_text(value)
           for value in (event.get('note'), event.get('evidence'))):
        return False
    if not re.match(r"^(?:the )?(?:clip|part|video|recording|episode) (?:starts?|begins?|ends?|ended|cuts? off|is cut off)\b", label):
        return False
    for side in _cut_sides({"label": label}):
        cut = _internal_boundary(source, side, cuts_s)
        if cut is not None and abs(ts - cut) <= KEY_CUT_GUARD_S:
            return True
    return False


def merge_jaws(ep_dir, parts, missing=()):
    """Retain independent part calibrations and proof, with explicit parent-clock coordinates."""
    from label.evidence_access import piece_reference, source_proof
    from label.episode import number
    views = sorted({view for _, result in parts for view in result.get('jaw_evidence') or {}})
    if not views:
        return {}
    context = json.loads((Path(ep_dir) / 'context.json').read_text())
    parent_proof = source_proof(context, ep_dir)
    merged = {}
    for view in views:
        rows = []
        for pc, result in sorted(parts, key=lambda item: item[0]['piece']['index']):
            piece = pc.get('piece') or {}
            start, end = number(piece.get('t0_s')), number(piece.get('t1_s'))
            record = copy.deepcopy((result.get('jaw_evidence') or {}).get(view) or {
                'status': 'abstained', 'reason': 'no_saved_measurement_for_part', 'events': []})
            owner = {key: piece.get(key) for key in ('index', 't0_s', 't1_s')}
            row = {'part': piece.get('index'), 'source_piece': owner, 'record': record,
                   'parse_ok': result.get('parse_ok'),
                   'source_proof': copy.deepcopy((result.get('input_identity') or {}).get('source_proof'))}
            location = piece_reference(ep_dir, result.get('episode_dir'), piece)
            if location is not None:
                row['source_location'] = location
            if start is not None and end is not None and end >= start:
                row['time_origin_s'] = start
                row['times_s'] = [number(value) + start if number(value) is not None else None
                                  for value in record.get('times_s') or []]
                row['events'] = [{**copy.deepcopy(event),
                                  **{key: number(event[key]) + start for key in ('start_s', 'end_s')
                                     if number(event.get(key)) is not None},
                                  'source_piece': dict(owner)} for event in record.get('events') or []]
            else:
                row['timing_reason'] = 'No exact owning part window; original local times retained only.'
            rows.append(row)
        merged[view] = {'status': 'segmented', 'source_proof': parent_proof, 'parts': rows,
                        'missing': copy.deepcopy(list(missing)),
                        'limitations': ['Each part retains its own calibration and coverage qualification.',
                                        'Original record times are part-local; mapped times add time_origin_s.',
                                        'No marker motion is inferred across a request cut or missing part.']}
    return merged


def merge_camera_observations(ep_dir: Path, parts: list[tuple[dict, dict]], missing, ep: dict) -> dict | None:
    """Only source-current, agreeing part observations describe a whole recording's view."""
    if not any(isinstance(r.get('camera_observations'), dict) for _, r in parts):
        return None
    from label.evidence_access import source_proof, piece_reference
    from label.harness import camera_observation_sources_match
    from label import episode as me
    from board.dictionary_projection import current_camera_observations
    ep_dir = Path(ep_dir)
    ctx = ep['context']
    views = me.views(ep)
    views = [view for view in views if any(
        isinstance(record.get('camera_observations'), dict)
        and view in (record['camera_observations'].get('views') or []) for _, record in parts)]
    result = {'version': 1, 'views': views, 'source_proof': source_proof(ctx, ep_dir),
              'observations': [], 'withheld_observations': [], 'parts': [],
              'provenance': {'method': 'agreement of source-bound final annotation parts'}}
    by_view = {view: [] for view in views}
    for pc, record in parts:
        owner = copy.deepcopy(pc.get('piece') or {})
        child = copy.deepcopy(record.get('camera_observations') or {})
        directory = Path(record['episode_dir']) if record.get('episode_dir') else None
        location = piece_reference(ep_dir, directory, owner)
        valid = False
        if location:
            actual_ctx = json.loads((directory / 'context.json').read_text())
            current_camera_observations(child, actual_ctx, directory)
            valid = (child.get('source_current') is True and camera_observation_sources_match(
                result['source_proof'], child.get('source_proof'), child.get('views')))
        result['parts'].append({'source_piece': {key: owner.get(key) for key in ('index', 't0_s', 't1_s')},
                                'source_location': location, 'record': child})
        if valid:
            for row in child.get('observations') or []:
                if row['view'] in by_view:
                    by_view[row['view']].append(row)
    expected = len(parts) + len(missing)
    for view in views:
        rows = by_view[view]
        if len(rows) == expected and len({r['content'] for r in rows}) == 1:
            result['observations'].append({'view': view, 'content': rows[0]['content'],
                'evidence': ' | '.join(dict.fromkeys(r['evidence'] for r in rows))})
        else:
            result['withheld_observations'].append({'view': view,
                'why': 'Request parts disagree or do not all supply a verified observation for this view.'})
    if result['withheld_observations']:
        result['withheld_observations'].extend({'observation': row,
            'why': 'Camera interpretation requires agreement for every supplied view ID.'}
            for row in result['observations'])
        result['observations'] = []
    return result


def stitch(ep_dir: Path, parts: list[tuple[dict, dict]], missing: list[dict] = (), seams: dict | None = None) -> dict:
    """One labelling result for the whole recording from its parts' results [(part context, part result), ...]
    in order. Times are shifted onto the recording's clock, the times each part's text quotes with them (_shift);
    observations and actual tasks are joined. Independently inferred request goals/outcomes/progress retain their
    scope under part_assessments, never becoming episode tasks or whole-recording progress; each timeline step keeps
    its part's progress, and progress_scope "request_parts" says it is the part's. A task still under way at a cut
    that no join reached reads unclear, with the cut under cut_continuation (mark_cut_tasks). Every list is put in
    time order (chronological), and no text keeps a sentence about our request cuts (without_cut_notes). Cut issues
    are set aside in _excluded. missing names
    the parts that gave no labels ({"part", "t0_s", "t1_s", "why"}, stitch_run): the recording is stitched from the
    rest, its cuts are still every cut, and the record keeps the gaps under stitched["missing"]. Where two labelled
    parts share a window at their cut (write_pieces), each step and key event of the window is kept from one part only
    and the tasks, and the steps of one arm, that both parts saw running across the cut are joined by time
    (stitch_steps); at a cut without one, seams ({cut: verdict}, label/seam.py) decide the task joins
    (join_across_cuts)."""
    from label import episode as me
    ep_dir = Path(ep_dir)
    ep = me.load(ep_dir)
    pl = me.plan(ep)
    missing = sorted(missing, key=lambda g: g["part"])
    count = len(parts) + len(missing)
    labelled = {int(pc["piece"].get("index") or n) for n, (pc, _) in enumerate(parts, start=1)}
    layout = cut_layout([{**pc["piece"], "index": int(pc["piece"].get("index") or n)}
                         for n, (pc, _) in enumerate(parts, start=1)] + list(missing))
    cuts_s = [c["cut_s"] for c in layout]
    # the windows both of whose parts gave labels; a part's view of the recording ends at its own edge, which is the
    # window's edge where it has one and the cut where it has none
    windows = {c["cut_s"]: c["window"] for c in layout if c["window"] and set(c["parts"]) <= labelled}
    edges_s = sorted({e for c in layout for e in ((float(c["window"]["t0_s"]), float(c["window"]["t1_s"]))
                                                  if c["window"] else (c["cut_s"],))})
    L = {"scene": {"objects": [], "setting": ""}, "timeline": [], "key_events": [], "state_changes": [],
         "scene_graph": [], "recovery": [], "instruction_variants": [], "data_issues": [], "operator_mistakes": [],
         "tasks": [], "recording_activities": [], "part_assessments": [], "progress_scope": "request_parts"}
    contacts_model, contacts_missing, views, strip_part = {}, [], {"shown": [], "strips": {}}, {}
    excluded, summaries, reviews, scene_objects = [], [], [], []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "est_cost_usd": 0.0,
             "cached_tokens": 0, "cache_write_tokens": 0, "latency_s": 0.0}
    still, part_info, dropped, outside = [], [], [], []
    for n, (pc, r) in enumerate(parts, start=1):
        i = int(pc["piece"].get("index") or n)      # the part's own number, with a gap where a part gave no labels
        t0, t1 = float(pc["piece"]["t0_s"]), float(pc["piece"]["t1_s"])
        from board.label_projection import project
        projected, omitted = project(r.get('labels') or {})
        lab = _shift(projected, t0, t1 - t0)
        owner = {"index": i, "t0_s": t0, "t1_s": t1}
        for field in ("tasks", "key_events", "timeline", "recording_activities"):
            lab[field] = [{**item, "source_piece": dict(owner)} for item in lab.get(field) or []]
        L['part_assessments'].append({
            'source_piece': dict(owner),
            **{field: copy.deepcopy(lab.get(field)) for field in
               ('task_summary', 'completion', 'performance_review', 'goal_alignment')},
            # a head-camera clip with an annotated goal: what this part saw of the goal's outcome (parts_goal_outcome)
            **({'goal_outcome': copy.deepcopy(lab['goal_outcome'])} if 'goal_outcome' in lab else {}),
            'progress': [copy.deepcopy(step) for step in lab['timeline'] if step.get('progress') is not None],
        })
        # a step keeps the progress its part gave it (the value part_assessments[].progress copies): progress toward
        # the sub-task under way in its own part, never a reading of the whole recording, which progress_scope
        # "request_parts" tells every reader (board/label_projection.py progress_toward_verdict). Records stitched
        # before kept it only under progress_in_part, with progress null, and the readers still read that.
        off = outside_part(lab, t0, t1)
        if off:
            outside.append({"part": i, "t0_s": t0, "t1_s": t1, **off})
        scene_objects += [(i, {**o, "source_piece": dict(owner)})
                          for o in (lab.get("scene") or {}).get("objects") or [] if isinstance(o, dict)]
        L["scene"]["setting"] = L["scene"]["setting"] or (lab.get("scene") or {}).get("setting") or ""
        for k in ("timeline", "key_events", "state_changes", "scene_graph", "recovery", "recording_activities"):
            L[k] += lab.get(k) or []
        for v in lab.get("instruction_variants") or []:
            if v not in L["instruction_variants"] and len(L["instruction_variants"]) < 6:
                L["instruction_variants"].append(v)
        for k in ("data_issues", "operator_mistakes"):
            for iss in lab.get(k) or []:
                iss = {**iss, "part": i}
                semantic = {key: value for key, value in iss.items() if key not in ('part', 'parts')}
                same = next((x for x in L[k] if x.get("t_s") is None and iss.get("t_s") is None
                             and {key: value for key, value in x.items() if key not in ('part', 'parts')} == semantic), None)
                if same is not None:
                    # an issue about a whole part, reported by several parts, is one issue about the recording
                    same["parts"] = sorted(set(same.get("parts") or [same["part"]]) | {i})
                    continue
                if is_cut_artifact(iss, i, count, t0, t1, edges_s, lab):
                    excluded.append({**iss, "list": k, "excluded_by": "piece_cut",
                                     "reason": "the labelling pipeline cut the recording into parts here; being cut "
                                               "off at this point describes our cut, not the recording"})
                else:
                    L[k].append(iss)
        # a contact cut by one of our cuts is shown by each part it reaches, with the begin strip only in the part where
        # it begins and the end strip only where it ends (label/episode.py contact_strips); each strip's times come from
        # the part that showed it, on the recording's clock
        cv = r.get("contact_views") or {}
        for cid in cv.get("shown") or []:
            if cid not in views["shown"]:
                views["shown"].append(cid)
                views["strips"][cid] = {}
            for k, ts in ((cv.get("strips") or {}).get(cid) or {}).items():
                if k not in views["strips"][cid]:
                    views["strips"][cid][k] = [round(float(x) + t0, 3) for x in ts]
                    strip_part[cid, k] = i
        # the first answer that saw a contact is kept, with its first and last touch frame from the parts whose strips
        # they count in
        for c in lab.get("contacts") or []:
            if not isinstance(c, dict) or not isinstance(c.get('id'), str):
                continue
            m = contacts_model.setdefault(c.get("id"), {k: v for k, v in c.items() if k not in STRIP_FIELDS.values()})
            for k, field in STRIP_FIELDS.items():
                if strip_part.get((c.get("id"), k)) == i and field in c:
                    m[field] = c[field]
        contacts_missing += [c for c in lab.get("contacts_missing") or [] if isinstance(c, dict)]
        summ = (lab.get("task_summary") or "").strip()
        if summ:
            summaries.append(summ)
        if lab.get("performance_review"):
            reviews.append(f"Part {i}: {lab['performance_review'].strip()}")
        if lab.get("tasks"):
            L["tasks"] += lab["tasks"]
        # what each part's reply broke of the output format, left out of its labels (label/harness.py typed_labels)
        dropped += [{**item, 'part': i} for item in omitted]
        u = r.get("usage") or {}
        for k in usage:
            total = usage[k] + float(u.get(k) or 0)
            usage[k] = total if k == 'est_cost_usd' else round(total, 4)
        cfg = r.get("config") or {}
        still += _shift(r.get("arm_still_spans") or [], t0)
        part_info.append({"part": i, "t0_s": t0, "t1_s": t1, "episode_dir": r.get("episode_dir"),
                          "example_dir": r.get("example_dir"),
                          **_part_dispatch(r),
                          **({'annotation_policy': copy.deepcopy(r['annotation_policy'])}
                             if r.get('annotation_policy') else {}),
                          'config': copy.deepcopy(cfg),
                          "cost_usd": u.get("est_cost_usd"), "parse_ok": r.get("parse_ok")})
    uniq = list(dict.fromkeys(summaries))
    L["task_summary"] = uniq[0] if len(uniq) == 1 else " ".join(f"({i}) {s}" for i, s in enumerate(uniq, 1))
    L["performance_review"] = " ".join(reviews)
    # whether the recording shows the asked work, from what each part saw of it (parts_goal_alignment): the board's
    # alignment chip, the consistency rules, the gate's align fact and the scores' mislabel test read it
    alignment = parts_goal_alignment(L["part_assessments"], count)
    if alignment is not None:
        L["goal_alignment"] = alignment
    # the output format each part was asked in (label_schema): in the tasks format the recording's completion follows
    # what the recording gives (board/label_projection.py derive_completion), from its tasks joined across the cuts
    # below; a part asked before it was asked in the episode or session mode of its policy, and a mix of the two has
    # no single reading
    formats = {r.get('label_schema') for _, r in parts}
    tasks_format = formats == {LABEL_SCHEMA}
    session = any((r.get('annotation_policy') or {}).get('task_mode') == 'session' for _, r in parts)
    gaps = ("; " + "; ".join(f"part {g['part']} has no labels, as {g['why']}" for g in missing)) if missing else ""
    empty = {"task_completed": None, "success_predicate": None, "completed_at_s": None, "goal_reached_at_s": None,
             "undone_at_s": None, "undone_by": None}
    parted = (f"Labelled in {count} requests with independently inferred goals. Local outcomes and progress are under "
              "part_assessments; they do not establish a whole-recording outcome.")
    rig = me.rig(ep)
    instruction = bool(task_claims(ep["context"])["instruction"])
    if len(formats) > 1:
        L["completion"] = {**empty, "reason": "parts labelled with different output formats" + gaps}
    elif not tasks_format:
        # a session has no recording-wide goal in one request or in many: its outcome is its tasks', joined across the
        # cuts below; an episode labelled in parts lacks a whole-recording verdict
        L["completion"] = {**empty, "task_completed": None if session else "unclear",
                           "reason": ("a session of several tasks; each task's outcome is under tasks" if session
                                      else parted) + gaps}
    elif rig != "ego_head" and instruction:
        # no part sees the whole recording, so none can judge it against the instruction: unclear, as an episode
        # labelled in parts always was, and every reader reads that verdict as main does; its tasks joined across the
        # cuts are listed beside it (basis "parts", board/label_projection.py shown_tasks)
        L["completion"] = {**empty, "task_completed": "unclear", "reason": parted + gaps, "basis": "parts"}
    # both parts of a shared window described it: each step and key event in it is kept from one of them
    for k, key in (("timeline", "start_s"), ("key_events", "t_s")):
        L[k], copies = (stitch_steps(L[k], windows) if k == "timeline"
                        else window_copies(L[k], list(windows.values()), key))
        excluded += [{**item, "list": k, "excluded_by": "shared_window",
                      "reason": "both parts labelled these seconds around the cut; "
                                + ("this step is kept only over its own part's half of the window"
                                   if item.get("clipped_to") else "the other part's copy is kept")}
                     for item in copies]
    L["tasks"] = mark_cut_tasks(join_across_cuts(L["tasks"], cuts_s, seams, windows), edges_s, L)
    if tasks_format and not (rig != "ego_head" and instruction):
        # the tasks joined across the cuts give the completion as one request's would; a part with no labels may hold
        # more of the work, so then there is no verdict
        steps = len(me.annotation_lines(ep["context"]))
        n = len(L["tasks"])
        # a head-camera clip with an annotated goal whose parts were asked the goal's outcome: the recording's outcome
        # from theirs (parts_goal_outcome), read as one clip's reply is (derive_completion)
        goal = parts_goal_outcome(L["part_assessments"], missing) if rig == "ego_head" and instruction else None
        if goal is not None:
            from board.label_projection import derive_completion
            L["goal_outcome"] = goal
            L["completion"] = derive_completion({k: v for k, v in L.items() if k != "completion"}, rig=rig,
                                                instruction=True)["completion"]
        elif rig == "ego_head" and (n != 1 or (steps and not instruction) or missing):
            L["completion"] = {**empty, "reason": f"a head-camera clip labelled in {count} requests; each task's "
                                                  "outcome is under tasks" + gaps}
        elif missing:
            L["completion"] = {**empty, "judged_against": None, "from_tasks": n, "basis": "tasks",
                               "reason": f"{n} task{'' if n == 1 else 's'} in the parts with labels" + gaps}
        else:
            L["completion"] = recording_completion(L["tasks"], task_prompts=0 if instruction else steps)
    L["scene"]["objects"] = join_scene_objects(scene_objects, L["tasks"])
    events, frames = [], part_frames(part_info)
    for event in L["key_events"]:
        if is_cut_key_event(event, edges_s, frames):
            excluded.append({**event, "list": "key_events", "excluded_by": "piece_cut",
                             "reason": "This event describes where the owning part's footage starts or ends at our "
                                       "cut."})
        else:
            events.append(event)
    L["key_events"] = events
    # a part labelled before the rule that an idle stretch is a low data issue gets it here (label/idle.py)
    from label.idle import idle_issues_low
    idle_issues_low(L)
    # the parts' lists were appended part after part: every list in time order
    chronological(L)
    first = parts[0][1]
    ctx = ep["context"]
    cfg = dict(first.get("config") or {})
    part_info = sorted(part_info + [{**g, "parse_ok": False} for g in missing], key=lambda x: x["part"])
    cfg['pieces'] = part_info
    _combine_request_config(cfg)
    # each part routed its own cell width; the recording's route records every part's, and its cost is theirs summed
    routes = [(r.get("config") or {}).get("resolution_route") or {} for _, r in parts]
    cfg["resolution_route"] = {**(routes[0] or {}), "parts": routes,
                               "cost_usd": math.fsum(float(x.get("cost_usd") or 0) for x in routes)}
    # each part's prompt had its own blocks (a contact or depth only some parts hold); the recording's record names
    # every block, output field and implied check any part had, in the order they first appear
    for k in ("prompt_blocks", "schema_fields", "checks_implied"):
        got = [x for _, r in parts for x in (r.get("config") or {}).get(k) or []]
        if got or k in cfg:
            cfg[k] = list(dict.fromkeys(got))
    # a contact of the recording is kept when the record of some part lists it; a part's record lists all its touch
    # contacts, shown or left out by the cap, so one timed by a signal that is not touch (touch_contacts) is left out
    asked = {c.get("id") for _, r in parts for c in r.get("contacts") or [] if isinstance(c, dict)}
    # the recording's contacts as write_pieces gave them to the parts: stored, or found once on the whole recording
    # when its context has none, with the touch verdicts write_pieces wrote into every part's signal entries, so the
    # ids match and no signal is judged again (the plan's verdicts for parts written without them)
    from label import contacts as lc
    entries = parts[0][0].get("signals") or []
    verdicts = (frozenset(s["name"] for s in entries if s["touch"]) if entries and all("touch" in s for s in entries)
                else pl["touch"])
    recorded = lc.of_episode(ep, verdicts) if asked else []
    if excluded:
        L["_excluded"] = excluded
    if dropped:
        L["_dropped"] = dropped
    if views["shown"] or contacts_missing:
        L["contacts"], L["contacts_missing"] = list(contacts_model.values()), contacts_missing
    # no sentence about our own request cuts in any text of the labels, the items set aside (_excluded) and the parts'
    # omitted values (_dropped) included: what the cuts did is in cut_joins, cut_continuation and the stitched record
    without_cut_notes(L)
    from label.sensor_evidence import merge
    sensor_evidence = merge(parts, ctx, ep_dir=ep_dir)
    from label.evidence_access import merge as merge_inspection
    evidence_inspection = merge_inspection(parts, ep_dir)
    jaw_evidence = merge_jaws(ep_dir, parts, missing)
    camera_observations = merge_camera_observations(ep_dir, parts, missing, ep)
    selected = policy.effective(ctx)
    result = {"episode_dir": str(ep_dir), "model": first.get("model"), "reasoning_effort": first.get("reasoning_effort"),
            'annotation_policy': selected,
            **({'camera_observations': camera_observations} if camera_observations is not None else {}),
            **({'jaw_evidence': jaw_evidence} if jaw_evidence else {}),
            **({"sensor_evidence": sensor_evidence} if sensor_evidence["sensors"] else {}),
            **({"evidence_inspection": evidence_inspection} if evidence_inspection['parts'] else {}),
            # each part was checked against the recording's instruction on what it shows (write_pieces); the parts'
            # comparisons are under part_assessments, since no part sees the whole asked work
            "given_prompt": task_claims(ctx)["instruction"],
            "prompt_mode": ("session" if selected.get('task_mode') == 'session' and not formats & {LABEL_SCHEMA}
                            else "given" if task_claims(ctx)["instruction"] else "inferred"),
            **({"label_schema": LABEL_SCHEMA} if tasks_format else {}),
            **({'task_scope_version': 1} if selected.get('rig') == 'ego_head' and tasks_format and not missing
               and all(type(r.get('task_scope_version')) is int and r['task_scope_version'] == 1
                       for _, r in parts) else {}),
            "task_label": ctx.get("task_label"), "sampling": first.get("sampling"),
            "arm_still_spans": still, "dataset_checks": pl["checks"], "config": cfg,
            "provider": first.get("provider"), "parse_ok": True, "labels": L, "usage": usage,
            "stitched": {"version": STITCH_VERSION, "parts": count, "cuts_s": cuts_s,
                         **({"missing": missing} if missing else {}),
                         **({"outside_part": outside} if outside else {}),
                         **({"windows": [c["window"] for c in layout if c["window"]]}
                            if any(c["window"] for c in layout) else {}),
                         **({"seams": copy.deepcopy(seams)} if seams else {})},
            # each part's undecodable stretches, already on the recording's clock (label/episode.py decode_failures)
            "decode_failed": [x for _, r in parts for x in r.get("decode_failed") or []],
            **({"contacts": [c for c in recorded if c.get("id") in asked], "contact_views": views}
               if views["shown"] else {})}
    _carry_part_billing(result, parts)
    return result


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan"])
    ap.add_argument("ep_dir", type=Path)
    a = ap.parse_args()
    from label import episode as me
    e = me.load(a.ep_dir)
    tt, mm = motion(e)
    print(json.dumps(choose_cuts(tt, mm, piece_max(e["context"])), indent=1))
