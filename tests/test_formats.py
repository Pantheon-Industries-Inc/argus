"""The reader for your own data (prepare/formats.py), on names and synthetic files: which camera fills which view,
names and paths, fixed-length packaging, packed LeRobot v3 placement, the frame writer, an MCAP's task text and
timed steps, and a recorder's folder of videos with its arm state in MCAP files. Data Review runs these cases too, against its browser pre-flight (its upload/test_formats.py)."""
from __future__ import annotations

import tempfile
from fractions import Fraction
from pathlib import Path

from prepare import formats as f

# (camera names, rig) -> expected {view: name}; view "exo" is the scene (or head) camera
CASES = [
    (["observation.images.cam_high", "observation.images.cam_left_wrist", "observation.images.cam_low",
      "observation.images.cam_right_wrist"], "teleop_arms",
     {"exo": "observation.images.cam_high", "left": "observation.images.cam_left_wrist", "right": "observation.images.cam_right_wrist",
      "extra1": "observation.images.cam_low"}),
    (["top", "wrist_left", "wrist_right"], "teleop_arms", {"exo": "top", "left": "wrist_left", "right": "wrist_right"}),
    (["exterior_image_1_left", "exterior_image_2_left", "wrist_image_left"], "teleop_arms",
     {"exo": "exterior_image_1_left", "left": "wrist_image_left", "extra1": "exterior_image_2_left"}),
    (["/zed/left/image/compressed", "/zed/right/image/compressed"], "teleop_arms", {"exo": "/zed/left/image/compressed"}),
    (["overhead_left", "leftCam", "rightCam"], "teleop_arms", {"exo": "overhead_left", "left": "leftCam", "right": "rightCam"}),
    (["bright_cam", "upright_view"], "teleop_arms", {"exo": "bright_cam", "extra1": "upright_view"}),
    # a fourth and fifth camera are sent too, the other eye of a stereo camera is not, and at most three extras
    (["front", "back", "side_a", "side_b", "side_c", "/zed/front/left", "/zed/front/right"], "teleop_arms",
     {"exo": "/zed/front/left", "extra1": "front", "extra2": "back", "extra3": "side_a", "extra4": "side_b"}),
    (["observation.images.left_camera_rgb_image", "observation.images.right_camera_rgb_image"], "handheld_gripper",
     {"left": "observation.images.left_camera_rgb_image", "right": "observation.images.right_camera_rgb_image"}),
    (["observation.images.camera_rgb_image"], "handheld_gripper", {"right": "observation.images.camera_rgb_image"}),
    (["/robot0/wrist_l", "/robot0/wrist_r", "/scene"], "teleop_arms", {"exo": "/scene", "left": "/robot0/wrist_l", "right": "/robot0/wrist_r"}),
    (["observation.images.top", "observation.images.top_depth", "observation.images.wrist_left"], "teleop_arms",
     {"exo": "observation.images.top", "left": "observation.images.wrist_left"}),
    # a view named for touch is its own view, never the scene or a gripper camera, and a pair of them are two sensors
    (["external_cam", "wrist_cam", "tactile_left", "tactile_right"], "teleop_arms",
     {"exo": "external_cam", "extra1": "wrist_cam", "extra2": "tactile_left", "extra3": "tactile_right"}),
]


EGO = [  # head rig: one camera, the one with a depth stream beside it
    (["/robot0/sensor/camera0/compressed", "/robot0/sensor/camera2/compressed", "/robot0/sensor/camera3/compressed"],
     ["/robot0/sensor/camera2/depth", "/robot0/sensor/camera2/compressed", "/robot0/sensor/camera0/compressed",
      "/robot0/sensor/camera3/compressed"], "/robot0/sensor/camera2/compressed"),
    (["/rgb", "/cam_a/color"], ["/rgb", "/cam_a/color", "/depth"], "/cam_a/color"),
]


def py_views(names, rig, all_names=None):
    return f.pick_cameras(names, rig, all_names or names)[0]


def test_each_camera_fills_the_view_its_name_says():
    for names, rig, want in CASES:
        assert py_views(names, rig) == want, (names, rig)
    for names, all_names, want in EGO:
        assert py_views(names, "ego_head", all_names) == {"exo": want}, names


def test_names_paths_packaging_and_packed_placement():
    bad = 0
    # names never collide, paths never leave the upload
    with tempfile.TemporaryDirectory() as t:
        out = Path(t)
        a = f.unique_dir(out, f.episode_name("run-1"))
        a.mkdir()
        b = f.unique_dir(out, f.episode_name("run_1"))
        if a == b:
            bad += 1
            print("episode names collide")
        for p in (out / "../x.mp4", Path("/etc/passwd")):
            try:
                f.inside(out, p)
                bad += 1
                print(f"inside() let {p} through")
            except ValueError:
                pass
        f.inside(out, out / "videos" / "a.mp4")
    for n, side in (("cam_left_wrist", "left"), ("wrist_r", "right"), ("bright_cam", None), ("upright", None)):
        if f.side_of(n) != side:
            bad += 1
            print(f"side_of({n}) = {f.side_of(n)}, want {side}")
    # fixed-length packaging: many files of one length; mixed lengths are not packaging
    if f.fixed_window([180.0, 179.2, 180.4, 95.0]) != 180.0 or f.fixed_window([60, 95, 180, 33]) is not None \
            or f.fixed_window([180, 180]) is not None:
        bad += 1
        print("fixed_window misjudged")
    # packed v3 without episode metadata: placed only when exactly one offset fits every file boundary
    counts = {"a": 300, "b": 250}
    real = f._frame_count
    f._frame_count = lambda p: counts[p]
    try:
        # the data holds episodes 10..15; file a holds 11..13 (100+120+80), file b 14..15 (130+120)
        lens = [(10, 90), (11, 100), (12, 120), (13, 80), (14, 130), (15, 120)]
        got = f._place_episodes(["a", "b"], lens)
        want = {11: ("a", 0), 12: ("a", 100), 13: ("a", 220), 14: ("b", 0), 15: ("b", 130)}
        if got != want:
            bad += 1
            print(f"packed placement: got {got}")
        counts["a"] = 200                       # no run of consecutive episodes fills file a exactly
        if f._place_episodes(["a", "b"], lens) != {} and 11 in f._place_episodes(["a", "b"], lens):
            bad += 1
            print("packed placement accepted an impossible layout")
        counts.update(a=100)                    # one file, several single episodes of that length: ambiguous
        if f._place_episodes(["a"], [(1, 100), (2, 100), (3, 100)]) != {}:
            bad += 1
            print("packed placement accepted an ambiguous layout")
    finally:
        f._frame_count = real
    assert bad == 0


def frame_writer_checks() -> int:
    """An H.264 camera copied from an MCAP keeps every frame it wrote: each packet's duration is the step to the next
    frame's time (the last one repeats the step before it), so the mp4's edit list reaches the end of the last frame.
    The raw stream's own duration (0, or a guess at 25 fps) ended a MicroAGI recording's edit list on a whole
    millisecond exactly where its last frame starts: it decoded one frame short of its times, and the board's clip
    then failed its frame count, and with it the whole job."""
    try:
        import av
        import numpy as np
    except ImportError:
        print("frame writer checks skipped: PyAV is not installed")
        return 0
    bad = 0
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = 64, 48, "yuv420p"
    enc.time_base = Fraction(1, 30)
    enc.options = {"preset": "ultrafast", "bframes": "0", "g": "30"}
    n = 61
    packets = []
    for i in range(n):
        fr = av.VideoFrame.from_ndarray(np.full((48, 64, 3), (i * 4) % 256, np.uint8), format="rgb24")
        fr.pts = i
        packets += [bytes(p) for p in enc.encode(fr)]
    packets += [bytes(p) for p in enc.encode()]
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "exo.mp4"
        w = f.FrameWriter(out, "h264")
        for i, pkt in enumerate(packets):
            w.add(i / 30, pkt)
        wrote = w.close()
        with av.open(str(out)) as c:
            st = c.streams.video[0]
            durs = [int(p.duration * p.time_base * f.TIME_BASE_DEN) for p in c.demux(st) if p.size]
        with av.open(str(out)) as c:
            decoded = sum(1 for _ in c.decode(video=0))
        steps = [b - a for a, b in zip(w.pts, w.pts[1:])]
        if not (wrote == decoded == n):
            bad += 1
            print(f"frame writer: {n} frames in, {wrote} written, {decoded} decode")
        if durs != steps + steps[-1:]:
            bad += 1
            print(f"frame writer: packet durations are not the steps between frame times (last {durs[-2:]}, "
                  f"steps {steps[-2:]})")
    return bad


def test_the_frame_writer_keeps_every_frame():
    assert frame_writer_checks() == 0


def mcap_task_text_checks() -> int:
    """An MCAP's task text is the topic named for the task, never the first of its steps. MicroAGI's fragments carry
    /task (a title for the fragment), /task/subtask (each step, repeated while it lasts, first on the clock) and
    /task/health (a heartbeat): the first-arrived text, the first step, had been the instruction of every fragment."""
    bad = 0
    s = 1_000_000_000
    rec = lambda x: f'title: "{x}"\n'
    steps = [(0.0, "Pick up the pipe and the elbow"), (0.7, "Press both onto the welding machine"),
             (6.5, "Press both onto the welding machine"), (18.7, "Remove both from the machine"),
             (20.2, "Press the pipe into the elbow"), (25.7, "Turn the assembly to align it with the frame")]
    texts, counts = {}, {}                        # as convert_mcap_generic reads them, message by message
    for t, x in steps:
        f.add_text(texts, counts, "/task/subtask", s + int(t * 1e9), rec(x))
    f.add_text(texts, counts, "/task", s, rec("The person heats a PVC pipe and an elbow, joins them and aligns the assembly"))
    for i in range(f.TEXT_MSGS_MAX + 1):
        f.add_text(texts, counts, "/task/health", s + i * 33_333_333, f"timestamp {{ nanos: {i} }}\nvalid: true\n")
    sub = texts["/task/subtask"]
    if len(sub) != 6:
        bad += 1
        print(f"MCAP steps: {len(sub)} of 6 step messages kept (a repeated step was merged)")
    instr, notes, prompts = f.mcap_task_texts(texts, {**counts, "/task/health": 930}, s)
    if instr != "The person heats a PVC pipe and an elbow, joins them and aligns the assembly" or prompts:
        bad += 1
        print(f"MCAP task text: instruction {instr!r}, want the /task title")
    if notes.get("/task/subtask") != ["0.0 s: Pick up the pipe and the elbow", "0.7 s: Press both onto the welding machine",
                                      "6.5 s: Press both onto the welding machine", "18.7 s: Remove both from the machine",
                                      "20.2 s: Press the pipe into the elbow", "25.7 s: Turn the assembly to align it with the frame"]:
        bad += 1
        print(f"MCAP task text: the steps did not reach the notes as a timeline: {notes.get('/task/subtask')}")
    if not str(notes.get("/task/health", "")).endswith("(the first of 930 messages)") or "task record" not in notes:
        bad += 1
        print(f"MCAP task text: heartbeat or task record wrong: {notes.get('/task/health')!r}, {sorted(notes)}")
    instr, notes, _ = f.mcap_task_texts({"/task/subtask": sub}, {"/task/subtask": 6}, s)
    if instr is not None or len(notes.get("/task/subtask") or []) != 6:
        bad += 1
        print(f"MCAP task text: steps alone gave the instruction {instr!r}")
    instr, _, _ = f.mcap_task_texts({"/language_instruction": [(s, "put the cup in the sink")]}, {}, s)
    if instr != "put the cup in the sink":
        bad += 1
        print(f"MCAP task text: a plain instruction topic gave {instr!r}")
    # a head camera's steps as the dataset's timed subtasks, every message as sent: each until the next begins, the
    # last until the end; the heartbeat under the same task topic is not a step
    st, subs = f.mcap_step_subtasks(texts, s, 31.0)
    want = [{"t0": 0.0, "t1": 0.7, "label": "Pick up the pipe and the elbow"},
            {"t0": 0.7, "t1": 6.5, "label": "Press both onto the welding machine"},
            {"t0": 6.5, "t1": 18.7, "label": "Press both onto the welding machine"},
            {"t0": 18.7, "t1": 20.2, "label": "Remove both from the machine"},
            {"t0": 20.2, "t1": 25.7, "label": "Press the pipe into the elbow"},
            {"t0": 25.7, "t1": 31.0, "label": "Turn the assembly to align it with the frame"}]
    if st != "/task/subtask" or subs != want:
        bad += 1
        print(f"MCAP steps as subtasks: {st} {subs}")
    if f.mcap_step_subtasks({"/task/health": texts["/task/health"][:5]}, s, 31.0) != (None, []):
        bad += 1
        print("MCAP steps as subtasks: a heartbeat topic was read as steps")
    # a long fragment's steps (one per 4.5 s window, more than TEXT_MSGS_MAX) are all kept, not cut to a heartbeat
    long_t, long_c = {}, {}
    for i in range(f.TEXT_MSGS_MAX + 15):
        f.add_text(long_t, long_c, "/task/subtask", s + int(i * 4.5e9), rec("Place a yellow anchor into the container"))
    st, subs = f.mcap_step_subtasks(long_t, s, (f.TEXT_MSGS_MAX + 15) * 4.5)
    _, notes, _ = f.mcap_task_texts(long_t, long_c, s)
    if len(subs) != f.TEXT_MSGS_MAX + 15 or subs[1]["t0"] != 4.5 or len(notes.get("/task/subtask") or []) != f.TEXT_MSGS_MAX + 15:
        bad += 1
        print(f"MCAP steps: {len(subs)} subtasks and {len(notes.get('/task/subtask') or [])} note lines of {f.TEXT_MSGS_MAX + 15} steps")
    # a task topic whose text changes names the task of each stretch: timed task prompts, each until the next, no
    # text chosen over another and no instruction for the recording: MicroAGI's placeholder at the start of a
    # fragment, the title sent at the same moment (the placeholder then names no stretch and is no prompt), a later
    # title
    instr, notes, prompts = f.mcap_task_texts({"/task": [(s, "open the drawer"), (s + 4 * 10**9, "close the drawer")]},
                                              {"/task": 2}, s, 9.0)
    if instr is not None or "/task" in notes or prompts != [
            {"t0": 0.0, "t1": 4.0, "label": "open the drawer", "column": "/task"},
            {"t0": 4.0, "t1": 9.0, "label": "close the drawer", "column": "/task"}]:
        bad += 1
        print(f"MCAP task text: a changing task topic gave {instr!r}, prompts {prompts} and notes {sorted(notes)}")
    idle = {"/task": [(s, rec("The agent is idle with no activity.")), (s + 1000, rec("A person minces ginger and garlic")),
                      (s + 220 * 10**9, rec("A person slices potato pieces"))]}
    instr, notes, prompts = f.mcap_task_texts(idle, {"/task": 3}, s, 300.0)
    if instr is not None or [(p["t0"], p["t1"], p["label"]) for p in prompts] != [
            (0.0, 220.0, "A person minces ginger and garlic"), (220.0, 300.0, "A person slices potato pieces")]:
        bad += 1
        print(f"MCAP task text: a placeholder then titles gave {instr!r} and {prompts}")
    return bad


def test_an_mcap_task_is_its_task_topic_and_its_steps_are_timed():
    assert mcap_task_text_checks() == 0


def test_openaoe_published_preparation_reads_a_clips_action_segments():
    """The published OpenAoE preparation reads a clip's action segments as timed steps."""
    with tempfile.TemporaryDirectory() as t:
        _openaoe_clip_segments(Path(t))


def _openaoe_clip_segments(tmp_path: Path):
    from prepare import openaoe
    clip = tmp_path / "raw_x_seg_1"
    (clip / "ego_annotation").mkdir(parents=True)
    (clip / "raw_video.mp4").write_bytes(b"")
    (clip / "ego_annotation" / "ego_action_annotation.json").write_text(
        '[{"start_ts": "0.00", "end_ts": "3.00", "atomic_action": [{"verb": "align", "object": "fabric", "hand": "both"}]}]')
    assert openaoe.clip_extra(clip, clip.name)["annotation_subtasks"] == [
        {"t0": 0.0, "t1": 3.0, "label": "align fabric (both hands)", "ok": True}]


def _clip(path: Path, n: int) -> None:
    import av
    import numpy as np
    c = av.open(str(path), "w")
    s = c.add_stream("mpeg4", rate=30)
    s.width, s.height, s.pix_fmt = 64, 36, "yuv420p"
    for k in range(n):
        fr = av.VideoFrame.from_ndarray(np.full((36, 64, 3), k * 9 % 256, np.uint8), format="rgb24")
        fr.pts = k
        for pkt in s.encode(fr):
            c.mux(pkt)
    for pkt in s.encode():
        c.mux(pkt)
    c.close()


def recorder_folder(root: Path, n: int = 12, t0: float = 1_790_000_000.0, third_arm: bool = False,
                    duplicate_stamps: bool = True) -> Path:
    """One episode as a capture stack records it: each camera's colour and depth video with a file of its frames'
    capture times (two frames stamped alike), each arm's joints (follower, joint_pos and gripper_pos) and commands
    (leader, seven values) as JSON MCAP channels beside a health channel, and a metadata file naming the task.
    third_arm adds a third arm that carries the scene camera (yam_camera, six joints and no gripper, driven by
    camera_leader), with the scene camera named arm_cam. Data Review's upload/test_formats.py reads the same folder
    with the page's reader."""
    import json
    import numpy as np
    from mcap.writer import Writer
    d = root / "episode_000001_ab12"
    d.mkdir(parents=True)
    for k, cam in enumerate(("arm_cam" if third_arm else "exo_cam", "left_wrist_cam", "right_wrist_cam")):
        for kind in ("rgb", "depth"):
            _clip(d / f"{cam}-images-{kind}.mp4", n)
            ts = t0 + 0.01 * k + np.arange(n) / 30
            if duplicate_stamps:
                ts[3] = ts[2]
            np.save(d / f"{cam}-{kind}-timestamp.npy", ts)
    arms = [(f"yam_{'leader_' if leader else ''}{side}", leader, True)
            for side in ("left", "right") for leader in (False, True)]
    if third_arm:
        arms += [("yam_camera", False, False), ("camera_leader", True, False)]
    for name, leader, gripper in arms:
        with open(d / f"{name}.mcap", "wb") as fh:
            w = Writer(fh)
            w.start()
            sid = w.register_schema(name=name, encoding="jsonschema", data=b"{}")
            ch = w.register_channel(topic=f"/{name}/{'joint_pos' if leader else 'joint_state'}", message_encoding="json",
                                    schema_id=sid)
            hc = w.register_channel(topic=f"/{name}/health", message_encoding="json", schema_id=sid)
            for i in range(n * 4):
                t = int((t0 - 0.05 + i / 120) * 1e9)
                g = [0.5 + 0.4 * float(np.sin(i / 20))] if gripper else []
                msg = {"joint_pos": [0.1 * i / n] * 6 + g} if leader else \
                    {"joint_pos": [0.1 * i / n] * 6, "joint_vel": [0.0] * 6, **({"gripper_pos": g} if g else {})}
                msg["name"] = [f"{name}_joint{joint}" for joint in range(1, 7)]
                if leader and gripper:
                    msg["name"].append(f"{name}_gripper")
                msg["units"] = ["rad"] * 6 + (["fraction"] if gripper else [])
                w.add_message(ch, log_time=t, publish_time=t, data=json.dumps(msg).encode())
                w.add_message(hc, log_time=t, publish_time=t, data=b'{"ok": true, "reason": ""}')
            w.finish()
    (d / "session_meta.json").write_text(json.dumps({"prompt": "Pick up the cube", "nodes": [{"name": "exo_cam"}]}))
    return d


def test_a_recorders_folder_is_one_episode_with_its_arm_state():
    """MCAP files with no camera beside videos are the episode's recorded state, never episodes of their own: a
    capture folder of three cameras (each also with a depth video) and four arm MCAPs had been read as four
    episodes of arm data with the footage left out. It is one episode of the three colour videos, placed on the
    recorder's clock by their frame times, with the followers' joints as its state, the leaders' as its action, and
    the task from its metadata."""
    import json
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "upload"
        recorder_folder(root)
        det, items = f.plan(root)
        assert det["format"] == "video" and len(items) == 1
        assert sorted(Path(p).name for p in items[0]["files"]) == [
            "exo_cam-images-rgb.mp4", "left_wrist_cam-images-rgb.mp4", "right_wrist_cam-images-rgb.mp4"]
        assert len(items[0]["state"]) == 4
        # each camera's depth video goes with it (depth_videos), never a camera of its own and never dropped
        assert any("3 depth videos were read with the colour camera they belong to" in u for u in det["used"])
        assert len(items[0]["depth"]) == 3
        rep = f.convert(root, "teleop_arms", Path(t) / "eps", "test", 900)
        assert not rep["failed"] and len(rep["episodes"]) == 1
        ep = Path(t) / "eps" / rep["episodes"][0]["episode_id"]
        ctx = json.loads((ep / "context.json").read_text())
        assert ctx["state_kind"] == "none" and ctx["state_why"] == "assumed_clock"
        assert ctx["instruction"] == "Pick up the cube" and ctx["camera_clock"]["exo"]
        assert ctx["cameras"]["exo"]["name"] == "exo_cam"
        assert ctx["source"]["unused_cameras"] == []
        z = np.load(ep / "state.npz")
        assert z["state"].shape == (12, 14) and z["action"].shape == (12, 14)
        tm = np.load(ep / "times.npz")
        assert abs(float(tm["left"][0]) - 0.01) < 1e-6 and abs(float(tm["right"][0]) - 0.02) < 1e-6


def test_a_third_arm_that_carries_the_scene_camera_is_neither_working_arm():
    """A rig with a third arm that carries the scene camera (yam_camera, driven by camera_leader, beside yam_left and
    yam_right) had its whole arm state dropped, because the third arm's topic names no side. The left and right arms
    are the state and their leaders the action, the third arm is named in the episode's notes, and the scene camera,
    whose name says it is on an arm, is described as on that arm rather than as a fixed camera."""
    import json
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / "upload"
        recorder_folder(root, third_arm=True, duplicate_stamps=False)
        rep = f.convert(root, "teleop_arms", Path(t) / "eps", "test", 900)
        assert not rep["failed"] and len(rep["episodes"]) == 1
        ep = Path(t) / "eps" / rep["episodes"][0]["episode_id"]
        ctx = json.loads((ep / "context.json").read_text())
        assert ctx["state_kind"] == "joints"
        assert ctx["state_note"] == ("The recording has a third arm (/yam_camera/joint_state) beside the left and right "
                                     "arms; it is read as neither working arm.")
        assert ctx["cameras"]["exo"]["name"] == "arm_cam"
        assert ctx["cameras"]["exo"]["desc"].startswith("a camera on a third arm, which is not either working arm "
                                                        "(its joints are recorded as /yam_camera/joint_state)")
        z = np.load(ep / "state.npz")
        assert z["state"].shape == (12, 14) and z["action"].shape == (12, 14)


def _videos_with_an_hdf5_arm_state(root: Path, n: int = 12, t0: float = 1_790_000_000.0) -> Path:
    """One episode of two cameras (each with a file of its frames' capture times) and a robot.h5 beside them holding
    two arms of six joints and a gripper as qpos, with the commands as action, at 100 Hz on the same recorder clock."""
    from test_prepare import joint_names
    import h5py
    import numpy as np
    d = root / "episode_000001"
    d.mkdir(parents=True)
    for k, cam in enumerate(("exo_cam", "left_wrist_cam")):
        _clip(d / f"{cam}-images-rgb.mp4", n)
        np.save(d / f"{cam}-rgb-timestamp.npy", t0 + 0.01 * k + np.arange(n) / 30)
    t = t0 - 0.1 + np.arange(int((n / 30 + 0.2) * 100)) / 100
    q = np.stack([0.3 * np.sin(t - t0 + j) for j in range(14)], axis=1)
    q[:, 6] = q[:, 13] = (t - t0 > 0.2).astype(float)
    with h5py.File(d / "robot.h5", "w") as h:
        h["timestamps"] = (t * 1e9).astype(np.int64)
        h["qpos"] = q
        h["action"] = q + 0.01
        for key in ("qpos", "action"):
            h[key].attrs["names"] = joint_names()
    return d


def test_an_hdf5_arm_state_beside_videos_is_the_episodes_state():
    """A robot.h5 of two arms' qpos beside the videos had every number read as a signal, since the video path never
    asked whether one of its arrays is the state, so the episode was labelled as if no arm state was recorded. Its
    qpos is the state and its action the action, by the same rule as an HDF5 episode's (h5_state), also when a
    second HDF5 file beside it puts each file's name before its arrays' names."""
    import json
    import h5py
    import numpy as np
    for glove in (False, True):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "upload"
            d = _videos_with_an_hdf5_arm_state(root)
            if glove:
                with h5py.File(d / "glove.h5", "w") as h:
                    tg = 1_790_000_000.0 - 0.1 + np.arange(60) / 100
                    h["timestamps"] = (tg * 1e9).astype(np.int64)
                    h["pressure"] = np.abs(np.sin(tg))[:, None].repeat(4, axis=1)
            det, items = f.plan(root)
            assert det["format"] == "video" and len(items) == 1 and len(items[0]["state"]) == 1 + glove
            rep = f.convert(root, "teleop_arms", Path(t) / "eps", "test", 900)
            assert not rep["failed"] and len(rep["episodes"]) == 1
            ep = Path(t) / "eps" / rep["episodes"][0]["episode_id"]
            ctx = json.loads((ep / "context.json").read_text())
            assert ctx["state_kind"] == "joints" and not ctx.get("state_note"), ctx.get("state_note")
            prefix = "robot " if glove else ""
            assert ctx["source"]["state"] == f"{prefix}qpos"
            names = {s["name"] for s in ctx.get("signals") or []}
            assert f"{prefix}qpos" not in names and f"{prefix}action" not in names, names
            assert ("glove pressure" in names) == glove, names
            z = np.load(ep / "state.npz")
            assert z["state"].shape == (12, 14) and z["action"].shape == (12, 14)
            assert np.allclose(z["action"], z["state"] + 0.01, atol=1e-4)


def test_names_that_name_a_position_a_velocity_or_an_effort_never_read_as_joints():
    """state_layout read names it could not parse by the width rule, so a pose in metres with units after its axes
    (x_m, roll_rad), a camelCase pose (eefPosX), a cartesian position numbered 0 to 5, UMI's eef position on an arm
    rig, and joint velocities or efforts all read as six joints and a gripper in radians. Each name is read as words
    (separators and camelCase, a trailing unit dropped): an axis as the last word makes a pose, a velocity or an
    effort is not a state the checks read, and a pose without axes the rule reads is not joints. HABIT's
    position_0 to position_13 declares neither joint meanings nor Cartesian axes and stays unsupported."""
    seven = lambda fmt, last: [fmt.format(i) for i in range(6)] + [last]
    umi = [f"robot0_eef_pos_{i}" for i in range(3)] + [f"robot0_eef_rot_axis_angle_{i}" for i in range(3)] + [
        "robot0_gripper_width"]
    cases = [
        ("teleop_arms", ["x_m", "y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad", "gripper_width"], "ee_pose"),
        ("teleop_arms", ["ee_x_m", "ee_y_m", "ee_z_m", "ee_roll_deg", "ee_pitch_deg", "ee_yaw_deg", "gripper_mm"],
         "ee_pose"),
        ("teleop_arms", ["eefPosX", "eefPosY", "eefPosZ", "eefRoll", "eefPitch", "eefYaw", "gripperWidth"], "ee_pose"),
        ("teleop_arms", seven("cartesian_position_{}", "gripper_position"), "none"),
        ("teleop_arms", umi, "none"),
        ("handheld_gripper", umi, "none"),               # axis-angle is not canonical roll pitch yaw
        ("teleop_arms", ["pos_0", "pos_1", "pos_2", "rot_6d_0", "rot_6d_1", "rot_6d_2", "gripper"], "none"),
        ("teleop_arms", [f"joint{i}_vel" for i in range(1, 7)] + ["gripper_vel"], "none"),
        ("teleop_arms", [f"joint{i}_effort" for i in range(1, 7)] + ["gripper_effort"], "none"),
        ("handheld_gripper", [f"joint{i}_velocity" for i in range(1, 7)] + ["gripper"], "none"),
        ("teleop_arms", ["force_x", "force_y", "force_z", "torque_x", "torque_y", "torque_z", "gripper"], "none"),
        ("teleop_arms", [f"jointTorque{i}" for i in range(1, 7)] + ["gripper"], "none"),
        # a frame word counts only before a number: joint names with rotation, rot, tool, flange or effector in them
        # stay joints, and a joint word does not save a numbered pose (wrist_rot_0)
        ("teleop_arms", ["base_rotation", "shoulder", "elbow", "wrist_pitch", "wrist_roll", "wrist_rotation",
                         "gripper"], "none"),
        ("teleop_arms", ["rotation", "pitch", "elbow", "wrist_pitch", "wrist_roll", "wrist_yaw", "jaw"], "none"),
        ("teleop_arms", ["torso_rot", "shoulder", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper"], "none"),
        ("teleop_arms", ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "tool_roll", "gripper"],
         "none"),
        ("teleop_arms", ["base", "shoulder", "elbow", "wrist1", "wrist2", "flange", "gripper"], "none"),
        ("teleop_arms", [f"arm_l_joint{i}" for i in range(1, 7)] + ["end_effector"], "none"),
        ("teleop_arms", [f"idx2{i}_arm_l_joint{i}" for i in range(1, 7)] + ["left_effector_position"], "none"),
        ("teleop_arms", ["wrist_pos_0", "wrist_pos_1", "wrist_pos_2", "wrist_rot_0", "wrist_rot_1", "wrist_rot_2",
                         "gripper"], "none"),
        ("teleop_arms", [f"actual_TCP_pose_{i}" for i in range(6)] + ["gripper_position"], "none"),
        # a plural position word cancels a quantity word as the singular does (current, the present position)
        ("teleop_arms", [f"current_joint_positions_{i}" for i in range(6)] + ["gripper"], "joints"),
        # Indexed positions are retained without guessed joint or Cartesian meanings.
        ("teleop_arms", [f"position_{i}" for i in range(14)], "none"),
        ("teleop_arms", [f"motor_{i}" for i in range(7)], "none"),
        ("teleop_arms", [f"j{i}_deg" for i in range(1, 7)] + ["gripper_pct"], "joints"),
        ("teleop_arms", [f"left_joint_{i}.pos" for i in range(6)] + ["left_gripper.pos"], "joints"),
    ]
    for rig, names, want in cases:
        kind, note = f.state_layout(len(names), rig, names)
        assert kind == want, (rig, names, kind, note)
        assert (note is None) == (want != "none"), (names, note)
    note = f.state_layout(7, "teleop_arms", [f"joint{i}_vel" for i in range(1, 7)] + ["gripper_vel"])[1]
    assert "joint1_vel" in note and "not a position" in note, note
    note = f.state_layout(7, "teleop_arms", seven("cartesian_position_{}", "gripper_position"))[1]
    assert "cartesian_position_0" in note and "without the axes" in note, note
    assert f.state_words("eefPosX") == ["eef", "pos", "x"] and f.state_words("roll_rad") == ["roll"]
    assert f.state_words("left_wrist.pos-x") == ["left", "wrist", "pos", "x"] and f.state_words("m") == ["m"]


def _two_arms_in_their_own_files_or_messages(tmp_path):
    """Two arms recorded apart, where only the value names or the file names say which arm is which: one
    /joint_states with the left and the right arm in messages of their own, and a left.h5 and a right.h5 beside the
    videos, each with one arm's qpos and action. Each side is that side's arm, through the same path two topics take,
    so the state is both arms, left first; one arm had been read as the whole state."""
    import json
    import h5py
    import numpy as np
    t0 = 1_790_000_000.0
    names = [f"joint{i}_rad" for i in range(1, 7)] + ["gripper"]
    tt = np.arange(-0.1, 3.1, 0.01)
    q = np.arange(0, 3, 1 / 30)
    left = np.stack([np.sin(tt + j) for j in range(7)], axis=1)
    right = np.stack([np.cos(tt + j) for j in range(7)], axis=1)
    path = tmp_path / "two_arms.mcap"
    _json_mcap(path, {"/joint_states": [(s, {"name": [f"left_{n}" for n in names], "position": left[k].tolist()})
                                        for k, s in enumerate(tt)]
                      + [(s + 0.002, {"name": [f"right_{n}" for n in names], "position": right[k].tolist()})
                         for k, s in enumerate(tt)]}, t0)
    st = f.mcap_joint_streams([path], t0 + q)
    state, _, note = f.joint_state(st, t0 + q)
    ref = np.concatenate([np.stack([np.interp(q, tt, a[:, j]) for j in range(7)], axis=1) for a in (left, right)],
                         axis=1)
    assert note is None and state.shape == (len(q), 14) and np.abs(state - ref).max() < 5e-3
    sig = f.mcap_signals([path], t0 + q, f.state_fields(st, state, None))
    assert not list(sig) and not sig.left_out, (list(sig), sig.left_out)
    root = tmp_path / "upload"
    d = _videos_with_an_hdf5_arm_state(root)
    (d / "robot.h5").unlink()
    th = t0 - 0.1 + np.arange(60) / 100
    for side, k in (("left", 0), ("right", 7)):
        a = np.stack([0.3 * np.sin(th - t0 + k + j) for j in range(7)], axis=1)
        with h5py.File(d / f"{side}.h5", "w") as h:
            h["timestamps"] = (th * 1e9).astype(np.int64)
            h["qpos"] = a
            h["action"] = a + 0.01
            for key in ("qpos", "action"):
                h[key].attrs["names"] = names
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    ep = tmp_path / "eps" / rep["episodes"][0]["episode_id"]
    ctx = json.loads((ep / "context.json").read_text())
    assert ctx["state_kind"] == "joints" and ctx["source"]["state"] == "left qpos and right qpos", ctx
    z = np.load(ep / "state.npz")
    assert z["state"].shape == (12, 14) and z["action"].shape == (12, 14)
    assert np.allclose(z["action"], z["state"] + 0.01, atol=1e-4)
    kept = {x["name"] for x in ctx.get("signals") or []}
    assert not {"left qpos", "right qpos", "left action", "right action"} & kept, kept


def _a_side_from_value_names_only_completes_a_pair(tmp_path):
    """A side read from value names had replaced "only" on any arm whose topic names no side, so one arm named
    right_* beside a base's wheels, one named r_* beside a gripper channel, a sideless arm beside left and right legs,
    and a follower named left_* beside a sideless leader lost their state or action. A side from value names is used
    only when it completes one left and one right arm of six joints and a gripper; otherwise the topics' sides stand."""
    import numpy as np
    t0 = 1_790_000_000.0
    joints = [f"joint{i}_rad" for i in range(1, 7)]
    tt = np.arange(0, 10.0, 0.01)
    q = t0 + np.arange(0, 10, 1 / 30)
    arm = lambda s, k=0: [float(np.sin(s + j + k)) for j in range(7)]
    cases = {
        "wheels": {"/joint_states": [(s, {"name": [f"right_{n}" for n in joints] + ["right_gripper"],
                                          "position": arm(s)}) for s in tt],
                   "/base/joint_states": [(s, {"name": ["left_wheel", "right_wheel"], "position": [s, -s]})
                                          for s in tt]},
        "leader": {"/follower/joint_states": [(s, {"name": [f"left_{n}" for n in joints] + ["left_gripper"],
                                                   "position": arm(s)}) for s in tt],
                   "/leader/joint_states": [(s, {"name": joints + ["gripper"], "position": arm(s, 0.1)}) for s in tt]},
        "gripper": {"/arm/joint_states": [(s, {"name": [f"r_{n}" for n in joints] + ["r_gripper"],
                                               "position": arm(s)}) for s in tt],
                    "/gripper/joint_states": [(s, {"name": ["finger_joint"], "position": [0.04]}) for s in tt]},
        "legs": {"/arm/joint_states": [(s, {"name": joints + ["gripper"], "position": arm(s)}) for s in tt],
                 "/joint_states": [(s, {"name": [f"left_leg_{i}" for i in range(6)], "position": [0.1] * 6})
                                   for s in tt]
                 + [(s + 0.002, {"name": [f"right_leg_{i}" for i in range(6)], "position": [0.2] * 6}) for s in tt]},
    }
    ref = np.stack([np.interp(q - t0, tt, [arm(s)[j] for s in tt]) for j in range(7)], axis=1)
    for label, chans in cases.items():
        path = tmp_path / f"{label}.mcap"
        _json_mcap(path, chans, t0)
        st = f.mcap_joint_streams([path], q)
        state, action, note = f.joint_state(st, q)
        assert note is None and state.shape == (len(q), 7), (label, note)
        assert np.abs(state - ref).max() < 1e-3, label
        assert (action is not None) == (label == "leader"), label


def _a_sided_set_pairs_only_when_its_names_are_an_arm(tmp_path):
    """A right arm and a left hand of seven joints on one /joint_states had paired as two arms, the hand read as the
    left arm. A set's side from its value names counts only when state_layout reads its names as six joints and a
    gripper, so the right arm is the only arm."""
    import numpy as np
    t0 = 1_790_000_000.0
    tt = np.arange(0, 10.0, 0.01)
    q = t0 + np.arange(0, 10, 1 / 30)
    arm = [f"right_joint{i}_rad" for i in range(1, 7)] + ["right_gripper"]
    hand = [f"left_hand_joint{i}" for i in range(1, 8)]
    path = tmp_path / "hand.mcap"
    _json_mcap(path, {"/joint_states": [(s, {"name": arm, "position": [float(np.sin(s + j)) for j in range(7)]})
                                        for s in tt]
                      + [(s + 0.002, {"name": hand, "position": [0.1] * 7}) for s in tt]}, t0)
    st = f.mcap_joint_streams([path], q)
    state, _, note = f.joint_state(st, q)
    assert note is None and state.shape == (len(q), 7), note
    assert np.abs(state[:, 0] - np.sin(q - t0)).max() < 1e-3


def test_a_sided_set_pairs_only_when_its_names_are_an_arm():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_sided_set_pairs_only_when_its_names_are_an_arm(Path(t))


def test_a_side_from_value_names_only_completes_a_pair():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_side_from_value_names_only_completes_a_pair(Path(t))


def _one_side_of_two_hdf5_arms_that_fails_reads_neither(tmp_path):
    """A left.h5 and a right.h5 beside videos whose right qpos cannot be read (an infinity in every reading, or nine
    values) had the left arm read alone as a one arm state with no note. As joint_state leaves both MCAP arms unread
    when one side's channel is not the layout, neither arm is read, and the note names the side that failed and why.
    One infinity alone no longer fails a side: that reading is missing and filled like any short gap (h5_state)."""
    from test_prepare import joint_names
    import json
    import h5py
    import numpy as np
    t0 = 1_790_000_000.0
    th = t0 - 0.1 + np.arange(60) / 100
    def upload(case, files):
        root = tmp_path / case / "upload"
        d = _videos_with_an_hdf5_arm_state(root)
        (d / "robot.h5").unlink()
        for stem, array, n in files:
            a = np.stack([0.3 * np.sin(th - t0 + j) for j in range(n)], axis=1)
            if case in ("inf", "one inf") and stem == "right":
                a[20 if case == "one inf" else slice(None), 2] = np.inf
            with h5py.File(d / f"{stem}.h5", "w") as h:
                h["timestamps"] = (th * 1e9).astype(np.int64)
                h[array] = a
                if array == "qpos" and n == 7:
                    h[array].attrs["names"] = joint_names((None,))
        rep = f.convert(root, "teleop_arms", tmp_path / case / "eps", "test", 900)
        ep = tmp_path / case / "eps" / rep["episodes"][0]["episode_id"]
        return json.loads((ep / "context.json").read_text()), ep
    for case, files, failed, kept in (("inf", [("left", "qpos", 7), ("right", "qpos", 7)], "right qpos", "left qpos"),
                                      ("wide", [("left", "qpos", 7), ("right", "qpos", 9)], "right qpos", "left qpos"),
                                      ("six", [("left", "qpos", 6), ("right", "qpos", 7)], "left qpos", "right qpos")):
        ctx, _ = upload(case, files)
        assert ctx["state_kind"] == "none" and failed in ctx["state_note"], (case, ctx.get("state_note"))
        assert kept in {x["name"] for x in ctx.get("signals") or []}
    ctx, ep = upload("one inf", [("left", "qpos", 7), ("right", "qpos", 7)])
    assert ctx["state_kind"] == "joints" and np.load(ep / "state.npz")["state"].shape == (12, 14), ctx.get("state_note")
    assert [i["signal"] for i in _issues(ctx, "signal_not_finite")] == ["right qpos"], ctx.get("reader_issues")
    # an array of the other side named as the state but not the arm's own array (a glove's state) never cancels it
    ctx, ep = upload("glove", [("right_arm", "qpos", 7), ("left_glove", "state", 5)])
    assert ctx["state_kind"] == "joints" and ctx["source"]["state"] == "right_arm qpos", ctx.get("state_note")
    assert np.load(ep / "state.npz")["state"].shape == (12, 7)


def test_one_side_of_two_hdf5_arms_that_fails_reads_neither():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _one_side_of_two_hdf5_arms_that_fails_reads_neither(Path(t))


def test_two_arms_in_their_own_files_or_messages():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _two_arms_in_their_own_files_or_messages(Path(t))


def test_a_value_name_with_no_words_says_nothing_and_never_raises():
    """A value name that splits into no words ("" or "_") raised IndexError in state_layout when every seventh name
    is a gripper. An incomplete set of value names does not establish physical state."""
    j = [f"j{i}" for i in range(1, 6)]
    assert f.state_words("") == [] and f.state_words("_") == []
    for blank in ("", "_", "__", " "):
        assert f.state_layout(7, "teleop_arms", [blank] + j + ["gripper"])[0] == "none"
        assert f.state_layout(7, "teleop_arms", j + [blank, "gripper"])[0] == "none"
        assert f.state_layout(7, "teleop_arms", [blank] * 7)[0] == "none"
        assert f.state_layout(7, "handheld_gripper", [blank] * 7)[0] == "none"
        assert f.state_layout(14, "teleop_arms", ([blank] + j + ["gripper"]) * 2)[0] == "none"
        # the other names still decide: a velocity named beside it is still not a position
        kind, note = f.state_layout(7, "teleop_arms", [blank] + j + ["gripper_vel"])
        assert kind == "none" and "gripper_vel" in note
        # a group that names a position for some values but is not a full pose is never read by width
        for rig in ("teleop_arms", "handheld_gripper"):
            kind, note = f.state_layout(7, rig, ["x", "y", "z", "roll", "pitch", blank, "gripper"])
            assert kind == "none" and "position for some values" in note, (rig, kind, note)


def test_joint_state_reads_only_the_layout_the_checks_read():
    import numpy as np
    q = np.linspace(0.0, 1.0, 11)
    arm = lambda dims: {"t": np.linspace(-0.1, 1.1, 30), "pos": np.ones((30, dims)),
                        "names": [f"joint{i}" for i in range(1, 7)] + ["gripper"] if dims == 7 else None,
                        "units": ["rad"] * 6 + ["fraction"] if dims == 7 else None}
    state, action, note = f.joint_state({"/left/joint_state": arm(7), "/right/joint_state": arm(7),
                                         "/leader_left/joint_pos": arm(7)}, q)
    assert state.shape == (11, 14) and action is None and note is None      # a command for one arm only is no action
    assert f.joint_state({"/arm/joint_state": arm(8)}, q)[2].startswith("Labelled from the cameras, because the recorded arms have 8")
    assert "does not cover" in f.joint_state({"/arm/joint_state": {**arm(7), "t": np.linspace(5, 6, 30)}}, q)[2]
    assert f.joint_state({"/left/joint_state": arm(7), "/arm/joint_state": arm(7)}, q)[2].endswith("which arm is which.")
    assert f.joint_state({}, q) == (None, None, None)
    # beside a left and a right arm, an arm that names no side is a third arm: the two sided arms are the state
    three = {"/left/joint_state": arm(7), "/right/joint_state": arm(7), "/camera/joint_state": arm(6),
             "/camera_leader/joint_pos": arm(6)}
    state, action, note = f.joint_state(three, q)
    assert state.shape == (11, 14) and action is None and note is None
    assert f.third_arms(three) == ["/camera/joint_state"]
    assert f.third_arms({"/left/joint_state": arm(7), "/arm/joint_state": arm(7)}) == []
    assert f.third_arms({"/left/joint_state": arm(7), "/right/joint_state": arm(7)}) == []


def test_an_arm_channel_that_names_seven_joints_and_no_gripper_is_not_read_as_six_and_a_gripper():
    """sensor_msgs/JointState names its values. Seven joints named and no gripper is a Franka arm, not six joints and
    a gripper; every joint field stays a signal. The same channels unnamed remain unsupported."""
    import numpy as np
    from prepare import formats
    q = np.arange(0, 3, 1 / 30)
    t = np.arange(-0.1, 3.1, 0.01)
    pos = np.stack([np.sin(t + j) for j in range(7)], axis=1)
    named = {f"/{s}/joint_states": {"t": t, "pos": pos, "names": [f"fr3_{s}_joint{j}" for j in range(1, 8)]}
             for s in ("left", "right")}
    state, action, note = formats.joint_state(named, q)
    assert state is None and action is None and "7 joints and no gripper" in note
    assert formats.state_fields(named, state, action) == {}
    unnamed = {k: {"t": v["t"], "pos": v["pos"]} for k, v in named.items()}
    state, _, note = formats.joint_state(unnamed, q)
    assert state is None and note is not None
    msg = {"name": ["j1", "j2"], "position": [0.0, 0.1], "gripper_pos": [0.5]}
    assert formats._joint_names(msg, 3) == ["j1", "j2", "gripper"] and formats._joint_names(msg, 2) == ["j1", "j2"]
    assert formats._joint_names({"name": [], "position": [0.0]}, 1) is None

    class Repeated:
        """A Protobuf repeated field: a sequence, but not a list."""
        def __init__(self, xs):
            self.xs = list(xs)

        def __len__(self):
            return len(self.xs)

        def __iter__(self):
            return iter(self.xs)

    class Msg:
        """A decoded ROS message: its fields are slots."""
        __slots__ = ("name", "position")

        def __init__(self):
            self.name = Repeated(["a", "b"])
            self.position = Repeated([0.0, 1.0])
    assert formats._joint_names(Msg(), 2) == ["a", "b"] and formats._joint_names({"name": "ab"}, 2) is None


def _an_mcap_joint_channel_keeps_the_names_its_messages_give(tmp_path):
    """The names reach joint_state from the file itself: a JointState style JSON channel naming seven Franka joints,
    and one naming six joints beside its gripper reading, are read with their names, and the Franka arm is left as
    signals."""
    import json
    import numpy as np
    from mcap.writer import Writer
    from prepare import formats
    t0 = 1_790_000_000.0
    path = tmp_path / "arms.mcap"
    with open(path, "wb") as fh:
        w = Writer(fh)
        w.start()
        sid = w.register_schema(name="joints", encoding="jsonschema", data=b"{}")
        franka = w.register_channel(topic="/left/joint_states", message_encoding="json", schema_id=sid)
        yam = w.register_channel(topic="/right/joint_state", message_encoding="json", schema_id=sid)
        health = w.register_channel(topic="/left/health", message_encoding="json", schema_id=sid)
        for i in range(330):
            ts = int((t0 - 0.1 + i / 100) * 1e9)
            w.add_message(franka, log_time=ts, publish_time=ts, data=json.dumps(
                {"name": [f"fr3_left_joint{j}" for j in range(1, 8)], "position": [0.01 * i + j for j in range(7)],
                 "velocity": [0.0] * 7}).encode())
            w.add_message(yam, log_time=ts, publish_time=ts, data=json.dumps(
                {"name": [f"joint{j}" for j in range(1, 7)], "position": [0.01 * i] * 6,
                 "gripper_pos": [0.5]}).encode())
            w.add_message(health, log_time=ts, publish_time=ts, data=b'{"ok": true}')
        w.finish()
    streams = formats.mcap_joint_streams([path])
    assert sorted(streams) == ["/left/joint_states", "/right/joint_state"]
    assert streams["/left/joint_states"]["names"] == [f"fr3_left_joint{j}" for j in range(1, 8)]
    assert streams["/right/joint_state"]["names"] == [f"joint{j}" for j in range(1, 7)] + ["gripper"]
    assert streams["/right/joint_state"]["pos"].shape == (330, 7)
    state, action, note = formats.joint_state(streams, t0 + np.arange(90) / 30)
    assert state is None and action is None and "7 joints and no gripper" in note


def test_an_mcap_joint_channel_keeps_the_names_its_messages_give():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _an_mcap_joint_channel_keeps_the_names_its_messages_give(Path(t))


def _json_mcap(path: Path, chans: dict, t0: float) -> None:
    """chans {topic: [(seconds after t0, message dict)]} as JSON channels of one MCAP, in time order."""
    import json
    from mcap.writer import Writer
    with open(path, "wb") as fh:
        w = Writer(fh)
        w.start()
        sid = w.register_schema(name="sensor_msgs/msg/JointState", encoding="jsonschema", data=b"{}")
        ids = {t: w.register_channel(topic=t, message_encoding="json", schema_id=sid) for t in chans}
        for s, t, m in sorted((s, t, m) for t, ms in chans.items() for s, m in ms):
            ns = int((t0 + s) * 1e9)
            w.add_message(ids[t], log_time=ns, publish_time=ns, data=json.dumps(m).encode())
        w.finish()


def _a_joint_states_rows_follow_their_own_names(tmp_path):
    """A JointState merged from several drivers lists the same joints in another order on every other message; its
    rows had been appended by position under the first message's names, so joints were swapped (0.9 rad off) in the
    state and in the signals. Each message's values are put in its name set's first order, by name."""
    import numpy as np
    t0 = 1_790_000_000.0
    names = [f"joint{i}_rad" for i in range(1, 7)] + ["gripper"]
    tt = np.arange(-0.1, 3.1, 0.01)
    truth = np.stack([0.1 * (j + 1) * np.sin(tt + j) for j in range(6)] + [0.04 + 0.02 * np.sin(tt)], axis=1)
    order = [3, 0, 6, 1, 5, 2, 4]
    msgs = [(s, {"name": [names[i] for i in (order if k % 2 else range(7))],
                 "position": [float(truth[k, i]) for i in (order if k % 2 else range(7))],
                 "velocity": [float(10 * truth[k, i]) for i in (order if k % 2 else range(7))]})
            for k, s in enumerate(tt)]
    path = tmp_path / "reorder.mcap"
    _json_mcap(path, {"/left_arm/joint_states": msgs}, t0)
    st = f.mcap_joint_streams([path])
    assert list(st) == ["/left_arm/joint_states"] and st["/left_arm/joint_states"]["names"] == names
    assert np.abs(st["/left_arm/joint_states"]["pos"] - truth).max() < 1e-9
    q = np.arange(0, 3, 1 / 30)
    state, _, note = f.joint_state(st, t0 + q)
    ref = np.stack([np.interp(q, tt, truth[:, j]) for j in range(7)], axis=1)
    assert note is None and np.abs(state - ref).max() < 1e-6
    sig = f.mcap_signals([path], t0 + q)
    for field, scale in (("position", 1), ("velocity", 10)):
        name = f"/left_arm/joint_states {field}"
        assert sig.meta[name]["names"] == names, sig.meta[name]
        assert np.abs(sig[name] - scale * ref).max() < 0.05 * scale, field
    # a detector whose labels change from message to message names no value that is one reading over time
    objects = ["cup", "bowl", "spoon", "fork", "plate", "lid", "box", "bag", "can", "jar"]
    path = tmp_path / "detections.mcap"
    _json_mcap(path, {"/detections": [(s, {"labels": [objects[k % 10], objects[(k + 3) % 10]], "scores": [0.9, 0.8]})
                                      for k, s in enumerate(tt)]}, t0)
    sig = f.mcap_signals([path], t0 + q)
    assert not sig and sig.left_out == [("/detections scores", "its messages name its values in more than 8 "
                                                               "different ways, so no value is one reading over time")]


def _a_message_without_names_reads_with_the_named_set_of_its_width(tmp_path):
    """A JointState whose name list is empty for its first second (a driver before it starts), or on every tenth
    message, had its unnamed rows made a group of their own, which sorted first by its label and lost the state or
    built it from the unnamed tenth. A message without names joins the only named set of its width, as the reader
    read it before name sets. The arm is the named set that fits the layout with the most readings, never the first
    label. An unnamed field of varying width is one signal per width, labelled by it, so a message of another width
    than the first is never dropped."""
    import numpy as np
    t0 = 1_790_000_000.0
    names = [f"joint{i}_rad" for i in range(1, 7)] + ["gripper"]
    tt = np.arange(0, 10.0, 0.01)
    q = np.arange(0, 10, 1 / 30)
    truth = np.stack([np.sin(tt + j) for j in range(7)], axis=1)
    ref = np.stack([np.interp(q, tt, truth[:, j]) for j in range(7)], axis=1)
    for label, unnamed in (("early", tt < 1.0), ("tenth", np.arange(len(tt)) % 10 == 0)):
        path = tmp_path / f"{label}.mcap"
        _json_mcap(path, {"/left_arm/joint_states": [(s, {"name": [] if unnamed[k] else names,
                                                          "units": ["rad"] * 6 + ["normalized"],
                                                          "position": truth[k].tolist()})
                                                     for k, s in enumerate(tt)]}, t0)
        st = f.mcap_joint_streams([path])
        assert list(st) == ["/left_arm/joint_states"] and st["/left_arm/joint_states"]["pos"].shape == (1000, 7)
        state, _, note = f.joint_state(st, t0 + q)
        assert note is None and np.abs(state - ref).max() < 1e-6, (label, note)
        sig = f.mcap_signals([path], t0 + q, f.state_fields(st, state, None))
        assert not list(sig) and not sig.left_out, (label, list(sig), sig.left_out)
    # two named sets that both fit the layout: the one with the most readings is the arm, whatever its label
    path = tmp_path / "two_sets.mcap"
    other = [f"alternate_joint{i}_rad" for i in range(1, 7)] + ["gripper"]
    _json_mcap(path, {"/left_arm/joint_states": [(s, {"name": names, "position": truth[k].tolist()})
                                                 for k, s in enumerate(tt)]
                      + [(s + 0.001, {"name": other, "position": [0.0] * 7}) for s in tt[::10]]}, t0)
    st = f.mcap_joint_streams([path])
    state, _, note = f.joint_state(st, t0 + q)
    assert note is None and np.abs(state - ref).max() < 1e-6
    # an unnamed field of varying width is one signal per width, labelled by it
    path = tmp_path / "widths.mcap"
    _json_mcap(path, {"/contacts": [(s, {"pressures": [1.0 + np.sin(s)] * (5 if k % 7 == 3 else 3)})
                                    for k, s in enumerate(tt)]}, t0)
    sig = f.mcap_signals([path], t0 + q)
    assert list(sig) == ["/contacts pressures (3 values)", "/contacts pressures (5 values)"] and not sig.left_out
    assert sig["/contacts pressures (3 values)"].shape == (300, 3) and sig["/contacts pressures (5 values)"].shape == (
        300, 5)
    path = tmp_path / "widths_rare.mcap"
    _json_mcap(path, {"/contacts": [(s, {"pressures": [1.0 + np.sin(s)] * (9 if k % 333 == 0 else 10)})
                                    for k, s in enumerate(tt)]}, t0)
    sig = f.mcap_signals([path], t0 + q)
    assert list(sig) == ["/contacts pressures (9 values)", "/contacts pressures (10 values)"], sig.left_out
    assert sig.meta["/contacts pressures (9 values)"]["rate_hz"] < 1 and not sig.left_out


def test_a_message_without_names_reads_with_the_named_set_of_its_width():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_message_without_names_reads_with_the_named_set_of_its_width(Path(t))


def test_a_field_whose_names_change_every_message_is_grouped_in_linear_time():
    """Each row was compared with every name set seen, so a detector's 7200 messages of new labels took 1.6 s where
    the reader took 0.06 s. Name sets are looked up by set, and a field stops being grouped once it passes
    NAME_SETS_MAX: 20000 messages of changing labels take well under a second."""
    import time
    groups = f.NameSets()
    start = time.perf_counter()
    for k in range(20000):
        f.name_group(groups, [f"obj{k}", f"obj{k + 1}"], [0.9, 0.8])
    assert time.perf_counter() - start < 0.5
    assert groups.overflow and len(groups) == f.NAME_SETS_MAX
    assert f.name_group(groups, ["obj0", "obj1"], [0.9, 0.8]) == (0, [0.9, 0.8])     # a set already seen still reads
    assert f.name_group(groups, ["obj1", "obj0"], [0.9, 0.8]) == (0, [0.8, 0.9])
    assert f.name_group(groups, ["new", "set"], [0.9, 0.8])[0] is None
    # only named sets count toward the limit: a field of eight unnamed widths still takes its first named set
    groups = f.NameSets()
    for n in range(1, 9):
        f.name_group(groups, None, [0.0] * n)
    assert f.name_group(groups, ["a", "b"], [1.0, 2.0]) == (8, [1.0, 2.0]) and not groups.overflow


def test_a_joint_states_rows_follow_their_own_names():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_joint_states_rows_follow_their_own_names(Path(t))


def _a_gripper_in_its_own_joint_states_messages_is_never_lost(tmp_path):
    """/joint_states that carries an arm's six joints and its gripper in messages of their own had every gripper
    message skipped (rows of another width), so the gripper was neither state, signal nor named as left out. A name
    set whose every name is a gripper's joins the channel's one other name set as its gripper, placed at the arm's
    message times, when it covers them; otherwise each name set is its own stream and its own signal. A name set
    beside the arm's that is not a gripper (wheels) stays a signal when the arm is read as the state."""
    import numpy as np
    t0 = 1_790_000_000.0
    joints = [f"joint{i}_rad" for i in range(1, 7)]
    tt = np.arange(-0.1, 3.1, 0.01)
    arm = np.stack([0.2 * np.sin(tt + j) for j in range(6)], axis=1)
    grip = 0.04 + 0.03 * np.sin(2 * tt)
    q = t0 + np.arange(0, 3, 1 / 30)

    def split(until):
        msgs = [(s, {"name": joints, "position": arm[k].tolist()}) for k, s in enumerate(tt)]
        return msgs + [(s + 0.003, {"name": ["finger_joint"], "position": [float(grip[k])]})
                       for k, s in enumerate(tt) if s < until]
    path = tmp_path / "split.mcap"
    _json_mcap(path, {"/joint_states": split(99)}, t0)
    st = f.mcap_joint_streams([path])
    assert list(st) == ["/joint_states"], list(st)
    s = st["/joint_states"]
    assert s["names"] == joints + ["finger_joint"] and s["pos"].shape == (len(tt), 7)
    assert np.abs(s["pos"][:, 6] - grip).max() < 0.002                # the gripper at the arm's message times
    state, _, note = f.joint_state(st, q)
    assert note is None and state.shape == (len(q), 7)
    sig = f.mcap_signals([path], q, f.state_fields(st, state, None))
    assert not [k for k in sig if "position" in k] and not [x for x, _ in sig.left_out if "position" in x]
    # a gripper that stops halfway does not cover the arm: each name set is its own stream and signal, the gripper's
    # NaN after its last message
    path = tmp_path / "half.mcap"
    _json_mcap(path, {"/joint_states": split(1.5)}, t0)
    st = f.mcap_joint_streams([path])
    assert sorted(st) == ["/joint_states (finger_joint)", "/joint_states (joint1_rad, joint2_rad and 4 more)"], sorted(st)
    state, _, note = f.joint_state(st, q)
    assert state is None and "6 values per frame" in note, note
    sig = f.mcap_signals([path], q, f.state_fields(st, state, None))
    assert sig.meta["/joint_states position (joint1_rad, joint2_rad and 4 more)"]["names"] == joints
    finger = sig["/joint_states position (finger_joint)"]
    assert np.isnan(finger[q - t0 > 1.6]).all() and np.isfinite(finger[q - t0 < 1.4]).all(), sig.left_out
    # the arm with its gripper is the state; wheels on the same channel stay a signal
    path = tmp_path / "wheels.mcap"
    named = joints + ["gripper"]
    wheels = ["left_wheel", "right_wheel"]
    _json_mcap(path, {"/joint_states": [(s, {"name": named, "position": arm[k].tolist() + [float(grip[k])]})
                                        for k, s in enumerate(tt)]
                      + [(s + 0.003, {"name": wheels, "position": [float(s), float(-s)]}) for s in tt]}, t0)
    st = f.mcap_joint_streams([path])
    state, _, note = f.joint_state(st, q)
    assert note is None and state.shape == (len(q), 7)
    assert np.abs(state[:, 0] - np.interp(q - t0, tt, arm[:, 0])).max() < 1e-6
    sig = f.mcap_signals([path], q, f.state_fields(st, state, None))
    assert list(sig) == ["/joint_states position (left_wheel, right_wheel)"], list(sig)
    assert sig.meta["/joint_states position (left_wheel, right_wheel)"]["names"] == wheels
    # a gripper of two fingers joins as one value, as _joint_row takes a gripper field's first value, and its cover is
    # judged against the footage: an arm channel that runs on past the footage does not keep it apart
    path = tmp_path / "fingers.mcap"
    long = np.arange(-2.0, 5.0, 0.01)
    fingers = ["finger_left", "finger_right"]
    _json_mcap(path, {"/joint_states": [(s, {"name": joints, "position": [0.2 * np.sin(s + j) for j in range(6)]})
                                        for s in long]
                      + [(s + 0.003, {"name": fingers, "position": [0.04 + 0.03 * np.sin(2 * s), 0.0]})
                         for s in tt]}, t0)
    st = f.mcap_joint_streams([path], q)
    assert list(st) == ["/joint_states"], list(st)
    assert st["/joint_states"]["names"] == joints + ["finger_left"] and st["/joint_states"]["pos"].shape[1] == 7
    state, _, note = f.joint_state(st, q)
    assert note is None and np.abs(state[:, 6] - (0.04 + 0.03 * np.sin(2 * (q - t0)))).max() < 0.002


def test_a_gripper_in_its_own_joint_states_messages_is_never_lost():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_gripper_in_its_own_joint_states_messages_is_never_lost(Path(t))


def test_a_list_of_names_beside_a_numeric_array_names_its_values():
    """A JointState's name gives one name per value of position, velocity and effort beside it, in a dict (JSON) and
    in a decoded ROS message with slots. Names with another count, names under another parent, a list with repeated
    entries (units), a field _numbers leaves out, two lists that could both name the array, and a field that already
    names its values give none of their own."""
    msg = {"header": {"stamp": {"sec": 1, "nanosec": 0}, "frame_id": "base"}, "name": ["j1", "j2", "j3"],
           "position": [0.0, 0.1, 0.2], "velocity": [1.0, 1.1, 1.2], "effort": [2.0, 2.1, 2.2]}
    nums = f._numbers(msg)
    for k in ("position", "velocity", "effort"):
        assert nums[k][2] == ["j1", "j2", "j3"], (k, nums[k])
    assert f._numbers({**msg, "name": ["j1", "j2"]})["position"][2] is None
    assert f._numbers({**msg, "name": []})["position"][2] is None
    nested = f._numbers({"names": ["a", "b", "c"], "arm": {"position": [0.0, 0.1, 0.2]}})
    assert nested["arm.position"][2] is None
    nested = f._numbers({"arm": {"names": ["a", "b", "c"]}, "position": [0.0, 0.1, 0.2]})
    assert nested["position"][2] is None
    two = f._numbers({"name": ["a", "b", "c"], "frames": ["x", "y", "z"], "position": [0.0, 0.1, 0.2]})
    assert two["position"][2] is None
    units = f._numbers({"units": ["rad", "rad", "rad"], "position": [0.0, 0.1, 0.2]})
    assert units["position"][2] is None
    one = f._numbers({"name": ["a", "b", "c"], "units": ["rad", "rad", "rad"], "position": [0.0, 0.1, 0.2]})
    assert one["position"][2] == ["a", "b", "c"]
    for skipped in ("stamp", "timestamp", "frame_index", "_names"):          # fields _numbers leaves out
        assert f._numbers({skipped: ["a", "b"], "position": [0.0, 1.0]})["position"][2] is None, skipped
    own =f._numbers({"name": ["a", "b"], "x": 1.0, "y": 2.0, "points": [{"u": 1.0}, {"u": 2.0}]})
    assert own[""][2] == ["x", "y"] and own["points"][2] == ["0.u", "1.u"]

    class Repeated:
        """A Protobuf repeated field: a sequence, but not a list."""
        def __init__(self, xs):
            self.xs = list(xs)

        def __len__(self):
            return len(self.xs)

        def __iter__(self):
            return iter(self.xs)

    class JointState:
        """A decoded ROS message: its fields are slots."""
        __slots__ = ("name", "position")

        def __init__(self):
            self.name = Repeated(["a", "b"])
            self.position = Repeated([0.0, 1.0])
    assert f._numbers(JointState())["position"][2] == ["a", "b"]


def _a_joint_channel_that_is_not_the_state_keeps_its_joint_names_as_signals(tmp_path):
    """A JointState channel read as signals, not as the state (the Franka of seven joints and no gripper): its
    position and velocity carry the joint names, and the rows at each instant are labelled by them, not [0] to [6]."""
    import json
    import numpy as np
    from mcap.writer import Writer
    from label import signals as sg
    t0 = 1_790_000_000.0
    path = tmp_path / "arm.mcap"
    joints = [f"fr3_left_joint{j}" for j in range(1, 8)]
    with open(path, "wb") as fh:
        w = Writer(fh)
        w.start()
        sid = w.register_schema(name="sensor_msgs/msg/JointState", encoding="jsonschema", data=b"{}")
        ch = w.register_channel(topic="/left/joint_states", message_encoding="json", schema_id=sid)
        for i in range(330):
            ts = int((t0 - 0.1 + i / 100) * 1e9)
            w.add_message(ch, log_time=ts, publish_time=ts, data=json.dumps(
                {"header": {"stamp": {"sec": ts // 10**9, "nanosec": ts % 10**9}, "frame_id": ""}, "name": joints,
                 "position": [0.01 * i + j for j in range(7)], "velocity": [0.02 * i * (j + 1) for j in range(7)],
                 "effort": []}).encode())
        w.finish()
    q = t0 + np.arange(90) / 30
    sig = f.mcap_signals([path], q)
    for field in ("position", "velocity"):
        name = f"/left/joint_states {field}"
        assert sig.meta[name]["names"] == joints, (name, sig.meta[name])
        rows = sg.summary_rows(name, sig[name], [0, 45, 89], names=sig.meta[name]["names"])
        assert [r for r, _ in rows] == [f"{name} {j}" for j in joints], rows


def test_a_joint_channel_that_is_not_the_state_keeps_its_joint_names_as_signals():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_joint_channel_that_is_not_the_state_keeps_its_joint_names_as_signals(Path(t))


JOINT_STATE_ROS2 = """std_msgs/Header header
string[] name
float64[] position
float64[] velocity
float64[] effort
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""


def _a_ros2_joint_state_keeps_its_joint_names_as_signals(tmp_path):
    """The same names through a real decoder: a sensor_msgs/msg/JointState written in ROS 2 CDR and decoded by
    mcap_ros2, whose messages are slots objects with name as a list of strings."""
    import numpy as np
    from mcap_ros2.writer import Writer
    t0 = 1_790_000_000.0
    path = tmp_path / "arm.mcap"
    joints = [f"fr3_left_joint{j}" for j in range(1, 8)]
    with open(path, "wb") as fh:
        w = Writer(fh)
        schema = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE_ROS2)
        for i in range(330):
            ts = int((t0 - 0.1 + i / 100) * 1e9)
            w.write_message("/left/joint_states", schema, {
                "header": {"stamp": {"sec": ts // 10**9, "nanosec": ts % 10**9}, "frame_id": "base"}, "name": joints,
                "position": [0.01 * i + j for j in range(7)], "velocity": [0.02 * i * (j + 1) for j in range(7)],
                "effort": []}, log_time=ts, publish_time=ts)
        w.finish()
    sig = f.mcap_signals([path], t0 + np.arange(90) / 30)
    for field in ("position", "velocity"):
        assert sig.meta[f"/left/joint_states {field}"]["names"] == joints, sig.meta


def test_a_ros2_joint_state_keeps_its_joint_names_as_signals():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    try:
        import mcap_ros2.writer  # noqa: F401
    except ImportError:
        print("ROS 2 joint names check skipped: mcap_ros2 is not installed")
        return
    with tempfile.TemporaryDirectory() as t:
        _a_ros2_joint_state_keeps_its_joint_names_as_signals(Path(t))


def test_an_accented_name_keeps_its_letters_in_the_episode_id():
    assert f.episode_name("Día 1 \u2013 cocina/toma 1 瓶子 🍶") == "episode_Dia_1_cocina_toma_1"
    assert f.episode_name("Überprüfung_Greifer-3") == "episode_Uberprufung_Greifer_3"
    assert f.episode_name("run-1") == "episode_run_1" and f.episode_name("瓶子") == "episode_0"


def test_state_that_covers_only_part_of_the_footage_is_not_held_flat_into_a_still_span():
    """Arms recorded moving over 0 to 6 s of 10 s footage: the state must not claim they stood still over the rest
    (np.interp holds the last sample flat), so the episode is labelled from the cameras with a note instead."""
    from test_prepare import joint_names
    import numpy as np
    from label import state as ls
    q = np.arange(300) / 30.0
    t = np.arange(180) / 30.0
    moving = np.stack([np.sin(t + j) for j in range(7)], axis=1)
    streams = {"/left/joint_state": {"t": t, "pos": moving, "names": joint_names((None,))}, "/right/joint_state": {"t": t, "pos": moving, "names": joint_names((None,))}}
    state, _, note = f.joint_state(streams, q)
    assert state is None and "does not cover the footage" in note
    # a stream that spans the footage is read as before
    t = np.arange(301) / 30.0 - 0.01
    full = np.stack([np.sin(t + j) for j in range(7)], axis=1)
    state, _, note = f.joint_state({k: {"t": t, "pos": full, "names": joint_names((None,))} for k in streams}, q)
    assert state is not None and note is None
    assert not ls.still_spans(state, fps=30.0, kind="joints", grip_range=None)


def test_a_long_gap_in_an_arms_readings_is_not_drawn_as_motion():
    """An arm channel whose recorder stopped for 2 s had the gap filled by a straight line, which the prompt showed as
    recorded motion and no still span could see. A gap longer than STATE_GAP_S leaves the state unread with a
    note naming the channel and the gap's time; a gap of three frames is filled as before."""
    from test_prepare import joint_names
    import numpy as np
    q = np.arange(300) / 30.0
    t = np.arange(-0.05, 10.05, 0.01)
    pos = np.stack([np.sin(t + j) for j in range(7)], axis=1)
    gap = (t < 4.0) | (t > 6.0)
    streams = {"/left/joint_state": {"t": t, "pos": pos, "names": joint_names((None,))}, "/right/joint_state": {"t": t[gap], "pos": pos[gap], "names": joint_names((None,))}}
    state, action, note = f.joint_state(streams, q)
    assert state is None and action is None
    assert note == ("Labelled from the cameras, because the recorded arm state /right/joint_state has no reading from "
                    "4.0 s to 6.0 s, a gap longer than the 0.5 s the reader fills."), note
    short = (t < 4.0) | (t > 4.1)
    state, _, note = f.joint_state({**streams, "/right/joint_state": {"t": t[short], "pos": pos[short], "names": joint_names((None,))}}, q)
    assert note is None and state.shape == (300, 14)
    assert np.abs(state[:, 7:] - np.stack([np.interp(q, t, pos[:, j]) for j in range(7)], axis=1)).max() < 5e-3
    # a command channel with a long gap is no action, while the state is read
    lead = {"/leader_left/joint_pos": {"t": t[gap], "pos": pos[gap], "names": joint_names((None,))}, "/leader_right/joint_pos": {"t": t, "pos": pos, "names": joint_names((None,))}}
    state, action, note = f.joint_state({"/left/joint_state": streams["/left/joint_state"],
                                         "/right/joint_state": {"t": t, "pos": pos, "names": joint_names((None,))}, **lead}, q)
    assert state is not None and action is None and note is None
    # a gap is measured inside the footage: one latched message 3 s before the first frame, then readings from 0.2 s
    late = np.concatenate([[-3.0], np.arange(0.2, 10.05, 0.01)])
    rows = np.stack([np.sin(late + j) for j in range(7)], axis=1)
    state, _, note = f.joint_state({"/left/joint_state": {"t": late, "pos": rows, "names": joint_names((None,))},
                                    "/right/joint_state": {"t": t, "pos": pos, "names": joint_names((None,))}}, q)
    assert note is None and state.shape == (300, 14), note
    # a gap is a stop only when it is also longer than STATE_STOP_STEPS of the stream's own steps: an arm logged at
    # 1.5 Hz is read as before, while a 30 Hz recorder that stops for 2 s is still not drawn as motion
    slow = np.arange(0, 10.01, 0.66)
    rows = np.stack([np.sin(slow + j) for j in range(7)], axis=1)
    state, _, note = f.joint_state({"/left_arm/joint_states": {"t": slow, "pos": rows, "names": joint_names((None,))}}, q)
    assert note is None and state.shape == (300, 7), note
    hz30 = np.arange(-0.05, 10.05, 1 / 30)
    hz30 = hz30[(hz30 < 4.0) | (hz30 > 6.0)]
    rows = np.stack([np.sin(hz30 + j) for j in range(7)], axis=1)
    state, _, note = f.joint_state({"/left_arm/joint_states": {"t": hz30, "pos": rows, "names": joint_names((None,))}}, q)
    assert state is None and "has no reading from 4.0 s to 6.0 s" in note, note
    for first, want in ((0.3, None), (0.8, (0.0, 0.8, 0.5))):      # (start, end, the longest gap allowed there)
        tt = np.concatenate([[-3.0], np.arange(first, 10.0, 0.01)])
        assert f.fill_rows(q, tt, np.zeros((len(tt), 1)))[1] == want, first


def _frame_times_read_relative_millisecond_stamps_as_milliseconds(tmp_path):
    """A recorder that stamps each frame in ms from the start of the recording (0, 33.3, 66.7, ...), not since 1970:
    the unit comes from the frame step, so a 3 s clip stays 3 s."""
    import numpy as np
    (tmp_path / "exo_cam-images-rgb.mp4").write_bytes(b"")
    np.save(tmp_path / "exo_cam-rgb-timestamp.npy", np.arange(90) * (1000 / 30))
    t = f.frame_times(tmp_path / "exo_cam-images-rgb.mp4", 90)
    assert abs(float(np.median(np.diff(t))) - 1 / 30) < 1e-6
    np.save(tmp_path / "exo_cam-rgb-timestamp.npy", 1_790_000_000_000_000_000 + np.arange(90) * (1e9 / 30))
    t = f.frame_times(tmp_path / "exo_cam-images-rgb.mp4", 90)          # stamps since 1970 in ns, as before
    assert abs(float(np.median(np.diff(t))) - 1 / 30) < 1e-6 and t[0] > 1.7e9


def _frame_times_read_their_unit_by_the_clock_rule_of_every_reader(tmp_path):
    """Frame stamps are read in the unit every other clock of a recording is read in (_seconds). A 60 fps camera
    stamped by a 100 ms boot clock repeats each stamp three times, and the plain median step of its stamps is 0,
    which had read the milliseconds as seconds (1.9 s of footage spanning 1900 s); stamps since 1970 in ms at
    1000 fps step by 1 and had read as seconds too."""
    import numpy as np
    video = tmp_path / "exo_cam-images-rgb.mp4"
    video.write_bytes(b"")
    cases = {"boot ms, three frames per 100 ms tick": (5e6 + np.repeat(np.arange(20) * 100.0, 3), 1.9),
             "boot ms, 60 fps by a 20 Hz clock": (5e6 + np.repeat(np.arange(100) * 50.0, 3), 4.95),
             "epoch ms, 1000 fps": (1.7e12 + np.arange(300, dtype=np.float64), 0.299)}
    for name, (stamps, span) in cases.items():
        np.save(tmp_path / "exo_cam-rgb-timestamp.npy", stamps)
        t = f.frame_times(video, len(stamps))
        assert abs(float(t[-1] - t[0]) - span) < 1e-6, (name, float(t[-1] - t[0]))
        np.testing.assert_array_equal(t, f._seconds(stamps))


def _an_mcap_keeps_every_other_number_it_records_as_a_signal(tmp_path):
    """The recorder's arm channels also carry joint_vel, and a gripper IMU runs beside them: both reach the episode as
    signals under their own names, while the joints and gripper already read as the state and a status report sent
    once do not. A channel that stops before the footage ends is kept, NaN after its last message, with a data issue
    giving the span it misses."""
    import json
    import numpy as np
    from mcap.writer import Writer
    root = tmp_path / "upload"
    d = recorder_folder(root, n=60, duplicate_stamps=False)          # 2 s of footage
    t0 = 1_790_000_000.0
    with open(d / "imu.mcap", "wb") as fh:
        w = Writer(fh)
        w.start()
        sid = w.register_schema(name="imu", encoding="jsonschema", data=b"{}")
        imu = w.register_channel(topic="/gripper/imu", message_encoding="json", schema_id=sid)
        slow = w.register_channel(topic="/system/cpu", message_encoding="json", schema_id=sid)
        half = w.register_channel(topic="/gripper/force", message_encoding="json", schema_id=sid)
        for i in range(330):
            t = int((t0 - 0.02 + i / 150) * 1e9)
            w.add_message(imu, log_time=t, publish_time=t, data=json.dumps(
                {"header": {"stamp": t}, "angular_velocity": {"x": 0.1 * i, "y": 0.0, "z": -0.1 * i}}).encode())
            if i < 150:                               # stops 1 s before the footage ends
                w.add_message(half, log_time=t, publish_time=t, data=json.dumps({"wrench": [1.0 * i, 0, 0]}).encode())
        w.add_message(slow, log_time=int(t0 * 1e9), publish_time=int(t0 * 1e9), data=b'{"cpu_percent": 3.0}')
        w.finish()
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1
    ep = tmp_path / "eps" / rep["episodes"][0]["episode_id"]
    ctx = json.loads((ep / "context.json").read_text())
    names = [s["name"] for s in ctx["signals"]]
    assert "/gripper/imu angular_velocity" in names and "/yam_left/joint_state joint_vel" in names, names
    assert not any("joint_pos" in n or "gripper_pos" in n for n in names if "leader" not in n), names
    assert not any(n.startswith("/system/cpu") for n in names) and "/gripper/force wrench" in names, names
    part = _issues(ctx, "signal_partial_span")
    assert [i["signal"] for i in part] == ["/gripper/force wrench"] and abs(part[0]["t0_s"] - 1.0) < 0.1, part
    z = np.load(ep / "signals.npz")
    imu = z[next(s["key"] for s in ctx["signals"] if s["name"] == "/gripper/imu angular_velocity")]
    assert imu.shape == (ctx["n_state_frames"], 3) and imu[-1, 0] > imu[0, 0]


def test_frame_times_read_relative_millisecond_stamps_as_milliseconds():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _frame_times_read_relative_millisecond_stamps_as_milliseconds(Path(t))


def test_frame_times_read_their_unit_by_the_clock_rule_of_every_reader():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _frame_times_read_their_unit_by_the_clock_rule_of_every_reader(Path(t))


def test_an_mcap_keeps_every_other_number_it_records_as_a_signal():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _an_mcap_keeps_every_other_number_it_records_as_a_signal(Path(t))


EPOCH = 1_788_210_000.0          # a moment in 2026, in seconds from the epoch


def test_a_fast_epoch_clock_is_read_in_its_own_unit():
    """A 1 kHz clock in nanoseconds steps by 1e6, which the step alone reads as microseconds; its size (1.79e18, which
    only nanoseconds put in this century) settles the unit."""
    import numpy as np
    for unit, scale in (("ns", 1e9), ("us", 1e6), ("ms", 1e3)):
        s = f._seconds((EPOCH + np.arange(50) / 1000.0) * scale)
        assert abs(s[0] - EPOCH) < 1 and abs((s[1] - s[0]) - 1e-3) < 1e-6, unit


def test_a_clock_from_boot_keeps_the_steps_reading():
    import numpy as np
    assert abs(f._seconds(np.arange(50) * 33_333_333.0)[1] - 1 / 30) < 1e-6       # 30 fps in ns from boot
    assert abs(f._seconds(np.arange(50) / 30.0)[1] - 1 / 30) < 1e-9               # already seconds


def test_a_clock_from_boot_in_nanoseconds_is_not_taken_for_milliseconds_from_the_epoch():
    """OpenTouch's HDF5 clock holds 2.6e12 ns after 43 minutes up, which is also a date in 2002 read as milliseconds;
    the step settles it (33 ms of nanoseconds would be 9 hours of milliseconds)."""
    import numpy as np
    s = f._seconds(2.6e12 + np.arange(50) * 33_333_333.0)
    assert abs(s[0] - 2600) < 1 and abs((s[1] - s[0]) - 1 / 30) < 1e-6


def test_a_slow_clock_from_days_of_uptime_keeps_the_steps_reading():
    """2e15 ns (23 days up) at 200 Hz is 2e9 read as microseconds, but that clock would step 5 s; a stream read as an
    epoch clock steps between 10 us and 1 s. The same holds for 2e12 us."""
    import numpy as np
    for start, step, unit in ((2e15, 5e6, "ns"), (2e12, 5e3, "us")):
        s = f._seconds(start + np.arange(50) * step)
        assert abs(s[0] - 2e6) < 1 and abs((s[1] - s[0]) - 5e-3) < 1e-6, unit


def test_a_nan_first_sample_does_not_hide_an_epoch_clock():
    import numpy as np
    t = (EPOCH + np.arange(50) / 1000.0) * 1e9
    t[0] = np.nan
    s = f._seconds(t)
    assert abs(s[1] - (EPOCH + 0.001)) < 1e-3 and abs((s[2] - s[1]) - 1e-3) < 1e-6


def test_a_leading_zero_sentinel_does_not_hide_an_epoch_clock():
    """A recorder that writes 0 before its first stamp: the clock's size is its median, not its first value."""
    import numpy as np
    t = (EPOCH + np.arange(50) / 1000.0) * 1e6
    t[0] = 0
    assert f._seconds_scale(t) == 1e-6


def test_a_single_stamp_is_read_by_its_size():
    import numpy as np
    assert abs(f._seconds(np.array([EPOCH * 1e9]))[0] - EPOCH) < 1


def test_an_empty_clock_is_empty():
    import numpy as np
    assert len(f._seconds(np.array([]))) == 0


BOOT_NS = 2_600e9                # 43 minutes of uptime, in nanoseconds


def _step_s(a):
    import numpy as np
    return float(np.median(np.diff(a)))


def test_a_fast_pad_in_the_cameras_unit_is_read_by_the_span_it_shares_with_the_camera():
    """A 1 kHz pad and a 30 fps camera, both in nanoseconds from boot: the pad's step of 1e6 alone reads as
    microseconds, which would make its 1.4 s span 1400 s."""
    import numpy as np
    cam = BOOT_NS + np.arange(40) * 33_333_333.0
    out = f._clocks_in_seconds({"cam": cam, "pad": cam[0] - 1e7 + np.arange(1400) * 1e6}, reference="cam")
    assert abs(_step_s(out["pad"]) - 1e-3) < 1e-9 and abs(_step_s(out["cam"]) - 1 / 30) < 1e-9


def test_a_pad_in_microseconds_beside_a_camera_in_nanoseconds_is_read_in_microseconds():
    """Each driver stamps in its own unit: a pad in microseconds from boot steps 1e3, which alone reads as
    milliseconds."""
    import numpy as np
    cam = BOOT_NS + np.arange(40) * 33_333_333.0
    out = f._clocks_in_seconds({"cam": cam, "pad": BOOT_NS / 1e3 + np.arange(1400) * 1e3}, reference="cam")
    assert abs(_step_s(out["pad"]) - 1e-3) < 1e-9


def test_a_camera_in_seconds_and_an_imu_in_nanoseconds_both_from_zero_keep_their_units():
    import numpy as np
    out = f._clocks_in_seconds({"cam": np.arange(40) / 30.0, "imu": np.arange(400) * 5e6})
    assert abs(_step_s(out["cam"]) - 1 / 30) < 1e-9 and abs(_step_s(out["imu"]) - 5e-3) < 1e-9


def test_a_pad_log_longer_than_the_clip_is_read_where_its_range_overlaps_the_cameras():
    """A 1 kHz pad in nanoseconds from boot that starts 3 s before a 3 s camera clip and ends 3 s after it: its span is
    three times the camera's, but only nanoseconds put its range over the camera's."""
    import numpy as np
    cam = BOOT_NS + np.arange(90) * 33_333_333.0
    pad = BOOT_NS - 3e9 + np.arange(9000) * 1e6
    out = f._clocks_in_seconds({"cam": cam, "pad": pad}, reference="cam")
    assert abs(_step_s(out["pad"]) - 1e-3) < 1e-9 and abs((out["pad"][0] - out["cam"][0]) + 3) < 1e-6


def test_a_pad_that_records_part_of_the_episode_is_read_where_its_range_overlaps_the_cameras():
    """A 1 kHz pad in nanoseconds from boot that ran for 40% of the clip, from 0.5 s in: its step alone reads as
    microseconds, and no unit puts its span within a factor of 2 of the camera's."""
    import numpy as np
    cam = BOOT_NS + np.arange(90) * 33_333_333.0
    pad = BOOT_NS + 5e8 + np.arange(1200) * 1e6
    out = f._clocks_in_seconds({"cam": cam, "pad": pad}, reference="cam")
    assert abs(_step_s(out["pad"]) - 1e-3) < 1e-9 and abs((out["pad"][0] - out["cam"][0]) - 0.5) < 1e-6


def test_a_clock_from_zero_whose_span_fits_no_unit_keeps_its_own_reading():
    """Beside a camera in seconds from the recording's start, a 100 Hz sensor in nanoseconds from that start that ran
    for a tenth of the clip: its start says nothing about its unit, so it is read as it would be alone."""
    import numpy as np
    short = np.arange(100) * 1e7
    out = f._clocks_in_seconds({"cam": np.arange(300) / 30.0, "short": short}, reference="cam")
    assert np.array_equal(out["short"], f._seconds(short))


def test_without_a_camera_clock_an_ambiguous_largest_step_clock_is_no_reference():
    """A 1 kHz pad in nanoseconds from boot has the largest step, but its size settles no unit (its step alone reads
    as microseconds), so a 100 Hz encoder in milliseconds is not matched to it and keeps its own 10 ms step."""
    import numpy as np
    raw = {"pad": BOOT_NS + np.arange(30000) * 1e6, "encoder": BOOT_NS / 1e6 + np.arange(3000) * 10.0}
    out = f._clocks_in_seconds(raw)
    assert abs(_step_s(out["encoder"]) - 1e-2) < 1e-9


def test_without_a_camera_clock_a_fast_pad_in_nanoseconds_is_read_against_a_clock_of_known_unit():
    """A 1 kHz pad in nanoseconds from boot steps by 1e6, as a 1 Hz clock in microseconds does, so its step alone
    left it read as microseconds, 1000 times slow. A 100 Hz encoder in milliseconds beside it has a step only one unit
    reads as a sampled stream, so the pad is read where its range overlaps the encoder's, and nothing is in doubt."""
    import numpy as np
    raw = {"pad": BOOT_NS + np.arange(30000) * 1e6, "encoder": BOOT_NS / 1e6 + np.arange(3000) * 10.0}
    doubts = {}
    out = f._clocks_in_seconds(raw, doubts=doubts)
    assert abs(_step_s(out["pad"]) - 1e-3) < 1e-9 and abs(_step_s(out["encoder"]) - 1e-2) < 1e-9
    assert doubts == {}


def test_a_clock_whose_unit_nothing_settles_keeps_its_reading_and_says_so():
    """Alone, or beside clocks whose units are in doubt too, the pad keeps its own reading and is reported with both
    readings, rather than guessed silently."""
    import numpy as np
    pad = BOOT_NS + np.arange(3000) * 1e6
    for raw in ({"pad": pad}, {"pad": pad, "other": BOOT_NS / 1e3 + np.arange(2000) * 1e3}):
        doubts = {}
        out = f._clocks_in_seconds(raw, doubts=doubts)
        assert np.array_equal(out["pad"], f._seconds(pad))
        assert doubts["pad"] == {"step": 1e6, "units": [1e-9, 1e-6], "kept": 1e-6}
        issue = f.clock_doubt_issue("pad", doubts["pad"])
        assert issue["kind"] == "clock_unit_assumed"
        assert "0.001 s in nanoseconds" in issue["what"] and "1 s in microseconds" in issue["what"]


def test_with_a_camera_clock_no_reading_changes_and_nothing_is_reported():
    import numpy as np
    cam = BOOT_NS + np.arange(40) * 33_333_333.0
    for pad in (cam[0] - 1e7 + np.arange(1400) * 1e6, np.arange(100) * 1e7):
        raw, doubts = {"cam": cam, "pad": pad}, {}
        assert all(np.array_equal(a, b) for a, b in zip(f._clocks_in_seconds(raw, reference="cam", doubts=doubts).values(),
                                                         f._clocks_in_seconds(raw, reference="cam").values()))
        assert doubts == {}


def test_an_hdf5_recording_without_a_camera_clock_reports_a_pad_clock_it_cannot_settle(tmp_path):
    import h5py
    import numpy as np
    for name, encoder in (("both.h5", True), ("pad.h5", False)):
        with h5py.File(tmp_path / name, "w") as h:
            pad = h.create_group("pad")
            pad.create_dataset("timestamp", data=(BOOT_NS + np.arange(3000) * 1e6).astype(np.int64))
            pad["pressure"] = np.arange(3000, dtype=np.float32)
            if encoder:
                enc = h.create_group("encoder")
                enc.create_dataset("timestamp", data=(BOOT_NS / 1e6 + np.arange(300) * 10.0).astype(np.int64))
                enc["position"] = np.arange(300, dtype=np.float32)
            st = f.h5_streams(h, "")
        assumed = [i for i in st["clock_issues"] if i["kind"] == "clock_unit_assumed"]
        if encoder:
            assert abs(_step_s(st["clock"]["pad/timestamp"]) - 1e-3) < 1e-9 and not assumed
        else:
            assert [i["signal"] for i in assumed] == ["pad/timestamp"]


def test_a_reference_clock_that_never_steps_leaves_the_other_clocks_alone():
    """A camera clock stuck at one value says nothing about its unit, so nothing is matched to it."""
    import numpy as np
    pad = BOOT_NS + np.arange(1000) * 1e6
    out = f._clocks_in_seconds({"cam": np.full(50, BOOT_NS), "pad": pad}, reference="cam")
    assert np.array_equal(out["pad"], f._seconds(pad))


def test_sparse_event_stamps_from_zero_keep_their_own_reading():
    """Three event stamps from the recording's start over 30 ms, in nanoseconds, beside a 30 s camera from that start in
    seconds: a few stamps are not a sampled stream, so their span is not matched to the camera's."""
    import numpy as np
    out = f._clocks_in_seconds({"cam": np.arange(900) / 30.0, "events": np.array([0, 1.5e7, 3e7])}, reference="cam")
    assert abs(_step_s(out["events"]) - 0.015) < 1e-9


def test_a_leading_zero_before_a_pads_first_stamp_does_not_hide_its_unit():
    """A recorder that writes 0 before a 1 kHz pad's first stamp in nanoseconds from boot: the clock's position is read
    from its median and its range from its 1st and 99th percentiles, so the 0 neither puts it near zero nor stretches
    its range over every unit."""
    import numpy as np
    cam = BOOT_NS + np.arange(90) * 33_333_333.0
    pad = BOOT_NS + np.arange(3000) * 1e6
    pad[0] = 0
    out = f._clocks_in_seconds({"cam": cam, "pad": pad}, reference="cam")
    assert abs(_step_s(out["pad"][1:]) - 1e-3) < 1e-9


def test_a_single_clock_is_read_as_it_would_be_alone():
    import numpy as np
    cam = BOOT_NS + np.arange(40) * 33_333_333.0
    assert np.array_equal(f._clocks_in_seconds({"cam": cam})["cam"], f._seconds(cam))


def test_a_steadily_rising_reading_stays_a_signal_unless_its_name_says_time():
    """A base driving forward at a steady speed rises by a steady step, as a clock does; only a time's name (timestamp,
    t_ns) makes a column a clock."""
    import numpy as np, pandas as pd
    n = 60
    df = pd.DataFrame({"base.odom_x": list(np.arange(n) * 0.01), "sensor_timestamp": list(1e9 + np.arange(n) * 3.3e7),
                       "gripper": list(np.r_[np.zeros(30), np.ones(30)])})
    out = f.recorded_signals(df, set(), n)
    assert "base.odom_x" in out and "gripper" in out
    assert "sensor_timestamp" not in out and "sensor_timestamp" in out.clocks


def _a_table_keeps_a_steadily_rising_column_unless_its_name_says_time(tmp_path):
    """The same rule for a CSV table beside the videos: odom_x rises by a steady step and stays a value, while the
    time column is the one that places the table and is not shown."""
    import numpy as np, pandas as pd
    n = 60
    pd.DataFrame({"time_s": np.arange(n) / 30.0, "odom_x": np.arange(n) * 0.01,
                  "grip": np.r_[np.zeros(30), np.ones(30)]}).to_csv(tmp_path / "traj.csv", index=False)
    pts = np.arange(n, dtype=np.int64)
    out = f.table_signals([tmp_path / "traj.csv"], None, {"pts": pts, "time_base": 1 / 30.0}, {})
    assert out.meta["traj"]["names"] == ["odom_x", "grip"]


def test_a_table_keeps_a_steadily_rising_column_unless_its_name_says_time():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_table_keeps_a_steadily_rising_column_unless_its_name_says_time(Path(t))


CLOCK_NAMES = ["timestamp", "sensor_timestamp", "sensorTimestamp", "observation.timestamp", "/hdas/imu.header.stamp",
               "t_ns", "ros_time", "capture_time_ns", "header.stamp.sec", "stamp_ns", "stamp_nsec", "header.t_usec",
               "time_msec", "ts_nanos", "timestampUtc", "epoch_ns", "time_nsecs", "stamp.nanosec", "TimeStamp"]
READING_NAMES = ["left_arm", "t_joint_3", "base.odom_x", "tact", "hat", "header.seq", "timeline_label", "stamped_force"]


def test_a_name_whose_last_word_is_a_time_word_or_a_unit_after_one_says_time():
    """A name's words are read as tokens() splits them (camelCase and separators), so sensorTimestamp, stamp.nanosec
    and timestampUtc say time as plainly as timestamp_ns does."""
    for name in CLOCK_NAMES:
        assert f.is_time_name(name), name


def test_a_name_that_only_contains_a_time_word_is_a_reading():
    for name in READING_NAMES:
        assert not f.is_time_name(name), name


def test_a_named_clock_needs_both_a_time_name_and_a_clocks_rise():
    import numpy as np
    rising = 1.79e18 + np.arange(60) * 3.3e7
    assert f.is_named_clock("sensorTimestamp", rising)
    assert not f.is_named_clock("base.odom_x", rising)
    assert not f.is_named_clock("sensorTimestamp", rising[::-1])


def test_a_camel_case_clock_column_is_a_clock_not_a_signal():
    import numpy as np, pandas as pd
    n = 60
    df = pd.DataFrame({"sensorTimestamp": list(1.79e18 + np.arange(n) * 3.3e7),
                       "gripper": list(np.r_[np.zeros(30), np.ones(30)])})
    out = f.recorded_signals(df, set(), n)
    assert "sensorTimestamp" in out.clocks and "sensorTimestamp" not in out


def _a_tables_camel_case_clock_places_it_and_is_not_a_value(tmp_path):
    import numpy as np, pandas as pd
    n = 60
    pd.DataFrame({"sensorTimestamp": 1.79e18 + np.arange(n) * 3.3e7,
                  "grip": np.r_[np.zeros(30), np.ones(30)]}).to_csv(tmp_path / "traj.csv", index=False)
    pts = np.arange(n, dtype=np.int64)
    out = f.table_signals([tmp_path / "traj.csv"], None, {"pts": pts, "time_base": 1 / 30.0}, {})
    assert out.meta["traj"]["names"] == ["grip"]


def test_a_tables_camel_case_clock_places_it_and_is_not_a_value():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_tables_camel_case_clock_places_it_and_is_not_a_value(Path(t))


COUNTED_OUT = "counts rows one by one, so it is bookkeeping"


def test_a_column_that_counts_rows_one_by_one_is_a_counter():
    import numpy as np
    assert f.is_counter(np.arange(60))
    assert f.is_counter(1000 + np.r_[np.arange(30), np.arange(29, 59)])     # a row stamped twice is still counting
    assert not f.is_counter(np.arange(60) * 2)                               # steps of 2 are a reading's
    assert not f.is_counter(np.arange(60) + 0.5)                             # not whole numbers


def test_a_sequence_number_is_left_out_of_the_signals_as_bookkeeping_with_the_reason():
    import numpy as np, pandas as pd
    n = 60
    df = pd.DataFrame({"seq": list(np.arange(n)), "frame_id": list(500 + np.arange(n)),
                       "encoder_ticks": list(np.cumsum(np.r_[np.arange(30) % 3, np.zeros(30)]) * 7),
                       "gripper": list(np.r_[np.zeros(30), np.ones(30)])})
    out = f.recorded_signals(df, set(), n)
    assert "seq" not in out and "seq" not in out.clocks and "frame_id" not in out
    assert ("seq", COUNTED_OUT) in out.left_out and ("frame_id", COUNTED_OUT) in out.left_out
    assert "encoder_ticks" in out and "gripper" in out


def _a_tables_sequence_number_is_left_out_as_bookkeeping(tmp_path):
    import numpy as np, pandas as pd
    n = 60
    pd.DataFrame({"time_s": np.arange(n) / 30.0, "seq": np.arange(n),
                  "grip": np.r_[np.zeros(30), np.ones(30)]}).to_csv(tmp_path / "traj.csv", index=False)
    pts = np.arange(n, dtype=np.int64)
    out = f.table_signals([tmp_path / "traj.csv"], None, {"pts": pts, "time_base": 1 / 30.0}, {})
    assert out.meta["traj"]["names"] == ["grip"]
    assert ("seq in traj.csv", COUNTED_OUT) in out.left_out


def test_a_tables_sequence_number_is_left_out_as_bookkeeping():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_tables_sequence_number_is_left_out_as_bookkeeping(Path(t))


def test_a_reading_missing_at_some_frames_is_kept_with_nan_there():
    """A column with a few empty or infinite cells is still a reading; the cells become NaN instead of the whole
    column being dropped."""
    import numpy as np, pandas as pd
    n = 60
    force = np.linspace(0, 1, n)
    force[[5, 6]] = np.nan
    force[9] = np.inf
    ft = [np.array([1.0, 2.0, 3.0]) for _ in range(n)]
    ft[20] = np.array([1.0, np.nan, 3.0])
    out = f.recorded_signals(pd.DataFrame({"force": list(force), "ft": ft}), set(), n)
    assert "force" in out and np.isnan(out["force"][[5, 6, 9], 0]).all() and np.isfinite(out["force"][10, 0])
    assert "ft" in out and np.isnan(out["ft"][20, 1])


def test_a_pressure_map_with_one_dead_cell_is_a_reading_at_every_frame():
    """A row has a reading when any of its values is finite, as checks/sensors.py counts it, so a 16 x 16 map whose
    last cell never reads is kept, NaN in that cell."""
    import numpy as np, pandas as pd
    n = 60
    cells = [np.r_[np.full(255, 3000.0), np.nan] for _ in range(n)]
    out = f.recorded_signals(pd.DataFrame({"pad": cells}), set(), n)
    assert "pad" in out and np.isnan(out["pad"][:, 255]).all() and (out["pad"][:, :255] == 3000).all()


def test_a_reading_missing_at_most_frames_is_kept_and_one_never_read_is_left_out_with_the_reason():
    import numpy as np, pandas as pd
    n = 60
    force = np.linspace(0, 1, n)
    force[:40] = np.nan
    out = f.recorded_signals(pd.DataFrame({"force": list(force), "dead": [np.nan] * n}), set(), n)
    assert "force" in out and np.isnan(out["force"][:40]).all() and np.isfinite(out["force"][40:]).all()
    assert "dead" not in out and ("dead", "no reading at any frame") in out.left_out


def test_a_clock_with_a_missing_stamp_is_still_a_clock():
    import numpy as np, pandas as pd
    n = 60
    t = 1.79e18 + np.arange(n) * 3.3e7
    t[[5, 40]] = np.nan
    out = f.recorded_signals(pd.DataFrame({"recv_time": list(t)}), set(), n)
    assert "recv_time" in out.clocks and "recv_time" not in out


def test_a_depth_stream_goes_with_the_camera_whose_name_has_all_its_camera_words():
    """HDF5 dataset paths and LeRobot feature keys are paired by one rule: the depth's words, less the words for what
    a file holds (depth, images), are all in the camera's name."""
    hdf5 = {"exo": "observations/images/cam_high", "left": "observations/images/cam_left_wrist"}
    depth = "observations/depth/cam_left_wrist"
    assert f.depth_camera(depth, hdf5, "exo") == ("left", depth)
    lerobot = {"exo": "observation.images.cam_high", "left": "observation.images.cam_left_wrist"}
    assert f.depth_camera("observation.depth.cam_high", lerobot, "exo") == ("exo", "observation.depth.cam_high")


LEROBOT_CAMERAS = {"exo": "observation.images.cam_high", "left": "observation.images.cam_left_wrist",
                   "right": "observation.images.cam_right_wrist"}


def test_a_depth_stream_named_only_by_the_datasets_prefix_goes_with_the_scene_camera_and_says_why():
    """observation.depth has only the word every camera key shares (observation), which names no camera."""
    view, source = f.depth_camera("observation.depth", LEROBOT_CAMERAS, "exo")
    assert view == "exo" and "scene camera" in source


def test_a_depth_stream_whose_words_fit_two_cameras_goes_with_the_scene_camera_and_says_why():
    """observation.depth.wrist fits cam_left_wrist and cam_right_wrist alike, so it is not paired with either."""
    view, source = f.depth_camera("observation.depth.wrist", LEROBOT_CAMERAS, "exo")
    assert view == "exo" and "scene camera" in source


def test_the_one_camera_of_an_episode_is_paired_by_its_own_words():
    assert f.depth_camera("cam_high_depth", {"exo": "cam_high"}, "exo") == ("exo", "cam_high_depth")


def test_a_depth_stream_with_no_camera_of_its_own_goes_with_the_scene_camera_and_says_why():
    view, source = f.depth_camera("observations/depth/zed", {"exo": "top", "left": "wrist_left"}, "exo")
    assert view == "exo" and source.startswith("observations/depth/zed (") and "scene camera" in source


def test_a_fast_signals_variation_is_kept_only_for_a_signal_named_for_touch():
    """A pose's jitter within frames is not where a slip shows, however its numbers rest and rise."""
    import numpy as np
    a = np.r_[np.zeros(30), np.linspace(0, 0.3, 10), np.full(20, 0.3)][:, None]
    var = np.r_[np.zeros(35), np.full(25, 0.1)][:, None]
    assert f._variation_matters("left_pressure", a, var)
    assert not f._variation_matters("observation.state.torso", a, var)


def test_a_name_says_touch_by_whole_words_alone_plural_or_numbered():
    for name in ("tactiles", "tactile_left_raw", "right_pressure", "pressure_topic", "fsr0", "left_contact",
                 "right_contact", "finger_force", "wrench.force"):
        assert f.names_touch(name), name
    for name in ("digital_cam", "reinforcement_reward", "observation.state.torso", "gripper_effort", "odom.position",
                 "contactless_id"):
        assert not f.names_touch(name), name


def test_a_hand_poses_finger_digits_are_not_touch():
    """digit names a DIGIT tactile camera, but in a hand pose it names a finger, so signals do not use the camera
    brands' words."""
    for name in ("hand.digits", "digit_1_tip", "left_hand.digit2.pos"):
        assert not f.names_touch(name), name


def test_a_command_is_never_touch():
    """A commanded force is not a measured one."""
    for name in ("action.gripper_force", "gripper_force_cmd", "target_pressure", "desired_contact",
                 "commanded_force", "force_commanded", "commandedPressure", "commanded1_contact"):
        assert not f.names_touch(name), name


def test_a_longer_word_does_not_turn_a_touch_measurement_into_a_command():
    for name in ("uncommanded_force", "pressure_commandedness"):
        assert f.names_touch(name), name


def test_tactile_camera_names_still_say_they_sense_touch():
    for name in ("tactile_left_heatmap", "gelsight_left", "digit_0", "xense_right", "tactile_left"):
        assert f.is_sensing(name), name
    assert not f.is_sensing("digital_cam")


# ---------------------------------------------------------------- no drop: keep what is usable, flag what is wrong

def _issues(ctx: dict, kind: str | None = None) -> list[dict]:
    return [i for i in ctx.get("reader_issues") or [] if kind is None or i["kind"] == kind]


def _episode_ctx(out: Path, rep: dict, name_part: str) -> dict:
    import json
    e = next(e for e in rep["episodes"] if name_part in e["name"])
    return json.loads((out / e["episode_id"] / "context.json").read_text())


def _a_mixed_upload_reads_every_format_it_holds(tmp_path):
    """An upload of plain videos, an HDF5 file with a camera and an HDF5 glove file with none had been read as HDF5
    alone: the videos were never mentioned. Every format is read, the glove file goes with the camera episode of its
    folder, and a file no reader opens is named. The camera file has no clock and the glove's counts from its own
    start, so the glove is placed from both starts: its arrays are signals marked as aligned by an assumed start,
    each a data issue, and its qpos is never read as the arm state."""
    import h5py
    import numpy as np
    root = tmp_path / "upload"
    (root / "a").mkdir(parents=True)
    _clip(root / "a" / "take1.mp4", 10)
    _clip(root / "a" / "take2.mp4", 10)
    with h5py.File(root / "b.h5", "w") as h:
        h["cam"] = np.zeros((10, 96, 96, 3), np.uint8)
    with h5py.File(root / "glove.h5", "w") as h:
        h["pressure"] = np.random.default_rng(0).random((10, 16, 16))
        h["qpos"] = np.stack([0.3 * np.sin(np.arange(10) / 3 + j) for j in range(14)], axis=1)
        h["time"] = np.arange(10) / 30
    (root / "calib.bin").write_bytes(b"x")
    det, items = f.plan(root)
    assert sorted(it["kind"] for it in items) == ["hdf5", "video", "video"], items
    h5 = next(it for it in items if it["kind"] == "hdf5")
    assert [Path(p).name for p in h5["state"]] == ["glove.h5"]
    assert any("calib.bin" in m for m in det["missing"]), det["missing"]
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 3, rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "b")
    sig = {s["name"]: s for s in ctx["signals"]}
    assert {"pressure", "qpos"} <= set(sig), ctx.get("signals")
    assert ctx["state_kind"] == "none" and "state" not in ctx["source"], (ctx["state_kind"], ctx["source"])
    assert sig["qpos"].get("aligned_by") == "assumed start" and sig["pressure"].get("aligned_by") == "assumed start"
    assert {i["signal"] for i in _issues(ctx, "signal_alignment_assumed")} == {"pressure", "qpos"}, ctx["reader_issues"]


def test_a_mixed_upload_reads_every_format_it_holds():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_mixed_upload_reads_every_format_it_holds(Path(t))


def _glove_h5(path: Path, n: int, t0: float = 0.0) -> None:
    import h5py
    import numpy as np
    with h5py.File(path, "w") as h:
        h["pressure"] = np.random.default_rng(1).random((n, 4, 4))
        h["time"] = t0 + np.arange(n) / 30


def _sensor_files_beside_videos_are_read_without_capture_times_and_by_take(tmp_path):
    """Sensor files beside videos had been read only when the folder held one episode and the videos carried capture
    times. Without capture times they are placed from both starts, as a table is, with a data issue saying the
    alignment assumes a common start (the arm state is never read that way, its channels stay signals); in a folder of
    several episodes a sensor file goes with the episode its name gives the take of, and one whose name gives none
    is listed with the reason."""
    import numpy as np
    root = tmp_path / "upload"
    one = root / "one"
    one.mkdir(parents=True)
    _clip(one / "top.mp4", 30)
    _glove_h5(one / "glove.h5", 30, t0=1_790_000_000.0)
    _json_mcap(one / "imu.mcap", {"/imu": [(k / 60, {"accel": [0.1 * k, 0.0, 9.8]}) for k in range(60)]},
               1_790_000_000.0)
    two = root / "two"
    two.mkdir()
    _clip(two / "run1.mp4", 30)
    _clip(two / "run2.mp4", 30)
    _glove_h5(two / "glove_run2.h5", 30)
    _glove_h5(two / "mat.h5", 30)
    det, items = f.plan(root)
    by = {it["name"]: it for it in items}
    assert [p.name for p in by["two/run2"]["state"]] == ["glove_run2.h5"] and not by["two/run1"]["state"]
    assert [p.name for p in by["two/run1"]["state_shared"]] == ["mat.h5"]
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "one/top")
    names = [s["name"] for s in ctx.get("signals") or []]
    assert any("pressure" in nm for nm in names) and any("/imu" in nm for nm in names), names
    issues = _issues(ctx, "signal_alignment_assumed")
    assert len(issues) == 2 and all("common start" in i["what"] for i in issues), ctx.get("reader_issues")
    run2 = _episode_ctx(tmp_path / "eps", rep, "two/run2")
    assert any("pressure" in s["name"] for s in run2["signals"]), run2.get("signals")
    run1 = _episode_ctx(tmp_path / "eps", rep, "two/run1")
    assert any(u.startswith("mat.h5") for u in run1["source"]["unused_signals"]), run1["source"]
    assert np.load(tmp_path / "eps" / run2["episode_id"] / "signals.npz")["s0"].shape[0] == 30


def test_sensor_files_beside_videos_are_read_without_capture_times_and_by_take():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _sensor_files_beside_videos_are_read_without_capture_times_and_by_take(Path(t))


def _one_bad_value_never_drops_a_signal(tmp_path):
    """A signal had been dropped whole for one inf among its readings, for starting or ending inside the footage, or
    for reading at fewer than half the frames. Each is kept, NaN where it has no finite reading, and each gap or bad
    value range is a data issue on the episode."""
    import json
    import h5py
    import numpy as np
    import pandas as pd
    root = tmp_path / "upload"
    root.mkdir()
    n = 60
    with h5py.File(root / "ep.h5", "w") as h:
        h["cam"] = np.zeros((n, 64, 64, 3), np.uint8)
        h["time"] = 1_790_000_000.0 + np.arange(n) / 30
        force = np.random.default_rng(2).random((n, 3))
        force[5, 0] = np.inf
        h["force"] = force
        late = h.create_group("late")
        late["time"] = 1_790_000_001.0 + np.arange(30) / 30            # from 1 s of the 2 s footage
        late["temp"] = np.linspace(20, 21, 30)
    rep = f.convert(root, "ego_head", tmp_path / "eps", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "ep")
    names = [s["name"] for s in ctx["signals"]]
    assert "force" in names and "late/temp" in names, (names, ctx["source"])
    bad = _issues(ctx, "signal_not_finite")
    assert [i["signal"] for i in bad] == ["force"] and abs(bad[0]["t0_s"] - 5 / 30) < 1e-3, ctx["reader_issues"]
    part = _issues(ctx, "signal_partial_span")
    assert [i["signal"] for i in part] == ["late/temp"] and part[0]["t0_s"] == 0.0, ctx["reader_issues"]
    assert abs(part[0]["t1_s"] - 1.0) < 0.1, part
    z = np.load(tmp_path / "eps" / ctx["episode_id"] / "signals.npz")
    temp = z[next(s["key"] for s in ctx["signals"] if s["name"] == "late/temp")]
    assert np.isnan(temp[:25]).all() and np.isfinite(temp[35:]).all()
    frc = z[next(s["key"] for s in ctx["signals"] if s["name"] == "force")]
    assert np.isnan(frc[5, 0]) and np.isfinite(frc[5, 1:]).all() and np.isfinite(np.delete(frc, 5, 0)).all()
    # an MCAP channel with an inf, and one that stops half way, are kept the same way
    q = 1_790_000_000.0 + np.arange(n) / 30
    _json_mcap(tmp_path / "s.mcap", {
        "/inf": [(k / 30, {"v": [float("inf") if k == 10 else float(np.sin(k / 5))]}) for k in range(n)],
        "/half": [(k / 30, {"v": [float(np.sin(k / 5))]}) for k in range(n // 2)]}, 1_790_000_000.0)
    sig = f.mcap_signals([tmp_path / "s.mcap"], q)
    assert "/inf v" in sig and "/half v" in sig, sig.left_out
    assert np.isnan(sig["/inf v"][10, 0]) and np.isnan(sig["/half v"][-5:]).all()
    assert [i["signal"] for i in sig.issues if i["kind"] == "signal_not_finite"] == ["/inf v"]
    # a table column with readings at a third of its rows is kept
    col = [np.nan] * n
    col[::3] = [1.0] * len(col[::3])
    got = f.recorded_signals(pd.DataFrame({"glove": col}), set(), n)
    assert "glove" in got and not got.left_out
    assert json.dumps(ctx)


def test_one_bad_value_never_drops_a_signal():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _one_bad_value_never_drops_a_signal(Path(t))


def _png(a) -> bytes:
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return b.getvalue()


def _lerobot(root: Path, episodes: dict, feats: dict | None = None, n_video: int = 30) -> None:
    """A LeRobot v2.1 folder of one scene camera (n_video frames, none when 0) and, per episode index, its data table's
    columns (episodes {index: {column: cells}}), with frame_index, episode_index and timestamp added."""
    import json
    import numpy as np
    import pandas as pd
    info = {"codebase_version": "v2.1", "fps": 30, "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": {"observation.images.cam_high": {"dtype": "video", "shape": [36, 64, 3]},
                         "observation.state": {"dtype": "float32", "shape": [14]}, **(feats or {})}}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps(info))
    (root / "data" / "chunk-000").mkdir(parents=True)
    for e, cols in episodes.items():
        m = len(next(iter(cols.values())))
        table = pd.DataFrame({**cols, "frame_index": np.arange(m), "episode_index": np.full(m, e),
                              "timestamp": np.arange(m) / 30})
        table.to_parquet(root / "data" / "chunk-000" / f"episode_{e:06d}.parquet")
        if n_video:
            d = root / "videos" / "chunk-000" / "observation.images.cam_high"
            d.mkdir(parents=True, exist_ok=True)
            _clip(d / f"episode_{e:06d}.mp4", n_video)


def _a_lerobot_episode_keeps_every_usable_value(tmp_path):
    """A LeRobot episode had lost a whole signal for one empty or odd sized cell or one undecodable pad image, every
    signal when its table was shorter than the video, and its state for one NaN frame (the episode was then told the
    dataset records no observation.state). Each is kept: a bad cell or image is NaN at its frame, a short table is NaN
    past its last row, a state with a short gap is filled and read, and each is a data issue."""
    from test_prepare import joint_names
    import json
    import numpy as np
    rng = np.random.default_rng(3)
    root = tmp_path / "upload"
    state = np.cumsum(rng.normal(0, 0.01, (30, 14)), axis=0)
    state[5] = np.nan
    glove = [rng.random(16) for _ in range(30)]
    glove[10], glove[11] = None, rng.random(15)
    pad = [{"bytes": _png((rng.random((8, 8)) * 255).astype(np.uint8))} for _ in range(30)]
    pad[7] = {"bytes": b"not a png"}
    short = np.cumsum(rng.normal(0, 0.01, (10, 14)), axis=0)
    _lerobot(root, {0: {"observation.state": list(state), "glove": glove, "tactile.pad": pad},
                    1: {"observation.state": list(short), "glove": [rng.random(16) for _ in range(10)],
                        "tactile.pad": pad[:7]  + pad[8:11]}},
             feats={"observation.state": {"dtype": "float32", "shape": [14], "names": joint_names()},
                    "tactile.pad": {"dtype": "image", "shape": [8, 8, 1]}})
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 2, rep
    ctx0 = _episode_ctx(tmp_path / "eps", rep, "000000")
    ep0 = tmp_path / "eps" / ctx0["episode_id"]
    assert ctx0["state_kind"] == "joints", ctx0.get("state_note")
    st = np.load(ep0 / "state.npz")["state"]
    assert st.shape == (30, 14) and np.isfinite(st).all()
    assert _issues(ctx0, "state_filled"), ctx0.get("reader_issues")
    z = np.load(ep0 / "signals.npz")
    sig = {s["name"]: z[s["key"]] for s in ctx0["signals"]}
    assert np.isnan(sig["glove"][[10, 11]]).all() and np.isfinite(np.delete(sig["glove"], [10, 11], 0)).all()
    assert np.isnan(sig["tactile.pad"][7]).all()
    assert np.isfinite(np.delete(sig["tactile.pad"], 7, 0)).all()
    assert {i["signal"] for i in _issues(ctx0, "signal_bad_cells")} == {"glove", "tactile.pad"}
    ctx1 = _episode_ctx(tmp_path / "eps", rep, "000001")
    ep1 = tmp_path / "eps" / ctx1["episode_id"]
    assert ctx1["state_kind"] == "none" and "records no observation.state" not in (ctx1.get("state_note") or "")
    assert "observation.state" in (ctx1.get("state_note") or ""), ctx1.get("state_note")
    z = np.load(ep1 / "signals.npz")
    sig = {s["name"]: z[s["key"]] for s in ctx1["signals"]}
    assert sig["observation.state"].shape == (30, 14) and np.isnan(sig["observation.state"][10:]).all()
    assert sig["glove"].shape == (30, 16) and np.isfinite(sig["glove"][:10]).all()
    assert _issues(ctx1, "table_short"), ctx1.get("reader_issues")
    assert json.dumps(ctx1)


def test_a_lerobot_episode_keeps_every_usable_value():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_lerobot_episode_keeps_every_usable_value(Path(t))


def test_lerobot_native_measurements_reach_inspection_with_source_presence_and_units():
    import io
    import json
    import numpy as np
    from PIL import Image
    from label import episode as me
    from label.evidence_access import Access
    from checks.sensors import clock_findings

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        encoded = []
        large = []
        for i in range(30):
            buffer = io.BytesIO()
            Image.fromarray(np.full((16, 16), 700 + 100 * (i % 2), np.uint16)).save(buffer, format="PNG")
            encoded.append({"bytes": buffer.getvalue(), "path": None})
            buffer = io.BytesIO()
            Image.fromarray(np.full((80, 80), 700 + 100 * (i % 2), np.uint16)).save(buffer, format="PNG")
            large.append({"bytes": buffer.getvalue(), "path": None})
        flags = np.array([2**60 + i % 2 for i in range(30)], dtype=np.uint64)
        gapped = [np.array([value, value + np.uint64(2)], np.uint64) for value in flags]
        gapped[7], gapped[10] = None, np.array([2**60], np.uint64)
        clock = 1_700_000_000_000_000_000 + np.arange(30, dtype=np.int64) * 30_000_000
        columns = {"observation.images.taxel": encoded, "tactile.pad": encoded, "observation.images.large_pad": large,
                   "contact_flags": flags, "gapped_flags": gapped,
                   "pressure_kpa": np.arange(100, 130, dtype=np.int16),
                   "camera_time_ns": clock, "sensor_time_us": clock // 1000, "conflicting_time": clock}
        features = {"observation.images.taxel": {"dtype": "image", "shape": [16, 16, 1],
                                                 "sensor_type": "pressure", "unit": "raw_count"},
                    "tactile.pad": {"dtype": "image", "shape": [16, 16, 1], "unit": "raw_count"},
                    "observation.images.large_pad": {"dtype": "image", "shape": [80, 80, 1],
                                                       "sensor_type": "pressure", "unit": "raw_count"},
                    "contact_flags": {"dtype": "uint64", "shape": [1]},
                    "gapped_flags": {"dtype": "uint64", "shape": [2]},
                    "pressure_kpa": {"dtype": "int16", "shape": [1], "unit": "kPa"},
                    "camera_time_ns": {"dtype": "int64", "shape": [1], "unit": "ns"},
                    "sensor_time_us": {"dtype": "int64", "shape": [1], "unit": "us"},
                    "conflicting_time": {"dtype": "int64", "shape": [1], "unit": "ns", "units": "us"}}
        _lerobot(root / "input", {0: columns}, feats=features)
        from unittest.mock import patch
        decoded = {}
        original_decode = f._image_values
        def decode_once(column):
            decoded[column.name] = decoded.get(column.name, 0) + 1
            return original_decode(column)
        with patch.object(f, '_image_values', decode_once):
            report = f.convert(root / "input", "ego_head", root / "out", "native", 900)
        assert decoded == {name: 1 for name in ('observation.images.taxel', 'tactile.pad', 'observation.images.large_pad')}
        assert not report["failed"] and len(report["episodes"]) == 1
        ep = root / "out" / report["episodes"][0]["episode_id"]
        context = json.loads((ep / "context.json").read_text())
        loaded = me.load(ep)
        access = Access(loaded)
        inventory = access.inventory()
        errors = []
        expected = {"observation.images.taxel": [700, 800], "tactile.pad": [700, 800],
                    "observation.images.large_pad": [700, 800],
                    "contact_flags": [2**60, 2**60 + 1], "gapped_flags": [2**60, 2**60 + 1],
                    "camera_time_ns": clock[:2].tolist(),
                    "sensor_time_us": (clock[:2] // 1000).tolist(), "conflicting_time": clock[:2].tolist()}
        for name, values in expected.items():
            native = [row for row in inventory if row["name"] == name and row["kind"] == "array"]
            if not native:
                errors.append(f"{name}: no typed source field")
                continue
            inspected = access.inspect({"field_id": native[0]["id"], "mode": "samples",
                                        "start_row": 0, "end_row": 2, "columns": [0]})
            if inspected["values"] != [[value] for value in values]:
                errors.append(f"{name}: source readings changed: {inspected['values']}")
            assert inspected["source_frame_indices"] == [0, 1]
            assert inspected["limitations"] and "times_s" not in inspected
            if name == "gapped_flags":
                missing = access.inspect({"field_id": native[0]["id"], "mode": "samples",
                                          "start_row": 7, "end_row": 11, "columns": [0, 1]})
                assert missing["values"][0] == [None, None] and missing["values"][-1] == [None, None]
                assert missing["values"][1] == [2**60, 2**60 + 2]
                variant = next(row for row in native if row['descriptor']['source_shape'] == [1])
                odd = access.inspect({"field_id": variant['id'], "mode": "samples",
                                      "start_row": 10, "end_row": 11, "columns": [0]})
                assert odd['values'] == [[2**60]] and odd['source_present'] == [True]
            if name in ("observation.images.taxel", "tactile.pad", "observation.images.large_pad"):
                assert native[0]["dtype"] == "uint16"
                assert inspected["component_units"] == ["raw_count"]
        for name in ("observation.images.taxel", "tactile.pad", "observation.images.large_pad"):
            if name not in loaded["signals"] or loaded["signals"][name][0, 0] != 700:
                errors.append(f"{name}: aligned image readings missing or quantized")
        if "pressure_kpa" not in loaded["signals"]:
            errors.append("declared pressure ramp erased as a counter")
        if clock_findings(loaded):
            errors.append(f"synchronized declared clocks reported apart: {context.get('clocks')}")
        assert not {"contact_flags", "gapped_flags"} & set(loaded["signals"]), "lossy integer projection exposed"
        assert "conflicting_time" not in {row['name'] for row in context['clocks']}
        assert any(issue['kind'] == 'clock_units_unresolved' and issue['signal'] == 'conflicting_time'
                   for issue in context['reader_issues'])
        assert not errors, "\n".join(errors)

        # A source with only exact integer evidence must enter the default discovery path on its own.
        from label import dictionary
        from label.evidence_access import needs_inspection, source_proof, equivalent_source_proof
        from label.source_eligibility import needs_extra_evidence
        _lerobot(root / "native_only", {0: {"contact_flags": flags}},
                 feats={"contact_flags": features["contact_flags"]})
        native_report = f.convert(root / "native_only", "ego_head", root / "native_out", "native", 900)
        assert not native_report['failed']
        native_ep = root / "native_out" / native_report['episodes'][0]['episode_id']
        native_ctx = json.loads((native_ep / 'context.json').read_text())
        native_ctx['represented_source_members'] = {'json': {name: [''] for name in native_ctx['recorded_metadata']}}
        (native_ep / 'context.json').write_text(json.dumps(native_ctx))
        native_loaded = me.load(native_ep)
        assert not native_loaded['signals'] and not needs_extra_evidence(native_loaded['context'])
        assert needs_inspection(native_loaded, {}, 'all')
        assert dictionary.needs_interpretation([native_ep])
        native_inventory = dictionary.inventory([native_ep])
        field = next(row for row in native_inventory['fields'] if row['name'] == 'contact_flags' and row['kind'] == 'native')
        assert field['dtype'] == 'uint64' and field['shape'] == [] and not field.get('summary')
        from label.dictionary_context import apply_context
        import copy
        receipt = dictionary._base(native_inventory, 'complete')
        receipt['raw_text'] = json.dumps({'entries': [{'id': field['id'], 'meaning': 'recorded status flags',
                                                      'role': 'event_flag'}]})
        dictionary._parse(receipt)
        overrides = {'schema': 1, 'revision': 1, 'entries': {field['id']: {'meaning': 'reviewed status flags'}}}
        native_loaded['context'] = apply_context(native_ctx, receipt, overrides)
        bound = next(row for row in Access(native_loaded).inventory() if row['kind'] == 'array')
        assert bound['descriptor']['interpretation']['meaning'] == 'reviewed status flags'
        assert bound['descriptor']['interpretation']['role'] == 'event_flag'
        for property, value in [('array', 'wrong_key'), ('descriptor', {'unit': 'other_units'})]:
            changed = copy.deepcopy(native_ctx)
            changed['table_field_inventory'][0][property] = value
            changed = apply_context(changed, receipt, overrides)
            assert not any(row['kind'] == 'native' for row in changed['data_dictionary']['fields'])
        assert str(root) not in json.dumps(Access(native_loaded).inventory())
        assert str(root) not in json.dumps(dictionary._request(native_inventory))
        before = source_proof(native_ctx, native_ep)
        with np.load(native_ep / native_ctx['recorded_table_fields']) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays[native_ctx['table_field_inventory'][0]['array']][1] += np.uint64(1)
        np.savez(native_ep / native_ctx['recorded_table_fields'], **arrays)
        assert not equivalent_source_proof(before, source_proof(native_ctx, native_ep))
        assert dictionary.inventory([native_ep])['digest'] != native_inventory['digest']
        rebound = next(row for row in Access(native_loaded).inventory() if row['kind'] == 'array')
        assert not rebound['descriptor']['interpretation'], 'source mutation must withhold machine and human meanings'


def test_lerobot_packed_table_native_arrays_keep_their_recorded_episode_owner():
    import numpy as np
    from label import episode as me
    from label.evidence_access import Access
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        flags = np.array([2**60 + i % 2 for i in range(15)] + [2**60 + 9 + i % 2 for i in range(15)], np.uint64)
        _lerobot_v3(root / 'input', {'observation.images.front': 30}, {
            'episode_index': np.repeat([0, 1], 15), 'frame_index': np.tile(np.arange(15), 2),
            'timestamp': np.tile(np.arange(15) / 30, 2), 'contact_flags': flags})
        report = f.convert(root / 'input', 'ego_head', root / 'out', 'native', 900)
        assert not report['failed'] and len(report['episodes']) == 2
        for episode in report['episodes']:
            loaded = me.load(root / 'out' / episode['episode_id'])
            owner = loaded['context']['episode_index']
            access = Access(loaded)
            native = next(row for row in access.inventory() if row['kind'] == 'array' and row['name'] == 'contact_flags')
            result = access.inspect({'field_id': native['id'], 'mode': 'samples', 'columns': [0]})
            assert result['values'] == [[int(value)] for value in flags[owner * 15:(owner + 1) * 15]]
            assert result['source_frame_indices'] == list(range(15))
            assert native['descriptor']['episode_index'] == owner


def test_lerobot_bookkeeping_alone_keeps_rgb_default_but_unknown_ramps_remain_measurements():
    import json
    import numpy as np
    from label import episode as me, dictionary
    from label.evidence_access import needs_inspection
    from label.source_eligibility import needs_extra_evidence
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        cases = [('seq', np.arange(30, dtype=np.int64), {}),
                 ('counter', np.uint64(2**60) + np.arange(30, dtype=np.uint64), {}),
                 ('camera_time_ns', 1_700_000_000_000_000_000 + np.arange(30, dtype=np.int64) * 30_000_000, {'unit': 'ns'}),
                 ('diagnostics', np.linspace(0, 1, 30), {'role': 'bookkeeping'}),
                 ('untyped_reading', np.arange(30, dtype=np.int64), {})]
        for name, values, metadata in cases:
            _lerobot(root / name, {0: {name: values}}, feats={name: {'dtype': str(values.dtype), 'shape': [1], **metadata}})
            report = f.convert(root / name, 'ego_head', root / (name + '_out'), 'native', 900)
            assert not report['failed']
            ep = root / (name + '_out') / report['episodes'][0]['episode_id']
            ctx = json.loads((ep / 'context.json').read_text())
            ctx['represented_source_members'] = {'json': {source: [''] for source in ctx['recorded_metadata']}}
            (ep / 'context.json').write_text(json.dumps(ctx))
            loaded = me.load(ep)
            assert not needs_extra_evidence(loaded['context'])
            assert needs_inspection(loaded, {}, 'all') == (name == 'untyped_reading'), name
            assert dictionary.needs_interpretation([ep]) == (name == 'untyped_reading'), name
            assert (name in loaded['signals']) == (name == 'untyped_reading'), name


def test_lerobot_typed_retention_checks_budget_before_stacking_and_names_withheld_fields():
    import numpy as np
    from label import episode as me
    from label.evidence_access import Access
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        values = [np.full(128, 2**60 + i % 2, np.uint64) for i in range(30)]
        _lerobot(root / 'input', {0: {'wide_flags': values, 'ordinary': np.linspace(0, 1, 30)}})
        from unittest.mock import patch
        original_stack = np.stack
        def bounded_stack(rows, *args, **kwargs):
            assert sum(row.nbytes for row in rows) <= 4096, 'native allocation occurred before its retention limit'
            return original_stack(rows, *args, **kwargs)
        with patch.object(f, 'SIGNAL_EPISODE_BYTES', 4096), patch.object(np, 'stack', bounded_stack):
            report = f.convert(root / 'input', 'ego_head', root / 'out', 'native', 900)
        assert not report['failed'], report['failed']
        loaded = me.load(root / 'out' / report['episodes'][0]['episode_id'])
        assert 'ordinary' in loaded['signals'] and 'wide_flags' not in loaded['signals']
        inventory = Access(loaded).inventory()
        assert not any(row['kind'] == 'array' and row['name'] == 'ordinary' for row in inventory)
        withheld = next(row for row in inventory if row['name'] == 'wide_flags' and row['kind'] == 'unreadable')
        assert 'limit' in withheld['descriptor']['reason']
        assert any(issue['kind'] == 'native_retention_limit' for issue in loaded['context']['reader_issues'])


def _jpeg(shade: int, w: int = 64, h: int = 48) -> bytes:
    import io
    import numpy as np
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.full((h, w, 3), shade, np.uint8)).save(b, format="JPEG")
    return b.getvalue()


def _camera_mcap(path: Path, topics: list[str], n: int = 20, t0: float = 1_790_000_000.0) -> None:
    import base64
    import json
    from mcap.writer import Writer
    with open(path, "wb") as fh:
        w = Writer(fh)
        w.start()
        sid = w.register_schema(name="foxglove.CompressedImage", encoding="jsonschema", data=b"{}")
        ch = {t: w.register_channel(topic=t, message_encoding="json", schema_id=sid) for t in topics}
        for k in range(n):
            ns = int((t0 + k / 30) * 1e9)
            for t in topics:
                w.add_message(ch[t], log_time=ns, publish_time=ns, data=json.dumps(
                    {"format": "jpeg", "data": base64.b64encode(_jpeg(k * 10 % 256)).decode()}).encode())
        w.finish()


def _every_camera_that_holds_a_picture_is_read(tmp_path):
    """Cameras had been lost to rules that match too much or too little: a name with seg, conf or vis_ inside a word
    (segway_cam) was taken for a mask or depth view, an MCAP whose only camera is infrared failed, an HDF5 camera
    stored channel first, as floats or under 64 pixels was not a camera, and one LeRobot camera whose images in the
    data file do not decode failed the episode. Each is now read, and a camera that cannot be read is listed and is a
    data issue."""
    import json
    import h5py
    import numpy as np
    assert not f.not_rgb("/segway_cam/image") and not f.not_rgb("conference_room") and not f.not_rgb("visual_top")
    assert f.not_rgb("/camera/depth/image") and f.not_rgb("/thermal/image") and f.not_rgb("ir_cam")
    # a RealSense infra1 stream stays a camera the model is shown, as it was before whole words
    assert not f.not_rgb("/camera/infra1/image_rect_raw") and f.not_rgb("hand_mask")
    assert set(f.pick_cameras(["/segway_cam/image", "/top/image"], "teleop_arms")[0].values()) == {
        "/segway_cam/image", "/top/image"}
    root = tmp_path / "mcap"
    root.mkdir()
    _camera_mcap(root / "ir_only.mcap", ["/ir/image/compressed"])
    rep = f.convert(root, "ego_head", tmp_path / "eps_mcap", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1, rep
    ctx = _episode_ctx(tmp_path / "eps_mcap", rep, "ir_only")
    assert [i["camera"] for i in _issues(ctx, "camera_not_colour")] == ["/ir/image/compressed"], ctx
    root = tmp_path / "h5"
    root.mkdir()
    n = 12
    with h5py.File(root / "ep.h5", "w") as h:
        h["front"] = np.random.default_rng(0).integers(0, 255, (n, 3, 48, 48)).astype(np.uint8)
        h["wrist_left"] = np.random.default_rng(1).random((n, 40, 40, 3)).astype(np.float32)
        h["wrist_right"] = np.random.default_rng(2).integers(0, 255, (n, 32, 32, 3)).astype(np.uint8)
    assert f.h5_has_camera(root / "ep.h5")
    rep = f.convert(root, "teleop_arms", tmp_path / "eps_h5", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps_h5", rep, "ep")
    assert {c["key"] for c in ctx["cameras"].values()} == {"front", "wrist_left", "wrist_right"}, ctx["cameras"]
    root = tmp_path / "lerobot"
    good = [{"bytes": _jpeg(k * 8, 96, 72)} for k in range(10)]
    bad = [{"bytes": b"not an image"} for _ in range(10)]
    _lerobot(root, {0: {"observation.state": [np.zeros(14)] * 10, "observation.images.top": good,
                        "observation.images.wrist_left": bad}},
             feats={"observation.images.top": {"dtype": "image", "shape": [72, 96, 3]},
                    "observation.images.wrist_left": {"dtype": "image", "shape": [72, 96, 3]},
                    "observation.images.cam_high": {"dtype": "image", "shape": [72, 96, 3]}}, n_video=0)
    rep = f.convert(root, "teleop_arms", tmp_path / "eps_lr", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1, rep
    ctx = _episode_ctx(tmp_path / "eps_lr", rep, "000000")
    assert [c["key"] for c in ctx["cameras"].values()] == ["observation.images.top"], ctx["cameras"]
    assert [i["camera"] for i in _issues(ctx, "camera_not_decodable")] == ["observation.images.wrist_left"]
    assert any(u.startswith("observation.images.wrist_left") for u in ctx["source"]["unused_cameras"])
    assert json.dumps(ctx)


def test_every_camera_that_holds_a_picture_is_read():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _every_camera_that_holds_a_picture_is_read(Path(t))


def _lerobot_v3(root: Path, cams: dict, data: dict | None) -> None:
    """A LeRobot v3.0 folder without meta/episodes: one packed file per camera ({key: frames}) and, when given, one
    packed data file of these columns."""
    import json
    import pandas as pd
    feats = {k: {"dtype": "video", "shape": [36, 64, 3]} for k in cams}
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 30, "features": {
        **feats, "observation.state": {"dtype": "float32", "shape": [3]}}}))
    for k, n in cams.items():
        d = root / "videos" / k / "chunk-000"
        d.mkdir(parents=True)
        _clip(d / "file-000.mp4", n)
    if data is not None:
        (root / "data" / "chunk-000").mkdir(parents=True)
        pd.DataFrame(data).to_parquet(root / "data" / "chunk-000" / "file-000.parquet")


def _lerobot_v3_without_its_episode_list_keeps_every_camera_it_can(tmp_path):
    """Without meta/episodes, an episode found in the data had been kept only when every camera's packed video placed
    it, a camera packed differently was dropped from whole recordings without a word on the episode, and a whole
    recording lost its data file's signals. An episode is kept with the cameras that place it, the others listed on
    it with the reason, and a recording keeps the signals of a data file with one row per frame."""
    import numpy as np
    rng = np.random.default_rng(4)
    top, wrist = "observation.images.top", "observation.images.wrist_left"
    lengths = [10, 12, 8]
    root = tmp_path / "placed"
    _lerobot_v3(root, {top: 30, wrist: 25}, {
        "episode_index": np.repeat([0, 1, 2], lengths), "frame_index": np.concatenate([np.arange(m) for m in lengths]),
        "timestamp": np.concatenate([np.arange(m) / 30 for m in lengths]),
        "observation.state": list(rng.random((30, 3)))})
    rep = f.convert(root, "teleop_arms", tmp_path / "eps_placed", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 3, rep
    for e in rep["episodes"]:
        ctx = _episode_ctx(tmp_path / "eps_placed", rep, e["name"])
        assert [c["key"] for c in ctx["cameras"].values()] == [top], ctx["cameras"]
        assert any(u.startswith(wrist) and "lined up" in u for u in ctx["source"]["unused_cameras"]), ctx["source"]
        assert [i["camera"] for i in _issues(ctx, "camera_not_aligned")] == [wrist], ctx.get("reader_issues")
    root = tmp_path / "whole"
    _lerobot_v3(root, {top: 30, wrist: 25}, {"observation.state": list(rng.random((30, 3))),
                                              "timestamp": np.arange(30) / 30})
    rep = f.convert(root, "teleop_arms", tmp_path / "eps_whole", "test", 900)
    # the wrist file cannot be lined up with the top one, so it is a recording of its own, never dropped
    assert not rep["failed"] and len(rep["episodes"]) == 2, rep
    ctx = _episode_ctx(tmp_path / "eps_whole", rep, top)
    assert ctx.get("unsplit") and "observation.state" in [s["name"] for s in ctx.get("signals") or []], ctx
    assert any(u.startswith(wrist) for u in ctx["source"]["unused_cameras"]), ctx["source"]
    assert [i["camera"] for i in _issues(ctx, "camera_not_aligned")] == [wrist], ctx.get("reader_issues")
    alone = _episode_ctx(tmp_path / "eps_whole", rep, wrist)
    assert [c["key"] for c in alone["cameras"].values()] == [wrist], alone["cameras"]


def test_lerobot_v3_without_its_episode_list_keeps_every_camera_it_can():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _lerobot_v3_without_its_episode_list_keeps_every_camera_it_can(Path(t))


def _a_lerobot_depth_stream_is_never_silently_left_out(tmp_path):
    """A LeRobot depth video that would not open, was stored in colour or had no frame in the episode's window had been
    skipped without a word. A depth video stored as an ordinary picture is shown as a camera of its own, as the video
    reader shows one, and one that cannot be read is listed with the reason and is a data issue."""
    import numpy as np
    root = tmp_path / "upload"
    depth = {"dtype": "video", "shape": [36, 64, 3], "info": {"video.is_depth_map": True}}
    _lerobot(root, {0: {"observation.state": [np.zeros(14)] * 30}},
             feats={"observation.images.top_depth": depth, "observation.depth.top": depth})
    d = root / "videos" / "chunk-000"
    (d / "observation.images.top_depth").mkdir()
    _clip(d / "observation.images.top_depth" / "episode_000000.mp4", 30)       # 8-bit colour, not distances
    (d / "observation.depth.top").mkdir()
    (d / "observation.depth.top" / "episode_000000.mp4").write_bytes(b"not a video")
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1, rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "000000")
    shown = {c["key"]: c for c in ctx["cameras"].values()}
    assert "ordinary picture" in (shown.get("observation.images.top_depth") or {}).get("desc", ""), shown
    assert any(u.startswith("observation.depth.top (") for u in ctx["source"]["unused_cameras"]), ctx["source"]
    assert [i["camera"] for i in _issues(ctx, "depth_not_read")] == ["observation.depth.top"], ctx.get("reader_issues")


def test_a_lerobot_depth_stream_is_never_silently_left_out():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_lerobot_depth_stream_is_never_silently_left_out(Path(t))


def _a_table_over_the_size_limit_is_read(tmp_path):
    """A CSV table over TABLE_MAX_BYTES beside an episode's videos had been ignored, as signals and as notes. It is read
    in chunks, and past TABLE_STREAM_MAX_ROWS rows every so many rows are kept (still finer than the frames), which is
    a data issue; its rows that hold text are read as notes."""
    import numpy as np
    root = tmp_path / "upload"
    root.mkdir()
    _clip(root / "top.mp4", 30)
    t = np.arange(3000) / 1000
    lines = ["time,force_x,force_y,note"] + [f"{x:.4f},{np.sin(x):.5f},{np.cos(x):.5f},{'grasp' if k == 7 else ''}"
                                             for k, x in enumerate(t)]
    (root / "traj.csv").write_text("\n".join(lines) + "\n")
    saved = f.TABLE_MAX_BYTES, f.TABLE_STREAM_MAX_ROWS
    f.TABLE_MAX_BYTES, f.TABLE_STREAM_MAX_ROWS = 1000, 400
    try:
        rep = f.convert(root, "ego_head", tmp_path / "eps", "test", 900)
        tables = dict(f.annotation_tables(root))
    finally:
        f.TABLE_MAX_BYTES, f.TABLE_STREAM_MAX_ROWS = saved
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "top")
    sig = {s["name"]: s for s in ctx.get("signals") or []}
    assert "traj" in sig and sig["traj"]["names"] == ["force_x", "force_y"], ctx.get("signals")
    assert _issues(ctx, "table_downsampled"), ctx.get("reader_issues")
    assert [r["note"] for r in tables.get("traj.csv") or []] == ["grasp"], tables


def test_a_table_over_the_size_limit_is_read():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_table_over_the_size_limit_is_read(Path(t))


def _a_signal_is_never_dropped_for_its_width_its_rate_or_its_size(tmp_path):
    """Messages of another width than a field's first had been dropped (counted only when the field was left out
    anyway), a channel slower than 1 Hz was left out as a setting, and an array wider than SIGNAL_MAX_VALUES was left
    out. Each width is now its own signal, a slow channel is kept with its rate, a single message is listed with its
    values, and a wide array is kept as a map."""
    import h5py
    import numpy as np
    import pandas as pd
    t0 = 1_790_000_000.0
    q = t0 + np.arange(150) / 30                                 # 5 s of footage
    _json_mcap(tmp_path / "s.mcap", {
        "/mixed": [(k / 30, {"v": [float(np.sin(k / 9))] * (5 if k % 10 == 0 else 3)}) for k in range(150)],
        "/slow": [(s, {"battery": 12.0 - 0.1 * s}) for s in (0.2, 2.2, 4.2)],
        "/once": [(1.0, {"gain": 3.5})]}, t0)
    sig = f.mcap_signals([tmp_path / "s.mcap"], q)
    assert "/mixed v (3 values)" in sig and "/mixed v (5 values)" in sig, (list(sig), sig.left_out)
    assert "/slow" in sig and sig.meta["/slow"]["rate_hz"] < 1, (list(sig), sig.left_out)
    assert any(k.startswith("/once") and "3.5" in k + why for k, why in sig.left_out), sig.left_out
    n = 6
    wide = f.recorded_signals(pd.DataFrame({"cloud": [np.arange(f.SIGNAL_MAX_VALUES + 4.0)] * n}), set(), n)
    assert wide["cloud"].shape == (n, f.SIGNAL_MAX_VALUES + 4) and not wide.left_out
    with h5py.File(tmp_path / "w.h5", "w") as h:
        h["cloud"] = np.zeros((n, f.SIGNAL_MAX_VALUES + 4), np.float32)
        assert f.h5_kind("cloud", h["cloud"]) == "signal"


def _an_episode_longer_than_its_header_is_trimmed_to_the_cap(tmp_path):
    """An episode whose measured length passed the footage cap, though its header said it fit, had been deleted. Its
    first minutes up to the cap are labelled, as the first episode's are."""
    root = tmp_path / "upload"
    root.mkdir()
    _clip(root / "a.mp4", 90)
    _clip(root / "b.mp4", 90)
    real = f._duration
    f._duration = lambda p: 0.3 if Path(p).name == "b.mp4" else real(p)
    try:
        rep = f.convert(root, "ego_head", tmp_path / "eps", "test", 4.5)
    finally:
        f._duration = real
    assert [e["name"] for e in rep["episodes"]] == ["a", "b"], rep
    assert abs(rep["episodes"][1]["seconds"] - 1.5) < 0.1 and abs(rep["seconds"] - 4.5) < 0.1, rep["episodes"]
    assert any(u.startswith("b is ") for u in rep["used"]), rep["used"]


def test_a_signal_is_never_dropped_for_its_width_its_rate_or_its_size():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_signal_is_never_dropped_for_its_width_its_rate_or_its_size(Path(t))


def test_an_episode_longer_than_its_header_is_trimmed_to_the_cap():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _an_episode_longer_than_its_header_is_trimmed_to_the_cap(Path(t))


def _every_camera_reaches_the_board_even_when_the_model_is_not_shown_it(tmp_path):
    """Cameras the model is not shown (the second eye of a stereo camera, an infrared video, every camera but one on a
    head rig, more extra cameras than the model takes) had no footage on the board at all. Each is written to the
    episode's context.json unshown_cameras with its file, its frames and the reason, so the board can play it named as
    not shown to the model; an MCAP or HDF5 camera is written to a video of its own for it."""
    import json
    root = tmp_path / "videos" / "take1"
    root.mkdir(parents=True)
    for cam in ("zed_left", "zed_right", "zed_ir"):
        _clip(root / f"{cam}.mp4", 20)
    rep = f.convert(tmp_path / "videos", "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1, rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "take1")
    un = {u["name"]: u for u in ctx.get("unshown_cameras") or []}
    assert set(un) == {"zed_right", "zed_ir"}, ctx.get("unshown_cameras")
    assert "stereo" in un["zed_right"]["why"] and "colour" in un["zed_ir"]["why"], un
    assert all(Path(u["packed"]).exists() and u["n_frames"] == 20 for u in un.values()), un
    root = tmp_path / "mcap"
    root.mkdir()
    _camera_mcap(root / "head.mcap", ["/cam_a/image/compressed", "/cam_b/image/compressed"])
    rep = f.convert(root, "ego_head", tmp_path / "eps_mcap", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps_mcap", rep, "head")
    un = ctx.get("unshown_cameras") or []
    assert len(un) == 1 and "one head camera" in un[0]["why"], un
    assert Path(un[0]["packed"]).exists() and un[0]["n_frames"] == 20 and abs(un[0]["start_s"]) < 1e-6, un
    assert json.dumps(ctx)


def test_every_camera_reaches_the_board_even_when_the_model_is_not_shown_it():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _every_camera_reaches_the_board_even_when_the_model_is_not_shown_it(Path(t))


def _an_upload_or_episode_with_no_camera_names_every_file_and_why(tmp_path):
    """The board shows an episode beside its footage, so an episode with no camera cannot be shown yet. A sensor only
    upload had been refused with a sentence that named none of its files, and a LeRobot episode with a data file but
    no video was dropped without a word. The refusal names every file and why, and the report names each such
    episode's data file."""
    import numpy as np
    root = tmp_path / "sensors"
    root.mkdir()
    _glove_h5(root / "glove.h5", 30)
    _json_mcap(root / "imu.mcap", {"/imu": [(k / 30, {"accel": [0.0, 0.0, 9.8]}) for k in range(30)]},
               1_790_000_000.0)
    (root / "notes.txt").write_text("left glove")
    try:
        f.detect(root)
    except ValueError as e:
        msg = str(e)
    else:
        raise AssertionError("a sensor only upload was accepted")
    assert all(name in msg for name in ("glove.h5", "imu.mcap", "notes.txt")), msg
    assert "no camera" in msg and "video" in msg, msg
    root = tmp_path / "lerobot"
    _lerobot(root, {0: {"observation.state": [np.zeros(14)] * 30}, 1: {"observation.state": [np.zeros(14)] * 30}})
    (root / "videos" / "chunk-000" / "observation.images.cam_high" / "episode_000001.mp4").unlink()
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert len(rep["episodes"]) == 1, rep
    assert any("episode_000001.parquet" in m and "no video" in m for m in rep["missing"]), rep["missing"]


def test_an_upload_or_episode_with_no_camera_names_every_file_and_why():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _an_upload_or_episode_with_no_camera_names_every_file_and_why(Path(t))


def _a_sensor_file_in_a_folder_of_several_episodes_of_any_format_joins_none_by_guess(tmp_path):
    """A folder with run.mp4, cam.h5 and glove.h5 had the glove joined to both episodes, since each format counted
    only its own episodes, and the HDF5 episode read its qpos as the arm state on an assumed start. A folder's
    episodes are counted across every format: the glove names no take, neither episode has a recorder clock to
    place it by, so it is listed on each with the reason and read as neither's state."""
    import h5py
    import numpy as np
    root = tmp_path / "upload"
    (root / "a").mkdir(parents=True)
    _clip(root / "a" / "run.mp4", 30)
    with h5py.File(root / "a" / "cam.h5", "w") as h:
        h["cam"] = np.random.default_rng(0).integers(0, 255, (30, 96, 96, 3)).astype(np.uint8)
    with h5py.File(root / "a" / "glove.h5", "w") as h:
        th = np.arange(30) / 30
        h["time"] = th
        h["qpos"] = np.stack([0.3 * np.sin(th * 3 + j) for j in range(14)], axis=1)
    det, items = f.plan(root)
    assert all(not it["state"] and [Path(p).name for p in it["state_shared"]] == ["glove.h5"] for it in items), items
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 2, rep
    for e in rep["episodes"]:
        ctx = _episode_ctx(tmp_path / "eps", rep, e["name"])
        assert ctx["state_kind"] == "none" and not ctx.get("signals"), (e["name"], ctx.get("signals"))
        assert any(u.startswith("glove.h5") for u in ctx["source"]["unused_signals"]), ctx["source"]
    assert any("glove.h5" in m and "listed" in m for m in rep["used"] + rep["missing"]), rep


def _a_shared_sensor_file_is_placed_by_clock_on_every_episode_of_any_format(tmp_path):
    """Two HDF5 camera episodes and a glove file whose name gives no take, in one folder: the glove had been
    silently unread while the report said it was placed. Both episodes have a recorder clock, so the glove is placed
    by its clock on each, and the report says it was placed on both."""
    import h5py
    import numpy as np
    root = tmp_path / "upload"
    root.mkdir()
    for k in (1, 2):
        with h5py.File(root / f"run{k}.h5", "w") as h:
            h["cam"] = np.random.default_rng(k).integers(0, 255, (30, 96, 96, 3)).astype(np.uint8)
            h["timestamps"] = 1_790_000_000.0 + 10 * k + np.arange(30) / 30
    with h5py.File(root / "glove.h5", "w") as h:
        h["time"] = 1_790_000_000.0 + np.arange(900) / 30
        h["pressure"] = np.arange(900, dtype=np.float64)[:, None] * np.ones((1, 4))
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 2, rep
    for k in (1, 2):
        ctx = _episode_ctx(tmp_path / "eps", rep, f"run{k}")
        z = np.load(tmp_path / "eps" / ctx["episode_id"] / "signals.npz")
        s = next(s for s in ctx.get("signals") or [] if s["name"] == "pressure")
        assert abs(float(z[s["key"]][0, 0]) - 300 * k) < 1.5, (k, z[s["key"]][:3, 0])
        assert not s.get("aligned_by"), s
    assert any("glove.h5" in u and "placed by its own clock on 2 episodes" in u for u in rep["used"]), rep["used"]


def _every_mcap_camera_is_named_and_the_models_choice_is_kept(tmp_path):
    """The whole word rule for cameras that are not colour took a RealSense infra1 stream for infrared and dropped it
    before cameras were chosen, so a camera the model had been shown was nowhere; a thermal or mask channel was
    never listed at all. infra1 is shown as before, and a thermal camera the model is not shown is listed among the
    unused cameras and written for the board."""
    root = tmp_path / "upload"
    root.mkdir()
    _camera_mcap(root / "rs.mcap", ["/realsense/color/image_raw/compressed", "/realsense/infra1/image_rect_raw",
                                    "/thermal/image/compressed"])
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "rs")
    keys = {c["key"] for c in ctx["cameras"].values()}
    assert "/realsense/infra1/image_rect_raw" in keys and "/thermal/image/compressed" not in keys, keys
    assert "/thermal/image/compressed" in ctx["source"]["unused_cameras"], ctx["source"]
    assert [u["name"] for u in ctx.get("unshown_cameras") or []] == ["/thermal/image/compressed"], ctx.get(
        "unshown_cameras")


def test_a_sensor_file_in_a_folder_of_several_episodes_of_any_format_joins_none_by_guess():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_sensor_file_in_a_folder_of_several_episodes_of_any_format_joins_none_by_guess(Path(t))


def test_a_shared_sensor_file_is_placed_by_clock_on_every_episode_of_any_format():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_shared_sensor_file_is_placed_by_clock_on_every_episode_of_any_format(Path(t))


def test_every_mcap_camera_is_named_and_the_models_choice_is_kept():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _every_mcap_camera_is_named_and_the_models_choice_is_kept(Path(t))


def test_a_streamed_table_keeps_its_epoch_times_and_rows_sit_on_their_frame_index():
    """A table read in chunks had every column cast to float32, which collapsed epoch seconds at 100 Hz into a few
    distinct times, and a table whose frame_index starts at 3 was moved to start at frame 0. A time column stays
    float64, and a row sits at the frame its frame_index gives."""
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "traj.csv"
        n = 3000
        ts = 1_790_000_000.0 + np.arange(n) / 100.0
        pd.DataFrame({"timestamp": ts, "x": np.sin(np.arange(n) / 50)}).to_csv(p, index=False)
        saved = f.TABLE_MAX_BYTES
        f.TABLE_MAX_BYTES = 10
        try:
            big, _, _, _ = f.read_number_table(p)
        finally:
            f.TABLE_MAX_BYTES = saved
    assert big["timestamp"].dtype == np.float64 and big["timestamp"].nunique() == n
    df = pd.DataFrame({"frame_index": np.arange(3, 10), "force": np.arange(3, 10, dtype=float)})
    out = f.recorded_signals(df, set(), 10)
    assert np.flatnonzero(np.isfinite(out["force"][:, 0])).tolist() == list(range(3, 10))
    assert out["force"][3, 0] == 3.0
    # a state's first row at frame 3 of 60 is held across the lead, within the edge slack (edge_slack)
    df = pd.DataFrame({"frame_index": np.arange(3, 60)})
    st = np.stack([np.arange(3, 60, dtype=float)] * 14, axis=1)
    state, _, kind, note, _ = f.state_on_frames(df, st, None, 60, 30.0, "joints", None)
    assert kind == "joints" and state[3, 0] == 3.0 and state[59, 0] == 59.0, (kind, note)


def _a_table_placed_from_both_starts_is_marked_signal_by_signal(tmp_path):
    """A table beside videos with no capture times is placed from both starts. It had no data issue, a second table
    overwrote the first's note, and nothing told the model the alignment was assumed. Each such signal is a data
    issue naming it, carries aligned_by in its meta, and its line in the prompt sits under the one that says its timing
    relative to the video is unknown, with no value of it at a sampled instant."""
    import numpy as np
    from label import episode as me
    root = tmp_path / "upload"
    root.mkdir()
    _clip(root / "top.mp4", 30)
    for name in ("traj", "grip"):
        t = np.arange(50) / 25
        (root / f"{name}.csv").write_text("time,v\n" + "\n".join(f"{x:.3f},{np.sin(x + len(name)):.4f}"
                                                                  for x in t) + "\n")
    rep = f.convert(root, "ego_head", tmp_path / "eps", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "top")
    sig = {s["name"]: s for s in ctx["signals"]}
    assert set(sig) == {"traj", "grip"} and all(s.get("aligned_by") == "assumed start" for s in sig.values()), sig
    assert {i["signal"] for i in _issues(ctx, "signal_alignment_assumed")} == {"traj", "grip"}, ctx["reader_issues"]
    ep = me.load(tmp_path / "eps" / ctx["episode_id"])
    text = me.build_prompt(ep, me.plan(ep), cell_w=448, cell_h=252)[1]
    unplaced = str(text).split("share no clock with the cameras, so their timing relative to the video is unknown")[1]
    lines = [x for x in unplaced.splitlines() if x.strip().startswith(("traj (", "grip ("))]
    assert len(lines) == 2, lines
    assert "at every instant you receive" not in str(text)


def test_a_table_placed_from_both_starts_is_marked_signal_by_signal():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_table_placed_from_both_starts_is_marked_signal_by_signal(Path(t))


def _lerobot_image_cameras_the_model_is_not_shown_reach_the_board(tmp_path):
    """A LeRobot episode whose cameras are images in its data file wrote no clip for a camera the model is not shown
    (a mask). It is written to a video of its own and listed in unshown_cameras."""
    import numpy as np
    root = tmp_path / "upload"
    good = [{"bytes": _jpeg(k * 8, 96, 72)} for k in range(10)]
    feat = {"dtype": "image", "shape": [72, 96, 3]}
    _lerobot(root, {0: {"observation.state": [np.zeros(14)] * 10, "observation.images.top": good,
                        "observation.images.top_mask": good}},
             feats={"observation.images.top": feat, "observation.images.top_mask": feat,
                    "observation.images.cam_high": feat}, n_video=0)
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "000000")
    un = ctx.get("unshown_cameras") or []
    assert [u["name"] for u in un] == ["observation.images.top_mask"] and un[0]["n_frames"] == 10, un
    assert Path(un[0]["packed"]).exists()

    # Mixed storage still uses camera roles, with each table image on its original source row.
    from label import episode as me
    from label.evidence_access import Access, current_descriptor
    from board import clips
    import pandas as pd
    import pytest
    import json
    for image_main in (False, True):
        mixed = tmp_path / ('image_scene' if image_main else 'video_scene')
        image_key = 'observation.images.head' if image_main else 'observation.images.aux_camera'
        cells = [{'bytes': _jpeg(40 + k * 5, 96, 72)} for k in range(12)]
        cells[3], cells[7] = {'bytes': b'broken jpeg'}, None
        source_descriptor = {**feat, 'vendor_metadata': {'optics': 'unclassified', 'calibration': None}}
        broken_key = 'observation.images.broken_camera'
        _lerobot(mixed, {0: {image_key: cells, broken_key: [{'bytes': b'broken'}] * 12,
                  'language_instruction': ['observe initial'] * 6 + ['observe later'] * 6}},
                 feats={image_key: source_descriptor, broken_key: feat,
                 'timestamp': {'dtype': 'int64', 'shape': [1], 'units': 'ns'}}, n_video=12)
        video_key = 'observation.images.tactile_camera' if image_main else 'observation.images.cam_high'
        if image_main:
            old = mixed / 'videos' / 'chunk-000' / 'observation.images.cam_high'
            old.rename(old.with_name(video_key))
            info_path = mixed / 'meta' / 'info.json'
            info = json.loads(info_path.read_text())
            info['features'][video_key] = info['features'].pop('observation.images.cam_high')
            info_path.write_text(json.dumps(info))
        table_path = mixed / 'data' / 'chunk-000' / 'episode_000000.parquet'
        table = pd.read_parquet(table_path)
        native_clock = np.arange(12, dtype=np.int64) * 40_000_000 + 8_000_000_000
        table['timestamp'] = native_clock
        table.to_parquet(table_path)
        output = tmp_path / ('eps_image_scene' if image_main else 'eps_video_scene')
        report = f.convert(mixed, 'ego_head', output, 'test', 900)
        assert not report['failed'], report
        context = _episode_ctx(output, report, '000000')
        directory = output / context['episode_id']
        episode = me.load(directory)
        assert context['cameras']['exo']['key'] == (image_key if image_main else video_key)
        (retained,) = context.get('unshown_cameras') or []
        assert retained['name'] == (video_key if image_main else image_key)
        assert current_descriptor(context, {'access_kind': 'image', 'view': 'unshown1'}) == retained
        assert current_descriptor(context, {'access_kind': 'image', 'view': 'exo'}) == context['cameras']['exo']
        assert retained['n_frames'] == 12
        assert {issue['camera'] for issue in _issues(context, 'camera_not_decodable')} == {broken_key}
        assert {issue['camera'] for issue in _issues(context, 'frames_not_decodable')} == {image_key}
        with np.load(directory / context['recorded_container_times']['file']) as clocks:
            np.testing.assert_array_equal(clocks['timestamp'], native_clock)
        assert context['recorded_container_times']['clocks']['timestamp']['units'] == 'ns'
        assert context['annotation_subtasks'][0]['t1'] == pytest.approx(.24 if image_main else .2)
        assert context['annotation_subtasks'][0]['raw_t0'] == 8_000_000_000
        access = Access(episode)
        images = [field for field in access.inventory() if field['kind'] == 'image']
        assert len(images) == 2
        image_field = next(field for field in images if field['descriptor'].get('key') == image_key)
        assert image_field['descriptor']['source_descriptor'] == source_descriptor
        receipt = access.inspect({'field_id': image_field['id'], 'mode': 'images', 'rows': [0, 3, 7, 11]})
        assert receipt['rows'] == [0, 11] and receipt['unavailable_rows'] == [3, 7]
        if image_main:
            np.testing.assert_allclose(episode['times']['exo'], np.arange(12) * .04)
        else:
            assert receipt['source_frames'][0]['source_row'] == 0
            assert receipt['source_frames'][-1]['source_row'] == 11
            assert receipt['source_frames'][-1]['source_time_s'] == pytest.approx(.44)
            assert 'times_s' not in receipt
        request = me.build_request(directory, inspect_evidence=True)
        assert request['plan']['ks'][0] == 0 and request['plan']['ks'][-1] == 11
        assert not any(name.startswith(image_key) for name in episode['signals'])
        jobs = clips.episode_jobs(directory, tmp_path / 'mixed_clips' / str(image_main), True)
        assert len(jobs) == 2
        for job in jobs:
            assert clips.extract_one(*job[:4], clips.find_ffmpeg(), 1, *job[4:13]) is None
            assert clips.clip_frames(job[3]) == 12


    # Packed video windows and embedded images retain the same proven episode owner.
    packed = tmp_path / 'packed_mixed'
    image_key, video_key = 'observation.images.head', 'observation.images.tactile_camera'
    packed_images = [{'bytes': _jpeg(20 + owner * 80 + row * 4, 96, 72)}
                     for owner in range(2) for row in range(12)]
    native_clock = np.tile(np.arange(12, dtype=np.int64) * 40_000_000, 2)
    _lerobot_v3(packed, {video_key: 24}, {'episode_index': np.repeat([0, 1], 12),
        'frame_index': np.tile(np.arange(12), 2), 'timestamp': native_clock, image_key: packed_images,
        'observation.images.depth': [{'bytes': _png(np.full((128, 128), 700 + owner * 100, np.uint16))}
                                     for owner in range(2) for _ in range(12)]})
    info_path = packed / 'meta' / 'info.json'
    info = json.loads(info_path.read_text())
    info['features'].update({image_key: feat, 'timestamp': {'dtype': 'int64', 'shape': [1], 'unit': 'ns'},
        'observation.images.depth': {'dtype': 'image', 'shape': [128, 128, 1], 'sensor_type': 'depth', 'units': 'mm'}})
    info_path.write_text(json.dumps(info))
    output = tmp_path / 'eps_packed_mixed'
    report = f.convert(packed, 'ego_head', output, 'test', 900)
    assert not report['failed'] and len(report['episodes']) == 2, report
    full_packets = f.probe(packed / 'videos' / video_key / 'chunk-000' / 'file-000.mp4')['pts']
    for record in report['episodes']:
        directory = output / record['episode_id']
        episode = me.load(directory)
        owner = episode['context']['episode_index']
        assert episode['context']['cameras']['exo']['key'] == image_key
        access = Access(episode)
        side = next(field for field in access.inventory() if field['kind'] == 'image' and
                    field['descriptor'].get('key') == video_key)
        receipt = access.inspect({'field_id': side['id'], 'mode': 'images', 'rows': [0, 11]})
        depth_field = next(field for field in access.inventory() if field['kind'] == 'depth')
        depth_receipt = access.inspect({'field_id': depth_field['id'], 'mode': 'regions', 'rows': [0, 11]})
        np.testing.assert_allclose(depth_receipt['values'], [[.7 + owner * .1], [.7 + owner * .1]], rtol=0, atol=1e-12)
        assert [frame['source_table_row'] for frame in depth_receipt['source_frames']] == [0, 11]
        assert [frame['source_pts'] for frame in receipt['source_frames']] == [
            int(full_packets[owner * 12]), int(full_packets[owner * 12 + 11])]
        with np.load(directory / episode['context']['recorded_container_times']['file']) as clocks:
            np.testing.assert_array_equal(clocks['timestamp'], native_clock[owner * 12:(owner + 1) * 12])
        images = me._decode_view(episode, 'exo', [0, 11])
        for row in (0, 11):
            assert abs(np.asarray(images[row]).mean() - (20 + owner * 80 + row * 4)) <= 3
        request = me.build_request(directory, inspect_evidence=True)
        assert request['timesteps'][-1] == pytest.approx(.44, abs=.001)
        from label import pieces, policy
        ctx = json.loads((directory / 'context.json').read_text())
        ctx['annotation_policy'] = {**policy.resolve(ctx), 'part_max_s': .25}
        (directory / 'context.json').write_text(json.dumps(ctx))
        parts = pieces.write_pieces(directory, tmp_path / 'packed_depth_parts' / str(owner))
        assert len(parts) == 2
        for part in parts:
            loaded_part = me.load(part)
            offset = int(np.searchsorted(np.arange(12) * .04, loaded_part['context']['piece']['t0_s'] - .0005))
            access_part = Access(loaded_part)
            native_depth = next(field for field in access_part.inventory() if field['kind'] == 'depth')
            result = access_part.inspect({'field_id': native_depth['id'], 'mode': 'regions', 'rows': [0]})
            assert result['source_frames'][0]['source_table_row'] == offset
            np.testing.assert_allclose(result['values'], [[.7 + owner * .1]], rtol=0, atol=1e-12)
            with np.load(loaded_part['context']['recorded_container_times']['file']) as original_clock:
                np.testing.assert_array_equal(original_clock['timestamp'], native_clock[owner * 12:(owner + 1) * 12])
            assert str(tmp_path) not in json.dumps(access_part.inventory())
        for job in clips.episode_jobs(directory, tmp_path / 'packed_clips' / str(owner), True):
            assert clips.extract_one(*job[:4], clips.find_ffmpeg(), 1, *job[4:13]) is None
            assert clips.clip_frames(job[3]) == 12


    # Declared scalar image measurements bypass the colour encoder, independent of pixel size.
    from label import depth as dp
    from label.evidence_access import same_source_proof
    cases = [('depth', {'units': 'mm', 'scale_m': .001}, np.uint16, 700, 800),
             ('depth', {}, np.uint16, 700, 800),
             ('disparity', {'units': 'px', 'scale_m': .001}, np.uint16, 700, 800),
             ('depth', {'units': 'mm'}, np.uint8, 70, 80),
             ('depth', {'units': 'mm', 'scale_m': 1.}, np.uint16, 700, 800),
             ('depth', {'units': 'mm'}, np.uint16, 700, 80, 'mixed_dtype'),
             ('depth', {'units': 'mm'}, np.uint8, 70, 80, 'rgb'),
             ('depth pressure', {'units': 'mm'}, np.uint16, 700, 800),
             ('camera', {}, np.uint8, 70, 80)]
    for index, case in enumerate(cases):
        representation, calibration, dtype, first, second = case[:5]
        variant = case[5] if len(case) > 5 else None
        source = tmp_path / f'declared_depth_{index}'
        key = 'observation.images.depth'
        shape = (128, 128, 3) if representation == 'camera' or variant == 'rgb' else (128, 128)
        values = [np.full(shape, first, dtype), np.full(shape, second, dtype), None, None,
                  np.zeros(shape, dtype)]
        if variant == 'mixed_dtype':
            values[1] = values[1].astype(np.uint8)
        cells = [{'bytes': _png(value)} if value is not None else None for value in values]
        cells[3] = {'bytes': b'not a PNG'}
        feature = {'dtype': 'image', 'shape': list(shape), 'sensor_type': representation, **calibration}
        _lerobot(source, {0: {key: cells}}, feats={key: feature,
                 'timestamp': {'dtype': 'int64', 'shape': [1], 'units': 'ns'}}, n_video=5)
        table_path = source / 'data/chunk-000/episode_000000.parquet'
        table = pd.read_parquet(table_path)
        clock = 1_700_000_000_000_000_000 + np.arange(5, dtype=np.int64) * 20_000_000
        table['timestamp'] = clock
        table.to_parquet(table_path)
        original = table_path.read_bytes()
        output = tmp_path / f'depth_output_{index}'
        from unittest.mock import patch
        from PIL import Image
        attempts, original_open = [], Image.open
        def open_once(payload, *args, **kwargs):
            if hasattr(payload, 'getvalue'):
                attempts.append(payload.getvalue())
            return original_open(payload, *args, **kwargs)
        with patch.object(Image, 'open', open_once):
            report = f.convert(source, 'ego_head', output, 'test', 900)
        assert len(attempts) == 4
        assert not report['failed'], report
        directory = output / report['episodes'][0]['episode_id']
        episode = me.load(directory)
        access = Access(episode)
        fields = access.inventory()
        measured = [field for field in fields if field['kind'] == 'depth']
        if representation == 'camera':
            assert not measured and any(field['kind'] == 'image' and field.get('descriptor', {}).get('key') == key
                                        for field in fields)
            continue
        if representation == 'depth pressure' or variant == 'rgb':
            assert not measured
            native = next(field for field in fields if field['kind'] == 'array' and field['name'] == key)
            receipt = access.inspect({'field_id': native['id'], 'mode': 'samples', 'start_row': 0,
                                      'end_row': 2, 'columns': [0]})
            assert receipt['values'] == [[first], [second]]
            continue
        assert len(measured) == (2 if variant == 'mixed_dtype' else 1), fields
        streams = {**episode['depth'], **episode['additional_depth']}
        for field in measured:
            descriptor = field['descriptor']
            assert descriptor['source_key'] == key
            assert descriptor['source_dtype'] in ({'uint8', 'uint16'} if variant == 'mixed_dtype' else {np.dtype(dtype).name})
            assert descriptor['source_units'] == calibration.get('units') and descriptor['paired_camera'] is None
            expected_rows = ([1] if descriptor['source_dtype'] == 'uint8' else [0, 4]) if variant == 'mixed_dtype' else [0, 1, 4]
            view, entry = field['name'], streams[field['name']]
            decoded = dp.at_anchor(episode, streams, view, [0, 1, 2, 3, 4])
            assert sorted(decoded) == expected_rows
            for row in decoded:
                np.testing.assert_array_equal(decoded[row], values[row])
                assert decoded[row].dtype == values[row].dtype
            receipt = access.inspect({'field_id': field['id'], 'mode': 'regions', 'rows': [0, 1, 2, 3, 4],
                                      'roi': [0, 0, 1, 1]})
            assert receipt['rows'] == expected_rows
            assert receipt['unavailable_rows'] == [row for row in range(5) if row not in expected_rows]
            metric = representation == 'depth' and calibration.get('units') == 'mm' and calibration.get('scale_m', .001) == .001
            factor = .001 if metric else 1
            expected = [[(first if row == 0 else second) * factor] if row != 4 else [None] for row in expected_rows]
            assert receipt['values'] == expected
            if 4 in expected_rows:
                assert receipt['frames'][-1]['valid_fraction'] == 0
            assert [frame['source_table_row'] for frame in receipt['source_frames']] == expected_rows
            assert 'times_s' not in receipt and receipt['limitations']
            from board.public_export import project
            projected = project({'context': episode['context'], 'depth': streams,
                                 'receipt': receipt, 'source_rows': 5})
            assert entry['source_row_map_file'] not in json.dumps(projected, default=lambda value: value.tolist())
            assert all('source_row_map_file' not in value for value in projected['depth'].values())
            assert projected['source_rows'] == 5
            assert [frame['source_table_row'] for frame in projected['receipt']['source_frames']] == expected_rows
        with np.load(directory / episode['context']['recorded_container_times']['file']) as clocks:
            np.testing.assert_array_equal(clocks['timestamp'], clock)
        assert table_path.read_bytes() == original
        from label.evidence_access import withhold_stale_untimed
        claim = {'headline': 'Stored region readings', 'adds_beyond_video': True,
                 'evidence': [{'evidence_id': receipt['id'], 'rows': [expected_rows[0]], 'columns': [0]}]}
        record = {**access.record(), **access.bind([claim])}
        assert record['untimed_findings'] and same_source_proof(record['source_proof'], episode['context'], directory)
        row_map = Path(entry['source_row_map_file'])
        rows = np.load(row_map)
        rows[0] += 1
        np.save(row_map, rows)
        assert not same_source_proof(record['source_proof'], episode['context'], directory)
        withhold_stale_untimed(record, episode['context'], directory)
        assert not record['untimed_findings'] and record['withheld_untimed_findings']
        assert str(tmp_path) not in json.dumps(fields)


def test_lerobot_image_cameras_the_model_is_not_shown_reach_the_board():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _lerobot_image_cameras_the_model_is_not_shown_reach_the_board(Path(t))


def test_messages_of_another_width_on_a_named_arm_channel_are_preserved_as_signals():
    """A named physical arm set must not swallow the same channel's anonymous wider messages.
    Their recorded values remain separate signals with their own width and sampling times."""
    from test_prepare import joint_names
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        t0 = 1_790_000_000.0
        tt = np.arange(-0.1, 3.1, 0.01)
        extra = lambda k: [0.0, 0.0] if k % 50 == 7 else []
        msgs = lambda: [(s, {"names": None if extra(k) else joint_names((None,)), "joint_pos": [0.1 * np.sin(s + j) for j in range(7)] + extra(k)})
                        for k, s in enumerate(tt)]
        path = Path(t) / "arms.mcap"
        _json_mcap(path, {"/left/joint_state": msgs(), "/right/joint_state": msgs()}, t0)
        q = t0 + np.arange(0, 3, 1 / 30)
        st = f.mcap_joint_streams([path], q)
        state, action, note = f.joint_state(st, q)
        assert state is not None and note is None
        sig = f.mcap_signals([path], q, f.state_fields(st, state, action))
        assert sorted(sig) == [f"/{side}/joint_state joint_pos (9 values)" for side in ("left", "right")]
        assert not sig.left_out and not f.joint_left_out(st, state, action)
        samples = [(t0 + s, payload["joint_pos"]) for s, payload in msgs() if len(payload["joint_pos"]) == 9]
        times = np.asarray([s for s, _ in samples])
        values = np.asarray([v for _, v in samples])
        expected = values[np.abs(times[:, None] - q).argmin(axis=0)]
        for values_on_frames in sig.values():
            np.testing.assert_allclose(values_on_frames, expected, atol=1e-7)


def _signals_over_the_episode_budget_are_kept_as_summaries(tmp_path):
    """A wide array was read as float64 several times over (a 480 MB signal took 5.9 GB). Arrays are read in their
    own float32, and the signals of an episode past SIGNAL_EPISODE_BYTES keep their widest as a summary per frame
    (the lowest, mean and highest value), a data issue, so an episode's signals fit in memory."""
    import h5py
    import numpy as np
    root = tmp_path / "upload"
    root.mkdir()
    n = 40
    rng = np.random.default_rng(5)
    with h5py.File(root / "ep.h5", "w") as h:
        h["cam"] = rng.integers(0, 255, (n, 64, 64, 3)).astype(np.uint8)
        h["timestamps"] = 1_790_000_000.0 + np.arange(n) / 30
        h["cloud"] = rng.random((n, 6000)).astype(np.float32)
        h["force"] = rng.random((n, 3))
    saved = f.SIGNAL_EPISODE_BYTES
    f.SIGNAL_EPISODE_BYTES = 100_000
    try:
        rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    finally:
        f.SIGNAL_EPISODE_BYTES = saved
    assert not rep["failed"], rep
    ctx = _episode_ctx(tmp_path / "eps", rep, "ep")
    sig = {s["name"]: s for s in ctx["signals"]}
    assert sig["force"]["dims"] == 3 and sig["cloud"]["dims"] == 3 and sig["cloud"]["summary_of"] == 6000, sig
    assert sig["cloud"]["names"] == ["lowest", "mean", "highest"]
    assert [i["signal"] for i in _issues(ctx, "signal_summarised")] == ["cloud"], ctx.get("reader_issues")
    z = np.load(tmp_path / "eps" / ctx["episode_id"] / "signals.npz")
    c = z[sig["cloud"]["key"]]
    assert c.shape == (n, 3) and (c[:, 0] <= c[:, 1]).all() and (c[:, 1] <= c[:, 2]).all()


def test_signals_over_the_episode_budget_are_kept_as_summaries():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _signals_over_the_episode_budget_are_kept_as_summaries(Path(t))


def test_a_short_lead_at_the_start_of_a_signal_is_no_issue_and_a_short_gap_inside_it_is():
    """A first reading within the edge slack (edge_slack) is a recorder starting up, as a camera's calibration
    first sent 0.2 s in; three frames with no reading inside the signal are a gap."""
    import numpy as np
    a = np.ones((60, 2))
    a[:3] = np.nan
    assert f.signal_gaps("force", a, np.arange(60) / 30) == []
    a[30:33] = np.nan
    got = f.signal_gaps("force", a, np.arange(60) / 30)
    assert got and got[0]["t0_s"] == 1.0 and "3 of its 60 frames" in got[0]["what"], got
    assert "1.07 s" in got[0]["what"], got


def test_a_short_channel_whose_name_says_time_is_a_clock_not_a_reading():
    """A slow sensor's own stamp (/d360_0/ght_topic ts, at 1.7 Hz) has too few messages to be judged a counter, and
    was shown to the model as a reading. A value whose name says time and that rises is a clock however few its
    messages."""
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        t0 = 1_790_000_000.0
        path = Path(t) / "ght.mcap"
        _json_mcap(path, {"/ght": [(s, {"ts": 6.48e6 + 600 * k, "sensor_ts": 4.14e8 + 600 * k,
                                         "temperature": 72.0 + 0.1 * k}) for k, s in enumerate(np.arange(0, 5, 0.6))]},
                   t0)
        sig = f.mcap_signals([path], t0 + np.arange(0, 5, 1 / 30))
    assert list(sig) == ["/ght"] and sig.meta["/ght"]["names"] == ["temperature"], (list(sig), sig.meta)
    out = f.recorded_signals(pd.DataFrame({"recv_time": [1.79e9 + k for k in range(8)],
                                           "v": np.arange(8.0)}), set(), 8)
    assert "recv_time" in out.clocks and "recv_time" not in out


def test_a_float_picture_is_judged_on_more_than_its_first_frame():
    """A float array whose first frame lies within 0 to 1 but whose later frames reach 1000 is not a picture."""
    import h5py
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        with h5py.File(Path(t) / "x.h5", "w") as h:
            a = np.random.default_rng(0).random((20, 32, 32, 3)).astype(np.float32)
            a[5:] *= 1000
            h["flow"] = a
            b = np.random.default_rng(1).random((20, 32, 32, 3)).astype(np.float32)
            b[0] = 0.0
            h["cam"] = b
            assert f.h5_kind("flow", h["flow"]) != "camera"
            assert f.h5_kind("cam", h["cam"]) == "camera" and f.picture_scale(h["cam"]) == 255.0


def _trimming_an_episode_drops_the_issues_past_its_new_end(tmp_path):
    root = tmp_path / "upload"
    root.mkdir()
    _clip(root / "a.mp4", 90)
    rep = f.convert(root, "ego_head", tmp_path / "eps", "test", 900)
    ep = tmp_path / "eps" / rep["episodes"][0]["episode_id"]
    import json
    ctx = json.loads((ep / "context.json").read_text())
    ctx["reader_issues"] = [{"kind": "signal_gap", "what": "early", "t0_s": 0.2, "t1_s": 2.5},
                            {"kind": "signal_gap", "what": "late", "t0_s": 2.0, "t1_s": 2.5},
                            {"kind": "table_short", "what": "untimed"}]
    (ep / "context.json").write_text(json.dumps(ctx))
    ctx = f.trim_episode(ep, 1.5)
    assert [i["what"] for i in ctx["reader_issues"]] == ["early", "untimed"], ctx["reader_issues"]
    assert ctx["reader_issues"][0]["t1_s"] <= 1.5


def test_trimming_an_episode_drops_the_issues_past_its_new_end():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _trimming_an_episode_drops_the_issues_past_its_new_end(Path(t))


def _unread_files_are_exactly_those_no_reader_opened(tmp_path):
    """A notes file no reader opens (a YAML file, a text file beside no episode) had been left off the list of files
    not read, by its extension alone, while a video's notes beside it are read."""
    root = tmp_path / "upload"
    (root / "a").mkdir(parents=True)
    _clip(root / "a" / "take.mp4", 10)
    (root / "a" / "take.txt").write_text("pick up the cube")
    (root / "a" / "calib.yaml").write_text("k: 1")
    (root / "misc").mkdir()
    (root / "misc" / "readme.txt").write_text("hello")
    det, _ = f.plan(root)
    line = next((m for m in det["missing"] if "no reader opens" in m), "")
    assert "a/calib.yaml" in line and "misc/readme.txt" in line and "take.txt" not in line, det["missing"]


def test_unread_files_are_exactly_those_no_reader_opened():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _unread_files_are_exactly_those_no_reader_opened(Path(t))


def _every_note_file_of_an_episode_is_read_and_named(tmp_path):
    """An episode folder with two cameras and a note beside each (top.txt, wrist.md) had neither note read, and one
    with annotations.json, notes.txt and a recorder's operator.json had only annotations.json read, while the list of
    files no reader opens named none of them. Every note file is read, each under its file name, a camera's own
    note is never taken for the episode's task, and a .json of the folder that gives neither the task nor a depth
    scale is named as not read."""
    import json
    root = tmp_path / "upload"
    ep1 = root / "ep1"
    ep1.mkdir(parents=True)
    _clip(ep1 / "top.mp4", 10)
    _clip(ep1 / "wrist.mp4", 10)
    (ep1 / "top.txt").write_text("the operator dropped the cup at 0.5 s")
    (ep1 / "wrist.md").write_text("wrist camera loose")
    ep2 = root / "ep2"
    ep2.mkdir()
    _clip(ep2 / "top.mp4", 10)
    _clip(ep2 / "wrist.mp4", 10)
    (ep2 / "annotations.json").write_text(json.dumps({"task": "pick the cup"}))
    (ep2 / "notes.txt").write_text("wrist camera came loose at the end")
    (ep2 / "operator.json").write_text(json.dumps({"operator_comment": "second attempt"}))
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    ctx = {}
    for e in rep["episodes"]:
        c = json.loads((tmp_path / "eps" / e["episode_id"] / "context.json").read_text())
        ctx[c["source"]["upload"]] = c
    assert ctx["ep1"]["uploader_notes"] == {"top.txt": "the operator dropped the cup at 0.5 s",
                                            "wrist.md": "wrist camera loose"}, ctx["ep1"]
    assert "instruction" not in ctx["ep1"]
    assert ctx["ep2"]["instruction"] == "pick the cup"
    assert ctx["ep2"]["uploader_notes"] == {"annotations.json": {"task": "pick the cup"},
                                            "notes.txt": "wrist camera came loose at the end"}, ctx["ep2"]
    line = next((m for m in rep["missing"] if "no reader opens" in m), "")
    assert "ep2/operator.json" in line, rep["missing"]
    assert not any(x in line for x in ("top.txt", "wrist.md", "annotations.json", "notes.txt")), line


def test_every_note_file_of_an_episode_is_read_and_named():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _every_note_file_of_an_episode_is_read_and_named(Path(t))


def _one_note_file_is_read_as_it_was_sent(tmp_path):
    """One note file stays its own text, never put under its file name (a note of one line is the task, as before),
    and a recorder's metadata that gives the task is read."""
    import json
    root = tmp_path / "upload"
    ep1 = root / "ep1"
    ep1.mkdir(parents=True)
    _clip(ep1 / "top.mp4", 10)
    _clip(ep1 / "wrist.mp4", 10)
    (ep1 / "notes.txt").write_text("wrist camera came loose\nat the end")
    (ep1 / "session_meta.json").write_text(json.dumps({"prompt": "Pick up the cube"}))
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    ctx = json.loads((tmp_path / "eps" / rep["episodes"][0]["episode_id"] / "context.json").read_text())
    assert ctx["uploader_notes"] == "wrist camera came loose\nat the end"
    assert ctx["uploader_annotation"] == "wrist camera came loose\nat the end"
    assert ctx["instruction"] == "Pick up the cube"
    assert not any("no reader opens" in m for m in rep["missing"]), rep["missing"]


def test_one_note_file_is_read_as_it_was_sent():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _one_note_file_is_read_as_it_was_sent(Path(t))


def _notes_case(tmp_path, files: dict, cams=("top", "wrist")):
    """The context of one episode folder ep1 with these cameras and note files ({name: text or JSON object})."""
    import json
    root = tmp_path / "upload"
    ep1 = root / "ep1"
    ep1.mkdir(parents=True)
    for c in cams:
        _clip(ep1 / f"{c}.mp4", 10)
    for k, v in files.items():
        (ep1 / k).write_text(v if isinstance(v, str) else json.dumps(v))
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    return json.loads((tmp_path / "eps" / rep["episodes"][0]["episode_id"] / "context.json").read_text()), rep


def _a_cameras_own_json_never_gives_the_task(tmp_path):
    """top.json beside top.mp4 and wrist.mp4 is about the top camera: its task key had been taken for the episode's
    task by the search of the folder's other .json files. It stays that camera's note."""
    import json
    ctx, _ = _notes_case(tmp_path, {"top.json": {"task": "calibrate the top camera"}})
    assert "instruction" not in ctx, ctx.get("instruction")
    assert "calibrate the top camera" in json.dumps(ctx["uploader_notes"])


def test_a_cameras_own_json_never_gives_the_task():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_cameras_own_json_never_gives_the_task(Path(t))


def _only_a_task_file_gives_the_task(tmp_path):
    """notes.txt of one line ("camera bumped at 3 s") had become the episode's task, the task text the uploader sent,
    and was dropped from the notes. A plain text file gives the task only when it is named for a task (instruction.txt,
    task.txt) or for the episode (ep1.txt, or the own .txt of an episode's only video); every other one is a note under
    its name. A JSON gives the task only through its task keys."""
    ctx, _ = _notes_case(tmp_path / "b", {"meta.json": {"operator": "A"}, "notes.txt": "camera bumped at 3 s"})
    assert "instruction" not in ctx
    assert ctx["uploader_notes"] == {"meta.json": {"operator": "A"}, "notes.txt": "camera bumped at 3 s"}
    ctx, _ = _notes_case(tmp_path / "n", {"notes.txt": "camera bumped at 3 s"})
    assert "instruction" not in ctx and ctx["uploader_notes"] == "camera bumped at 3 s"
    ctx, _ = _notes_case(tmp_path / "m", {"annotations.json": "pick the cup"})
    assert "instruction" not in ctx and ctx["uploader_notes"] == {"annotations.json": "pick the cup"}
    assert any(i["kind"] == "metadata_unreadable" for i in ctx["reader_issues"])
    ctx, _ = _notes_case(tmp_path / "f", {"instruction.txt": "pick the cup", "notes.txt": "dropped it once"})
    assert ctx["instruction"] == "pick the cup" and ctx["uploader_notes"] == {"notes.txt": "dropped it once"}
    ctx, _ = _notes_case(tmp_path / "e", {"ep1.txt": "pick the cup"})
    assert ctx["instruction"] == "pick the cup" and "uploader_notes" not in ctx
    ctx, _ = _notes_case(tmp_path / "g", {"top.txt": "pick the cup"}, cams=("top",))
    assert ctx["instruction"] == "pick the cup" and "uploader_notes" not in ctx


def test_only_a_task_file_gives_the_task():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _only_a_task_file_gives_the_task(Path(t))


def _a_cameras_own_note_is_given_under_its_file_name(tmp_path):
    """top.txt alone beside top.mp4 and wrist.mp4 had been given as bare text, so neither the model nor the board knew
    it is about the top camera. It is given under its file name; a single note of the episode stays bare."""
    ctx, _ = _notes_case(tmp_path / "a", {"top.txt": "operator bumped the top camera at 3 s"})
    assert ctx["uploader_notes"] == {"top.txt": "operator bumped the top camera at 3 s"}
    assert ctx["uploader_annotation"] == '{"top.txt": "operator bumped the top camera at 3 s"}'
    ctx, _ = _notes_case(tmp_path / "n", {"notes.txt": "camera bumped\nat 3 s"})
    assert ctx["uploader_notes"] == "camera bumped\nat 3 s"


def test_a_cameras_own_note_is_given_under_its_file_name():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_cameras_own_note_is_given_under_its_file_name(Path(t))


def _upload_notes(tmp_path, videos, files: dict):
    """({upload name: context}, report) of an upload of these videos and note files ({path: text, bytes or JSON})."""
    import json
    root = tmp_path / "upload"
    for v in videos:
        (root / v).parent.mkdir(parents=True, exist_ok=True)
        _clip(root / v, 10)
    for k, v in files.items():
        (root / k).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(v, bytes):
            (root / k).write_bytes(v)
        else:
            (root / k).write_text(v if isinstance(v, str) else json.dumps(v))
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    ctx = {}
    for e in rep["episodes"]:
        c = json.loads((tmp_path / "eps" / e["episode_id"] / "context.json").read_text())
        ctx[c["source"]["upload"]] = c
    return ctx, rep


def _unread_line(rep) -> str:
    return next((m for m in rep["missing"] if "no reader opens" in m), "")


def _another_episodes_note_never_gives_an_episode_its_task(tmp_path):
    """Two takes in one folder (top_ep1, wrist_ep1, top_ep2, wrist_ep2) and a note of the second take (ep2.json, or its
    top camera's top_ep2.json) had given the first take that task, through the search of the folder's .json files;
    so had ep2.json at the root of camera folders (top/ep1.mp4, top/ep2.mp4). A folder's .json gives an episode its task
    only for a file named for no video and no episode of the folder, which the folder's episodes share."""
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "a", takes, {"d/ep2.json": {"task": "pour the tea"}})
    assert "instruction" not in ctx["d/ep1"] and ctx["d/ep2"]["instruction"] == "pour the tea"
    ctx, _ = _upload_notes(tmp_path / "b", takes, {"d/top_ep2.json": {"task": "pour the tea"}})
    assert "instruction" not in ctx["d/ep1"] and "instruction" not in ctx["d/ep2"]
    assert ctx["d/ep2"]["uploader_notes"] == {"top_ep2.json": {"task": "pour the tea"}}
    folders = ["top/ep1.mp4", "wrist/ep1.mp4", "top/ep2.mp4", "wrist/ep2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "c", folders, {"ep2.json": {"task": "pour the tea"}})
    assert "instruction" not in ctx["ep1"] and ctx["ep2"]["instruction"] == "pour the tea"
    # a recorder's file named for no video and no episode of the folder is shared by the folder: every take's task
    ctx, rep = _upload_notes(tmp_path / "d", takes, {"d/session_meta.json": {"prompt": "pour the tea"}})
    assert [c.get("instruction") for c in ctx.values()] == ["pour the tea", "pour the tea"], ctx
    assert "session_meta.json" not in _unread_line(rep), rep["missing"]
    # in a folder of one episode, the file of a video that is not one of its cameras (an infrared video) is not its task
    ctx, rep = _upload_notes(tmp_path / "e", ["ep1/top.mp4", "ep1/wrist.mp4", "ep1/top_ir.mp4"],
                             {"ep1/top_ir.json": {"task": "calibrate the infrared camera"}})
    assert "instruction" not in ctx["ep1"]
    assert ctx["ep1"]["uploader_notes"] == {"top_ir.json": {"task": "calibrate the infrared camera"}}
    assert "ep1/top_ir.json" not in _unread_line(rep)


def test_another_episodes_note_never_gives_an_episode_its_task():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _another_episodes_note_never_gives_an_episode_its_task(Path(t))


def _a_note_is_found_by_its_name_in_any_case(tmp_path):
    """Instruction.TXT and top.TXT were read on a filesystem that does not tell case apart and also listed as not read,
    and on one that does were never read; ep2.JSON gave its take the task and was listed as not read. A note's name is
    compared casefolded, so it is found, read and not listed on every filesystem."""
    ctx, rep = _upload_notes(tmp_path / "a", ["ep1/top.mp4", "ep2/top.mp4"],
                             {"ep1/Instruction.TXT": "pick the cup", "ep2/top.TXT": "pour the tea"})
    assert ctx["ep1/top"]["instruction"] == "pick the cup" and ctx["ep2/top"]["instruction"] == "pour the tea", ctx
    assert not _unread_line(rep), rep["missing"]
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    ctx, rep = _upload_notes(tmp_path / "b", takes, {"d/ep2.JSON": {"task": "pour the tea"}})
    assert "instruction" not in ctx["d/ep1"] and ctx["d/ep2"]["instruction"] == "pour the tea", ctx
    assert not _unread_line(rep), rep["missing"]


def test_a_note_is_found_by_its_name_in_any_case():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_note_is_found_by_its_name_in_any_case(Path(t))


def _a_note_named_for_an_episode_in_a_subfolder_never_gives_the_folders_episode_its_task(tmp_path):
    """ep1/top.mp4 is the one episode of ep1, and ep1/ep2/top.mp4 an episode of its own folder. ep1/ep2.json, the note
    of the episode in the subfolder ep2, had given ep1/top its task through the search of ep1's .json files, as had
    s/ep1/ep2_meta.json; so had ep1/ep2.json beside the cameras of the episode folder ep1 holding the episode ep1/ep2.
    A file named for a subfolder that holds an episode is about that episode, never the folder's own."""
    lone = ["ep1/top.mp4", "ep1/ep2/top.mp4"]
    ctx, rep = _upload_notes(tmp_path / "a", lone, {"ep1/ep2.json": {"task": "pour the tea"}})
    assert not any("instruction" in c for c in ctx.values()), ctx
    assert "ep1/ep2.json" in _unread_line(rep), rep["missing"]
    ctx, _ = _upload_notes(tmp_path / "b", ["s/ep1/top.mp4", "s/ep1/ep2/top.mp4"],
                           {"s/ep1/ep2_meta.json": {"task": "pour the tea"}})
    assert not any("instruction" in c for c in ctx.values()), ctx
    nested = ["ep1/top.mp4", "ep1/wrist.mp4", "ep1/ep2/top.mp4", "ep1/ep2/wrist.mp4"]
    ctx, _ = _upload_notes(tmp_path / "c", nested, {"ep1/ep2.json": {"task": "pour the tea"}})
    assert not any("instruction" in c for c in ctx.values()), ctx
    # a recorder's file that names no episode stays the folder's
    ctx, _ = _upload_notes(tmp_path / "d", nested, {"ep1/session_meta.json": {"prompt": "pick the cup"}})
    assert ctx["ep1"]["instruction"] == "pick the cup" and "instruction" not in ctx["ep1/ep2"]


def test_a_note_named_for_an_episode_in_a_subfolder_never_gives_the_folders_episode_its_task():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_note_named_for_an_episode_in_a_subfolder_never_gives_the_folders_episode_its_task(Path(t))


def _a_folder_json_named_for_an_episode_by_its_words_never_gives_another_episode_its_task(tmp_path):
    """A folder's .json had counted as named for an episode only when its whole name was the episode's, in the same
    case: ep1_meta.json gave the take ep2 its task, ep1_session.json gave ep10, ep2_meta.json gave ep1 though ep1.json
    was there, EP2.json and Top_ep2.json gave ep1, and ep-2.json gave the take spelt ep_1, each said to be the task the
    uploader sent with that episode. A file is named for what its words (casefolded, a number apart from the letters
    beside it) hold: a video's name, a camera's, an episode's or a subfolder's that holds an episode. It gives the task
    only to the one episode it is named for, and a file named for nothing is shared by every episode of its folder."""
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    tens = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep10.mp4", "d/wrist_ep10.mp4"]
    ctx, _ = _upload_notes(tmp_path / "a", tens, {"d/ep1_session.json": {"task": "pick the cup"}})
    assert ctx["d/ep1"]["instruction"] == "pick the cup" and "instruction" not in ctx["d/ep10"], ctx
    ctx, _ = _upload_notes(tmp_path / "b", takes, {"d/ep1_meta.json": {"task": "pick the cup"}})
    assert ctx["d/ep1"]["instruction"] == "pick the cup" and "instruction" not in ctx["d/ep2"], ctx
    ctx, _ = _upload_notes(tmp_path / "c", takes, {"d/ep2_meta.json": {"task": "pour the tea"},
                                                   "d/ep1.json": {"operator": "A"}})
    assert "instruction" not in ctx["d/ep1"] and ctx["d/ep2"]["instruction"] == "pour the tea", ctx
    for name in ("EP2.json", "ep_2.json", "Top_ep2.json", "topEp2Meta.json"):
        ctx, _ = _upload_notes(tmp_path / name, takes, {f"d/{name}": {"task": "pour the tea"}})
        assert "instruction" not in ctx["d/ep1"], (name, ctx["d/ep1"])
    dashed = ["d/top_ep-1.mp4", "d/wrist_ep-1.mp4", "d/top_ep-2.mp4", "d/wrist_ep-2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "e", dashed, {"d/ep-2.json": {"task": "pour the tea"}})
    assert "instruction" not in ctx["d/ep_1"] and ctx["d/ep_2"]["instruction"] == "pour the tea", ctx
    # top.json in a folder of takes is about the top camera of every take: no take's task, retained as its camera note
    ctx, rep = _upload_notes(tmp_path / "f", takes, {"d/top.json": {"task": "calibrate the top camera"}})
    assert not any("instruction" in c for c in ctx.values()), ctx
    assert all(c["uploader_notes"] == {"top.json": {"task": "calibrate the top camera"}} for c in ctx.values())
    assert "d/top.json" not in _unread_line(rep), rep["missing"]
    # a recorder's file named for nothing stays every take's
    ctx, _ = _upload_notes(tmp_path / "g", tens, {"d/session_meta.json": {"prompt": "pour the tea"}})
    assert [c.get("instruction") for c in ctx.values()] == ["pour the tea", "pour the tea"], ctx


def test_a_folder_json_named_for_an_episode_by_its_words_never_gives_another_episode_its_task():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_folder_json_named_for_an_episode_by_its_words_never_gives_another_episode_its_task(Path(t))


def _folder_json_files_that_name_different_tasks_give_none_and_are_named(tmp_path):
    """Two recorder files of one folder that named different tasks gave every episode the first one by name order,
    and the other was listed as not read. Neither is the task then: both are given as notes under their file names and
    the disagreement is a data issue of the episode. Files that name the same task give it and are both read."""
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    ctx, rep = _upload_notes(tmp_path / "a", takes, {"d/a_session.json": {"prompt": "pick the cup"},
                                                     "d/b_session.json": {"prompt": "pour the tea"}})
    for c in ctx.values():
        assert "instruction" not in c, c
        assert c["uploader_notes"] == {"a_session.json": {"prompt": "pick the cup"},
                                       "b_session.json": {"prompt": "pour the tea"}}, c
        (issue,) = [i for i in c.get("reader_issues") or [] if i["kind"] == "task_files_disagree"]
        assert "a_session.json" in issue["what"] and "b_session.json" in issue["what"], issue
    assert not _unread_line(rep), rep["missing"]
    ctx, rep = _upload_notes(tmp_path / "b", ["ep1/top.mp4", "ep1/wrist.mp4"],
                             {"ep1/a.json": {"prompt": "pick the cup"}, "ep1/b.json": {"task": "pick the cup"}})
    assert ctx["ep1"]["instruction"] == "pick the cup" and "uploader_notes" not in ctx["ep1"], ctx
    assert not ctx["ep1"].get("reader_issues") and not _unread_line(rep), rep["missing"]


def test_folder_json_files_that_name_different_tasks_give_none_and_are_named():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _folder_json_files_that_name_different_tasks_give_none_and_are_named(Path(t))


def _a_folder_json_is_named_for_the_longest_name_it_holds_and_a_date_names_no_take(tmp_path):
    """top_ep1_meta.json beside the takes ep1 and ep2 holds top, the camera of every take, inside top_ep1, the video
    of ep1 alone, and was read as named for every take, so it gave ep1 no task; 2024_01_02_session.json beside the
    takes 01 and 02 was read as named for both, so the session's task reached neither. A name inside a longer name the
    file holds counts as the longer one, and a bare number beside other numbers (a date or a time) is no take's name."""
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "a", takes, {"d/top_ep1_meta.json": {"task": "pick the cup"}})
    assert ctx["d/ep1"]["instruction"] == "pick the cup" and "instruction" not in ctx["d/ep2"], ctx
    numbered = ["d/top_01.mp4", "d/wrist_01.mp4", "d/top_02.mp4", "d/wrist_02.mp4"]
    ctx, _ = _upload_notes(tmp_path / "b", numbered, {"d/2024_01_02_session.json": {"prompt": "pick the cup"}})
    assert [c.get("instruction") for c in ctx.values()] == ["pick the cup", "pick the cup"], ctx
    ctx, _ = _upload_notes(tmp_path / "c", numbered, {"d/session_02.json": {"prompt": "pour the tea"}})
    assert "instruction" not in ctx["d/01"] and ctx["d/02"]["instruction"] == "pour the tea", ctx


def test_a_folder_json_is_named_for_the_longest_name_it_holds_and_a_date_names_no_take():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_folder_json_is_named_for_the_longest_name_it_holds_and_a_date_names_no_take(Path(t))


def _a_hidden_file_names_nothing(tmp_path):
    """A hidden file the upload carries (._session.mp4, a resource fork a Mac writes beside a file) added its name to
    the folder's, so session_meta.json read as named for it and gave no task. Hidden files are never read for names,
    as the upload page never sees them."""
    ctx, _ = _upload_notes(tmp_path, ["ep1/top.mp4", "ep1/wrist.mp4"],
                           {"ep1/._session.mp4": b"\x00\x05\x16\x07",
                            "ep1/session_meta.json": {"prompt": "pick the cup"}})
    assert ctx["ep1"]["instruction"] == "pick the cup", ctx


def test_a_hidden_file_names_nothing():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_hidden_file_names_nothing(Path(t))


def _absent_line(rep) -> str:
    return next((m for m in rep["missing"] if "not in the upload" in m), "")


def _a_folder_json_whose_words_name_no_episode_stays_shared(tmp_path):
    """A recorder's file had been read as named for an episode by a word that names none: metadata_v2.json beside the
    takes 1 and 2 gave only take 2 its task (v2 split into v and 2), robot1_config.json and rs2_settings.json likewise;
    session_01.json inside the folder session_01 of takes 01 and 02 counted as named for take 01; scene_description.json
    beside takes whose cameras are all named scene counted as named for every take; session_meta.json beside a
    subfolder session holding a lone clip counted as named for that clip. Each names no episode, so every take of the
    folder shares it. A number is split from the letters before it only after a take word (ep1, take3), a file named
    as its own folder is the folder's, a camera every take has names a file only as its whole name (scene.json), and a
    subfolder named in words alone names a file only as its whole name."""
    two = ["d/top_1.mp4", "d/wrist_1.mp4", "d/top_2.mp4", "d/wrist_2.mp4"]
    for name in ("metadata_v2.json", "robot1_config.json", "rs2_settings.json"):
        ctx, _ = _upload_notes(tmp_path / name, two, {f"d/{name}": {"task": "pick the cup"}})
        assert [c.get("instruction") for c in ctx.values()] == ["pick the cup"] * 2, (name, ctx)
    folder = [f"session_01/{c}_{i}.mp4" for i in ("01", "02") for c in ("top", "wrist")]
    ctx, _ = _upload_notes(tmp_path / "a", folder, {"session_01/session_01.json": {"task": "pick the cup"}})
    assert [c.get("instruction") for c in ctx.values()] == ["pick the cup"] * 2, ctx
    scene = ["d/scene_1.mp4", "d/wrist_1.mp4", "d/scene_2.mp4", "d/wrist_2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "b", scene, {"d/scene_description.json": {"task": "pick the cup"}})
    assert [c.get("instruction") for c in ctx.values()] == ["pick the cup"] * 2, ctx
    ctx, rep = _upload_notes(tmp_path / "c", scene, {"d/scene.json": {"task": "calibrate the scene camera"}})
    assert not any("instruction" in c for c in ctx.values()), ctx
    assert all(c["uploader_notes"] == {"scene.json": {"task": "calibrate the scene camera"}} for c in ctx.values())
    assert "d/scene.json" not in _unread_line(rep)
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "d", takes + ["d/session/clip.mp4"],
                           {"d/session_meta.json": {"prompt": "pour the tea"}})
    assert [ctx[k].get("instruction") for k in ("d/ep1", "d/ep2")] == ["pour the tea"] * 2, ctx
    ctx, _ = _upload_notes(tmp_path / "e", ["ep1/top.mp4", "ep1/wrist.mp4", "ep1/raw/full.mp4"],
                           {"ep1/raw_meta.json": {"task": "pour the tea"}})
    assert ctx["ep1"]["instruction"] == "pour the tea", ctx


def test_a_folder_json_whose_words_name_no_episode_stays_shared():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_folder_json_whose_words_name_no_episode_stays_shared(Path(t))


def _a_take_number_is_read_by_its_value(tmp_path):
    """ep1.json beside the takes ep01 and ep02 named no take, so both were given its task. A number is read by its
    value, so ep1 is the take ep01."""
    takes = ["d/top_ep01.mp4", "d/wrist_ep01.mp4", "d/top_ep02.mp4", "d/wrist_ep02.mp4"]
    ctx, _ = _upload_notes(tmp_path, takes, {"d/ep1.json": {"task": "pick the cup"}})
    assert ctx["d/ep01"]["instruction"] == "pick the cup" and "instruction" not in ctx["d/ep02"], ctx


def test_a_take_number_is_read_by_its_value():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_take_number_is_read_by_its_value(Path(t))


def _a_take_word_is_learned_from_separated_or_glued_episode_names(tmp_path):
    """A take word before a separate number had not been learned, so demo1_meta.json was shared beside demo_1
    and demo_2. Both spellings identify the numbered take, including a take that was not uploaded."""
    for word in ("demo", "seq", "sequence", "clip", "part", "seg", "segment", "shot", "rec", "recording",
                 "session", "chunk"):
        for sep in ("_", "-", "", "."):
            videos = [f"d/{c}_{word}{sep}{i}.mp4" for i in (1, 2) for c in ("top", "wrist")]
            for meta_sep in ("", "_"):
                name = f"{word}{meta_sep}1_meta.json"
                ctx, _ = _upload_notes(tmp_path / word / (sep or "glued") / (meta_sep or "glued"), videos,
                                       {f"d/{name}": {"task": "pick the cup"}})
                take = word + ("_" if sep else "")
                assert ctx[f"d/{take}1"]["instruction"] == "pick the cup", ctx
                assert "instruction" not in ctx[f"d/{take}2"], ctx
            absent = f"{word}3_meta.json"
            ctx, rep = _upload_notes(tmp_path / word / (sep or "glued") / "absent", videos,
                                     {f"d/{absent}": {"task": "stack the blocks"}})
            assert not any("instruction" in c for c in ctx.values()), ctx
            assert f"d/{absent}" in _absent_line(rep), rep["missing"]


def test_a_take_word_is_learned_from_separated_or_glued_episode_names():
    with tempfile.TemporaryDirectory() as t:
        _a_take_word_is_learned_from_separated_or_glued_episode_names(Path(t))


def _one_uploaded_take_keeps_its_positive_take_alias(tmp_path):
    """A sole take grouped by its folder had lost the common take name of its videos, so demo1 metadata was
    treated as absent beside top_demo_1 and wrist_demo_1. The explicit common take alias still owns that metadata."""
    for word in ("ep", "episode", "take", "run", "trial", "demo", "seq", "sequence", "clip", "part", "seg",
                 "segment", "shot", "rec", "recording", "session", "chunk"):
        for sep in ("_", "", "-"):
            for cameras in (("top", "wrist"), ("top",)):
                videos = [f"d/{c}_{word}{sep}1.mp4" for c in cameras]
                ctx, rep = _upload_notes(tmp_path / word / (sep or "glued") / str(len(cameras)), videos,
                                         {f"d/{word}1_meta.json": {"task": "pick the cup"}})
                assert len(ctx) == 1 and next(iter(ctx.values()))["instruction"] == "pick the cup", ctx
                assert not _absent_line(rep) and not _unread_line(rep), rep["missing"]
                assert set(ctx) == ({"d"} if len(cameras) == 2 else {f"d/top_{word}{sep}1"}), ctx
    for names in (("top_v2", "wrist_v2"), ("camera1", "camera2"), ("top_2024_01_02", "wrist_2024_01_02")):
        ctx, _ = _upload_notes(tmp_path / names[0], [f"d/{c}.mp4" for c in names],
                               {"d/session_meta.json": {"task": "pick the cup"}})
        assert all(c["instruction"] == "pick the cup" for c in ctx.values()), ctx
    ctx, _ = _upload_notes(tmp_path / "folder", ["ep2/top_demo_1.mp4", "ep2/wrist_demo_1.mp4"],
                           {"ep2/ep2.json": {"task": "pour the tea"},
                            "ep2/demo1_meta.json": {"task": "pick the cup"}})
    assert set(ctx) == {"ep2"} and ctx["ep2"]["instruction"] == "pour the tea", ctx


def test_one_uploaded_take_keeps_its_positive_take_alias():
    with tempfile.TemporaryDirectory() as t:
        _one_uploaded_take_keeps_its_positive_take_alias(Path(t))


def _process_diagnostics_and_logs_stay_bookkeeping_with_their_values(tmp_path):
    """Process diagnostics and numeric log fields had been stated as sensor observations. Their recorded arrays
    stay available as bookkeeping, while sensor columns in a mixed record still reach the model."""
    from label import episode as me
    import numpy as np
    video = tmp_path / "top.mp4"
    _clip(video, 10)
    values = np.arange(30, dtype=np.float32).reshape(10, 3) / 7
    sig = f.Signals()
    sig.add("/worker/status", values, names=["pid", "rss_kb", "cpu_percent"], source="MCAP channel /worker/status")
    sig.add("/logger/rosout", values[:, :1], names=["level"], source="MCAP channel /logger/rosout")
    sig.add("/device/system_info", values[:, :2], names=["rss_kb", "temperature"], source="column status")
    sig.add("/sensor/log_force", values[:, :1], names=["force"])
    sig.add("/sensor/environment", values[:, :2], names=["temperature", "humidity"])
    ctx = f.video_views_episode(tmp_path / "ep", {"exo": ("top", video)}, "teleop_arms", "test", {}, signals=sig)
    assert {s["name"] for s in ctx["signals"]} == {"/device/system_info", "/sensor/log_force",
                                                   "/sensor/environment"}, ctx
    mixed = next(s for s in ctx["signals"] if s["name"] == "/device/system_info")
    assert mixed["names"] == ["temperature"] and mixed["dims"] == 1, mixed
    bookkeeping = ctx["source"]["bookkeeping"]
    assert {s["name"] for s in bookkeeping} == {"/worker/status", "/logger/rosout", "/device/system_info"}, ctx
    with np.load(tmp_path / "ep" / "signals.npz") as stored:
        for i, a in enumerate(sig.values()):
            assert np.array_equal(stored[f"s{i}"], a), i
        assert np.array_equal(stored[mixed["key"]], values[:, 1:2])
    assert all("bookkeeping" in s["why"] and s["file"] == "signals.npz" for s in bookkeeping), bookkeeping
    prompt = me.build_request(tmp_path / "ep")["prompt"]
    assert "/worker/status" not in prompt and "/logger/rosout" not in prompt and "rss_kb" not in prompt, prompt
    assert "/sensor/environment" in prompt and "/sensor/log_force" in prompt and "temperature" in prompt, prompt


def test_process_diagnostics_and_logs_stay_bookkeeping_with_their_values():
    with tempfile.TemporaryDirectory() as t:
        _process_diagnostics_and_logs_stay_bookkeeping_with_their_values(Path(t))


def _a_folder_json_named_for_a_take_not_in_the_upload_gives_no_task(tmp_path):
    """ep3.json, ep3_meta.json or take3.json beside the takes ep1 and ep2, 3.json beside the takes 1 and 2, and
    ep2.json in the folder of the one episode ep1 named no episode there, so every take was given the task of a take
    that was not uploaded. A take word and a number no episode of the folder has (a bare number of the takes' digit
    count, not beside another number) name an absent take: the file gives no episode its task and is named as not read
    because its take is not in the upload."""
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    for name in ("ep3.json", "ep3_meta.json", "take3.json"):
        ctx, rep = _upload_notes(tmp_path / name, takes, {f"d/{name}": {"task": "stack the blocks"}})
        assert not any("instruction" in c for c in ctx.values()), (name, ctx)
        assert f"d/{name}" in _absent_line(rep) and f"d/{name}" not in _unread_line(rep), rep["missing"]
    two = ["d/top_1.mp4", "d/wrist_1.mp4", "d/top_2.mp4", "d/wrist_2.mp4"]
    ctx, rep = _upload_notes(tmp_path / "bare", two, {"d/3.json": {"task": "stack the blocks"}})
    assert not any("instruction" in c for c in ctx.values()) and "d/3.json" in _absent_line(rep), ctx
    ctx, rep = _upload_notes(tmp_path / "one", ["ep1/top.mp4", "ep1/wrist.mp4"],
                             {"ep1/ep2.json": {"task": "stack the blocks"}})
    assert "instruction" not in ctx["ep1"] and "ep1/ep2.json" in _absent_line(rep), ctx
    # a date beside numbered takes names no take and stays shared
    ctx, _ = _upload_notes(tmp_path / "date", two, {"d/session_2024_10_03.json": {"task": "stack the blocks"}})
    assert [c.get("instruction") for c in ctx.values()] == ["stack the blocks"] * 2, ctx


def test_a_folder_json_named_for_a_take_not_in_the_upload_gives_no_task():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_folder_json_named_for_a_take_not_in_the_upload_gives_no_task(Path(t))


def _a_folder_json_named_for_its_episodes_outranks_a_shared_one(tmp_path):
    """ep1_meta.json and session_meta.json naming different tasks had given ep1 no task, though the file named for ep1
    is about it alone, as live read it. A file named for this episode outranks a shared one, and only files of one
    rank can disagree; tasks that differ only in case or spacing agree; a file named for several takes
    (ep1_ep2_summary.json) gives each of them its task."""
    takes = ["d/top_ep1.mp4", "d/wrist_ep1.mp4", "d/top_ep2.mp4", "d/wrist_ep2.mp4"]
    ctx, _ = _upload_notes(tmp_path / "a", takes, {"d/ep1_meta.json": {"task": "pick the red cup"},
                                                   "d/session_meta.json": {"prompt": "pick a cup"}})
    assert ctx["d/ep1"]["instruction"] == "pick the red cup" and ctx["d/ep2"]["instruction"] == "pick a cup", ctx
    assert not any(c.get("reader_issues") for c in ctx.values()), ctx
    ctx, _ = _upload_notes(tmp_path / "b", ["ep1/top.mp4", "ep1/wrist.mp4"],
                           {"ep1/a.json": {"task": "pick  the cup"},
                            "ep1/session_meta.json": {"prompt": "Pick the cup"}})
    assert ctx["ep1"]["instruction"] == "pick  the cup" and not ctx["ep1"].get("reader_issues"), ctx
    ctx, _ = _upload_notes(tmp_path / "c", takes, {"d/ep1_ep2_summary.json": {"task": "pick the cup"}})
    assert [c.get("instruction") for c in ctx.values()] == ["pick the cup"] * 2, ctx


def test_a_folder_json_named_for_its_episodes_outranks_a_shared_one():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_folder_json_named_for_its_episodes_outranks_a_shared_one(Path(t))


def _a_folder_json_keeps_its_uploaded_owners_when_another_take_is_absent(tmp_path):
    """An absent take in a metadata name had discarded its uploaded owners too. Only those owners keep the task
    or an attributed note, and the absent take is reported without saying the whole file was unread."""
    takes = [f"d/{c}_ep{i}.mp4" for i in (1, 2, 4) for c in ("top", "wrist")]
    name = "ep1_ep3_ep4_summary.json"
    for mode, data in (("task", {"task": "pick the cup"}), ("note", {"note": "cup handle is loose"}),
                       ("own_task", {"task": "pick the cup", "note": "cup handle is loose"})):
        files = {f"d/{name}": data}
        if mode == "own_task":
            files.update({f"d/ep{i}.json": {"task": "pour the tea"} for i in (1, 4)})
        ctx, rep = _upload_notes(tmp_path / mode, takes, files)
        for owner in ("d/ep1", "d/ep4"):
            if mode == "task":
                assert ctx[owner]["instruction"] == "pick the cup", ctx
            else:
                assert ctx[owner]["uploader_notes"][name] == data, ctx
                assert ctx[owner].get("instruction") == ("pour the tea" if mode == "own_task" else None), ctx
        assert "instruction" not in ctx["d/ep2"] and "uploader_notes" not in ctx["d/ep2"], ctx
        line = _absent_line(rep)
        assert f"d/{name}" in line and "not read" not in line, rep["missing"]
        assert f"d/{name}" not in _unread_line(rep), rep["missing"]


def test_a_folder_json_keeps_its_uploaded_owners_when_another_take_is_absent():
    with tempfile.TemporaryDirectory() as t:
        _a_folder_json_keeps_its_uploaded_owners_when_another_take_is_absent(Path(t))


def _the_notes_of_a_folder_holding_one_video_are_read(tmp_path):
    """A video alone in its folder (ep1/top.mp4) is an episode of its own, and the notes of its folder (instruction.txt,
    ep1.txt named for the folder, a recorder's session_meta.json) had never been read, so its task was lost. When a
    folder's videos make one episode, that folder's notes are read as an episode folder's are; videos beside other
    videos that are episodes of their own share no folder notes."""
    ctx, rep = _upload_notes(tmp_path / "a", ["ep1/top.mp4", "ep2/top.mp4", "ep3/top.mp4", "ep4/top.mp4"], {
        "ep1/instruction.txt": "pick the cup", "ep2/ep2.txt": "pour the tea",
        "ep3/session_meta.json": {"prompt": "stack the blocks"}, "ep4/notes.txt": "camera bumped\nat 3 s"})
    assert ctx["ep1/top"]["instruction"] == "pick the cup" and "uploader_notes" not in ctx["ep1/top"]
    assert ctx["ep2/top"]["instruction"] == "pour the tea"
    assert ctx["ep3/top"]["instruction"] == "stack the blocks"
    assert "instruction" not in ctx["ep4/top"] and ctx["ep4/top"]["uploader_notes"] == "camera bumped\nat 3 s"
    assert not _unread_line(rep), rep["missing"]
    ctx, rep = _upload_notes(tmp_path / "b", ["clips/IMG_0001.mp4", "clips/IMG_0002.mp4"],
                             {"clips/instruction.txt": "pick the cup"})
    assert not any("instruction" in c for c in ctx.values()) and "clips/instruction.txt" in _unread_line(rep)


def test_the_notes_of_a_folder_holding_one_video_are_read():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _the_notes_of_a_folder_holding_one_video_are_read(Path(t))


def _the_task_comes_from_the_first_source_that_gives_one(tmp_path):
    """ep1.txt of one line ("camera bumped at 3 s") had been taken for the task over instruction.txt beside it. The
    task comes from a JSON note's task keys, then instruction.txt or task.txt, then the text file named for the
    episode, then a video's own .txt; a lower source is a note under its file name, and one that only repeats the task
    is not given again."""
    ctx, _ = _notes_case(tmp_path / "a", {"ep1.txt": "camera bumped at 3 s", "instruction.txt": "pick the cup"})
    assert ctx["instruction"] == "pick the cup" and ctx["uploader_notes"] == {"ep1.txt": "camera bumped at 3 s"}
    ctx, _ = _notes_case(tmp_path / "b", {"annotations.json": {"task": "pick the cup"}, "task.txt": "pour the tea"})
    assert ctx["instruction"] == "pick the cup"
    assert ctx["uploader_notes"] == {"annotations.json": {"task": "pick the cup"}, "task.txt": "pour the tea"}
    ctx, _ = _upload_notes(tmp_path / "c", ["ep1/top.mp4"], {"ep1/top.txt": "the lens was dirty",
                                                             "ep1/ep1.txt": "pick the cup"})
    assert ctx["ep1/top"]["instruction"] == "pick the cup"
    assert ctx["ep1/top"]["uploader_notes"] == {"top.txt": "the lens was dirty"}
    ctx, _ = _notes_case(tmp_path / "d", {"instruction.txt": "pick the cup", "task.txt": "pick the cup"})
    assert ctx["instruction"] == "pick the cup" and "uploader_notes" not in ctx, ctx.get("uploader_notes")


def test_the_task_comes_from_the_first_source_that_gives_one():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _the_task_comes_from_the_first_source_that_gives_one(Path(t))


def _a_camera_folders_own_note_is_that_cameras(tmp_path):
    """In camera folders (top/ep1.mp4, wrist/ep1.mp4) the top camera's ep1.txt or ep1.json had become the episode's task
    while the wrist camera's said something else. A camera's own note is a note of that camera, named with its folder;
    it is the task only when every camera's own note gives the same text."""
    cams = ["top/ep1.mp4", "wrist/ep1.mp4"]
    ctx, _ = _upload_notes(tmp_path / "a", cams, {"top/ep1.txt": "the top camera was loose",
                                                  "wrist/ep1.txt": "pick the cup"})
    assert "instruction" not in ctx["ep1"]
    assert ctx["ep1"]["uploader_notes"] == {"top/ep1.txt": "the top camera was loose", "wrist/ep1.txt": "pick the cup"}
    ctx, _ = _upload_notes(tmp_path / "b", cams, {"top/ep1.json": {"task": "calibrate the top camera"}})
    assert "instruction" not in ctx["ep1"]
    assert ctx["ep1"]["uploader_notes"] == {"top/ep1.json": {"task": "calibrate the top camera"}}
    ctx, _ = _upload_notes(tmp_path / "c", cams, {"top/ep1.txt": "pick the cup", "wrist/ep1.txt": "pick the cup"})
    assert ctx["ep1"]["instruction"] == "pick the cup" and "uploader_notes" not in ctx["ep1"]
    # the episode's own note beside the camera folders shares the camera note's file name, and keeps its own: each is
    # named by its path from the episode's folder, never by the name of the folder the upload sits in
    ctx, _ = _upload_notes(tmp_path / "d", cams, {"ep1.json": {"operator": "A"}, "top/ep1.json": {"exposure": 3}})
    assert ctx["ep1"]["uploader_notes"] == {"ep1.json": {"operator": "A"}, "top/ep1.json": {"exposure": 3}}


def test_a_camera_folders_own_note_is_that_cameras():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_camera_folders_own_note_is_that_cameras(Path(t))


def _a_note_is_read_without_its_byte_order_mark(tmp_path):
    """instruction.txt saved with a byte order mark had given a task starting with it."""
    ctx, _ = _notes_case(tmp_path, {"instruction.txt": "\ufeffpick the cup\r\n"})
    assert ctx["instruction"] == "pick the cup"


def test_a_note_is_read_without_its_byte_order_mark():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_note_is_read_without_its_byte_order_mark(Path(t))


def _a_json_lines_file_with_no_row_is_named_as_not_read(tmp_path):
    """A JSON Lines file none of whose lines parses was passed over by the table reader and named nowhere."""
    _, rep = _upload_notes(tmp_path, ["clips/IMG_0001.mp4", "clips/IMG_0002.mp4"],
                           {"clips/labels.jsonl": "pick the cup\npour the tea\n"})
    assert "clips/labels.jsonl" in _unread_line(rep), rep["missing"]


def test_a_json_lines_file_with_no_row_is_named_as_not_read():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_json_lines_file_with_no_row_is_named_as_not_read(Path(t))


def test_notes_cut_for_the_prompt_name_the_files_left_out():
    notes = {"a.txt": "x" * (f.ANNOTATION_MAX_CHARS - 20), "b.txt": "y" * 100, "c.txt": "z"}
    txt = f.annotation_text(notes, files=True)
    assert txt.endswith(" [truncated, the end of b.txt and all of c.txt left out]"), txt[-120:]
    assert f.annotation_text("x" * (f.ANNOTATION_MAX_CHARS + 5)).endswith("x [truncated]")
    # a file whose notes hold another file's name as a key is never taken for where that file starts
    nested = {"a.json": {"b.txt": "y" * 10, "pad": "x" * f.ANNOTATION_MAX_CHARS}, "b.txt": "z"}
    txt = f.annotation_text(nested, files=True)
    assert txt.endswith(" [truncated, the end of a.json and all of b.txt left out]"), txt[-120:]


def _the_no_camera_refusal_accounts_for_every_file(tmp_path):
    root = tmp_path / "sensors"
    root.mkdir()
    for k in range(5):
        _glove_h5(root / f"glove{k}.h5", 10)
    (root / "a.bin").write_bytes(b"x")
    saved = f.NO_CAMERA_FILES_MAX
    f.NO_CAMERA_FILES_MAX = 2
    try:
        f.detect(root)
    except ValueError as e:
        msg = str(e)
    finally:
        f.NO_CAMERA_FILES_MAX = saved
    assert "6 files" in msg and "5 HDF5 files" in msg and "1 other file" in msg, msg


def test_the_no_camera_refusal_accounts_for_every_file():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _the_no_camera_refusal_accounts_for_every_file(Path(t))


def _an_mcap_beside_videos_of_the_same_length_is_noted_as_a_possible_duplicate(tmp_path):
    root = tmp_path / "upload"
    root.mkdir()
    _camera_mcap(root / "rec.mcap", ["/cam/image/compressed"], n=30)
    _clip(root / "rec_cam.mp4", 30)
    det, items = f.plan(root)
    assert len(items) == 2
    assert any("rec.mcap" in u and "same footage" in u for u in det["used"]), det["used"]


def test_an_mcap_beside_videos_of_the_same_length_is_noted_as_a_possible_duplicate():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _an_mcap_beside_videos_of_the_same_length_is_noted_as_a_possible_duplicate(Path(t))


def _a_folder_read_by_a_dataset_adapter_is_not_called_unread(tmp_path):
    """Structured annotations are read; an empty file with no metadata structure stays listed."""
    clip = tmp_path / "upload" / "raw_x_seg_1"
    (clip / "ego_annotation").mkdir(parents=True)
    _clip(clip / "raw_video.mp4", 10)
    action = '{"verb": "align", "object": "fabric", "hand": "both"}'
    (clip / "ego_annotation" / "ego_action_annotation.json").write_text(
        '[{"start_ts": "0.00", "end_ts": "0.30", "atomic_action": [' + action + ']}]')
    (clip / "video_info.json").write_text("{}")
    det, _ = f.plan(tmp_path / "upload")
    assert [m for m in det["missing"] if "no reader opens" in m] == [
        "1 file that no reader opens: raw_x_seg_1/video_info.json."]


def test_a_folder_read_by_a_dataset_adapter_is_not_called_unread():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _a_folder_read_by_a_dataset_adapter_is_not_called_unread(Path(t))


def _an_own_sensor_file_recorded_outside_the_footage_is_listed_not_placed(tmp_path):
    """An HDF5 episode and its own glove file are both on epoch clocks, the glove recorded an hour earlier. It had been
    placed from both starts, as if the two shared no clock; both clocks are real and the glove covers none of the
    footage, so it is listed as recorded outside it and never placed."""
    import h5py
    import numpy as np
    root = tmp_path / "a"
    root.mkdir()
    with h5py.File(root / "run1.h5", "w") as h:
        h["cam"] = np.random.default_rng(1).integers(0, 255, (60, 96, 96, 3)).astype(np.uint8)
        h["timestamps"] = 1_790_003_600.0 + np.arange(60) / 30
    with h5py.File(root / "glove.h5", "w") as h:
        h["time"] = 1_790_000_000.0 + np.arange(60) / 30
        h["pressure"] = np.random.default_rng(2).random((60, 4, 4))
    rep = f.convert(root, "teleop_arms", tmp_path / "eps", "test", 900)
    ctx = _episode_ctx(tmp_path / "eps", rep, "run1")
    assert not ctx.get("signals") and not _issues(ctx, "signal_alignment_assumed"), ctx.get("signals")
    assert ctx["source"]["sensor_files"]["glove.h5"].startswith("not placed: recorded from"), ctx["source"]
    assert any(u.startswith("glove.h5 (recorded from") and "outside the footage" in u
               for u in ctx["source"]["unused_signals"]), ctx["source"]


def test_an_own_sensor_file_recorded_outside_the_footage_is_listed_not_placed():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _an_own_sensor_file_recorded_outside_the_footage_is_listed_not_placed(Path(t))


def _the_episode_budget_holds_while_signals_are_read(tmp_path):
    """The budget on an episode's signals had been applied only after every signal was in memory. It holds as they are
    read: an array that would take the running total past SIGNAL_EPISODE_BYTES is kept as its summary when it is
    added, an HDF5 array that would is summarised a block of rows at a time and never read whole, and signals merged
    from another reader count toward the same total."""
    import h5py
    import numpy as np
    n = 40
    rng = np.random.default_rng(6)
    saved = f.SIGNAL_EPISODE_BYTES, f.float_rows
    seen = []
    f.SIGNAL_EPISODE_BYTES = 400_000                       # one 40 x 2000 float32 array (320 kB) fits, two do not
    f.float_rows = lambda a: seen.append(np.shape(a)) or saved[1](a)
    try:
        out = f.Signals()
        out.add("a", rng.random((n, 2000)).astype(np.float32))
        out.add("b", rng.random((n, 2000)).astype(np.float32), metadata={
            "units": ["N"] * 1000 + ["Nm"] * 1000, "calibration": {"axes": "original components"},
            "coordinate_frame": "tool", "response_direction": "positive"})
        assert out["a"].shape == (n, 2000) and out["b"].shape == (n, 3) and out.meta["b"]["summary_of"] == 2000
        assert not any(k in out.meta["b"] for k in ("units", "calibration", "coordinate_frame", "response_direction"))
        assert [i["signal"] for i in out.issues] == ["b"]
        raw = f.Signals({"a": rng.random((n, 2000)).astype(np.float32),
                         "b": rng.random((n, 2000)).astype(np.float32)})
        raw.meta["a"] = {"units": "ADC", "calibration": {"axes": "original components"}}
        ctx = {"n_state_frames": n, "fps": 30}
        f.write_signals(tmp_path, ctx, raw)
        pooled = next(s for s in ctx["signals"] if s.get("summary_of"))
        assert pooled["units"] == "ADC" and "calibration" not in pooled and pooled["names"] == f.SUMMARY_NAMES
        more = f.Signals()
        more.add("c", rng.random((n, 2000)).astype(np.float32))
        f.merge_signals(out, more)
        assert out["c"].shape == (n, 3) and out.meta["c"]["names"] == f.SUMMARY_NAMES
        with h5py.File(tmp_path / "ep.h5", "w") as h:
            h["timestamps"] = 1_790_000_000.0 + np.arange(n) / 30
            h["cloud_a"] = rng.random((n, 2000)).astype(np.float32)
            h["cloud_b"] = rng.random((n, 2000)).astype(np.float32)
        with h5py.File(tmp_path / "ep.h5", "r") as h:
            st = f.h5_streams(h, "")
            got = f.h5_signals(h, st, st["clock"]["timestamps"], None, n)
    finally:
        f.SIGNAL_EPISODE_BYTES, f.float_rows = saved
    assert got["cloud_a"].shape == (n, 2000) and got["cloud_b"].shape == (n, 3), {k: v.shape for k, v in got.items()}
    assert (n, 2000) in seen and seen.count((n, 2000)) == 1 + 2, seen   # cloud_b is never read whole


def test_the_episode_budget_holds_while_signals_are_read():
    # no pytest fixture: Data Review runs this file's tests as plain functions (upload/test_formats.py)
    with tempfile.TemporaryDirectory() as t:
        _the_episode_budget_holds_while_signals_are_read(Path(t))


def test_a_signal_removed_or_replaced_gives_its_budget_back():
    """A signal taken out of the signals (h5_state reads it as the state) or replaced under its name had stayed in the
    running total, so a later signal could be summarised for room no longer used."""
    import numpy as np
    saved = f.SIGNAL_EPISODE_BYTES
    f.SIGNAL_EPISODE_BYTES = 400_000                       # one 40 x 2000 float32 array (320 kB) fits, two do not
    try:
        out = f.Signals()
        wide = lambda: np.random.default_rng(7).random((40, 2000)).astype(np.float32)
        out.add("qpos", wide())
        out.pop("qpos")
        out.add("a", wide())
        out.add("a", wide())                               # replaced under its name: counted once
        del out["a"]
        out.add("b", wide())
    finally:
        f.SIGNAL_EPISODE_BYTES = saved
    assert out["b"].shape == (40, 2000) and not out.issues and out.bytes == 40 * 2000 * 4, (out.issues, out.bytes)


def _structured_recordings_read_owned_side_notes(tmp_path):
    import json
    import h5py
    import numpy as np
    for kind in ('mcap', 'hdf5', 'hdf5_empty', 'lerobot'):
        root, out = tmp_path / kind / 'upload', tmp_path / kind / 'eps'
        root.mkdir(parents=True)
        if kind == 'mcap':
            _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
            own = 'bag_0'
        elif kind.startswith('hdf5'):
            with h5py.File(root / 'lift_ph.h5', 'w') as h:
                for name in ('demo_0', 'demo_1'):
                    g = h.create_group('data/' + name)
                    g['obs/front'] = np.full((10, 36, 64, 3), 80, dtype=np.uint8)
                    if kind == 'hdf5':
                        g.attrs['instruction'] = 'recorded task'
            own = 'lift_ph'
        else:
            _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
            own = 'episode_000000'
        (root / (own + '.json')).write_text(json.dumps({'task': 'owned outside task', 'note': 'lens glare'}))
        (root / 'session_meta.json').write_text(json.dumps({'task': 'shared outside task', 'operator': 'A'}))
        (root / 'Instruction.txt').write_text('outside text task')
        if kind == 'mcap':
            (root / 'info.json').write_text(json.dumps({'note': 'recording metadata'}))
        (root / 'ep99_meta.json').write_text(json.dumps({'task': 'absent task'}))
        (root / 'broken_meta.json').write_text('{broken')
        if kind == 'lerobot':
            (root / 'meta' / 'Session.JSON').write_text(json.dumps({'note': 'root metadata'}))
            cam_note = 'videos/chunk-000/observation.images.cam_high/episode_000000.json'
            (root / cam_note).write_text(json.dumps({'task': 'camera task', 'note': 'camera lens glare'}))
        rep = f.convert(root, 'teleop_arms', out, 'test', 900)
        assert not rep['failed'], rep
        for ep in rep['episodes']:
            ctx = json.loads((out / ep['episode_id'] / 'context.json').read_text())
            assert ctx['instruction'] == ('recorded task' if kind == 'hdf5' else 'owned outside task'), ctx
            notes = ctx['uploader_notes']
            notes = notes.get('outside files', notes)
            assert notes[own + '.json']['note'] == 'lens glare', notes
            assert notes['session_meta.json']['operator'] == 'A', notes
            assert notes['Instruction.txt'] == 'outside text task', notes
            if kind == 'mcap':
                assert notes['info.json']['note'] == 'recording metadata'
            if kind == 'lerobot':
                assert notes['meta/Session.JSON']['note'] == 'root metadata'
                assert notes[cam_note]['note'] == 'camera lens glare'
            assert 'ep99_meta.json' not in notes and notes['broken_meta.json'] == '{broken', notes
            assert any(i['kind'] == 'metadata_unreadable' for i in ctx['reader_issues'])
        _, items = f.plan(root)
        opened = {p.name for p in f.opened_notes(items)}
        assert {own + '.json', 'session_meta.json', 'Instruction.txt'} <= opened, opened
        assert 'ep99_meta.json' not in opened and 'broken_meta.json' in opened, opened


def test_structured_recordings_read_owned_side_notes():
    with tempfile.TemporaryDirectory() as t:
        _structured_recordings_read_owned_side_notes(Path(t))


def _camera_metadata_keeps_its_owners_without_becoming_the_task(tmp_path):
    videos = ['d/top_ep1.mp4', 'd/wrist_ep1.mp4', 'd/top_ep2.mp4', 'd/wrist_ep2.mp4',
              'd/top_ep1_ir.mp4', 'd/top_ep9_ir.mp4']
    notes = {'d/top.json': {'task': 'calibrate top', 'note': 'top lens glare'},
             'd/top_ep1_ir_meta.json': {'task': 'calibrate infrared', 'note': 'infrared lens glare'},
             'd/top_ep9_ir.json': {'task': 'unowned task', 'note': 'unowned lens glare'}}
    contexts, rep = _upload_notes(tmp_path / 'whole', videos, notes)
    for name, ctx in contexts.items():
        assert 'instruction' not in ctx, ctx
        assert ctx['uploader_notes']['top.json']['note'] == 'top lens glare'
        if name == 'd/ep1':
            assert ctx['uploader_notes']['top_ep1_ir_meta.json']['note'] == 'infrared lens glare'
        else:
            assert 'top_ep1_ir_meta.json' not in ctx['uploader_notes']
        assert 'top_ep9_ir.json' not in ctx['uploader_notes']
    root = tmp_path / 'whole' / 'upload'
    _, items = f.plan(root)
    for item in items:
        ctx = f.convert_video(item, 'teleop_arms', tmp_path / 'subset' / item['name'].replace('/', '_'), 'test')
        assert ctx.get('instruction') == contexts[item['name']].get('instruction')
        assert ctx['uploader_notes'] == contexts[item['name']]['uploader_notes']
    contexts, _ = _upload_notes(tmp_path / 'folders', ['top/ep1.mp4', 'wrist/ep1.mp4'],
                                {'top.json': {'task': 'calibrate top', 'note': 'lens glare'}})
    assert contexts['ep1']['uploader_notes'] == {'top.json': {'task': 'calibrate top', 'note': 'lens glare'}}
    assert 'instruction' not in contexts['ep1']
    contexts, _ = _upload_notes(tmp_path / 'equal', ['top/ep1.mp4', 'wrist/ep1.mp4'],
                                {'top/ep1.json': {'task': 'Pick  the cup'},
                                 'wrist/ep1.json': {'task': 'pick the cup'}})
    assert contexts['ep1']['instruction'] == 'Pick  the cup'


def test_camera_metadata_keeps_its_owners_without_becoming_the_task():
    with tempfile.TemporaryDirectory() as t:
        _camera_metadata_keeps_its_owners_without_becoming_the_task(Path(t))


def test_pid_control_values_stay_sensor_readings():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        values = np.arange(20, dtype=np.float32).reshape(10, 2)
        signals = f.Signals()
        signals.add('/controller/pid', values[:, :1], names=['pid'])
        signals.add('/worker/status', values, names=['pid', 'rss_kb'], shape=[2])
        ctx = {'n_state_frames': 10, 'fps': 30}
        f.write_signals(Path(t), ctx, signals)
        assert [s['name'] for s in ctx['signals']] == ['/controller/pid'], ctx
        saved = np.load(Path(t) / 'signals.npz')
        assert np.array_equal(saved['s0'], values[:, :1])
        assert np.array_equal(saved['s1'], values)
        saved.close()


def test_writing_bookkeeping_again_keeps_the_same_metadata():
    import copy
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        values = np.arange(20, dtype=np.float32).reshape(10, 2)
        signals = f.Signals()
        signals.add('/worker/status', values, names=['rss_kb', 'temperature'], shape=[2])
        ctx = {'n_state_frames': 10, 'fps': 30}
        f.write_signals(Path(t), ctx, signals)
        first = copy.deepcopy(ctx)
        f.write_signals(Path(t), ctx, signals)
        assert ctx == first, ctx
        book = ctx['source']['bookkeeping'][0]
        assert book['record_names'] == ['rss_kb', 'temperature'] and book['record_shape'] == [2], book
        assert ctx['signals'][0]['names'] == ['temperature'] and ctx['signals'][0]['dims'] == 1
        saved = np.load(Path(t) / 'signals.npz')
        assert np.array_equal(saved['s0'], values) and np.array_equal(saved['s0_readings'], values[:, 1:])
        saved.close()


def test_lerobot_task_tables_are_read_while_foreign_notes_stay_listed(monkeypatch):
    import io
    import json
    import numpy as np
    import pandas as pd
    import pytest
    import urllib.error
    from prepare import fastumi
    native_listing = fastumi.hub.ls
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0] * 10}})
        pd.DataFrame({'task_index': [0], 'task': ['recorded task']}).to_parquet(root / 'meta' / 'tasks.parquet')
        (root / 'ep99_meta.json').write_text('{"task":"unowned task"}')
        (root / 'broken_meta.json').write_text('{broken')
        det, items = f.plan(root)
        unread = f.unread_files(root, det, items)
        assert 'meta/tasks.parquet' not in unread, unread
        assert root / 'broken_meta.json' in f.opened_notes(items)
        assert root / 'ep99_meta.json' not in f.opened_notes(items)

        for case, (tasks, table, unavailable, expected) in enumerate([
                (['owned task'], True, False, 'owned task'), ([0], True, False, 'recorded task'),
                ([], False, True, ''), ([], True, True, 'recorded task')]):
            raw = Path(t) / str(case) / 'raw'
            task = 'single_arm/example'
            source = raw / task
            values = np.arange(70, dtype=np.float32).reshape(10, 7)
            _lerobot(source, {0: {'observation.state': list(values), 'action': list(values + 1),
                                  'task_index': [0] * 10}})
            info_path = source / 'meta' / 'info.json'
            info = json.loads(info_path.read_text())
            camera = 'observation.images.camera_rgb_image'
            info['features'][camera] = info['features'].pop('observation.images.cam_high')
            info_path.write_text(json.dumps(info))
            (source / 'videos' / 'chunk-000' / 'observation.images.cam_high').rename(
                source / 'videos' / 'chunk-000' / camera)
            (source / 'meta' / 'episodes.jsonl').write_text(json.dumps(
                {'episode_index': 0, 'length': 10, 'tasks': tasks}) + '\n')
            if table:
                pd.DataFrame({'task_index': [0], 'task': ['recorded task'], 'extra_payload': [73]}).to_parquet(
                    source / 'meta' / 'tasks.parquet')
            requested = []
            def download(path, raw_root):
                requested.append(path)
                return raw_root / path
            monkeypatch.setattr(fastumi, '_dl', download)
            if unavailable:
                def listing_failure(req, timeout):
                    if table:
                        raise urllib.error.URLError('offline listing')
                    raise urllib.error.HTTPError(req.full_url, 404, 'Not Found', {}, io.BytesIO(b'{}'))
                monkeypatch.setattr(fastumi.hub.urllib.request, 'urlopen', listing_failure)
                monkeypatch.setattr(fastumi.hub.time, 'sleep', lambda _: None)
                monkeypatch.setattr(fastumi.hub, 'ls', native_listing)
            else:
                monkeypatch.setattr(fastumi.hub, 'ls', lambda repo, path: [
                    {'type': 'file', 'path': task + '/meta/tasks.parquet'}] if table else [])
            out = raw.parent / 'out'
            assert fastumi.prepare_one(task + '/0', raw, out, False) == 'ok'
            prepared = out / fastumi.episode_dir_name(task + '/0')
            ctx = json.loads((prepared / 'context.json').read_text())
            assert ctx.get('instruction', '') == expected
            assert (task + '/meta/tasks.parquet' in requested) == (table and not unavailable)
            if unavailable:
                with pytest.raises(fastumi.hub.HubReadError) as caught:
                    native_listing(fastumi.REPO, task + '/meta')
                assert isinstance(caught.value, RuntimeError)
                assert isinstance(caught.value.__cause__, urllib.error.URLError)
            if table:
                # the task code over every row names the episode's task: kept as a task claim, never a step
                span = (ctx.get('annotation_task_claims') or ctx['annotation_subtasks'])[0]
                assert span['values'] == [0] * 10
                assert span['raw_times'] == (np.arange(10) / 30).tolist()
            else:
                assert [claim['value'] for claim in ctx['annotation_unresolved']] == [0] * 10
                assert [claim['raw_time'] for claim in ctx['annotation_unresolved']] == (np.arange(10) / 30).tolist()
            assert ctx['recorded_metadata'][str(source / 'meta' / 'episodes.jsonl')][0]['fields']['tasks'] == tasks
            kinds = {issue['kind'] for issue in ctx.get('reader_issues', [])}
            assert ('metadata_unreadable' in kinds) == (tasks == [0])
            assert ('metadata_limit' in kinds) == (not table or unavailable)
            if table:
                assert '73' in json.dumps(ctx['annotation_tables'])
            with np.load(prepared / 'state.npz') as saved:
                np.testing.assert_array_equal(saved['state'], values)
                np.testing.assert_array_equal(saved['action'], values + 1)
        def programmer_error(repo, path):
            raise RuntimeError('broken listing implementation')
        monkeypatch.setattr(fastumi.hub, 'ls', programmer_error)
        with pytest.raises(RuntimeError, match='broken listing implementation'):
            fastumi.prepare_one(task + '/0', raw, out, True)
        class MalformedListing(io.BytesIO):
            headers = {}
        monkeypatch.setattr(fastumi.hub, 'ls', native_listing)
        monkeypatch.setattr(fastumi.hub.urllib.request, 'urlopen', lambda *a, **k: MalformedListing(b'{broken'))
        with pytest.raises(json.JSONDecodeError):
            fastumi.prepare_one(task + '/0', raw, out, True)


def _converted_notes(root, out):
    import json
    from label.episode import build_request
    rep = f.convert(root, 'teleop_arms', out, 'test', 900)
    assert not rep['failed'], rep
    return rep, [(json.loads((out / e['episode_id'] / 'context.json').read_text()),
                  build_request(out / e['episode_id'])['prompt']) for e in rep['episodes']]


def test_camera_notes_keep_all_accepted_forms_on_proven_owners():
    import json
    with tempfile.TemporaryDirectory() as t:
        for ext in f.NOTE_OWN_EXT:
            root = Path(t) / ext[1:] / 'upload'
            root.mkdir(parents=True)
            for stem in ('top_ep1', 'wrist_ep1', 'top_ep2', 'wrist_ep2', 'top_ep1_ir', 'top_ep9_ir'):
                _clip(root / (stem + '.mp4'), 10)
            for stem in ('top', 'top_ep1_ir', 'top_ep9_ir'):
                obj = {'note': stem + ' lens glare'}
                (root / (stem + ext)).write_text(json.dumps(obj) if ext in ('.json', '.jsonl') else obj['note'])
            rep, episodes = _converted_notes(root, root.parent / 'out')
            for ctx, prompt in episodes:
                notes = ctx['uploader_notes']
                assert 'instruction' not in ctx
                assert 'top' + ext in notes and 'top lens glare' in prompt
                assert ('top_ep1_ir' + ext in notes) == ctx['episode_id'].endswith('ep1')
                assert 'top_ep9_ir' + ext not in notes and 'top_ep9_ir lens glare' not in prompt
                assert len(ctx['source']['note_files']) == len(set(ctx['source']['note_files']))
            _, items = f.plan(root)
            expected = {ctx['episode_id']: ctx for ctx, _ in episodes}
            for item in items:
                ctx = f.convert_video(item, 'teleop_arms', root.parent / 'selected', 'test')
                assert ctx.get('instruction') == expected[ctx['episode_id']].get('instruction')
                assert ctx['uploader_notes'] == expected[ctx['episode_id']]['uploader_notes']


def test_lerobot_root_recorder_names_are_not_official_metadata_paths():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
        for name in ('info', 'stats'):
            (root / (name + '.json')).write_text('{"note":"' + name + ' recorder note"}')
        _, episodes = _converted_notes(root, Path(t) / 'out')
        for ctx, prompt in episodes:
            for name in ('info', 'stats'):
                assert ctx['uploader_notes'][name + '.json']['note'] == name + ' recorder note'
                assert name + ' recorder note' in prompt
            assert 'instruction' not in ctx


def test_failed_and_unopened_official_metadata_stays_visible():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0] * 10}})
        (root / 'meta' / 'stats.json').write_text('{malformed')
        (root / 'meta' / 'tasks.parquet').write_bytes(b'not parquet')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        missing = ' '.join(rep['missing'])
        assert 'meta/stats.json' in missing and 'no reader opens' in missing
        assert 'meta/tasks.parquet' in missing and 'could not' in missing
        for ctx, prompt in episodes:
            assert 'instruction' not in ctx
            assert 'meta/tasks.parquet' in prompt
            assert any(i['kind'] == 'metadata_unreadable' for i in ctx['reader_issues'])
        (root / 'meta' / 'tasks.parquet').unlink()
        (root / 'meta' / 'tasks.jsonl').write_text('{"task_index":0,"task":"pick cup"}\n{broken\n')
        rep, episodes = _converted_notes(root, Path(t) / 'partial')
        assert 'tasks.jsonl' in ' '.join(rep['missing'])
        assert episodes[0][0]['instruction'] == 'pick cup'
        assert 'tasks.jsonl' in episodes[0][1]


def test_structured_text_notes_keep_owned_and_shared_claims_without_tasks():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        for kind in ('mcap', 'lerobot'):
            root = Path(t) / kind / 'upload'
            root.mkdir(parents=True)
            if kind == 'mcap':
                _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
                own = 'bag_0'
            else:
                _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
                own = 'episode_000000'
            for ext in ('.txt', '.md'):
                for stem in (own + '_operator_notes', 'operator_notes', 'ep99_operator_notes'):
                    (root / (stem + ext)).write_text(stem + ' camera loose')
            _, episodes = _converted_notes(root, root.parent / 'out')
            for ctx, prompt in episodes:
                assert 'instruction' not in ctx
                for ext in ('.txt', '.md'):
                    for stem in (own + '_operator_notes', 'operator_notes'):
                        notes = ctx['uploader_notes']
                        assert notes[stem + ext] == stem + ' camera loose'
                        assert stem + ' camera loose' in prompt
                    assert 'ep99_operator_notes' + ext not in notes


def test_structured_notes_preserve_distinct_relative_paths_during_task_disagreement():
    import json
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        for recorded in (False, True):
            for agree in (False, True):
                root = Path(t) / str(recorded) / str(agree) / 'upload'
                _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0] * 10}})
                if recorded:
                    pd.DataFrame({'task_index': [0], 'task': ['recorded task']}).to_parquet(root / 'meta/tasks.parquet')
                paths = ('Session.JSON', 'meta/Session.JSON', 'meta/a/Session.JSON', 'meta/b/Session.JSON')
                expected = {}
                for n, name in enumerate(paths):
                    p = root / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    expected[name] = {'task': 'pick cup' if agree else 'task ' + str(n), 'note': 'note ' + str(n)}
                    p.write_text(json.dumps(expected[name]))
                _, episodes = _converted_notes(root, root.parent / 'out')
                for ctx, prompt in episodes:
                    assert ctx['uploader_notes']['outside files'] == expected
                    assert 'recorded notes' in ctx['uploader_notes']
                    if not recorded:
                        assert len(ctx['annotation_unresolved']) == 10
                        assert all(x['value'] == 0 and x['why'] for x in ctx['annotation_unresolved'])
                    assert ctx['source']['note_files'] == list(expected)
                    assert ctx.get('instruction') == ('recorded task' if recorded else 'pick cup' if agree else None)
                    for n, name in enumerate(paths):
                        assert name in prompt and 'note ' + str(n) in prompt
                    if not agree:
                        issue = next(i for i in ctx['reader_issues'] if i['kind'] == 'task_files_disagree')
                        assert all(name in issue['what'] for name in paths)


def test_metadata_failures_and_limits_have_visible_issue_families():
    import hashlib
    import json
    import numpy as np
    import pandas as pd
    from board.families import Families
    families = Families()
    assert families.list_of(families.reader_family('metadata_unreadable')) == 'data'
    assert families.list_of(families.reader_family('metadata_limit')) == 'handling'
    classified = families.classify({'dataset_checks': {'reader_issues': [
        {'kind': 'metadata_unreadable'}, {'kind': 'metadata_limit'}]}})
    assert 'metadata-unreadable' in classified['counted']
    assert 'read-with-a-limit' in classified['not_counted']
    with tempfile.TemporaryDirectory() as t:
        for case in ('absent', 'partial', 'conflict', 'fractional', 'mixed'):
            root = Path(t) / case / 'upload'
            codes = [0] * 5 + [7] * 5 if case == 'partial' else [0.5 if case == 'fractional' else 7] * 10
            if case == 'mixed':
                codes = [7] * 5 + [0.5] * 5
            _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10,
                               'task_index': codes, 'mystery_signal': list(range(10))}})
            (root / 'meta/episodes.jsonl').write_text(json.dumps({
                'episode_index': 0, 'tasks': ['Owned episode goal'], 'length': 10}) + '\n')
            table_path = root / 'meta/tasks.parquet'
            if case != 'absent':
                pd.DataFrame({'task_index': [7, 7] if case == 'conflict' else [0],
                              'task': ['first claim', 'different claim'] if case == 'conflict' else ['mapped step'],
                              'extra_payload': [73, 74] if case == 'conflict' else [73]}).to_parquet(table_path)
            source = root / 'data/chunk-000/episode_000000.parquet'
            original = hashlib.sha256(source.read_bytes()).hexdigest()
            native = pd.read_parquet(source)
            out = root.parent / 'out'
            _, episodes = _converted_notes(root, out)
            ctx, prompt = episodes[0]
            assert ctx['instruction'] == 'Owned episode goal'
            missing = ctx['annotation_unresolved']
            expected_codes = codes[5:] if case == 'partial' else codes
            assert [claim['value'] for claim in missing] == expected_codes
            assert all(claim['raw_time'] == native['timestamp'].iloc[claim['row']] for claim in missing)
            code_issues = [i for i in ctx['reader_issues'] if 'has unresolved recorded annotation codes' in i['what']]
            expected = {'metadata_limit'} if case in ('absent', 'partial') else {'metadata_unreadable'}
            if case == 'mixed':
                expected.add('metadata_limit')
            assert {i['kind'] for i in code_issues} == expected
            groups = families.classify({'dataset_checks': {'reader_issues': code_issues}})
            assert ('metadata-unreadable' in groups['counted']) == ('metadata_unreadable' in expected)
            assert ('read-with-a-limit' in groups['not_counted']) == ('metadata_limit' in expected)
            assert 'task_index' in prompt
            signal = next(s for s in ctx['signals'] if s['name'] == 'mystery_signal')
            folder = next(out.glob('episode_*'))
            with np.load(folder / 'signals.npz') as signals:
                assert np.array_equal(signals[signal['key']][:len(native)].reshape(-1), native['mystery_signal'])
            if case != 'absent':
                table = ctx['annotation_tables'][str(table_path)]['task_index']
                assert next(iter(table['labels'].values()))['claims'][0]['fields']['extra_payload'] == 73
            if case == 'partial':
                step = ctx['annotation_subtasks'][0]
                assert step['label'] == 'mapped step' and step['values'] == [0] * 5
                assert step['raw_times'] == native['timestamp'].iloc[:5].tolist()
            assert hashlib.sha256(source.read_bytes()).hexdigest() == original
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0] * 10}})
        pd.DataFrame({'task_index': [0], 'task': [123]}).to_parquet(root / 'meta/tasks.parquet')
        (root / 'episode_000000_large.json').write_text('{"note":"' + 'x' * f.NOTE_JSON_MAX_BYTES + '"}')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        for ctx, prompt in episodes:
            assert 'instruction' not in ctx
            assert 'meta/tasks.parquet' in prompt and 'episode_000000_large.json' in prompt
            assert 'limit' in prompt
            assert {'metadata_unreadable', 'metadata_limit'} <= {i['kind'] for i in ctx['reader_issues']}
        assert 'episode_000000_large.json' in ' '.join(rep['missing'])
        pd.DataFrame({'episode_index': ['bad'], 'instruction': ['invented task']}).to_parquet(
            root / 'meta/tasks_annotated.parquet')
        rep, episodes = _converted_notes(root, Path(t) / 'bad_annotation')
        assert 'instruction' not in episodes[0][0]
        assert 'tasks_annotated.parquet' in episodes[0][1]
        pd.DataFrame({'episode_index': ['0', 'bad'], 'instruction': ['valid task', 'invented task']}).to_parquet(
            root / 'meta/tasks_annotated.parquet')
        original = (root / 'meta/tasks_annotated.parquet').read_bytes()
        rep, episodes = _converted_notes(root, Path(t) / 'mixed_annotation')
        assert episodes[0][0]['instruction'] == 'valid task'
        ctx, prompt = episodes[0]
        rejected = ctx['unassigned_metadata'][0]
        assert rejected['fields'] == {'episode_index': 'bad', 'instruction': 'invented task'}
        assert rejected['source'] == str(root / 'meta/tasks_annotated.parquet')
        assert 'no episode owner' in rejected['why']
        assert 'invented task' in prompt and ctx['task_label'] != ['invented task']
        assert ctx['recorded_metadata'][str(root / 'meta/tasks_annotated.parquet')][0]['fields'] == {
            'episode_index': '0', 'instruction': 'valid task'}
        assert 'tasks_annotated.parquet' in episodes[0][1]
        assert (root / 'meta/tasks_annotated.parquet').read_bytes() == original
        (root / 'meta/tasks_annotated.parquet').unlink()
        pd.DataFrame({'task_index': ['0', 'bad'], 'task': ['valid table task', 'invented task']}).to_parquet(
            root / 'meta/tasks.parquet')
        _, episodes = _converted_notes(root, Path(t) / 'mixed_task_table')
        assert episodes[0][0]['instruction'] == 'valid table task'
        assert episodes[0][0]['task_label'] == ['valid table task']
        table = episodes[0][0]['annotation_tables'][str(root / 'meta/tasks.parquet')]['task_index']
        rejected = table['issues'][0]
        assert rejected['value'] == 'bad' and type(rejected['value']) is str
        assert rejected['fields'] == {'task': 'invented task'} and rejected['why']
        assert rejected['source'] == str(root / 'meta/tasks.parquet')
        assert 'invented task' in episodes[0][1] and 'unresolved' in episodes[0][1]
        assert 'tasks.parquet' in episodes[0][1]


def test_structured_text_notes_keep_mixed_present_and_absent_owners():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        root.mkdir()
        for n in (1, 2):
            _camera_mcap(root / ('bag_ep' + str(n) + '.mcap'), ['/front/image/compressed'])
        (root / 'bag_ep1_ep3_notes.txt').write_text('known owner camera loose')
        (root / 'bag_ep3_notes.txt').write_text('absent owner camera loose')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        for ctx, prompt in episodes:
            assert 'instruction' not in ctx
            assert ('known owner camera loose' in prompt) == ctx['episode_id'].endswith('bag_ep1')
            assert 'absent owner camera loose' not in prompt
        assert 'bag_ep1_ep3_notes.txt' in ' '.join(rep['missing'])


def test_valid_json_text_notes_remain_notes_without_an_object_task_key():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        root.mkdir()
        _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
        (root / 'operator_notes.json').write_text('"camera lens glare"')
        _, episodes = _converted_notes(root, Path(t) / 'out')
        assert 'instruction' not in episodes[0][0]
        assert episodes[0][0]['uploader_notes']['operator_notes.json'] == 'camera lens glare'
        assert 'camera lens glare' in episodes[0][1]
        assert 'metadata_unreadable' not in [i['kind'] for i in episodes[0][0].get('reader_issues', [])]


def test_custom_annotation_files_are_recorder_notes_at_supported_extensions_only():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
        (root / 'meta/annotation.json').write_text('{"note":"camera loose"}')
        (root / 'meta/annotation.txt').write_text('operator stopped early')
        _, episodes = _converted_notes(root, Path(t) / 'out')
        ctx, prompt = episodes[0]
        assert ctx['uploader_notes']['meta/annotation.json'] == {'note': 'camera loose'}
        assert ctx['uploader_notes']['meta/annotation.txt'] == 'operator stopped early'
        assert 'instruction' not in ctx
        assert 'camera loose' in prompt and 'operator stopped early' in prompt


def test_valid_episode_rows_survive_invalid_and_fractional_recorded_indices():
    import json
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
        p = root / 'meta/episodes.jsonl'
        rows = [{'episode_index': 0, 'tasks': ['valid task'], 'length': 10},
                {'episode_index': 'bad', 'tasks': ['invented task'], 'length': 10},
                {'episode_index': 0.5, 'tasks': ['fractional task'], 'length': 10}]
        p.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        original = p.read_bytes()
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert len(episodes) == 1 and episodes[0][0]['instruction'] == 'valid task'
        ctx, prompt = episodes[0]
        claims = ctx['unassigned_metadata']
        assert [c['fields'] for c in claims] == rows[1:]
        assert all(c['source'] == str(p) and 'no episode owner' in c['why'] for c in claims)
        assert 'invented task' in prompt and 'fractional task' in prompt
        assert ctx['task_label'] == ['valid task']
        assert ctx['recorded_metadata'][str(p)][0]['fields'] == rows[0]
        assert len(ctx['recorded_metadata'][str(p)]) == 1
        assert 'meta/episodes.jsonl' in episodes[0][1]
        assert 'meta/episodes.jsonl' in ' '.join(rep['missing'])
        assert p.read_bytes() == original


def test_partial_jsonl_notes_keep_valid_payloads_and_name_bad_lines():
    import json
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        root.mkdir()
        _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
        p = root / 'bag_0_operator_notes.jsonl'
        p.write_text('{"note":"camera loose"}\n{broken\n')
        original = p.read_bytes()
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        ctx, prompt = episodes[0]
        assert 'camera loose' in json.dumps(ctx['uploader_notes']['bag_0_operator_notes.jsonl'])
        assert 'camera loose' in prompt and 'bag_0_operator_notes.jsonl' in prompt
        assert 'instruction' not in ctx
        assert any(i['kind'] == 'metadata_unreadable' for i in ctx['reader_issues'])
        assert 'bag_0_operator_notes.jsonl' in ' '.join(rep['missing'])
        assert p.read_bytes() == original


def test_fractional_task_indices_never_borrow_an_integral_task():
    import pandas as pd
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        for recorded_index in (0.5, True):
            root = Path(t) / str(recorded_index) / 'upload'
            _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0] * 10}})
            pd.DataFrame({'task_index': [recorded_index], 'task': ['invented task']}).to_parquet(root / 'meta/tasks.parquet')
            _, episodes = _converted_notes(root, root.parent / 'out')
            assert 'instruction' not in episodes[0][0]
            assert 'meta/tasks.parquet' in episodes[0][1]


def test_v3_episode_tables_keep_valid_rows_beside_fractional_indices():
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        camera = 'observation.images.cam_high'
        _lerobot_v3(root, {camera: 10}, None)
        p = root / 'meta/episodes/chunk-000/file-000.parquet'
        p.parent.mkdir(parents=True)
        row = {'episode_index': 0.0, 'length': 10, 'tasks': ['valid task'],
               f'videos/{camera}/chunk_index': 0, f'videos/{camera}/file_index': 0,
               f'videos/{camera}/from_timestamp': 0.0, f'videos/{camera}/to_timestamp': 10 / 30}
        pd.DataFrame([row, {**row, 'episode_index': 0.5, 'tasks': ['invented task']}]).to_parquet(p)
        original = p.read_bytes()
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert len(episodes) == 1 and episodes[0][0]['instruction'] == 'valid task'
        ctx, prompt = episodes[0]
        rejected = ctx['unassigned_metadata'][0]
        assert rejected['fields'] == {**row, 'episode_index': 0.5, 'tasks': ['invented task']}
        assert rejected['source'] == str(p) and 'no episode owner' in rejected['why']
        assert 'invented task' in prompt and ctx['task_label'] == ['valid task']
        assert ctx['recorded_metadata'][str(p)][0]['fields'] == row
        assert len(ctx['recorded_metadata'][str(p)]) == 1
        assert 'meta/episodes/chunk-000/file-000.parquet' in episodes[0][1]
        assert p.read_bytes() == original


def test_malformed_info_names_its_actual_parse_failure_and_keeps_footage():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
        p = root / 'meta/info.json'
        p.write_text('{broken')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert episodes
        assert 'meta/info.json' in episodes[0][1]
        assert 'Expecting property name' in ' '.join(rep['missing'])


def test_owned_note_parse_failures_retain_raw_claims_without_tasks():
    import json
    with tempfile.TemporaryDirectory() as t:
        for n, text in enumerate(('{broken', '"camera loose"', '')):
            root = Path(t) / str(n) / 'upload'
            root.mkdir(parents=True)
            _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
            (root / 'bag_0.json').write_text(text)
            _, episodes = _converted_notes(root, root.parent / 'out')
            ctx, prompt = episodes[0]
            assert 'instruction' not in ctx
            assert 'bag_0.json' in ctx['source']['note_files']
            assert ctx['uploader_notes']['bag_0.json'] == ('camera loose' if n == 1 else text)
            assert 'bag_0.json' in prompt
            issues = ctx.get('reader_issues', [])
            assert any(i['kind'] == 'metadata_unreadable' for i in issues) == (n != 1)
        root = Path(t) / 'jsonl' / 'upload'
        root.mkdir(parents=True)
        _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
        for name in ('bag_0.jsonl', 'operator_notes.jsonl'):
            (root / name).write_text('{"note":"camera loose"}\n{"note":"hand occluded"}\n{broken\n')
        _, episodes = _converted_notes(root, root.parent / 'out')
        ctx, prompt = episodes[0]
        assert 'instruction' not in ctx
        for name in ('bag_0.jsonl', 'operator_notes.jsonl'):
            assert 'camera loose' in json.dumps(ctx['uploader_notes'][name])
            assert 'hand occluded' in json.dumps(ctx['uploader_notes'][name])
            assert '{broken' in json.dumps(ctx['uploader_notes'][name])
            assert name in prompt
        assert 'camera loose' in prompt and 'hand occluded' in prompt
        for name in ('bag_0.jsonl', 'operator_notes.jsonl'):
            (root / name).write_text('{"note":"camera loose"}\n{"note":"hand occluded"}\n')
        _, episodes = _converted_notes(root, root.parent / 'valid_jsonl')
        ctx, prompt = episodes[0]
        assert 'instruction' not in ctx
        for name in ('bag_0.jsonl', 'operator_notes.jsonl'):
            assert ctx['uploader_notes'][name] == [{'note': 'camera loose'}, {'note': 'hand occluded'}]
            assert name in prompt
        assert 'camera loose' in prompt and 'hand occluded' in prompt
        assert not any(i['kind'] == 'metadata_unreadable' for i in ctx.get('reader_issues', []))


def test_official_jsonl_open_failures_keep_footage_and_name_the_actual_reason():
    import numpy as np
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
        broken = root / 'meta/tasks.jsonl'
        broken.write_text('{"task_index":0,"task":"invented task"}\n')
        original = Path.read_text
        def unreadable(p, *args, **kwargs):
            if p == broken:
                raise OSError('controlled metadata open failure')
            return original(p, *args, **kwargs)
        with patch.object(Path, 'read_text', unreadable):
            rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert episodes and 'instruction' not in episodes[0][0]
        assert 'meta/tasks.jsonl' in ' '.join(rep['missing'])
        assert 'it could not be opened (OSError)' in episodes[0][1]


def test_task_tables_keep_recorded_text_indices_without_inventing_numeric_tasks():
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        for n, task in enumerate(('recorded task', 123)):
            root = Path(t) / str(n) / 'upload'
            _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0] * 10}})
            pd.DataFrame({'task_index': [0]}, index=[task]).to_parquet(root / 'meta/tasks.parquet')
            _, episodes = _converted_notes(root, root.parent / 'out')
            ctx, prompt = episodes[0]
            assert ctx.get('instruction') == ('recorded task' if n == 0 else None)
            assert any(i['kind'] == 'metadata_unreadable' for i in ctx.get('reader_issues', [])) == (n == 1)


def test_unnamed_readme_is_accounted_without_becoming_a_shared_recorder_note():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        root.mkdir()
        _camera_mcap(root / 'bag_0.mcap', ['/front/image/compressed'])
        (root / 'README.md').write_text('Dataset description')
        (root / 'operator_notes.txt').write_text('camera loose')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert 'README.md' in ' '.join(rep['missing'])
        assert 'Dataset description' not in episodes[0][1]
        assert episodes[0][0]['uploader_notes'] == {'operator_notes.txt': 'camera loose'}


def test_successfully_read_official_jsonl_tables_are_not_reported_unopened():
    import numpy as np
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10}})
        (root / 'meta/episodes_stats.jsonl').write_text(
            '{"episode":"000000","episode_index":0,"note":"camera loose"}\n{broken\n')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert 'camera loose' in episodes[0][1]
        assert 'meta/episodes_stats.jsonl' in ' '.join(rep['missing'])
        assert 'lines 2' in ' '.join(rep['missing'])
        assert 'meta/episodes_stats.jsonl' not in ' '.join(m for m in rep['missing'] if 'no reader' in m)


def test_fractional_data_indices_keep_footage_without_borrowing_task_owners():
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10, 'task_index': [0.5] * 10}})
        pd.DataFrame({'task_index': [0], 'task': ['invented task']}).to_parquet(root / 'meta/tasks.parquet')
        rep, episodes = _converted_notes(root, Path(t) / 'out')
        assert episodes and 'instruction' not in episodes[0][0]
        assert 'task_index' in episodes[0][1] and '0.5' in episodes[0][1]
        root = Path(t) / 'v3' / 'upload'
        _lerobot_v3(root, {'observation.images.cam_high': 10}, {'episode_index': [0.5] * 10})
        rep, episodes = _converted_notes(root, Path(t) / 'v3_out')
        assert episodes and 'instruction' not in episodes[0][0]
        assert 'episode_index' in episodes[0][1] and '0.5' in episodes[0][1]


def _episode_row_upload(root, version, changed):
    """Two readable episodes, with a separate metadata file for each packed row."""
    import json
    import numpy as np
    import pandas as pd
    if version == 'v2':
        _lerobot(root, {0: {'observation.state': [np.zeros(14)] * 10},
                        1: {'observation.state': [np.zeros(14)] * 10}}, n_video=10)
        p = root / 'meta/episodes.jsonl'
        rows = [{'episode_index': 0, 'length': 10, 'tasks': ['first recorded task']},
                {'episode_index': 1, 'length': 10, 'tasks': ['second recorded task'], **changed}]
        p.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    else:
        camera = 'observation.images.cam_high'
        _lerobot_v3(root, {camera: 20}, {'episode_index': [0] * 10 + [1] * 10,
                                      'frame_index': list(range(10)) * 2,
                                      'observation.state': [np.zeros(3)] * 20})
        for index in (0, 1):
            p = root / f'meta/episodes/chunk-000/file-{index:03d}.parquet'
            p.parent.mkdir(parents=True, exist_ok=True)
            row = {'episode_index': index, 'length': 10,
                   'tasks': [f'{"first" if index == 0 else "second"} recorded task'],
                   'data/chunk_index': 0, 'data/file_index': 0,
                   f'videos/{camera}/chunk_index': 0, f'videos/{camera}/file_index': 0,
                   f'videos/{camera}/from_timestamp': index * 10 / 30,
                   f'videos/{camera}/to_timestamp': (index + 1) * 10 / 30}
            if index == 1:
                row.update(changed)
            pd.DataFrame([row]).to_parquet(p)
    return p


def test_bad_episode_lengths_keep_recorded_owners_and_readable_windows():
    with tempfile.TemporaryDirectory() as t:
        for version in ('v2', 'v3'):
            for n, length in enumerate(('bad', {'unknown': 'length'}, 0.5, True, -1, 0, [10, 20])):
                root = Path(t) / version / str(n) / 'upload'
                p = _episode_row_upload(root, version, {'length': length})
                original = p.read_bytes()
                det, items = f.plan(root)
                assert [i['row']['eidx'] for i in items] == [0, 1]
                assert items[0]['row']['length'] == 10
                assert items[1]['row']['length'] is None
                rep, episodes = _converted_notes(root, root.parent / 'out')
                assert len(episodes) == 2 and not rep['failed']
                ctx, prompt = episodes[1]
                assert ctx['n_state_frames'] == 10
                assert ctx['instruction'] == 'second recorded task'
                assert ctx['stream_checks']['episode_length_meta'] is None
                key = p.relative_to(root).as_posix()
                assert ctx['uploader_notes'][key] == {'episode_index': 1, 'length': length}
                assert key in ctx['source']['note_files']
                assert key in prompt and 'length' in prompt
                assert any(i['kind'] == 'metadata_unreadable' for i in ctx['reader_issues'])
                assert p.read_bytes() == original


def test_bad_episode_tasks_stay_claims_without_asserted_nontext_instructions():
    with tempfile.TemporaryDirectory() as t:
        for version in ('v2', 'v3'):
            controls = [(123, None), ({'claim': 'invented'}, None), ([123], None),
                        ('   ', None), (['second recorded task', ''], 'second recorded task')]
            if version == 'v2':
                controls.append((['second recorded task', 123], 'second recorded task'))
            for n, (tasks, instruction) in enumerate(controls):
                root = Path(t) / version / str(n) / 'upload'
                p = _episode_row_upload(root, version, {'tasks': tasks})
                original = p.read_bytes()
                rep, episodes = _converted_notes(root, root.parent / 'out')
                assert len(episodes) == 2 and not rep['failed']
                ctx, prompt = episodes[1]
                assert ctx.get('instruction') == instruction
                assert ctx['task_label'] == ([instruction] if instruction else ['000001'])
                key = p.relative_to(root).as_posix()
                assert ctx['uploader_notes'][key] == {'episode_index': 1, 'tasks': tasks}
                assert key in ctx['source']['note_files'] and key in prompt
                assert any(i['kind'] == 'metadata_unreadable' for i in ctx['reader_issues'])
                assert p.read_bytes() == original


def test_invalid_episode_tasks_keep_valid_recorded_table_tasks_and_note_sources():
    import numpy as np
    import pandas as pd
    with tempfile.TemporaryDirectory() as t:
        for version in ('v2', 'v3'):
            root = Path(t) / version / 'upload'
            p = _episode_row_upload(root, version, {'tasks': [123]})
            data = (root / 'data/chunk-000/episode_000001.parquet' if version == 'v2' else
                    root / 'data/chunk-000/file-000.parquet')
            df = pd.read_parquet(data)
            df['task_index'] = np.zeros(len(df), dtype=int)
            df.to_parquet(data)
            (root / 'meta/tasks.jsonl').write_text('{"task_index":0,"task":"recorded table task"}\n')
            (root / 'operator_notes.json').write_text('{"note":"camera loose"}')
            rep, episodes = _converted_notes(root, root.parent / 'out')
            ctx, prompt = episodes[1]
            assert ctx['instruction'] == 'recorded table task'
            assert ctx['task_label'] == ['recorded table task']
            assert set(ctx['source']['note_files']) == {p.relative_to(root).as_posix(), 'operator_notes.json'}
            assert 'camera loose' in prompt and '123' in prompt


def _projected_task_notes_keep_recorder_fields_and_timing_without_duplicate_task_text(tmp_path):
    import copy
    import json
    from prepare.lerobot_labels import retain_metadata
    spans = {'task_index': [
        {'label': 'recorded table task', 'row_start': 0, 'row_end': 0,
         'notes': {'task': 'recorded table task'}, 'raw_times': [None],
         'timing_reason': 'timestamp is missing or nonfinite'},
        {'label': 'recorded table task', 'row_start': 1, 'row_end': 1,
         'notes': {'task': 'recorded table task', 'note': 'camera loose',
                   'task_status': 'publisher verdict sentinel'}, 'raw_times': [None],
         'timing_reason': 'timestamp is missing or nonfinite'}]}
    notes = {'recorded annotation spans': spans, 'operator_notes.json': {'note': 'operator held the camera'}}
    original = copy.deepcopy(notes)
    ctx = {'episode_index': 0, 'uploader_notes': notes}
    root = {'dir': str(tmp_path), 'episode_metadata': {}, 'metadata_read': set()}
    retain_metadata(ctx, root, None, None)
    projected = ctx['uploader_notes']['recorded annotation spans']['task_index']
    assert 'notes' not in projected[0]
    assert projected[1]['notes'] == {'note': 'camera loose'}
    assert all(row['raw_times'] == [None] and row['timing_reason'] == 'timestamp is missing or nonfinite'
               for row in projected)
    assert ctx['recorded_uploader_notes'] == original and notes == original
    assert 'camera loose' in ctx['uploader_annotation'] and 'operator held the camera' in ctx['uploader_annotation']
    assert 'publisher verdict sentinel' not in ctx['uploader_annotation']
    assert 'publisher verdict sentinel' in json.dumps(ctx['recorded_uploader_notes'])


def test_projected_task_notes_keep_recorder_fields_and_timing_without_duplicate_task_text():
    # Data Review invokes reader tests as plain functions.
    with tempfile.TemporaryDirectory() as t:
        _projected_task_notes_keep_recorder_fields_and_timing_without_duplicate_task_text(Path(t))


def test_valid_episode_lengths_and_text_tasks_stay_recorded_without_issues():
    import json
    with tempfile.TemporaryDirectory() as t:
        for version in ('v2', 'v3'):
            for n, tasks in enumerate(('second recorded task', ['second recorded task'],
                                       ['second recorded task', 'additional recorded task'])):
                root = Path(t) / version / str(n) / 'upload'
                path = _episode_row_upload(root, version, {'tasks': tasks})
                det, items = f.plan(root)
                assert [i['row']['length'] for i in items] == [10, 10]
                rep, episodes = _converted_notes(root, root.parent / 'out')
                ctx, prompt = episodes[1]
                assert ctx['instruction'] == ('second recorded task' if n < 2 else
                                              'second recorded task; additional recorded task')
                assert ctx['stream_checks']['episode_length_meta'] == 10
                from prepare.annotations import original
                if path.suffix == '.jsonl':
                    expected = [json.loads(line) for line in path.read_text().splitlines()][1]
                else:
                    import pandas as pd
                    table = pd.read_parquet(path)
                    expected = {key: original(table[key].iloc[0]) for key in table.columns}
                assert ctx['recorded_metadata'][str(path)][0]['fields'] == expected
                assert len(ctx['recorded_metadata'][str(path)]) == 1
                info_path = root / 'meta/info.json'
                assert ctx['recorded_metadata'][str(info_path)] == json.loads(info_path.read_text())
                # the row's own LeRobot columns reach the prompt as the instruction and length, never again as notes,
                # and LeRobot's derived fields (stats, spans) never reach the notes at all
                noted = ((ctx.get('uploader_notes') or {}).get('recorded episode metadata') or {}).get(str(path))
                fields = set(noted[0].get('fields') or {}) if noted else set()
                assert not {'tasks', 'length', 'episode_index'} & fields
                assert not any(f.LEROBOT_DERIVED_FIELD.fullmatch(k) for k in fields)
                assert not any(i['kind'] == 'metadata_unreadable' for i in ctx.get('reader_issues', []))


def _real_episode_row():
    import json
    return json.loads((Path(__file__).parent / 'fixtures' / 'lerobot_v3_episode_row.json').read_text())


def test_lerobot_derived_episode_fields_stay_recorded_but_leave_the_prompt_notes():
    # A real v3 meta/episodes row carries LeRobot's per-column statistics and storage offsets, which ran past the
    # note limit and cut off the uploader's own fields. The uploader's tasks and custom fields reach the prompt; the
    # derived fields stay whole in recorded_metadata.
    real = _real_episode_row()['episode_row']
    stats = {k: v for k, v in real.items() if k.startswith('stats/')}
    assert len(stats) == 80
    own = {'success': True, 'tags': ['night shift'], 'operator_note': 'gripper sticks near the bin'}
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        path = _episode_row_upload(root, 'v3', {**stats, 'dataset_from_index': 10, 'dataset_to_index': 20,
                                                'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 1,
                                                **own})
        rep, episodes = _converted_notes(root, root.parent / 'out')
        ctx, prompt = episodes[1]
        notes = prompt[prompt.index("THE UPLOADER'S OWN NOTES"):]
        for derived in ('stats/', 'chunk_index', 'file_index', 'from_timestamp', 'to_timestamp',
                        'dataset_from_index', 'dataset_to_index'):
            assert derived not in notes, derived
        assert '"success": true' in notes and 'night shift' in notes and 'gripper sticks near the bin' in notes
        # the row's task text and length reach the prompt as its instruction and length, never again as notes
        assert '"tasks"' not in notes and '"length"' not in notes
        assert 'second recorded task' in prompt
        recorded = ctx['recorded_metadata'][str(path)][0]['fields']
        assert {k: recorded[k] for k in stats} == stats and recorded['dataset_from_index'] == 10
        assert not any(i['kind'] == 'metadata_limit' for i in ctx.get('reader_issues', []))


def test_lerobot_v21_episode_stats_rows_stay_recorded_but_leave_the_prompt_notes():
    # v2.1 keeps the same statistics as one nested object per row in meta/episodes_stats.jsonl; a row holding only
    # its episode_index and stats says nothing the uploader wrote.
    import json
    real = _real_episode_row()['episode_row']
    nested = {}
    for key, value in real.items():
        if key.startswith('stats/'):
            _, column, stat = key.split('/')
            nested.setdefault(column, {})[stat] = value
    with tempfile.TemporaryDirectory() as t:
        root = Path(t) / 'upload'
        _episode_row_upload(root, 'v2', {})
        path = root / 'meta/episodes_stats.jsonl'
        path.write_text(''.join(json.dumps({'episode_index': i, 'stats': nested}) + '\n' for i in (0, 1)))
        rep, episodes = _converted_notes(root, root.parent / 'out')
        ctx, prompt = episodes[1]
        # nothing the uploader wrote is left in these rows (the task text is the instruction), so no notes may
        # carry them
        notes = prompt[prompt.index("THE UPLOADER'S OWN NOTES"):] if "THE UPLOADER'S OWN NOTES" in prompt else ''
        assert 'episodes_stats.jsonl' not in notes and '"stats"' not in notes and '"q99"' not in notes
        assert '"tasks"' not in notes and 'second recorded task' in prompt
        assert ctx['recorded_metadata'][str(path)][0]['fields'] == {'episode_index': 1, 'stats': nested}


def test_lerobot_dataset_totals_stay_recorded_but_leave_the_prompt_notes(tmp_path):
    # meta/info.json totals (episodes, frames, file sizes, splits) are the same in every episode's request.
    info = {**_real_episode_row()['info'], 'license': 'cc-by-4.0'}
    ctx = {'episode_index': 0}
    f.lerobot_metadata(ctx, {'dir': str(tmp_path), 'info': info})
    info_path = str(tmp_path / 'meta' / 'info.json')
    assert ctx['recorded_metadata'][info_path] == info
    shown = ctx['uploader_notes']['recorded episode metadata'][info_path]
    assert shown == {'license': 'cc-by-4.0'}
    assert 'total_frames' not in ctx['uploader_annotation'] and 'splits' not in ctx['uploader_annotation']


def test_video_encoder_settings_under_video_info_are_not_evidence(tmp_path):
    """lerobot/droid_100's info.json keeps each camera's encoder settings under 'video_info'. Read as evidence, they
    sent every episode to inspection and so labelled each alone (staging job R5Ra1oUR7LOI5ib2DgmY, 2026-12-09)."""
    from label.source_eligibility import needs_extra_evidence
    encoder = {'video.fps': 15.0, 'video.codec': 'av1', 'video.pix_fmt': 'yuv420p', 'video.is_depth_map': False,
               'has_audio': False}
    camera = {'dtype': 'video', 'shape': [180, 320, 3], 'names': ['height', 'width', 'channel']}
    info = {'codebase_version': 'v3.0', 'robot_type': 'Franka', 'fps': 15,
            'features': {'observation.images.wrist_image_left': {**camera, 'video_info': encoder},
                         'observation.images.exterior_image_1_left': {**camera, 'info': encoder}}}
    ctx = {'episode_index': 0}
    f.lerobot_metadata(ctx, {'dir': str(tmp_path), 'info': info})
    assert not needs_extra_evidence(ctx)
    # a depth video's calibration says how stored values map to distance, so it stays evidence under either key
    depth = {**camera, 'video_info': {**encoder, 'video.depth_min': 0.1}}
    ctx = {'episode_index': 0}
    f.lerobot_metadata(ctx, {'dir': str(tmp_path), 'info': {**info, 'features': {'observation.images.depth': depth}}})
    assert needs_extra_evidence(ctx)
    assert f.lerobot_depth_flag({'video_info': {'video.is_depth_map': True}})
    assert not f.lerobot_depth_flag(info['features']['observation.images.wrist_image_left'])


def test_trimmed_lerobot_producers_bound_signal_summaries_to_the_camera_window():
    """Both raw table layouts must drop signal rows past a preparation duration cap."""
    import json
    import hashlib
    import numpy as np
    from label import episode as me
    for version in ('v2', 'v3'):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            root = home / 'raw'
            raw_pressure = np.zeros((90, 4), dtype=np.float32)
            raw_pressure[45:] = 1000
            columns = {'pressure': list(raw_pressure), 'confidence': list(np.ones((90, 2), dtype=np.float32))}
            if version == 'v2':
                _lerobot(root, {0: columns}, n_video=90)
            else:
                _lerobot_v3(root, {'observation.images.cam_high': 90},
                            {**columns, 'frame_index': np.arange(90), 'episode_index': np.zeros(90, dtype=int),
                             'timestamp': np.arange(90, dtype=np.float32) / 30})
            original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file()}
            out = home / 'prepared'
            report = f.convert(root, 'ego_head', out, 'trim', 1.5)
            assert not report['failed'], report
            ep = out / report['episodes'][0]['episode_id']
            # The actual request must distinguish the selected rows from preserved source extents.
            selected_request = me.build_request(ep)
            assert 'nothing was trimmed' not in selected_request['prompt']
            assert 'first 1.5 s of a 3 s recording' in selected_request['prompt']
            assert 'Source metadata may describe the full recording' in selected_request['prompt']
            from label.evidence_access import Access
            discovery = Access(me.load(ep)).selection_content(selected_request['content'])
            discovery_context = json.loads(discovery[0]['text'].split('\n', 1)[1])
            assert 'first 1.5 s of a 3 s recording' in discovery_context['request_window']
            loaded = me.load(ep)
            assert loaded['sources'][me.anchor(loaded)]['n_frames'] == 45
            with np.load(ep / 'signals.npz') as stored:
                assert all(len(stored[key]) == 45 for key in stored.files)
                key = next(s['key'] for s in loaded['context']['signals'] if s['name'] == 'pressure')
                assert np.array_equal(stored[key], raw_pressure[:45])
            assert all(len(value) == 45 for value in loaded['signals'].values())
            assert not np.any(loaded['signals']['pressure'])
            pressure_meta = loaded['signal_meta']['pressure']
            assert pressure_meta['swing'] == 0 and pressure_meta['rest'] == [0] * 4
            assert loaded['context']['contacts'] == []
            assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_trimming_prepared_signals_preserves_native_clocks_and_placement_limits():
    """Stored signals use anchor rows even when source clock placement is qualified or unavailable."""
    import json
    import numpy as np
    from label import episode as me, contacts as lc
    from prepare.signal_alignment import ALIGNED_ASSUMED, COARSE_CLOCK
    with tempfile.TemporaryDirectory() as directory:
        home = Path(directory)
        root = home / 'raw'
        root.mkdir()
        _clip(root / 'camera.mp4', 90)
        out = home / 'prepared'
        report = f.convert(root, 'ego_head', out, 'trim', 900)
        ep = out / report['episodes'][0]['episode_id']
        ctx = json.loads((ep / 'context.json').read_text())
        signals = f.Signals()
        arrays = {}
        for name, placement, dtype in (('pressure', None, np.float32),
                                        ('independent', ALIGNED_ASSUMED, np.int16),
                                        ('coarse', COARSE_CLOCK, np.float64)):
            values = np.zeros((90, 4), dtype=dtype)
            values[45:] = 1000
            arrays[name] = values
            signals.add(name, values, shape=[2, 2], source='controlled source ' + name)
            if placement:
                signals.meta[name]['aligned_by'] = placement
        f.write_signals(ep, ctx, signals)
        ctx['contacts'] = [{'id': 'obsolete', 'start_s': 2, 'end_s': 2.8, 'peak_s': 2.2}]
        for signal in ctx['signals']:
            signal.update(touch=True, rest=[1000] * 4, swing=1000, scale_note='full recording')
        native = np.arange(130, dtype=np.int64) * 100_000_000 + 1_000_000_000_000_000_000
        np.savez(ep / 'recorded_container_times.npz', independent=native)
        native_bytes = (ep / 'recorded_container_times.npz').read_bytes()
        ctx['recorded_container_times'] = {'file': 'recorded_container_times.npz', 'cameras': {},
                                           'note': 'Original independent source clock; no shared origin is declared.'}
        ctx.setdefault('source', {})['unused_signals'] = ['unplaced sensor (no shared clock)']
        (ep / 'context.json').write_text(json.dumps(ctx))
        trimmed = f.trim_episode(ep, 1.5)
        assert (ep / 'recorded_container_times.npz').read_bytes() == native_bytes
        assert trimmed['recorded_container_times'] == ctx['recorded_container_times']
        assert trimmed['source']['unused_signals'] == ctx['source']['unused_signals']
        assert 'contacts' not in trimmed
        with np.load(ep / 'signals.npz') as stored:
            for signal in trimmed['signals']:
                actual = stored[signal['key']]
                assert actual.dtype == arrays[signal['name']].dtype
                assert np.array_equal(actual, arrays[signal['name']][:45])
                assert signal['shape'] == [2, 2]
                assert signal.get('aligned_by') == next(s.get('aligned_by') for s in ctx['signals']
                                                         if s['name'] == signal['name'])
                assert not {'touch', 'rest', 'swing', 'scale_note'} & signal.keys()
        assert not lc.of_episode(me.load(ep))


def test_camera_words_are_matched_whole_so_a_laptop_camera_is_not_the_top_camera():
    """scene_rank matched words inside words: laptop_cam ranked as a top camera and took the scene slot from a front
    camera, and every name containing cam ranked 8th. The mount and fixed words matched any word they began, so
    handle_cam was a hand camera."""
    views, _ = f.assign_views(["laptop_cam", "front_cam"], "teleop_arms")
    assert views["exo"] == "front_cam"
    assert f.scene_rank("laptop_cam") == f.scene_rank("camera_0") == f.SCENE_WORDS.index(("cam", "camera"))
    assert f.scene_rank("top_cam") == f.scene_rank("topcam") == 0 and f.scene_rank("realsense_d435") == 99
    assert not f.is_mount_named("handle_cam") and f.is_mount_named("wristcam") and f.is_mount_named("cam_left_wrist")
    # glued and camelCase camera words still split; a stereo camera's model name is still a fixed camera
    assert f.side_of("leftCam") == f.side_of("leftcam") == "left" and f.mounted_side("zedx_left") is None
    assert f.word_tokens("RGBCamera2") == ["rgb", "camera", "2"]
    # an episode's uuid is one id, never letters that read as ee
    assert not f.is_mount_named("episode_e73c0f86-4739-42cd-81b2-3a7229fe71ee")


def test_a_joint_state_topic_that_says_action_inside_a_word_is_a_state_not_a_command():
    """ACTION_TOPIC matched inside words, so /interaction_arm/joint_states was read as a command and its arm lost from
    the state. Command words now match whole, as every other name word does (_names_word)."""
    import numpy as np
    arm = {"pos": np.zeros((5, 7)), "t": np.arange(5) / 10.0, "names": None}
    streams = {"/interaction_arm/joint_states": arm, "/leader/joint_states": dict(arm)}
    assert f.arm_streams(streams, False) == {"only": "/interaction_arm/joint_states"}
    assert f.arm_streams(streams, True) == {"only": "/leader/joint_states"}
    assert not f.names_action("extreme_exposure_fraction") and f.names_action("action.arm") and f.names_action("/cmd_vel")
    assert f.names_text("/task/subtask") and not f.names_text("/multitasking_status")
    assert f.names_depth("/camera/aligned_depth_to_color/image_raw") and not f.names_depth("/depthai/rgb/image")
    assert f.names_joint("panda_joint1") and f.names_joint("arm_j2") and not f.names_joint("obj1")
    assert f.names_gripper("left_finger_joint") and not f.names_gripper("system_fingerprint")


# ---------------------------------------------------------------- the words of names
# The words of camera, topic and field names (prepare/formats.py word_tokens) and every matcher that reads them.
#
# Main matched a word anywhere inside a name, so laptop_cam ranked as a top camera and /interaction_arm/joint_states
# read as a command. Matching whole words fixed that, but at first it also stopped reading names whose words are
# glued (leftwrist, jointcmd, observation.images.depthmap) and started reading letters cut off digits (l515 as left,
# cam_3ee4f as an end effector). These tests hold the rule that settles both, and compare it with main on real names.
import json
import time
from pathlib import Path

import pytest


MAIN_BEFORE_WHOLE_WORDS = "c916262"     # main before the whole-word matchers (PR 60)
# main's reading of every corpus name by every matcher below, written once from main's prepare/formats.py at that
# commit by tests/fixtures/make_name_readings.py, so the comparison needs no git history (CI checks out one commit)
MAIN_READINGS = Path(__file__).resolve().parent / "fixtures" / f"name_readings_{MAIN_BEFORE_WHOLE_WORDS}.json"

# every camera, topic and field name of the LeRobot datasets in robot-data-audit/data/raw, the subgoal_ab slice's
# context.json and sources.json, the test fixtures, and the review of PR 61
NAME_CORPUS = """
    /action /arm/command /arm/jointcommand /cam_front/image/compressed /cam_wrist/video /camera/depth/image_raw
    /chunks_size /codebase_version /data_path /follower/cmdvel /fps /head/video /interaction_arm/joint_states
    /joint_states /leaderarm/joint_states /left_arm/joint_states /right_arm/joint_states /robot/arm_command
    /robot_type /task /task/subtask /top-depth /video_path IPEC-COMMUNITY/FastUMI_100k_lerobot __index_level_0__
    _rig access_descriptor_digest access_field_id access_kind action action.arm action0 actionChunk action_semantics
    actions adapter adapter_commit adds_beyond_video advancing agentview_image allenai/MolmoAct2-BimanualYAM-Dataset
    alternative annotation_subtasks annotation_tables annotation_unresolved arm arm_cmd_left arm_j2
    audit_ego_rgb.json audit_franka.json audit_optical_handoff.json audit_umi_rgb.json av1 available_modes
    base_0_rgb base_s bi_yam_follower both c916262 cam_3ee4f cam_high cam_l cam_left_wrist cam_low cam_r cam_r1
    cam_top camera.overhead camera:extra3 camera:extra4 camera_key camera_l515 camera_labels camera_mounting
    camera_views camera_wrist_right cameras capabilities channel channels chunks_size claim claim_type claims
    clock_mapping cmd2 cmd_vel cmdvel codebase_version codec column column_dtypes columns command commandedPose
    completed_at_s completion component_names component_units confidence contribution
    controlled/data/chunk-000/episode_000904.parquet controlled_instruction controlled_recording count counter
    d360_1_compressed data/chunk_index data/file_index data_files_size_in_mb data_path data_source dataset
    dataset_from_index dataset_to_index depth depth0 depth:242abc18100117cd depth_image depthcam depthimg desc
    description descriptor detail dtype dual_arm/Put_Food_into_Electric_Oven duration_s ee_pose eef_pose_cmd eefcam
    ego_head egocam eight_tasks_all_done end_s episode episode_001283.json
    episode_0b3c8daeaee44aafbdd48e9596866759.json episode_327f2ad9-a689-4845-b3c4-8aa0dbdb24e7.json
    episode_Steam_Rice_20250721_008_000015.json episode_dual_arm__Add_Rice_to_Rice_Cooker__000030.json
    episode_dual_arm__Put_Food_into_Electric_Oven__000039 episode_dual_arm__Put_Food_into_Electric_Oven__000086
    episode_dual_arm__Put_Food_into_Electric_Oven__000087 episode_habit_007221.json episode_id episode_index
    episode_length_meta episode_raw_350766_seg_350811.json episode_waveform_sound_probe.json episodes.jsonl
    event_labels evidence evidence_inspection exo exterior_image_1_left extra1 extra2 extra3 extra4 failure fastumi
    features field field_id fields file findings float32 foxglove.CompressedVideo fps frame_index frames
    frames_on_grid front_camera frontal_cam fsr12 goal_finished_while_robot_waits goal_reached_at_s
    goal_reached_then_undone grip_width gripper gripper_pos gripper_range gripper_value gripperpos gripperwidth
    handcam handeye handheld_gripper has_audio head head_camera head_left headline height high_level_instruction
    human_role_subtask_index human_subtasks.jsonl id idle image_response_change image_top images index info
    input_key inspect_s inspections instruction instruction_key instruction_note int64 interaction interpretation
    issues j1 joint_cmd jointcmd jointpos joints json key kind known l515 label labels laptop laptop_cam left left0
    left_gripper left_gripper.pos left_joint_0.pos left_joint_1.pos left_joint_2.pos left_joint_3.pos
    left_joint_4.pos left_joint_5.pos left_jointpos left_pitch left_roll left_tactile_left left_tactile_right
    left_wrist_0_rgb left_x left_y left_yaw left_z leftgripper lefthand leftimage leftrgb leftwrist length
    limitations low_level_instruction low_level_task_index low_level_tasks max mean median_stored medium
    meta/episodes/chunk_index meta/episodes/file_index metadata_limit min mode molmo motors mpeg4
    my_msgs/msg/StampedString n_frames n_state_frames name names next_observation notes numeric observation
    observation.controlled_state observation.images.cam_high_depth observation.images.camera_rgb_image
    observation.images.depthmap observation.images.head_right observation.images.laptop observation.images.left
    observation.images.left_camera_rgb_image observation.images.right observation.images.right_camera_rgb_image
    observation.images.top observation.state observations observations/images observations/images/cam_high operation
    outcome overhead_cam packed paired_camera panda_finger_joint1 panda_joint1 percentiles_stored pitch pixels
    prepare.fastumi prepare.molmo preview_rows producer profile progress provenance pts q01 q10 q50 q90 q99 q_target
    r1_head_camera r1pro_wrist raw_t0 raw_times reader_issues realsense realsense_compressed realsense_infra1_rect
    recorded_evidence recorded_metadata recorded_uploader_notes recovered regions relationship relative repeat_last
    represented_source_members reviewed rgb rgbd_depth rgbleft rice_cooker_lid_beyond_instruction right
    right_gripper right_gripper.pos right_joint_0.pos right_joint_1.pos right_joint_2.pos right_joint_3.pos
    right_joint_4.pos right_joint_5.pos right_pitch right_roll right_tactile_left right_tactile_right right_x
    right_y right_yaw right_z rightarm righthand rightwrist robot0_eye_in_hand_image robot_type roi
    roi_valid_fraction role roll row row_end row_offset row_start rows scale_m scope second_filter_after_goal
    selected_rows sensor_evidence sensor_id sensor_msgs/msg/CompressedImage sensor_msgs/msg/JointState sensors
    series series_id session_with_an_unfinished_task setpoint1 shape shoulder_pan sid side source source_current
    source_frame source_frames source_recording source_shape source_time_s splits start_s state state_dict
    state_identities state_kind states status std std_msgs/String stream_checks sub_episode_idx subtasks.jsonl
    success success_then_undone t0 t_s table_key tables tactile_0 target targetPos targetpos task task_completed
    task_index task_label task_status tasks tasks.jsonl teleop/cmd teleop_arms teleoperator terminal thirdperson
    time_s times times_s timestamp timing_reason top_camera top_rgb topcam total_chunks total_episodes total_frames
    total_pixels total_rows_in_window total_tasks total_videos train unavailable_rows unclear
    unclear_but_labels_reach_one undone_at_s unit unit_name units unshown1 unshown_cameras unspecified
    uploader_annotation uploader_notes v2.1 v3.0 valid_fraction valid_pixels value values version video
    video.channels video.codec video.fps video.height video.is_depth_map video.pix_fmt video.width
    video_files_size_in_mb video_path view what why width wrist_left wristflex wristview x y yaw yuv420p z
    zed2i_left zedmini zedxm
""".split()


def test_a_glued_run_splits_only_into_known_words_and_short_words_count_only_alone():
    # a run of letters fully covered by known words is those words; any other run stays one word
    assert f.word_tokens("leftwrist") == ["left", "wrist"] and f.word_tokens("jointcmd") == ["joint", "cmd"]
    assert f.word_tokens("observation.images.depthmap") == ["observation", "images", "depth", "map"]
    assert f.word_tokens("laptop_cam") == ["laptop", "cam"] and f.word_tokens("interaction") == ["interaction"]
    assert f.word_tokens("backstop") == ["backstop"]    # backs + top would need a plural before another word
    assert f.word_tokens("gripper") == ["gripper"]      # a known word stays whole, never grip + per
    # digits are their own pieces; a one or two letter word counts only when it stood alone
    assert f.word_tokens("l515") == ["515"] and f.word_tokens("cam_3ee4f") == ["cam", "3", "4"]
    assert f.word_tokens("cam_l") == ["cam", "l"] and f.word_tokens("imageL") == ["image", "l"]
    assert f.word_tokens("ee_pose") == ["ee", "pose"]
    assert f.word_tokens("episode_e73c0f86-4739-eef1-81b2-3a7229fe71ee") == [
        "episode", "e73c0f864739eef181b23a7229fe71ee"]    # a uuid is one id, its eef1 group not eef


@pytest.mark.parametrize("name, side, mount", [
    ("leftwrist", "left", True), ("rightwrist", "right", True), ("lefthand", "left", True),
    ("righthand", "right", True), ("leftgripper", "left", True), ("rightarm", "right", True),
    ("leftimage", "left", False), ("leftrgb", "left", False), ("rgbleft", "left", False), ("handeye", None, True),
    ("wristview", None, True), ("l515", None, False), ("camera_l515", None, False), ("r1_head_camera", None, False),
    ("r1pro_wrist", None, True), ("cam_r1", None, False), ("cam_3ee4f", None, False), ("cam_l", "left", False),
    ("left0", "left", False), ("handle_cam", None, False)])
def test_camera_sides_and_mounts_read_glued_words_and_never_letters_cut_off_digits(name, side, mount):
    assert f.side_of(name) == side and f.is_mount_named(name) is mount


def test_command_depth_joint_and_gripper_names_read_glued_words():
    for name in ("/leaderarm/joint_states", "jointcmd", "/arm/jointcommand", "targetpos", "cmdvel", "teleoperator"):
        assert f.names_action(name), name
    assert not f.names_action("/interaction_arm/joint_states") and not f.names_action("valid_fraction")
    assert f.names_depth("observation.images.depthmap") and f.names_depth("depthimg")
    assert not f.names_depth("lerobot_v21_bimanual_7dof_nodepth") and not f.names_depth("/depthai/rgb/image")
    assert all(f.names_joint(n) for n in ("jointpos", "wristflex", "shoulderpan", "arm_j2", "j_3", "panda_joint1"))
    assert not f.names_joint("jointly") and not f.names_joint("obj1")
    assert f.names_gripper("gripperpos") and f.names_gripper("gripperwidth") and not f.names_gripper("fingerprint")
    assert f.scene_rank("laptop_cam") == f.SCENE_WORDS.index(("cam", "camera")) and f.scene_rank("frontal_cam") == 5
    assert f.mounted_side("zedmini_left") is None and f.mounted_side("thirdperson_left") is None
    # a state value's words split glued words the same way, so a velocity is never read as a joint position
    assert f.state_words("left_jointvel") == ["left", "joint", "vel"]
    assert f.state_words("eefPosX_m") == ["eef", "pos", "x"]


def name_matchers(new):
    """{matcher: this branch's reading} for every place a name's words are matched. The fixture holds main's reading by
    each (tests/fixtures/make_name_readings.py main_matchers): main matched some of them with its own patterns
    (ACTION_TOPIC, DEPTH_TOPIC, the joint and gripper patterns, TEXT_TOPIC and the patterns written inline at their
    call sites), which this branch reads through word_tokens."""
    return {
        "side_of": new.side_of,
        "recorded_side": lambda n: sorted(filter(None, [new.recorded_state_identity(n)["side"]])),
        "is_mount_named": new.is_mount_named,
        "mounted_side": new.mounted_side,
        "scene_rank": new.scene_rank,
        "action": new.names_action,
        "depth": new.names_depth,
        "joint": new.names_joint,
        "gripper": new.names_gripper,
        "text": new.names_text,
        "instruction_task": lambda s: new._names_word(s, ("instruction", "task")),
        "disparity": lambda s: new._names_word(s, ("disparity", "disparities", "inverse")),
        "has_side": lambda s: new.side_of(s) is not None,
        "arm_topic": lambda s: new._names_word(s, ("arm",)),
        "ee_topic": lambda s: new._names_word(s, ("ee", "gripper")),
        "frame_times": new.says_frame_times,
        "command": lambda s: new._names_word(s, new.COMMAND_WORDS),
        "touch": new.names_touch,
        "sensing": new.is_sensing,
        "not_rgb": new.not_rgb,
        "camera_named": new.camera_named,
        "state_words": new.state_words,
    }


# Every reading on the corpus where this branch and main differ, each one where main was wrong.
# Main matched a word inside a longer word (interaction is not action, laptop not top, overhead not head, handoff not
# hand, a subtask is not the task, a fraction not an action).
IN_A_LONGER_WORD = {
    ('action', '/interaction_arm/joint_states'): (True, False),
    ('action', 'interaction'): (True, False),
    ('action', 'roi_valid_fraction'): (True, False),
    ('action', 'valid_fraction'): (True, False),
    ('instruction_task', 'annotation_subtasks'): (True, False),
    ('instruction_task', 'human_role_subtask_index'): (True, False),
    ('instruction_task', 'human_subtasks.jsonl'): (True, False),
    ('instruction_task', 'subtasks.jsonl'): (True, False),
    ('is_mount_named', 'audit_optical_handoff.json'): (True, False),
    ('scene_rank', 'camera.overhead'): (2, 3),
    ('scene_rank', 'headline'): (2, 99),
    ('scene_rank', 'laptop'): (0, 99),
    ('scene_rank', 'laptop_cam'): (0, 8),
    ('scene_rank', 'observation.images.laptop'): (0, 99),
    ('scene_rank', 'overhead_cam'): (2, 3),
}
# Main's call site looked only for the words left and right, missing a side letter standing alone that main's own
# side_of read (cam_l is left).
A_SIDE_LETTER_ALONE = {
    ('has_side', 'cam_l'): (False, True),
    ('has_side', 'cam_r'): (False, True),
}
# Main missed known words glued together (leftwrist, jointcmd, depthmap), and a plural (teleop_arms names arms).
GLUED_WORDS = {
    ('arm_topic', '/leaderarm/joint_states'): (False, True),
    ('arm_topic', 'rightarm'): (False, True),
    ('arm_topic', 'teleop_arms'): (False, True),
    ('command', '/arm/jointcommand'): (False, True),
    ('command', '/follower/cmdvel'): (False, True),
    ('command', 'cmdvel'): (False, True),
    ('command', 'jointcmd'): (False, True),
    ('command', 'targetpos'): (False, True),
    ('ee_topic', 'gripperpos'): (False, True),
    ('ee_topic', 'gripperwidth'): (False, True),
    ('ee_topic', 'leftgripper'): (False, True),
    ('is_mount_named', '/leaderarm/joint_states'): (False, True),
    ('is_mount_named', 'leftgripper'): (False, True),
    ('is_mount_named', 'lefthand'): (False, True),
    ('is_mount_named', 'leftwrist'): (False, True),
    ('is_mount_named', 'rightarm'): (False, True),
    ('is_mount_named', 'righthand'): (False, True),
    ('is_mount_named', 'rightwrist'): (False, True),
    ('mounted_side', 'rgbleft'): (None, 'left'),
    ('not_rgb', 'depthcam'): (False, True),
    ('not_rgb', 'depthimg'): (False, True),
    ('not_rgb', 'observation.images.depthmap'): (False, True),
    ('recorded_side', 'rgbleft'): ([], ['left']),
    ('side_of', 'rgbleft'): (None, 'left'),
    ('state_words', '/arm/jointcommand'): (['arm', 'jointcommand'], ['arm', 'joint', 'command']),
    ('state_words', '/follower/cmdvel'): (['follower', 'cmdvel'], ['follower', 'cmd', 'vel']),
    ('state_words', '/leaderarm/joint_states'): (['leaderarm', 'joint', 'states'],
                                                 ['leader', 'arm', 'joint', 'states']),
    ('state_words', 'cmdvel'): (['cmdvel'], ['cmd', 'vel']),
    ('state_words', 'depthcam'): (['depthcam'], ['depth', 'cam']),
    ('state_words', 'depthimg'): (['depthimg'], ['depth', 'img']),
    ('state_words', 'eefcam'): (['eefcam'], ['eef', 'cam']),
    ('state_words', 'egocam'): (['egocam'], ['ego', 'cam']),
    ('state_words', 'gripperpos'): (['gripperpos'], ['gripper', 'pos']),
    ('state_words', 'gripperwidth'): (['gripperwidth'], ['gripper', 'width']),
    ('state_words', 'handcam'): (['handcam'], ['hand', 'cam']),
    ('state_words', 'handeye'): (['handeye'], ['hand', 'eye']),
    ('state_words', 'jointcmd'): (['jointcmd'], ['joint', 'cmd']),
    ('state_words', 'jointpos'): (['jointpos'], ['joint', 'pos']),
    ('state_words', 'left_jointpos'): (['left', 'jointpos'], ['left', 'joint', 'pos']),
    ('state_words', 'leftgripper'): (['leftgripper'], ['left', 'gripper']),
    ('state_words', 'lefthand'): (['lefthand'], ['left', 'hand']),
    ('state_words', 'leftimage'): (['leftimage'], ['left', 'image']),
    ('state_words', 'leftrgb'): (['leftrgb'], ['left', 'rgb']),
    ('state_words', 'leftwrist'): (['leftwrist'], ['left', 'wrist']),
    ('state_words', 'observation.images.depthmap'): (['observation', 'images', 'depthmap'],
                                                     ['observation', 'images', 'depth', 'map']),
    ('state_words', 'rgbleft'): (['rgbleft'], ['rgb', 'left']),
    ('state_words', 'rightarm'): (['rightarm'], ['right', 'arm']),
    ('state_words', 'righthand'): (['righthand'], ['right', 'hand']),
    ('state_words', 'rightwrist'): (['rightwrist'], ['right', 'wrist']),
    ('state_words', 'targetpos'): (['targetpos'], ['target', 'pos']),
    ('state_words', 'thirdperson'): (['thirdperson'], ['third', 'person']),
    ('state_words', 'topcam'): (['topcam'], ['top', 'cam']),
    ('state_words', 'wristflex'): (['wristflex'], ['wrist', 'flex']),
    ('state_words', 'wristview'): (['wristview'], ['wrist', 'view']),
    ('state_words', 'zedmini'): (['zedmini'], ['zed', 'mini']),
}


def test_on_real_names_the_matchers_differ_from_main_only_where_main_was_wrong():
    main = json.loads(MAIN_READINGS.read_text())
    readers = name_matchers(f)
    assert main["commit"] == MAIN_BEFORE_WHOLE_WORDS
    assert sorted(main["readings"]) == sorted(readers) and all(
        sorted(r) == sorted(set(NAME_CORPUS)) for r in main["readings"].values()), (
        "the corpus or the matchers changed: rerun python tests/fixtures/make_name_readings.py")
    got = {}
    for m, read in readers.items():
        for name in NAME_CORPUS:
            if main["readings"][m][name] != read(name):
                got[(m, name)] = (main["readings"][m][name], read(name))
    assert got == {**IN_A_LONGER_WORD, **A_SIDE_LETTER_ALONE, **GLUED_WORDS}


def test_two_letter_words_never_split_out_of_a_glued_run():
    # ts, ir and the axes rx, ry, rz are words only standing alone: posts is not pos and ts, rgbir not rgb and ir
    assert f.word_tokens("posts") == ["posts"] and f.word_tokens("rgbir") == ["rgbir"]
    assert f.word_tokens("toprx") == ["toprx"] and not f.says_frame_times("posts")
    assert f.word_tokens("pos_ts") == ["pos", "ts"] and f.word_tokens("cam_ir") == ["cam", "ir"]


def test_a_frame_times_file_is_any_word_beginning_time_or_stamp():
    # frame_times keeps a file only when its numbers fit the video, so the name test is wide: a word that begins time
    # or stamp, inside a longer word too (StampedString, timeline), never one that only contains it (lifetime)
    for stem in ("exo_cam-rgb-timestamp", "timesteps", "StampedString", "timeline", "frame_times", "stamps_ns"):
        assert f.says_frame_times(stem), stem
    for stem in ("lifetime", "untimed", "postmark", "exo_cam-rgb"):
        assert not f.says_frame_times(stem), stem


def test_a_long_glued_run_is_split_in_time_proportional_to_its_length():
    # trying every split took 22s on a run of 3000 cams; each piece is at most the longest known word (and its plural)
    for run in ("cam" * 3000, "cam" * 3000 + "q", "x" * 9000, "leftwrist" * 1000):
        f._GLUED.pop(run, None)
        start = time.perf_counter()
        f.glued_words(run)
        assert time.perf_counter() - start < 1.0, run[:12]
        f._GLUED.pop(run, None)
    assert f.glued_words("cam" * 3000) == ("cam",) * 3000
    assert f.glued_words("cam" * 3000 + "q") == ("cam" * 3000 + "q",)
    assert f.glued_words("leftwrist" * 1000) == ("left", "wrist") * 1000
    longest = max(sorted(f.name_vocabulary()), key=len)
    assert f.glued_words("left" + longest + "s") == ("left", longest + "s")   # the longest word, plural, last


@pytest.mark.parametrize("name", ["handheld", "Handheld", "HandHeld", "hand_held", "handheld_left", "HandheldCam",
                                  "observation.images.handheld", "handhelds", "handheldcam"])
def test_a_handheld_camera_is_mounted_however_its_name_is_written(name):
    # 7113ecf read handheld as one word that was no mount, so a handheld camera stopped reading as the gripper's camera
    # while HandHeld (hand and held) still did; a handheld camera is held in the hand, so it is mounted
    assert f.is_mount_named(name)
    assert f.mounted_side("handheld_left") == "left"


def test_an_episode_with_data_but_no_video_is_named_through_a_linked_root():
    """inside() gives resolved paths while a dataset's root stays as the caller named it, so the two differ when the
    upload's path holds a link: Modal mounts its jobs volume at /data/jobs, a link to /__modal/volumes/<id>. Naming a
    packed v3 episode whose data file came and whose video did not (a part of lerobot/droid_1.0.1) then raised
    "is not in the subpath of" as the uploader's error."""
    camera = 'observation.images.cam_high'
    with tempfile.TemporaryDirectory() as t:
        real = Path(t) / 'volume'
        _episode_row_upload(real / 'J' / 'upload', 'v3', {f'videos/{camera}/file_index': 1})
        (Path(t) / 'jobs').symlink_to(real)
        up = Path(t) / 'jobs' / 'J' / 'upload'
        rep = f.convert(up, 'teleop_arms', up.parent / 'episodes', 'ds', 1e6)
        named = [m for m in rep['missing'] if 'data file but no video' in m]
        assert len(named) == 1 and 'data/chunk-000/file-000.parquet' in named[0], rep['missing']
        assert len(rep['episodes']) == 1
