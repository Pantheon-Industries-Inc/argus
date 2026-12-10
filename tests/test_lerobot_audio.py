"""LeRobot audio features (dtype audio, huggingface/lerobot#2824) are read as sound lanes, and LeRobot's depth flag is
read under both of its names.

The fixtures are cut from real recordings: lerobot_audio_v3 is the first 10s of CarolinePascal/so101_audio (LeRobot
v3.0, Apache-2.0) with its front camera scaled down and its microphone file stream-copied; lerobot_audio_v21 is episode
0 of CarolinePascal/plug_socket_mixed (LeRobot v2.1, Apache-2.0) with camera 1 scaled down and its microphone file as
recorded. lerobot_depth_info.json is meta/info.json of CarolinePascal/depth_dataset_video_20260628_201813."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from prepare import formats as f

FIXTURES = Path(__file__).with_name("fixtures")


def _loudest_window_s(audio: Path) -> float:
    """The start, on the audio file's own clock, of its loudest 1/30s window, decoded by the ffmpeg CLI: an answer
    that does not come from the reader under test."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-f", "f32le", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    w = 48000 // 30
    m = len(x) // w
    return float(np.argmax((x[:m * w].reshape(m, w) ** 2).mean(1))) / 30


def _read(name: str, tmp: Path) -> tuple[dict, dict, dict]:
    root = tmp / "upload"
    shutil.copytree(FIXTURES / name, root)
    rep = f.convert(root, "teleop_arms", tmp / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1, rep
    ep = tmp / "eps" / rep["episodes"][0]["episode_id"]
    ctx = json.loads((ep / "context.json").read_text())
    with np.load(ep / "signals.npz") as z:
        arrays = {k: z[k] for k in z.files}
    return rep, ctx, arrays


def _audio_lane(name: str, key: str, lead_s: float, audio_rel: str):
    with tempfile.TemporaryDirectory() as t:
        rep, ctx, arrays = _read(name, Path(t))
        sig = {s["name"]: s for s in ctx.get("signals") or []}
        assert key in sig, f"no sound lane for {key}: {sorted(sig)}"
        s = sig[key]
        assert s["kind"] == "samples" and s["sample_rate"] == 48000.0, s
        assert s["names"] == ["root mean square", "peak"], s
        loud = arrays[s["key"]]
        assert loud.shape == (ctx["n_state_frames"], 2), loud.shape
        # the loudest frame of the lane is where the file's loudest moment falls on the episode's clock: the file's
        # time less the audio LeRobot recorded before frame 0 (start_time_s)
        event_s = _loudest_window_s(FIXTURES / name / audio_rel)
        assert abs(int(np.nanargmax(loud[:, 0])) - round((event_s - lead_s) * 30)) <= 1, \
            (int(np.nanargmax(loud[:, 0])), event_s)
        # the audio folder is read, so its file is not named among the files no reader opens
        assert not any("audio/" in m for m in rep["missing"]), rep["missing"]


def test_a_lerobot_v3_microphone_is_a_sound_lane_on_the_frames_it_was_heard():
    """so101_audio's microphone had been skipped: an upload with sound showed its cameras only, and the m4a was named
    as a file no reader opens. Its loudness is a lane marked as samples at 48kHz, and the loud moment at 9.8s of the
    file lands on frame 264, since LeRobot starts recording sound 1s (start_time_s) before frame 0."""
    _audio_lane("lerobot_audio_v3", "observation.audio.mic0", 1.0,
                "audio/observation.audio.mic0/chunk-000/file-000.m4a")


def test_a_lerobot_v21_microphone_per_episode_file_is_a_sound_lane():
    """plug_socket_mixed keeps one m4a per episode under info.json's audio_path, with no start_time_s: the plug
    seating at 12.27s of the file is frame 368."""
    _audio_lane("lerobot_audio_v21", "observation.audio.camera_1", 0.0,
                "audio/chunk-000/observation.audio.camera_1/episode_000000.m4a")


def test_an_audio_file_that_is_missing_is_named_not_dropped():
    """An audio feature whose file is not uploaded is named in the episode's left-out signals with why."""
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        root = tmp / "upload"
        shutil.copytree(FIXTURES / "lerobot_audio_v21", root)
        shutil.rmtree(root / "audio")
        rep = f.convert(root, "teleop_arms", tmp / "eps", "test", 900)
        assert not rep["failed"], rep
        ctx = json.loads((tmp / "eps" / rep["episodes"][0]["episode_id"] / "context.json").read_text())
        text = json.dumps(ctx)
        assert "observation.audio.camera_1" in text and "not in the upload" in text, text[:2000]


def test_lerobot_depth_flag_is_read_under_both_names():
    """LeRobot's depth format writes is_depth_map in a video feature's info; earlier exports wrote video.is_depth_map.
    Only the second was read, so a depth video whose name does not say depth was read as a colour camera."""
    feats = json.loads((FIXTURES / "lerobot_depth_info.json").read_text())["features"]
    assert "video.is_depth_map" not in feats["observation.images.top_depth"]["info"]
    assert f.lerobot_depth_flag(feats["observation.images.top_depth"])
    assert not f.lerobot_depth_flag(feats["observation.images.top"])
    assert f.lerobot_depth_flag({"info": {"video.is_depth_map": True}})


def test_a_depth_video_named_plainly_is_read_as_depth_from_its_flag():
    """read_root sorts a video whose info says is_depth_map into the depth cameras even when its name does not say
    depth, with the real depth dataset's metadata and the feature renamed."""
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        info = json.loads((FIXTURES / "lerobot_depth_info.json").read_text())
        info["features"]["observation.images.range"] = info["features"].pop("observation.images.top_depth")
        (root / "meta").mkdir()
        (root / "meta" / "info.json").write_text(json.dumps(info))
        r = f.read_root(root, "")
        assert r["depth_cams"] == ["observation.images.range"], r["depth_cams"]
        assert "observation.images.range" not in r["cams"], r["cams"]
