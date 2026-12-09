"""The board plays a recording's microphone with its video: board/clips.py cuts each microphone's sound to the board
clock (audio/<mic>/<episode>.m4a, whose 0 is the main video's 0), board/sensors.py lists it, board/serve.py serves it
and board/static.py copies it into a static build.

The recording is tests/fixtures/lerobot_audio_v3, the first 10s of CarolinePascal/so101_audio (LeRobot v3.0,
Apache-2.0). Its loudest moment, a hand setting the cube down hard on the table at frame 264, is 9.80s into the audio
file, which starts 1s before the first frame. Where a cut puts that moment is measured by the ffmpeg CLI, not by the
code under test."""
from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from board import clips
from prepare import formats as f

FIXTURES = Path(__file__).with_name("fixtures")
MIC = "observation.audio.mic0"
EVENT_FILE_S = 9.80          # the loud moment on the audio file's own clock
LEAD_S = 1.0                 # the audio LeRobot records before frame 0 (the feature's start_time_s)

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="no ffmpeg")


def _prepared(tmp: Path) -> Path:
    root = tmp / "upload"
    shutil.copytree(FIXTURES / "lerobot_audio_v3", root)
    rep = f.convert(root, "teleop_arms", tmp / "eps", "test", 900)
    assert not rep["failed"] and len(rep["episodes"]) == 1, rep
    return tmp / "eps" / rep["episodes"][0]["episode_id"]


def _loudest_s(audio: Path) -> float:
    """The start of the loudest 1/30s window of a sound file, on its own clock, decoded by the ffmpeg CLI."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
                         capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    w = 48000 // 30
    m = len(x) // w
    return float(np.argmax((x[:m * w].reshape(m, w) ** 2).mean(1))) / 30


def _seconds(audio: Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(audio)],
                         capture_output=True, text=True, check=True).stdout
    return float(out)


def _cut(ep: Path, out_dir: Path) -> Path:
    jobs = clips.audio_jobs(ep, out_dir, False)
    assert len(jobs) == 1, jobs
    ffmpeg = clips.find_ffmpeg()
    for src, start, dur, out, tag in jobs:
        clips.cut_audio(src, start, dur, out, ffmpeg, tag)
    return clips.audio_clip(out_dir, ep.name, clips.audio_name(MIC))


def test_each_microphone_is_cut_so_its_sound_plays_at_the_videos_time(tmp_path):
    """The cut's loud moment is at the board time of the frame that shows it (frame 264, 8.80s): the file's time less
    the second recorded before frame 0. A cut that kept the file's own clock puts it at 9.80s, one that ignored the
    lead (start_time_s) at 10.80s, past the episode. The cut spans the whole episode, and a second run keeps it."""
    ep = _prepared(tmp_path)
    entry = json.loads((ep / "audio.json").read_text())[MIC]
    assert entry["offset_s"] == pytest.approx(LEAD_S) and entry["sample_rate"] == 48000.0, entry
    m4a = _cut(ep, tmp_path / "clips")
    assert abs(_loudest_s(m4a) - (EVENT_FILE_S - LEAD_S)) <= 1 / 30, _loudest_s(m4a)
    assert _seconds(m4a) == pytest.approx(10.0, abs=0.05)
    assert clips.audio_jobs(ep, tmp_path / "clips", False) == []
    assert clips.audio_clips(tmp_path / "clips", ep.name) == {clips.audio_name(MIC): m4a}


def test_a_sound_that_starts_after_the_clock_is_padded_and_a_moved_clock_moves_it(tmp_path):
    """A microphone that started 0.5s after frame 0 (offset -0.5s) is silent for that half second and its loud moment
    comes 0.5s later; a clock moved by a dropped camera (clock_zero_s 0.25s) moves it 0.25s earlier."""
    ep = _prepared(tmp_path)
    audio = json.loads((ep / "audio.json").read_text())
    audio[MIC]["offset_s"] = -0.5
    (ep / "audio.json").write_text(json.dumps(audio))
    ctx = json.loads((ep / "context.json").read_text())
    (ep / "context.json").write_text(json.dumps({**ctx, "duration_s": 11.0, "clock_zero_s": 0.25}))
    m4a = _cut(ep, tmp_path / "clips")
    assert abs(_loudest_s(m4a) - (EVENT_FILE_S + 0.5 - 0.25)) <= 1 / 30, _loudest_s(m4a)
    assert _seconds(m4a) == pytest.approx(11.0, abs=0.05)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(m4a), "-ac", "1", "-ar", "48000", "-t", "0.2",
                          "-f", "f32le", "-"], capture_output=True, stdin=subprocess.DEVNULL, check=True).stdout
    assert np.abs(np.frombuffer(raw, np.float32)).max() < 1e-3


def test_a_part_of_a_long_recording_plays_the_sound_of_its_own_seconds(tmp_path, monkeypatch):
    """A recording cut into parts (label/pieces.py) gives each part the sound of its own span: the second part starts
    at frame 150 (5.0s), so the loud moment is 3.80s into it."""
    from label import pieces, policy
    ep = _prepared(tmp_path)
    ctx = json.loads((ep / "context.json").read_text())
    ctx["annotation_policy"] = {**policy.resolve(ctx), "part_max_s": 6.0}
    (ep / "context.json").write_text(json.dumps(ctx))
    monkeypatch.setattr(pieces, "choose_cuts", lambda *args, **kw: [{"frame": 150}])
    parts = pieces.write_pieces(ep, tmp_path / "parts", overlap_s=0.0)
    assert len(parts) == 2
    second = parts[1]
    assert json.loads((second / "audio.json").read_text())[MIC]["offset_s"] == pytest.approx(LEAD_S + 5.0)
    m4a = _cut(second, tmp_path / "clips")
    assert abs(_loudest_s(m4a) - (EVENT_FILE_S - LEAD_S - 5.0)) <= 1 / 30, _loudest_s(m4a)


def test_the_board_lists_serves_and_publishes_the_sound(tmp_path, monkeypatch):
    """The sensors file names the microphone the page offers a switch for, api/audio serves its sound as audio/mp4 with
    byte ranges (a seek) and refuses a path out of the sound folder, and a static build copies it byte for byte."""
    from board import sensors, serve
    ep = _prepared(tmp_path)
    m4a = _cut(ep, tmp_path / "clips")
    doc = sensors.episode_doc(ep)
    assert doc["audio"] == {MIC: {"mic": clips.audio_name(MIC), "sample_rate": 48000.0}}
    assert sensors.summary(doc)["audio"] == [clips.audio_name(MIC)]

    import socketserver
    import threading
    monkeypatch.setattr(serve, "MP4_DIR", (tmp_path / "clips").resolve())
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), serve.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        req = urllib.request.Request(f"{base}/api/audio?id={ep.name}&mic={clips.audio_name(MIC)}",
                                     headers={"Range": "bytes=100-199"})
        with urllib.request.urlopen(req) as r:
            assert r.status == 206 and r.headers["Content-Type"] == "audio/mp4"
            assert r.read() == m4a.read_bytes()[100:200]
        for mic in ("..%2F..%2Fclips", "nothing"):
            with pytest.raises(urllib.error.HTTPError) as no:
                urllib.request.urlopen(f"{base}/api/audio?id={ep.name}&mic={mic}")
            assert no.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_a_static_build_carries_each_microphones_sound(tmp_path):
    """The static build lists the sound among the episode's media under audio_<mic> and copies it as it is, an m4a."""
    import argparse
    from board import build as board_build, static
    from test_board_sensors import _board, _episode
    ep = _episode(tmp_path / "eps", depth=False)
    board = _board(tmp_path, ep)
    board_build.build(board)
    clips_dir = tmp_path / "clips"
    sound = clips.audio_clip(clips_dir, "episode_000000", "mic0")
    sound.parent.mkdir(parents=True)
    sound.write_bytes(b"a sound clip")
    (e,) = static.plan(board / "qa", clips_dir)
    assert e["media"]["audio_mic0"]["audio"] and e["media"]["audio_mic0"]["rel"].endswith(".m4a")
    a = argparse.Namespace(board=board, qa=board / "qa", clips=clips_dir, compare=None, hands=None, keypoints=None,
                           out=tmp_path / "out", build_id="b1", force=False, public_base=None, title="Data Dashboard",
                           jobs=1, threads=1, limit_per_dataset=0, dataset=None)
    assert static.cmd_media(a) == 0
    rel = e["media"]["audio_mic0"]["rel"]
    assert (tmp_path / "out" / "media" / rel).read_bytes() == b"a sound clip"
    assert static.cmd_site(a) == 0
    (rec,) = json.loads((tmp_path / "out" / "b1" / "data" / "lists" / "mine.json").read_text())
    assert rec["_media"]["audio_mic0"] == rel and rel.startswith("v/audio_mic0/episode_000000.")
