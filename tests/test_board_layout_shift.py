"""The board page keeps still while it loads and while the footage is scrubbed: its cumulative layout shift stays under
0.05 at desktop widths.

Every part of an episode fills in after the page appears: the episode list and the dataset's heading from the first
read, the episode's panels once it is drawn, and each video's size only once its metadata arrives. A part that takes
its size only when it fills in pushes everything under it down, and a person reading the board sees it jump (a review
of a ROS 2 upload measured 0.26 on a full-screen board at 1440px on 2026-12-09, and this test measured 0.19 to 0.39
before the page reserved each part's space, and 0.0003 to 0.0022 after). This test serves a teleop board of a scene camera and two wrist cameras
with real clips (board/serve.py), opens it in headless Chrome at 1280px to 1920px with a layout-shift observer
installed before the page's first byte, waits for the episode and its videos, then seeks the main video through the
clip as a person scrubbing does, and asks for a total shift under 0.05. Without Chrome or ffmpeg the test is skipped."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from board import clips
from test_board_serve import _output, _sensors, _serve
from test_layout_fits import _devtools, chrome

LIMIT = 0.05

OBSERVER = """window.__cls = 0; window.__shifts = [];
new PerformanceObserver(list => { for (const e of list.getEntries()) { if (e.hadRecentInput) continue;
  window.__cls += e.value;
  window.__shifts.push({value: e.value, at_ms: Math.round(e.startTime), sources: (e.sources || []).map(s => {
    const n = s.node, el = n && n.nodeType === 1 ? n : n && n.parentElement;
    const name = el ? el.tagName.toLowerCase() + (el.id ? '#' + el.id : '') + (el.className && typeof el.className === 'string'
      ? '.' + el.className.trim().split(/\\s+/).slice(0, 2).join('.') : '') : String(n && n.nodeName);
    return name + ' y ' + Math.round(s.previousRect.y) + '->' + Math.round(s.currentRect.y)
      + ' h ' + Math.round(s.previousRect.height) + '->' + Math.round(s.currentRect.height); })}); } })
  .observe({type: 'layout-shift', buffered: true});"""

READY = """(() => { const name = document.getElementById('current-ep');
  const vids = [...document.querySelectorAll('main video')].filter(v => v.getAttribute('src') || v.currentSrc);
  return !!(name && name.textContent.trim() && vids.length >= 3 && vids.every(v => v.readyState >= 1)); })()"""

SEEK = """(t => { const v = document.querySelector('main video'); if (!v) return false; v.muted = true; v.currentTime = t;
  return true; })"""


def _clip(path: Path, size: str, seconds: int = 10) -> None:
    subprocess.run([clips.find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30",
                    "-t", str(seconds), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags",
                    "+faststart", str(path)], check=True)


def teleop_board(tmp: Path, clip_dir: Path, scene_size: str = "640x360") -> Path:
    """A board of one bimanual teleop dataset, as a ROS 2 humanoid upload gives it: six episodes of a scene camera
    (SCENE_SIZE pixels) and two wrist cameras (640x480) with clips, recorded signals, a timeline, key events and issues."""
    board = tmp / "boards" / "b"
    scene, wrist = tmp / "scene.mp4", tmp / "wrist.mp4"
    _clip(scene, scene_size)
    _clip(wrist, "640x480")
    run = tmp / "runs" / "hiro" / "r1"
    (run / "out").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"run_id": "r1", "code": "abc1234", "kind": "full", "status": "done",
                                              "slice": str(tmp / "episodes" / "hiro")}))
    for i in range(6):
        ep = tmp / "episodes" / "hiro" / f"episode_{i:06d}"
        ep.mkdir(parents=True)
        (ep / "context.json").write_text(json.dumps({"dataset": "you/humanoid-logs", "profile": "teleop_arms",
                                                     "duration_s": 10.0}))
        _sensors(ep)
        out = _output(ep, "openai/gpt-6-astra", False)
        out["labels"]["timeline"] = [{"start_s": float(k), "end_s": float(k + 2), "arm": ("left", "right")[k % 2],
                                      "action": "grasp the shirt edge", "object": "black shirt",
                                      "contribution": "advancing", "progress": (k + 2) / 10} for k in range(0, 10, 2)]
        out["labels"]["key_events"] = [{"t_s": 1.0 + 2 * k, "label": f"gripper closes on edge {k + 1}",
                                        "kind": "processing_pass_complete", "outcome": "success"} for k in range(4)]
        out["config"].update(views=["exo", "left", "right"], cam_labels=["top", "left wrist", "right wrist"])
        for cam, src in (("exo", scene), ("left", wrist), ("right", wrist)):
            clip = clips.clip_path(clip_dir, ep.name, cam)
            clip.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, clip)
        (run / "out" / f"{ep.name}.json").write_text(json.dumps(out))
    board.mkdir(parents=True)
    (board / "manifest.json").write_text(json.dumps({"board": "humanoid logs", "datasets": [
        {"dataset": "hiro", "run": str(run), "episodes": str(tmp / "episodes" / "hiro")}]}))
    from board import build
    build.build(board)
    return board


def layout_shift(browser: str, url: str, width: int, height: int = 900, timeout: float = 60.0) -> dict:
    """{"cls", "shifts"}: the cumulative layout shift of URL at WIDTH x HEIGHT from its first byte, through its first
    episode and videos loading, and while the main video is sought to 2s, 4s, 6s and 8s with 0.8s between."""
    with tempfile.TemporaryDirectory() as profile:
        send, close = _devtools(browser, ["--headless=new", "--disable-gpu", "--no-sandbox", "--no-first-run",
                                          "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                                          "--hide-scrollbars", "--disable-extensions", "--autoplay-policy=no-user-gesture-required",
                                          f"--user-data-dir={profile}", f"--window-size={width},{height}",
                                          "about:blank"])
        try:
            deadline = time.monotonic() + timeout
            target = send("Target.createTarget", {"url": "about:blank"}, deadline=deadline)["targetId"]
            session = send("Target.attachToTarget", {"targetId": target, "flatten": True}, deadline=deadline)["sessionId"]
            send("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1,
                                                        "mobile": False}, session, deadline)
            send("Page.enable", {}, session, deadline)
            send("Page.addScriptToEvaluateOnNewDocument", {"source": OBSERVER}, session, deadline)
            send("Page.navigate", {"url": url}, session, deadline)

            def ev(expr: str):
                return send("Runtime.evaluate", {"expression": expr, "returnByValue": True}, session,
                            deadline)["result"].get("value")
            while not ev(READY):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"the episode and its videos did not load at {width}px")
                time.sleep(0.2)
            time.sleep(1.5)                       # the panels that fill in once the videos know their size
            for t in (2, 4, 6, 8):
                ev(f"{SEEK}({t})")
                time.sleep(0.8)
            return {"cls": ev("window.__cls"), "shifts": ev("window.__shifts")}
        finally:
            close()


# the scene camera at the shape of the panes' boxes (16:9), and at another (4:3) that the box letterboxes
@pytest.mark.skipif(not chrome() or not shutil.which("ffmpeg"), reason="Chrome or ffmpeg is not installed")
@pytest.mark.parametrize("width,scene", [(1280, "640x360"), (1440, "640x360"), (1920, "640x360"), (1440, "640x480")])
def test_board_does_not_move_while_it_loads_and_is_scrubbed(tmp_path, monkeypatch, width, scene):
    clip_dir = tmp_path / "clips"
    board = teleop_board(tmp_path, clip_dir, scene)
    httpd, url = _serve(monkeypatch, board, clip_dir)
    try:
        got = layout_shift(chrome(), url + "/", width)
    finally:
        httpd.shutdown()
        httpd.server_close()
    worst = sorted(got["shifts"], key=lambda s: -s["value"])[:6]
    assert got["cls"] < LIMIT, f"layout shift {got['cls']:.4f} at {width}px; largest: {json.dumps(worst, indent=1)}"


def test_a_board_of_one_dataset_draws_without_the_dataset_tabs():
    """A board that says it holds one dataset is drawn with the strip of dataset tabs already folded away
    (single-dataset), so the page does not move up when its episode list arrives; any other board keeps the strip."""
    from board import serve
    assert '<body class="single-dataset">' in serve.render_index("Argus", {"mode": "api", "datasets": 1})
    for n in (None, 2):
        assert '<body class="single-dataset">' not in serve.render_index("Argus", {"mode": "api", "datasets": n})
