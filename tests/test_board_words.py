"""What a customer reads on an episode page: no empty camera tiles, step counts that add up to the steps, a step the
model left unclassified said in words, sensor lanes in plain words, the board titled Argus by Pantheon, a board that
does not name its model never naming it, and an empty scene said in words. The episode is the shape a label takes
when the model leaves fields out: one step with no arm and no contribution, no scene, no camera list."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from board import build as board_build
from test_board_sensors import _board, _episode
from test_board_serve import _get, _serve

JS = Path(__file__).with_name("board_words.js")
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def _words(page: Path, base: str, *extra: str) -> dict:
    r = subprocess.run([shutil.which("node"), str(JS), str(page), base, *extra], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr or r.stdout
    return json.loads(r.stdout)


def _served(tmp_path, monkeypatch):
    ep = _episode(tmp_path / "eps")
    board = _board(tmp_path, ep)
    board_build.build(board)
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / f"{ep.name}.mp4").write_bytes(b"\0" * 64)           # the main camera's clip, and no other
    return _serve(monkeypatch, board, clips)


def test_an_episode_page_says_what_it_shows_in_plain_words(tmp_path, monkeypatch):
    httpd, url = _served(tmp_path, monkeypatch)
    try:
        code, _, body = _get(url + "/")
        page = tmp_path / "page.html"
        page.write_bytes(body)
        w = _words(page, url + "/")
        off = _words(page, url + "/", "off")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert code == 200 and "<h1>Argus by Pantheon</h1>" in body.decode()
    right, left, sensors = w["right"], w["left"], w["sensors"]
    # the one step: counted once, so the chips add up to it, and its missing fields are words, not "?" or "-"
    assert '<span class="ds-total">1 step</span>' in right
    chips = [int(n) for n in re.findall(r'class="ds-chip [a-z]+">(\d+) ', right)]
    assert sum(chips) == 1 and '1 not classified</span>' in right
    feed = right[right.index('id="feed"'):]
    assert 'class="contrib none">not classified</span>' in feed
    assert not re.search(r'>\s*[?-]\s*<', feed), feed
    # the force sensor: what it is and when it is active, with none of the reader's own terms
    lane = re.search(r'fingertip force <span class="lane-sum">([^<]*)</span>', sensors).group(1)
    assert lane.startswith("1 value") and "Active 2 times, first from 2.0s to 3.0s." in lane, lane
    for jargon in ("undeclared", "away from rest", "bucket", "extrema", "drawn as their activity", "rises when active",
                   "falls when active"):
        assert jargon not in sensors, jargon
    # a scene with nothing in it says so in words
    assert "No objects listed" in left and ">empty<" not in left
    # the task header names the model on a board that names models, and never on one that does not
    assert "Task, as model assessed it" in right
    assert "Task, as Argus read it" in off["right"] and "as model assessed" not in off["right"]


def test_a_side_camera_whose_clip_is_missing_is_taken_off():
    """A label with no camera list makes the page guess the rig's usual cameras; the server, or a static site, answers
    404 for a camera with no clip, and the page takes that cell off instead of leaving an empty black tile."""
    r = subprocess.run([shutil.which("node"), str(JS), "--drop"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert not out["loading"] and not out["network"] and not out["main"]
    assert out["missing"] and out["left"] == ["cam-cell cam-exo"] and out["single"]


def test_the_caption_under_the_video_prints_no_bare_marks_for_missing_fields():
    r = subprocess.run([shutil.which("node"), str(JS), "--caption"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert not re.search(r'>\s*[?-]\s*<', out["html"]) and "vo-contrib" not in out["html"], out["html"]
    assert '>advancing</span>' in out["advancing"] and '>left</span>' in out["advancing"]


def test_a_sensor_lane_says_what_it_is_and_when_it_moves():
    r = subprocess.run([shutil.which("node"), str(JS), "--sensor"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["once"] == ("6 values (units not recorded), drawn as their overall activity. "
                           "Active once, from 10.9s to 17.2s."), out["once"]
    assert out["clipped"] == "1 value in N. This overview leaves out some peaks.", out["clipped"]
    # a loudness blip shorter than the 0.1s the title prints reads as one moment, not "from 8.2s to 8.2s"
    assert out["blip"] == "2 values (units not recorded). Active 2 times, first at 8.2s.", out["blip"]
