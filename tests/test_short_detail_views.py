"""A short request sends its first and last detail views at SHORT_DETAIL_MAX_W, a longer one at native size.

On 8s ALOHA episodes the two 640x2024 stacks of four cameras were about 3,100 image tokens per call, sent in the
annotation and in the first evidence selection round, the same as on a long episode (label/episode.py detail_max_w).
"""
import base64
import io

import av
import numpy as np
import pytest
from PIL import Image

from label import episode
from prepare import formats


def _video(path, n, fps=10, w=640, h=480):
    with av.open(str(path), "w") as dst:
        stream = dst.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for k in range(n):
            image = np.full((h, w, 3), (k * 3) % 256, np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)


def _episode(tmp_path, seconds, fps=10):
    n = int(seconds * fps)
    files, times = {}, {}
    for view in ("exo", "left"):
        _video(tmp_path / f"{view}.mp4", n, fps)
        files[view] = (view, tmp_path / f"{view}.mp4")
        times[view] = np.arange(n) / fps
    ep = tmp_path / "episode_a"
    formats.video_views_episode(ep, files, "teleop_arms", "probe", {}, real=times,
                                signals={"force": np.arange(n)[:, None].astype(float)})
    return ep


def _detail_views(request):
    parts, out = request["content"], {}
    for caption, image in zip(parts, parts[1:]):
        if caption.get("type") == "text" and caption["text"].startswith("=== detail view,") \
                and image.get("type") == "image_url":
            jpeg = base64.b64decode(image["image_url"]["url"].split(",", 1)[1])
            out[caption["text"].split(",")[1].strip()] = Image.open(io.BytesIO(jpeg)).size
    return out


@pytest.mark.parametrize("seconds, width, said", [
    (8, 448, "448x336 (the recording is 640x480)"),
    (20, 640, "the full 640x480")])
def test_first_and_last_views_are_capped_only_on_a_short_request(tmp_path, seconds, width, said):
    request = episode.build_request(_episode(tmp_path, seconds), cell_w=224)
    views = _detail_views(request)
    assert set(views) == {"first frame of the episode", "last frame of the episode"}
    for w, h in views.values():
        # two cameras stacked, each with a 26px name strip
        assert (w, h) == (width, 2 * (width * 480 // 640 + 26))
    assert f"repeated larger, at {said};" in request["prompt"]
    # the grids are untouched: every cell stays at the requested 224px
    assert request["cell"][0] == 224
