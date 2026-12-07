"""label/remote_video.py: a remote stand-in is read only with ARGUS_REMOTE_VIDEO=on; off, every reader sees the path."""
import json

import pytest

from label import content_identity, remote_video


def stand_in(path, url="https://store.example/proxy.mp4?sig=a", identity="media-1:1234"):
    path.write_text(json.dumps({"remote_video": 1, "url": url, "size": 1234, "identity": identity}))
    return path


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setenv(remote_video.ENV, "on")


def test_off_by_default_reads_the_path(tmp_path, monkeypatch):
    monkeypatch.delenv(remote_video.ENV, raising=False)
    p = stand_in(tmp_path / "exo.mp4")
    assert not remote_video.enabled()
    assert remote_video.read(p) is None
    assert remote_video.location(p) == str(p)
    assert remote_video.ffmpeg_input(p) == ["-i", str(p)]
    assert remote_video.identity(p) is None
    assert content_identity.identity(p)["size"] == p.stat().st_size      # the file's own bytes, as before


def test_on_reads_the_url_with_network_options(tmp_path, on):
    p = stand_in(tmp_path / "exo.mp4")
    assert remote_video.location(p) == "https://store.example/proxy.mp4?sig=a"
    args = remote_video.ffmpeg_input(p)
    assert args[-2:] == ["-i", "https://store.example/proxy.mp4?sig=a"] and "-reconnect" in args
    assert remote_video.av_options(str(p)) == {}


def test_identity_is_stable_across_presigns(tmp_path, on):
    a = content_identity.identity(stand_in(tmp_path / "a.mp4", url="https://s/x?sig=1"))
    b = content_identity.identity(stand_in(tmp_path / "b.mp4", url="https://s/x?sig=2"))
    c = content_identity.identity(stand_in(tmp_path / "c.mp4", identity="media-2:1234"))
    assert a["size"] == 1234 and a["sha256"] == b["sha256"] != c["sha256"]


@pytest.mark.parametrize("body", [b"\x00\x00\x00\x18ftypisom", b'{"remote_video": 1, "url": "file:///etc/passwd", "size": 1, "identity": "x"}',
                                  b'{"remote_video": 1, "url": "https://s/x"}', b'{"other": 1}', b"{not json"])
def test_anything_else_is_not_a_stand_in(tmp_path, on, body):
    p = tmp_path / "exo.mp4"
    p.write_bytes(body)
    assert remote_video.read(p) is None and remote_video.location(p) == str(p)


def test_open_video_opens_the_url(tmp_path, on, monkeypatch):
    import av
    from prepare import formats
    seen = {}
    monkeypatch.setattr(av, "open", lambda loc, **kw: seen.update(loc=loc, **kw) or "container")
    assert formats.open_video(stand_in(tmp_path / "exo.mp4")) == "container"
    assert seen["loc"].startswith("https://") and seen["format"] == formats.DEMUXER[".mp4"] and seen["options"]["reconnect"] == "1"


def _raise(err):
    def open_(*a, **kw):
        raise err
    return open_


@pytest.mark.parametrize("code", ["HTTPServerError", "HTTPTooManyRequestsError", "EOFError"])
def test_a_retryable_remote_read_failure_raises_read_error(tmp_path, on, monkeypatch, code):
    import av
    from label import episode, frames
    monkeypatch.setattr(av, "open", _raise(getattr(av.error, code)(-1, "x")))
    with pytest.raises(remote_video.ReadError) as got:
        frames.extract_frames(stand_in(tmp_path / "exo.mp4"), 0.0, 3, [0], pts=[0, 1, 2])
    assert not episode._decode_error(got.value)


@pytest.mark.parametrize("code", ["HTTPNotFoundError", "InvalidDataError"])
def test_other_errors_are_not_retried(tmp_path, on, monkeypatch, code):
    import av
    from label import frames
    monkeypatch.setattr(av, "open", _raise(getattr(av.error, code)(-1, "x")))
    with pytest.raises(getattr(av.error, code)):
        frames.extract_frames(stand_in(tmp_path / "exo.mp4"), 0.0, 3, [0], pts=[0, 1, 2])


def test_reconnects_on_the_retryable_statuses_only():
    assert remote_video.AV_OPTIONS["reconnect_on_http_error"] == "408,429,500,502,503,504"
