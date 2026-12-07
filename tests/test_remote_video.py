"""label/remote_video.py: a remote stand-in is read only with ARGUS_REMOTE_VIDEO=on; off, every reader sees the path."""
import json
from types import SimpleNamespace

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


def _http_500():
    import av
    return av.error.HTTPServerError(-1482175992, "Server returned 5XX Server Error reply")


def _http_404():
    import av
    return av.error.HTTPNotFoundError(-1482175736, "Server returned 404 Not Found")


def _cut_short():
    import av
    return av.error.EOFError(-541478725, "End of file")


def _invalid_data():
    import av
    return av.error.InvalidDataError(-1094995529, "Invalid data found when processing input")


class _Container:
    """A PyAV container stub whose decode raises err."""

    def __init__(self, err):
        self.err = err
        stream = SimpleNamespace(codec_context=SimpleNamespace(), time_base=None)
        self.streams = SimpleNamespace(video=[stream])

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def seek(self, *a, **kw):
        pass

    def decode(self, s):
        raise self.err


def _stub_av(monkeypatch, err, at_open):
    import av
    from prepare import display

    def fake_open(loc, **kw):
        if at_open:
            raise err
        return _Container(err)
    monkeypatch.setattr(display, "geometry", lambda p: {})
    monkeypatch.setattr(av, "open", fake_open)


@pytest.mark.parametrize("at_open", [True, False])
@pytest.mark.parametrize("err", [_http_500, _http_404, _cut_short])
def test_remote_read_failure_is_a_read_error_not_a_decode_fault(tmp_path, on, monkeypatch, at_open, err):
    from label import episode
    from label import frames as mf
    _stub_av(monkeypatch, err(), at_open)
    with pytest.raises(remote_video.ReadError) as got:
        mf.extract_frames(stand_in(tmp_path / "exo.mp4"), 0.0, 3, [0], pts=[0, 1, 2])
    assert isinstance(got.value, OSError) and not episode._decode_error(got.value)


def test_local_file_errors_stay_decode_faults(tmp_path, monkeypatch):
    from label import episode
    from label import frames as mf
    monkeypatch.delenv(remote_video.ENV, raising=False)
    p = tmp_path / "exo.mp4"
    p.write_bytes(b"\x00")
    for err in (_cut_short(), _invalid_data()):
        _stub_av(monkeypatch, err, at_open=False)
        with pytest.raises(type(err)) as got:
            mf.extract_frames(p, 0.0, 3, [0], pts=[0, 1, 2])
        assert episode._decode_error(got.value)


def test_remote_data_that_does_not_decode_stays_a_decode_fault(tmp_path, on, monkeypatch):
    from label import episode
    from label import frames as mf
    _stub_av(monkeypatch, _invalid_data(), at_open=False)
    with pytest.raises(Exception) as got:
        mf.extract_frames(stand_in(tmp_path / "exo.mp4"), 0.0, 3, [0], pts=[0, 1, 2])
    assert not isinstance(got.value, remote_video.ReadError) and episode._decode_error(got.value)


def _one_camera(p):
    return {"sources": {"exo": {"packed": str(p), "base_s": 0.0, "n_frames": 3}}, "kmap": {}, "times": None,
            "context": {}}


def test_decode_view_raises_a_remote_read_failure(tmp_path, monkeypatch):
    from label import episode
    from label import frames as mf

    def fail(*a, **kw):
        raise remote_video.ReadError("reading the remote recording failed: HTTPServerError")
    monkeypatch.setattr(episode, "ep_fps", lambda ep: 30.0)
    monkeypatch.setattr(mf, "extract_frames", fail)
    failed = set()
    with pytest.raises(remote_video.ReadError):
        episode._decode_view(_one_camera(tmp_path / "exo.mp4"), "exo", [0, 1, 2], failed=failed)
    assert not failed


def test_decode_view_drops_only_the_frames_a_decode_fault_hits(tmp_path, monkeypatch):
    from label import episode
    from label import frames as mf

    def corrupt_at_1(packed, base_s, n, js, **kw):
        if 1 in js:
            raise _invalid_data()
        return {j: f"frame {j}" for j in js}
    monkeypatch.setattr(episode, "ep_fps", lambda ep: 30.0)
    monkeypatch.setattr(mf, "extract_frames", corrupt_at_1)
    failed = set()
    got = episode._decode_view(_one_camera(tmp_path / "exo.mp4"), "exo", [0, 1, 2], failed=failed)
    assert got == {0: "frame 0", 2: "frame 2"} and failed == {1}


def test_reconnects_on_any_5xx():
    assert "5xx" in remote_video.AV_OPTIONS["reconnect_on_http_error"].split(",")
