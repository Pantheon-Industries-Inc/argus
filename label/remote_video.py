"""Reading a recording in place over HTTPS instead of from a local copy (ARGUS_REMOTE_VIDEO, off unless set to on).

A pipeline that keeps its recordings in object storage can write a small JSON file, a remote stand-in, under the camera's
own file name (exo.mp4, left_wrist.mp4, ...) instead of copying the video's bytes:

    {"remote_video": 1, "url": "https://...", "size": <bytes>, "identity": "<a stable name for the recording>"}

Discovery, camera naming and timestamp sidecar pairing see the file name and are unchanged. With ARGUS_REMOTE_VIDEO=on,
every reader of a source video opens location(path) instead of path: PyAV with av_options(), ffmpeg and ffprobe with the
URL as their input. content_identity records identity(path): the stand-in's own identity and size, never the URL, whose
signature can change each time it is issued, so a resume of the same recording is the same input.

With the flag off (the default) read() finds no stand-in, location() is the path itself and av_options() is empty, so
every reader behaves exactly as before."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os

ENV = "ARGUS_REMOTE_VIDEO"
KEY = "remote_video"
MAX_BYTES = 64 << 10
# ffmpeg's http options for a long read: reconnect on a dropped connection or a transient status (408, 429, 502, 503,
# 504). Never on 500, a generic server failure that may be a lasting bug: no fast reconnect loop on it; the unit fails
# instead (reading, ReadError) and its caller's capped, backed-off resume decides. 240 s I/O timeout
AV_OPTIONS = {"reconnect": "1", "reconnect_on_network_error": "1", "reconnect_on_http_error": "408,429,502,503,504",
              "reconnect_delay_max": "10", "timeout": "240000000", "rw_timeout": "240000000"}


def enabled() -> bool:
    """Whether stand-ins are read: ARGUS_REMOTE_VIDEO=on. Read at each call, like ARGUS_RESOLUTION_ROUTE."""
    return os.environ.get(ENV, "off").strip().lower() == "on"


def read(path) -> dict | None:
    """The stand-in at path, or None: always None with the flag off, and for a video (or anything else) with it on."""
    if not enabled():
        return None
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return None
        with open(path, "rb") as f:
            head = f.read(MAX_BYTES)
        if not head.lstrip().startswith(b'{"' + KEY.encode() + b'"'):
            return None
        doc = json.loads(head)
    except (OSError, ValueError):
        return None
    ok = isinstance(doc, dict) and isinstance(doc.get("url"), str) and doc["url"].startswith("https://")
    return doc if ok and isinstance(doc.get("size"), int) and doc.get("identity") else None


def location(path) -> str:
    """What ffmpeg, ffprobe and PyAV open for path: a stand-in's URL, else the path."""
    doc = read(path)
    return doc["url"] if doc else str(path)


def av_options(loc: str) -> dict:
    """PyAV/ffmpeg input options for what location() returned: the http options for a URL, none for a path."""
    return dict(AV_OPTIONS) if str(loc).startswith("https://") else {}


def ffmpeg_input(path) -> list[str]:
    """ffmpeg's or ffprobe's input arguments for path: ["-i", path], or the http options then ["-i", url]."""
    loc = location(path)
    out = []
    for k, v in av_options(loc).items():
        out += [f"-{k}", v]
    return out + ["-i", loc]


def open_av(path, **kwargs):
    """av.open for reading a source video at path, through its stand-in's URL when it has one."""
    import av
    loc = location(path)
    extra = av_options(loc)
    if extra:
        kwargs["options"] = {**extra, **(kwargs.get("options") or {})}
    return av.open(loc, **kwargs)


class ReadError(OSError):
    """Reading a recording over HTTPS failed: the store answered an HTTP error, or the input ended before the frames
    asked for. A fault on our side, like a file that cannot be opened, and never the recording's: a caller that tells
    a decode fault from a read failure by OSError (label/episode.py _decode_error) raises it, so the unit fails and is
    redone instead of losing frames to it."""


def read_failure(e: BaseException) -> bool:
    """Whether PyAV's error e, raised while reading a URL, is the read failing in a way a later read may not: a server
    error (PyAV's HTTPServerError, every 5xx: ffmpeg does not pass the code on; AV_OPTIONS already reconnected on
    502, 503 and 504, never on 500), too many requests (429), or the input ending early (EOFError). A 408 is reconnected by
    ffmpeg itself (AV_OPTIONS); PyAV folds it into HTTPOtherClientError with the other 4xx, which are not retried,
    nor are 400, 401, 403 and 404. Data that arrives and does not decode (InvalidDataError and the like) stays the
    recording's own fault."""
    import av
    return isinstance(e, (av.error.HTTPServerError, av.error.HTTPTooManyRequestsError, av.error.EOFError))


@contextlib.contextmanager
def reading(path):
    """Around opening and decoding path with open_av: a read failure (read_failure) of its stand-in's URL is raised
    as ReadError; a local file, and every other error, raise as they are."""
    try:
        yield
    except Exception as e:
        if read_failure(e) and location(path).startswith("https://"):
            raise ReadError(f"reading the remote recording for {path} failed: {type(e).__name__}: {e}") from e
        raise


def identity(path) -> dict | None:
    """The content identity of a stand-in (content_identity.identity's keys), or None for any other file."""
    doc = read(path)
    if not doc:
        return None
    st = os.stat(path)
    return {"size": int(doc["size"]), "sha256": hashlib.sha256(str(doc["identity"]).encode()).hexdigest(),
            "mtime_ns": st.st_mtime_ns}
