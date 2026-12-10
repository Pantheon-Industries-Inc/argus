"""Read a folder of your own robot data into episode sidecars (the layout label/episode.py reads). Data Review
reads every upload with this module, and `python -m prepare folder` runs it on a folder on disk.

Accepted uploads, in the order they are recognised:

1. LeRobot, v2.0 / v2.1 (one parquet and one mp4 per camera per episode) or v3.0 (episodes packed
   into shared parquet and mp4 files). Every folder that holds a LeRobot dataset is read, so a collection
   with one sub-dataset per task directory (as FastUMI ships) is one upload. A dataset is recognised by
   meta/info.json, or without it by its data/ and videos/ layout (RoboPRO ships no info.json). Missing
   metadata degrades instead of failing:
     - no meta/info.json: cameras are the videos/ folders, the frame rate comes from the data's
       timestamps or the frames' own times, and the version from the file layout;
     - v2 without meta/episodes.jsonl: episodes are the per-episode files;
     - v3 without meta/episodes: episodes are recovered from the data files' episode_index and accepted
       only if their frame counts add up exactly to every packed video's frame count; otherwise each
       packed video is kept whole, as one recording;
     - no data parquet: the episode is labelled from video.
   Cameras stored as images inside the parquet are written to H.264 at their frame times.
   LeRobot episodes use the generic reader with recorded task tables and publisher claims kept under their sources.
   Complete named arm and scalar gripper columns are joined structurally by the generic reader.
2. MCAP, one file per episode, whatever its layout (RealOmin, Gen-HumanEgo and ABC-130k recordings included), and
   a ROS 2 bag stored as SQLite (.db3), which holds the same messages in another container and is copied into one
   MCAP per bag before planning (prepare/ros2_bag.py). Either is read by the generic reader for its cameras (every compressed-image or compressed-video channel), its depth image channels (each with the camera
   whose topic it shares), its arm joints on a teleoperated rig (joint_state: any channel whose messages carry a joint
   vector and a gripper reading, its side from the topic, a leader or command channel as the action), every other
   number it records as a signal (mcap_signals), and its text channels (the task topic, and on a head camera a step
   topic as the timed steps).
3. HDF5 (h5, hdf5), read by what each array is (plan_hdf5, h5_kind): sibling groups that share one layout are one
   episode each, image frames or encoded images are cameras, a large 16-bit or float picture is depth, a rising array
   named for time is a clock, every other numeric array is a signal, and strings, records and attributes are the
   uploader's notes.
4. Plain video (mp4, mov, mkv, webm, avi). Either one file per episode, or one folder per episode
   holding the cameras of one episode (group_videos says how names and folders group them). MCAP and HDF5 files with
   no camera beside the videos are the episode's recorded state and sensor data, read as in 2 and 3 and placed on the
   frames' capture times from the timestamp file a recorder writes beside each video (frame_times), and so is a CSV
   table of numbers beside them (table_signals). A depth video beside a colour one goes with that camera
   (depth_videos); an infrared or mask video is left out. A file is never split: an unsplit recording is one episode,
   and the pipeline labels a long one in pieces and stitches the labels back into one timeline. When
   many files share one length, the recorder cut continuous footage into fixed-length files; the episodes
   say so, so a file that starts or ends mid-activity is read as packaging, not a truncated episode. Owned JSON
   atomic action spans and device metadata are read structurally with their original fields and boundaries.

An upload that holds several of these (plain videos beside an HDF5 file with a camera, a LeRobot dataset beside loose
MCAP recordings) is read in every one of them (detect), and the files no reader opens are named in the report. MCAP and
HDF5 files with no camera go with the episodes of their folder, whatever format those are (assign_sensors).

An archive (.zip, .tar, .tar.gz, .tar.bz2, .tar.xz) is read as the folder it holds (open_archives). Data
Review's upload page opens archives in the browser and sends their files; this is for archives on disk.

Anything else the uploader sends next to an episode (a .txt, .json, .jsonl or .md with the same name as a video, or
instruction.txt / annotations.json inside an episode folder or the folder of a video that is the only episode there)
is passed to the model as the uploader's own annotation, a claim to check against the video, never as truth; every
such file is read, and several are given each under its file name. The instruction comes from a JSON note's task
keys, then a plain text note named for the task (instruction.txt, task.txt), then one named for the episode, then a
video's own .txt; any other text note stays a note. A recorder's metadata file in an episode's folder that names the
task (its prompt, instruction or task) gives the instruction to the folder's episodes when its name names nothing
there, and to the episodes it names when it names only episodes; a file whose name holds the words of another
episode, a video that is no episode's, a camera every episode there has (as its whole name) or a subfolder holding
an episode is never an episode's task. A file naming an absent take keeps its task or attributed note on its
identified uploaded owners; the absent take is reported separately, and a file naming only absent takes is not read
(named_for). A file named for the episode outranks a shared one, and files of one rank that name
different tasks give none of them: each is given as a note and the disagreement is a data issue of the episode. One
that names neither the task nor a depth scale is listed as not read. A note's name is compared in any case.

Camera metadata in every accepted own-note form retains its file path on the episodes that own the camera,
including unshown cameras.
A camera task stays a camera note unless the established episode task rule proves agreement.

MCAP and HDF5 container sidecars belong to the episodes in that container. LeRobot sidecars name the recorded
episode index. Applicable outside files retain their filenames as uploader notes. Recorded instruction text keeps
priority over every outside task. Standard log channels and named process diagnostics remain in the saved signal
arrays and source bookkeeping, while only sensor readings are given to the model as signals.

Recorded state is used when it has 7 values per arm or gripper (6 joints plus gripper for teleop
arms; x y z roll pitch yaw plus opening for handheld grippers). When the dataset names the values, the names settle
it (state_layout): seven named joints and no gripper stay signals. Unsupported homogeneous LeRobot state rows retain
their native dtype in a raw state.npz archive with state_kind none and an explicit qualification. Every other number is a signal
(Signals), under its own name, with its shape (a 16 x 16 pressure map stays 16 x 16) and its values' names, which
write_signals also takes from any declaration in the recording or a rig description beside it (prepare/value_names.py)
and otherwise marks unnamed: counters
and clocks are bookkeeping, a topic that names its sensor per message is split, a sensor faster than the camera is
summarised per frame (place_on_frames), and a frame with no reading near it is NaN. Anything read but not kept is
listed with the reason, never dropped without a word. After every episode is read, the upload's depth ranges, each
signal's resting level and swing, and each episode's contacts (label/contacts.py) are measured across the upload.
Nothing in the footage is re-encoded except image frames (MCAP image channels, LeRobot image features), which are
written to H.264 at their real capture times.

Every episode's duration is known before conversion (metadata or container headers), so the
footage cap is applied before any heavy work: episodes are taken in order until the cap is reached
and the rest are listed as skipped. The report lists, in plain words, what was read and used and what
could not be read and what was done instead.

What every adapter writes, one folder per episode (label/episode.py reads it):
  context.json     the facts the harness may state: dataset, rig (profile), state kind, fps, cameras, instruction,
                   signals and contacts
  signals.npz      the other signals, one row per anchor-camera frame (absent when there are none)
  depth.json       each camera's depth stream, with depth_kmap_<view>.npy and depth_times.npz
  sources.json     per camera: the video file (packed), the episode's offset in it (base_s) and its frame count
  state.npz        state and action, one row per anchor-camera frame (absent when there is no usable state)
  times.npz        each camera's real frame times and exact pts, when frames are not on the k / fps grid
  kmap_<view>.npy  for a camera paired to the anchor camera by nearest time, its frame for each anchor frame
  instruction.txt  the instruction, for reading by eye

context.json's fields: dataset, profile (the rig: teleop_arms, handheld_gripper or ego_head), state_kind (joints,
ee_pose or none), fps, n_state_frames, cameras (per view exo, left, right: its name, width, height and desc, what
the camera is), task_label, and the task text when there is one, instruction or annotation_subtasks (a list of
{"t0", "t1", "label"}, the dataset's timed steps); uploader_annotation, notes sent with the episode in whatever form
they came (the model is shown them as claims to check); real_times names times.npz when frames carry real capture
times. sources.json gives per view the video file (packed), the episode's offset in it in seconds (base_s), its
exact frame count (n_frames) and, for a camera paired to the anchor camera by time, its kmap file.

No drop. When part of an upload is imperfect (a signal with a bad value or a gap, a table shorter than the video, a
camera that does not decode, a sensor placed on the video by an assumed common start), the usable rest is kept and the
problem is recorded on the episode, never used as a reason to drop it. context.json's reader_issues is that record, a
list of {"kind": a short snake_case tag (signal_not_finite, signal_partial_span, signal_gap, table_short,
camera_not_decodable, ...), "what": one plain sentence a reviewer reads on the board, and when they apply "camera",
"signal", "t0_s" and "t1_s" (raw capture seconds, with clock_zero_s subtracted by consumers)}. add_issue appends one
entry and never overwrites the others;
the board shows them as the episode's data issues. What could not be used at all is still listed with its reason
(context["source"] unused_*), and an episode with nothing to label is listed in the report with why. A signal placed
from both starts, because the reader had no clock in common to place it by, also carries "aligned_by": "assumed start"
in its context.json signal entry (mark_assumed), and a table placed one row per frame "aligned_by": "row per frame"
(ALIGNED_ROWS), which the prompt's signal line states; neither is ever read as the arm state. A signal past the
episode's SIGNAL_EPISODE_BYTES is kept as its lowest, mean and highest value at each frame, with "summary_of" giving
its width.

Every camera reaches the board. A camera the model is not shown (more extra cameras than MAX_EXTRA_CAMERAS, the second
eye of a stereo camera, every camera but one on a head rig, an infrared, thermal or mask video) is listed in
context.json's unshown_cameras, [{"name", "why" (the reason the model is not shown it), "packed" (its video file),
"base_s" (the episode's offset in it), "n_frames", "start_s" (its first frame on the raw capture clock), "fps"}], so the
board plays it named as not shown to the model; an MCAP or HDF5 camera is written to a video of its own for it.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import os
import pickle
import re
import unicodedata
import sys
import threading
from fractions import Fraction
from pathlib import Path

import numpy as np

from label.atomic import cached_while_unchanged, private_name, write_atomic
from label.presented import presented, presented_pts
from prepare.hdf_metadata import open_hdf5
from prepare.isolation import allow_quiet, beating, quiet_allowance
from prepare.camera_clock import UNKNOWN_CAMERA_FPS, camera_issue_kind, coarse_rows, presentation_clock
from prepare.state_notes import STATE_WHY
from prepare.signal_alignment import ALIGNED_ROWS, ALIGNED_ASSUMED, ALIGNED_CAMERA, COARSE_CLOCK
from prepare.frame_rate import KEY as FPS_KEY, declared_fps, episode_fps, episode_seconds, stored_fps


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
RIGS = ("teleop_arms", "handheld_gripper", "ego_head")
TIME_BASE_DEN = 1_000_000
ANNOTATION_MAX_CHARS = 4000
EGO_DESC = ("the camera worn on the person's head, looking forward and down at their hands and the work "
            "in front of them")
FIXED_WINDOW_TOLERANCE_S = 2.5
FIXED_WINDOW_MIN_FILES = 3
PACKAGING_TAGS = ["truncated_episode", "incomplete_demonstration"]


SYSTEM_FILES = {"thumbs.db", "ehthumbs.db", "desktop.ini", "icon\r"}


def hidden_part(s: str) -> bool:
    """A path part that is never read: hidden files and tool caches (.DS_Store, .cache/huggingface), __MACOSX, and
    the files operating systems leave in folders (Thumbs.db, desktop.ini). read.js hiddenPath, the same rule."""
    return s.startswith(".") or s == "__MACOSX" or s.lower() in SYSTEM_FILES


def hidden(p: Path, root: Path) -> bool:
    try:
        parts = p.relative_to(root).parts
    except ValueError:
        parts = p.parts
    return any(hidden_part(s) for s in parts)


def files_under(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and not hidden(p, Path(root)))


# ---------------------------------------------------------------- data issues

class part:
    """One optional part of an episode: its recorded state and signals, its text and notes, its metadata, a depth
    stream, a sensor file. An episode is shown and labelled beside its cameras, so nothing that goes wrong reading
    any other part may cost the cameras: whatever it raises is recorded as damage to that part (on issues, a list
    of add_issue fields) and the episode goes on without it. This is the one boundary for the class, so a new kind
    of damage needs no new exception type here. Only cameras can fail an episode.

        with part(issues, "the recorded state"):
            skip_when_cameras_only()
            state = read_state(...)
    """

    def __init__(self, issues: list, what: str, kind: str = "part_unreadable"):
        self.issues, self.what, self.kind = issues, what, kind
        self.failed: BaseException | None = None

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        if error is None or not isinstance(error, Exception):
            return False                 # nothing went wrong, or an interrupt: never swallowed
        if isinstance(error, CamerasOnly):
            if self.what not in LEFT_UNREAD:
                LEFT_UNREAD.append(self.what)    # named by the retry's one issue (read_episode)
            return True                  # left unread on purpose
        self.failed = error
        detail = str(error).strip().splitlines()[0][:200] if str(error).strip() else ""
        self.issues.append({"kind": self.kind,
                            "what": f"{self.what[0].upper()}{self.what[1:]} could not be read "
                                    f"({type(error).__name__}{': ' + detail if detail else ''}); the episode keeps "
                                    "its cameras without it."})
        return True


class CamerasOnly(Exception):
    """Raised at the start of an optional part when the episode is being read with its cameras alone (cameras_only)."""


LEFT_UNREAD: list[str] = []      # the parts this process left unread for a read with its cameras alone, in order


def skip_when_cameras_only() -> None:
    from prepare.isolation import cameras_only
    if cameras_only():
        raise CamerasOnly()


def add_part_issues(ctx: dict, issues: list) -> None:
    for issue in issues:
        add_issue(ctx, **issue)


def add_issue(ctx: dict, kind: str, what: str, camera: str | None = None, signal: str | None = None,
              t0_s: float | None = None, t1_s: float | None = None,
              footage_complete: bool | None = None, unreadable_spans_s: list | None = None,
              clock_problem: str | None = None, source_rows: int | None = None,
              camera_frames: int | None = None, source: str | None = None, signal_source: str | None = None,
              signal_field: str | None = None) -> dict:
    """One entry appended to ctx["reader_issues"] (the module docstring's No drop): kind, a short snake_case tag; what,
    one plain sentence for the board; the camera or signal it is about and its time span in seconds of the episode
    when known. An entry already there is not added twice, so a reader that writes an episode's context twice
    (finish_episode after video_views_episode) records each problem once."""
    entry = {"kind": str(kind), "what": str(what)}
    if source is not None:
        entry["source"] = str(source)
    for k, v in (("camera", camera), ("signal", signal), ("signal_source", signal_source),
                 ("signal_field", signal_field)):
        if v is not None:
            entry[k] = str(v)
    for k, v in (("t0_s", t0_s), ("t1_s", t1_s)):
        if v is not None and np.isfinite(v):
            entry[k] = round(float(v), 3)
    if footage_complete is not None:
        entry["footage_complete"] = bool(footage_complete)
    if unreadable_spans_s is not None:
        entry["unreadable_spans_s"] = unreadable_spans_s
    if clock_problem is not None:
        entry["clock_problem"] = str(clock_problem)
    for k, v in (("source_rows", source_rows), ("camera_frames", camera_frames)):
        if v is not None:
            entry[k] = int(v)
    issues = ctx.setdefault("reader_issues", [])
    if entry not in issues:
        issues.append(entry)
    return entry


# ---------------------------------------------------------------- archives

ARCHIVE_RE = re.compile(r"\.(zip|tar|tar\.gz|tgz|tar\.bz2|tbz2?|tar\.xz|txz)$", re.I)
UNPACK_MAX_BYTES = int(float(os.environ.get("UPLOAD_UNPACK_MAX_GB", 40)) * 1e9)
UNPACK_MAX_FILES = int(os.environ.get("UPLOAD_MAX_FILES", 20000))
# free disk an unpack always leaves on the volume it writes to (Data Review passes its own reserve); an upload unpacks
# at most to what the volume has free above it, so a small archive that expands far past its size never fills a disk
UNPACK_MIN_FREE = int(float(os.environ.get("UPLOAD_UNPACK_MIN_FREE_GB", 5)) * 1e9)
UNPACK_RECHECK = 256 << 20         # free space is read again after this many bytes, for other writers on the volume


def _free_bytes(where: Path) -> int:
    import shutil
    where = Path(where)
    while not where.exists() and where != where.parent:
        where = where.parent
    return shutil.disk_usage(where).free


def _short_of_disk(name: str) -> "UnpackLimit":
    return UnpackLimit(f"{name} unpacks to more than the disk has room for right now, so it was not unpacked. Please "
                       "try again later.")


def _member_parts(name: str) -> list[str] | None:
    """The parts of an archive member's path, or None for a path that could leave the folder it is unpacked
    into (absolute, a drive, "..") or that could not be uploaded (server.clean_path's rules)."""
    name = name.replace("\\", "/")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name) or "\0" in name:
        return None
    parts = [x for x in name.split("/") if x and x != "."]
    if not parts or len(parts) > 32 or len("/".join(parts).encode()) > 1024 \
            or any(x == ".." or len(x.encode()) > 250 for x in parts):
        return None
    return parts


def _normalized(parts: list[str]) -> list[str] | None:
    """A member path with ".." parts resolved; None when it climbs out of the archive."""
    out = []
    for x in parts:
        if x == "..":
            if not out:
                return None
            out.pop()
        elif x not in ("", "."):
            out.append(x)
    return out


def zip_name(info) -> str:
    """A zip member's name as its maker meant it. zipfile reads a name without the UTF-8 flag as CP437; macOS and
    Linux write UTF-8 without setting the flag, so such a name is read as UTF-8 when it is valid UTF-8 (read.js
    zipName, the same rule; Windows Explorer's CP437 names are not valid UTF-8 and stay CP437)."""
    if info.flag_bits & 0x800:
        return info.filename
    x = info.extra
    while len(x) >= 4:                          # Info-ZIP Unicode path field
        tag, size = int.from_bytes(x[:2], "little"), int.from_bytes(x[2:4], "little")
        if tag == 0x7075 and size > 5 and x[4] == 1:
            return x[9:4 + size].decode("utf-8", "replace")
        x = x[4 + size:]
    try:
        return info.orig_filename.encode("cp437").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


ZIP_METHODS = {9: "Deflate64", 93: "Zstandard", 95: "XZ", 98: "PPMd"}


class UploadInputError(ValueError):
    """An expected input refusal that the folder CLI can report without a traceback."""


class UnpackLimit(UploadInputError):
    """An upload that unpacks to more than one upload may hold: it stops the unpacking, never only one member."""


def _archive_members(path: Path, max_files: int | None = None):
    """([(parts, size, open)] for every regular file in the archive, how many members were left out, the open archive,
    the members that cannot be read, each named with why, and the members whose owner the archive does not prove,
    [(label, size, open)]). Links, devices, folders, hidden files and __MACOSX are never unpacked. A password-protected member or one in a compression Python does not open is left out by itself,
    and a tar cut short keeps every member whose header comes before the cut, as the upload page does: one bad member
    had cost the whole archive. A tar with more than max_files files (what is left of the upload's UNPACK_MAX_FILES)
    raises UnpackLimit the moment its headers pass it."""
    max_files = UNPACK_MAX_FILES if max_files is None else max_files
    import stat
    import tarfile
    import zipfile
    out, skipped, bad, unverified = [], 0, [], []
    from contextlib import nullcontext
    from prepare.archive_recovery import (ArchiveNote, checked_directory, local_members, local_stored_members,
                                          member_opener, usable, zip_member)
    if not zipfile.is_zipfile(path):
        with path.open('rb') as source:
            local_zip = source.read(4) == b'PK\x03\x04'
        if local_zip:
            out, skipped, bad = local_stored_members(path, _member_parts, UNPACK_MAX_FILES, UNPACK_MAX_BYTES)
            return out, skipped, nullcontext(), bad, unverified
    if zipfile.is_zipfile(path):              # by its bytes, not its name: a tar named .zip is opened as a tar
        try:
            zf = zipfile.ZipFile(path)
            infos = zf.infolist()
        except Exception as error:  # noqa: BLE001 - zipfile on upload bytes raises many types; recorded as an ArchiveNote
            # the directory is one of a ZIP's two indexes; the members' own headers are the other
            out, skipped, bad = local_members(path, _member_parts, UNPACK_MAX_FILES, UNPACK_MAX_BYTES,
                                              ArchiveNote(f"{path.name} has a ZIP directory that could not be read "
                                                          f"({type(error).__name__}); its members were read from their "
                                                          "own headers", 'archive'))
            return out, skipped, nullcontext(), bad, unverified
        infos, replaced, unlisted, lost = checked_directory(path, infos, UNPACK_MAX_FILES, UNPACK_MAX_BYTES)
        if replaced or unlisted or lost:
            bad.append(ArchiveNote(f"{path.name} has a damaged ZIP directory; {len(replaced) + len(unlisted)} member"
                                   f"{'s were' if len(replaced) + len(unlisted) != 1 else ' was'} read from their own "
                                   "headers" + (f" and {len(lost)} could not be found" if lost else ""), 'archive'))
            bad.extend(f"{name} (its directory entry matches no member)" for name in lost)
        for entry in [*replaced.values(), *unlisted]:
            reason = usable(entry)
            if reason:
                bad.append(f"{entry['name']} ({reason}; member was skipped)")
                continue
            if entry.get('conflicting_names'):
                # A name decides which recording, camera and task a member joins, and no checksum covers one. When the
                # two indexes disagree the member is returned apart from the archive's tree, to be read as an upload
                # of its own (open_archives), so no file of the upload can describe it, whatever it is named.
                first, second = entry['conflicting_names']
                ext = ''.join(_common_suffixes(first, second))
                label = f"{path.stem}-byte_{entry['offset']}"
                unverified.append((label, f"member{ext}", entry['size'], member_opener(path, entry, bad)))
                bad.append(ArchiveNote(f"the member at byte {entry['offset']:,} is named {first} by the ZIP directory "
                                       f"and {second} by its own header; neither name can be verified, so it was read as "
                                       f"an upload of its own, {label}, which no other file describes", 'archive'))
                continue
            name = entry['name']
            if not entry['flags'] & 0x800:
                try:
                    name = entry['raw_name'].decode('utf-8')     # zip_name's rule for an unflagged UTF-8 name
                except UnicodeDecodeError:
                    pass
            parts = _member_parts(name)
            if parts is None or name.endswith('/'):
                skipped += 1
                continue
            out.append((parts, entry['size'], member_opener(path, entry, bad)))
        regular = {"/".join(p) for p in (_member_parts(zip_name(i)) for i in infos
                                        if not i.is_dir() and stat.S_IFMT(i.external_attr >> 16) in (0, stat.S_IFREG)) if p}
        by_parts = {"/".join(p): i for i in infos for p in [_member_parts(zip_name(i))] if p}
        for info in infos:
            if info.is_dir():
                continue
            kind = stat.S_IFMT(info.external_attr >> 16)      # 0 when the zip was made without Unix modes
            if kind == stat.S_IFLNK and info.file_size < 4096 and not info.flag_bits & 1:
                # a symbolic link stored as one (ditto, zip -y) is the member it names, when the archive has it;
                # read.js listZip, the same rule
                parts = _member_parts(zip_name(info))
                target = zf.read(info).decode("utf-8", "replace")
                norm = None if target.startswith("/") or parts is None else _normalized(parts[:-1] + target.split("/"))
                tpath = "/".join(norm) if norm else None
                if parts is None or tpath not in regular:
                    skipped += 1
                    continue
                ti = by_parts[tpath]
                out.append((parts, ti.file_size, lambda i=ti: zip_member(zf, i, bad)))
                continue
            if kind and kind != stat.S_IFREG:
                skipped += 1
                continue
            if info.flag_bits & 1:
                bad.append(f"{zip_name(info)} (password-protected)")
                continue
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
                # Deflate64 (Windows Explorer, for large files) and others; the upload page decodes Deflate64 itself
                method = ZIP_METHODS.get(info.compress_type, f"method {info.compress_type}")
                bad.append(f"{zip_name(info)} ({method} compression, which Python's zip reader does not open; unzip "
                           "it and give the folder)")
                continue
            parts = _member_parts(zip_name(info))
            if parts is None:
                skipped += 1
                continue
            out.append((parts, info.file_size, lambda i=info: zip_member(zf, i, bad)))
        return out, skipped, zf, bad, unverified
    tf = tarfile.open(path, "r:*")
    members = []
    files = folders = 0
    try:
        for m in tf:
            # Every header is held in memory as it is read, so the file budget is spent as the headers are read, never
            # after all are: a 5.6 MB .tgz of 1.2 million empty members had held 1.26 GB of headers before it was
            # refused. A file counts as the upload counts it (every member but a folder, written or left out), and
            # folders are held to the same number, which no upload within the budget needs more of.
            members.append(m)
            if m.isdir():
                folders += 1
            else:
                files += 1
            if files > max_files or folders > UNPACK_MAX_FILES:
                tf.close()
                raise UnpackLimit(f"{path.name} holds more than one upload can: at most {UNPACK_MAX_FILES:,} files "
                                  f"and {UNPACK_MAX_BYTES / 1e9:.0f} GB unpacked")
    except UnpackLimit:
        raise
    except Exception:  # noqa: BLE001 - tarfile on upload bytes raises many types; recorded as an ArchiveNote
        # cut short: every member whose header came before the cut is listed, and one whose bytes the cut reaches
        # fails as it is unpacked (open_archives)
        from prepare.archive_recovery import ArchiveNote
        bad.append(ArchiveNote(f"{path.name} is cut short, so only the files before the cut were unpacked", 'cut'))
    for m in members:
        if m.isdir():
            continue
        if m.islnk() or m.issym():
            # a link is the member it points to when that member is in the archive (tarfile resolves it among the
            # archive's own members only, never on disk); read.js resolveLinks, the same rule
            try:
                target = tf._find_link_target(m)
            except Exception:  # noqa: BLE001 - not in the archive, or after the cut of one cut short (recorded at 462)
                target = None
            if target is None or not target.isreg():
                skipped += 1
                continue
            parts = _member_parts(m.name)
            if parts is None:
                skipped += 1
                continue
            out.append((parts, target.size, lambda mm=target: tf.extractfile(mm)))
            continue
        if not m.isreg():
            skipped += 1
            continue
        parts = _member_parts(m.name)
        if parts is None:
            skipped += 1
            continue
        out.append((parts, m.size, lambda mm=m: tf.extractfile(mm)))
    return out, skipped, tf, bad, unverified


def _written_why(error: OSError) -> str:
    """Why the filesystem refused a path, in words ("File name too long")."""
    return error.strerror or type(error).__name__


def _member_why(error: Exception) -> str:
    """Why a member was left out: the filesystem refusing where it would be written, or its own bytes."""
    if isinstance(error, OSError) and error.errno is not None:
        return f"could not be written: {_written_why(error)}"
    return "cut short or damaged"


def _common_suffixes(first: str, second: str) -> list[str]:
    """The extensions (at most two, as in .tar.gz) that both names of a member end with, so a member whose name cannot be
    verified is still read as the kind of file both names say it is."""
    a, b, common = Path(first).suffixes, Path(second).suffixes, []
    while a and b and a[-1].lower() == b[-1].lower() and len(common) < 2:
        common.insert(0, a.pop())
        b.pop()
    return common


def open_archives(root: Path, dest: Path) -> tuple[Path, list[str], list[Path]]:
    """Direct archives get an owned immutable input and a fresh extraction tree per conversion. Returns the upload's
    root, what was done, and the folders of members whose owner the archive does not prove, each outside the root
    and read as an upload of its own (_unpack_archives)."""
    root, dest = Path(root), Path(dest)
    if not root.is_file() or not ARCHIVE_RE.search(root.name):
        return _unpack_archives(root, dest)
    import hashlib
    import shutil
    import tempfile
    dest.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix='archive-', dir=dest))
    try:
        incoming = workspace / 'input' / root.name
        incoming.parent.mkdir()
        digest = hashlib.sha256()
        before = root.stat()
        with root.open('rb') as source, incoming.open('xb') as target:
            remaining = before.st_size
            while remaining:
                block = source.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError('Archive changed while its input snapshot was being read')
                digest.update(block)
                target.write(block)
                remaining -= len(block)
            if source.read(1):
                raise ValueError('Archive grew while its input snapshot was being read')
        after = root.stat()
        identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if identity(before) != identity(after):
            raise ValueError('Archive changed while its input snapshot was being read')
        expanded, notes, apart = _unpack_archives(incoming, workspace / 'files')
        write_atomic(workspace / '.archive-source.json', {'name': root.name, 'sha256': digest.hexdigest()})
        return expanded, notes, apart
    except BaseException:
        def cleanup_error(function, name, error):
            # macOS can remove a payload's AppleDouble companion before rmtree reaches its directory entry.
            if not isinstance(error[1], FileNotFoundError):
                raise error[1]
        shutil.rmtree(workspace, onerror=cleanup_error)
        raise


def _unpack_archives(root: Path, dest: Path) -> tuple[Path, list[str], list[Path]]:
    """Unpack the upload's archives the way Data Review's upload page opens them (its read.js openArchives): an
    archive whose files sit in one folder unpacks to that folder, one of loose files to a folder named after it.
    An upload that is itself an archive unpacks into dest, which becomes the upload; archives inside a folder
    unpack beside themselves. Archives inside archives are opened in turn, at any depth, within the
    upload's file and byte budget (a zip of episode zips). Returns the upload's root and what was done, in words.

    Every member is checked before a byte is written: paths that could leave the folder, links and devices are
    skipped, as are hidden files and __MACOSX; an upload holds at most UNPACK_MAX_FILES files and
    UNPACK_MAX_BYTES unpacked, counted from what each member really yields, so an archive whose members hold
    more than they declare stops at the limit.

    A member whose owner the archive does not prove (_archive_members) is written outside the upload's tree, one
    folder each, and returned apart, so the upload's own files and names can never reach it. It is an upload of its
    own in every way: its folder is made fresh beside the tree this call unpacks, which this conversion alone owns, so no
    other conversion can compute it, and an archive it holds joins the same queue, on the same budget. The folders an
    archive produced are recorded in its done marker, so a later run finds them from that record, never from a name."""
    import tempfile
    root = Path(root)
    apart, apart_root, allocated = [], [], []

    def apart_folder(label: str) -> Path:
        if not apart_root:
            tree = Path(dest) if root.is_file() else root
            tree.parent.mkdir(parents=True, exist_ok=True)
            apart_root.append(Path(tempfile.mkdtemp(prefix='.apart-', dir=tree.parent)))
        # numbered by every folder made, including one whose member then failed, so no two members share one
        folder = apart_root[0] / private_name(label, f"{len(allocated):03d}-")
        allocated.append(folder)
        folder.mkdir()
        return folder

    def apart_input(folder: Path) -> Path:
        held = apart_root[0] / '.input' / folder.name
        held.mkdir(parents=True)
        return held
    if root.is_file():
        if not ARCHIVE_RE.search(root.name):
            return root, [], apart
        archives, base_of = [root], {root: Path(dest)}
    else:
        archives = [p for p in files_under(root) if ARCHIVE_RE.search(p.name)]
        base_of = {a: a.parent for a in archives}
    notes, total, count, depth = [], 0, 0, {a: 0 for a in archives}
    # the bytes this upload may unpack: its own ceiling, or what the volume has free above its reserve when that is less
    volume = Path(dest) if root.is_file() else root
    room = _free_bytes(volume) - UNPACK_MIN_FREE
    limit = min(UNPACK_MAX_BYTES, room)
    checked = 0

    def over(name: str, n: int) -> None:
        # n bytes unpacked so far, this member's included: past the upload's ceiling, past the room the volume had,
        # or (read again every UNPACK_RECHECK bytes) the volume now holding less than its reserve
        nonlocal checked
        if n > UNPACK_MAX_BYTES:
            raise UnpackLimit(f"{name} unpacks to more than {UNPACK_MAX_BYTES / 1e9:.0f} GB")
        if n > limit:
            raise _short_of_disk(name)
        if n - checked >= UNPACK_RECHECK:
            checked = n
            if _free_bytes(volume) < UNPACK_MIN_FREE:
                raise _short_of_disk(name)
    for a in archives:                          # grows as archives inside archives are unpacked
        # Everything an archive does on the filesystem is inside its own boundary, and everything a member does inside
        # the member's, so a path the filesystem refuses (too long for it, not writable) costs that archive or member
        # alone, never the members beside it or the rest of the upload.
        try:
            done = base_of[a] / private_name(a.name, '.', '.unpacked')
            finished = done.exists()
        except OSError as error:
            notes.append(f"{a.name} could not be unpacked where it lies ({_written_why(error)}), so it was left out.")
            continue
        if finished:
            # unpacked by an earlier run: the members it kept apart, as its done marker records them, are still apart
            try:
                recorded = json.loads(done.read_text() or '[]')
            except (OSError, ValueError):
                recorded = []
            apart += [Path(p) for p in recorded if isinstance(p, str) and Path(p).is_dir()]
            continue
        try:
            members, skipped, handle, bad, unverified = _archive_members(a, UNPACK_MAX_FILES - count)
        except UnpackLimit:
            raise
        except ValueError as e:
            notes.append(f"{e}, so it was not opened.")
            continue
        except Exception:  # noqa: BLE001 - any archive that does not open is named in the notes
            notes.append(f"{a.name} could not be opened as an archive; it may be damaged.")
            continue
        with handle:
            if count + len(members) + skipped > UNPACK_MAX_FILES:
                # a member whose name is refused is never written, but it still had to be read, so it counts
                raise UnpackLimit(f"{a.name} holds more than one upload can: at most {UNPACK_MAX_FILES:,} files "
                                 f"and {UNPACK_MAX_BYTES / 1e9:.0f} GB unpacked")
            # what the archive declares, before a byte is written; what each member really yields is counted again
            # while it streams (over), so one that declares less than it holds stops at the same limit
            declared = total + sum(m[1] for m in members) + sum(u[2] for u in unverified)
            if declared > UNPACK_MAX_BYTES:
                raise UnpackLimit(f"{a.name} holds more than one upload can: at most {UNPACK_MAX_FILES:,} files "
                                  f"and {UNPACK_MAX_BYTES / 1e9:.0f} GB unpacked")
            if declared > limit:
                raise _short_of_disk(a.name)
            members = [m for m in members if not any(hidden_part(x) for x in m[0])]
            tops = {m[0][0] if len(m[0]) > 1 else "" for m in members}
            base = base_of[a] if len(tops) == 1 and "" not in tops else base_of[a] / ARCHIVE_RE.sub("", a.name)
            try:
                base.mkdir(parents=True, exist_ok=True)
                broot = base.resolve()
            except OSError as error:
                notes.append(f"{a.name} could not be unpacked where it lies ({_written_why(error)}), so it was left "
                             "out.")
                continue
            wrote, made, conflicts = 0, [], []

            def keep_apart(label, filename, size, opener, why_label=None) -> bool:
                # A member kept apart is an upload of its own exactly as a direct upload is. An archive among them is
                # held outside the folder it unpacks to, as open_archives holds a direct archive outside its tree, so
                # the folder holds only what the archive holds and is read from its own dataset root.
                nonlocal total, count
                if count >= UNPACK_MAX_FILES or total + size > UNPACK_MAX_BYTES:
                    raise UnpackLimit(f"{a.name} holds more than one upload can: at most {UNPACK_MAX_FILES:,} files "
                                      f"and {UNPACK_MAX_BYTES / 1e9:.0f} GB unpacked")
                is_archive = bool(ARCHIVE_RE.search(filename))
                got = 0
                try:
                    folder = apart_folder(label)
                    target = (apart_input(folder) / filename) if is_archive else folder / filename
                    with opener() as src, target.open('xb') as dst:
                        while buf := src.read(1 << 20):
                            got += len(buf)
                            over(a.name, total + got)
                            dst.write(buf)
                except UnpackLimit:
                    raise
                except Exception as error:  # noqa: BLE001 - a member that does not unpack is named with why
                    bad.append(f"{why_label or label} ({_member_why(error)})")
                    return False
                total += got
                count += 1
                apart.append(folder)
                made.append(str(folder))
                if is_archive and target not in depth:
                    archives.append(target)
                    base_of[target], depth[target] = folder, depth[a] + 1
                return True
            for label, filename, size, opener in unverified:
                keep_apart(label, filename, size, opener)
            for parts, size, opener in members:
                if count >= UNPACK_MAX_FILES or total + size > UNPACK_MAX_BYTES:
                    raise UnpackLimit(f"{a.name} holds more than one upload can: at most {UNPACK_MAX_FILES:,} files "
                                     f"and {UNPACK_MAX_BYTES / 1e9:.0f} GB unpacked")
                target = base.joinpath(*parts)
                tmp = None
                got = 0
                try:
                    if broot not in target.resolve().parents:
                        skipped += 1
                        continue
                    existed = target.exists() or target.is_symlink()
                    if existed and not (target.is_file() and target.stat().st_size == size):
                        # A file already at this path is this member only as an earlier run that stopped part way
                        # unpacked it, so it has the member's size. Any other file there (the folder's own copy of
                        # take1/cam.mp4 beside take1.zip) is a different file of the same name: neither is lost
                        # for the other, and which one the path's folder describes is not proven, so the upload's
                        # file keeps the path and the member is read as an upload of its own, as a member of
                        # unproven name is.
                        name = '/'.join(parts)
                        label = f"{ARCHIVE_RE.sub('', a.name)}-{parts[-1]}"
                        if keep_apart(label, parts[-1], size, opener, name):
                            conflicts.append((name, Path(made[-1]).name))
                        continue
                    if not existed:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with opener() as src, tempfile.NamedTemporaryFile(
                                dir=target.parent, prefix='.unpack-', suffix='.part', delete=False) as dst:
                            tmp = Path(dst.name)
                            while True:
                                buf = src.read(1 << 20)
                                if not buf:
                                    break
                                got += len(buf)
                                over(a.name, total + got)
                                dst.write(buf)
                        tmp.replace(target)
                        tmp = None
                except UnpackLimit:
                    if tmp is not None:
                        tmp.unlink(missing_ok=True)
                    raise
                except Exception as error:  # noqa: BLE001 - a member that does not unpack is named with why
                    # a member cut short or damaged (a tar cut inside it, a zip member that fails its check), or one the
                    # filesystem will not hold, is left out by itself and named; the members before and after it are
                    # unpacked
                    if tmp is not None:
                        tmp.unlink(missing_ok=True)
                    bad.append(f"{'/'.join(parts)} ({_member_why(error)})")
                    continue
                # an archive inside an archive is opened at any depth: every level it unpacks spends the same file
                # and byte budget (UNPACK_MAX_FILES, UNPACK_MAX_BYTES), which is what bounds an archive built to
                # unpack forever, so a fixed depth would only drop readable recordings
                if ARCHIVE_RE.search(target.name) and target not in depth:
                    archives.append(target)
                    base_of[target], depth[target] = target.parent, depth[a] + 1
                if not existed:
                    total += got
                    count += 1
                    wrote += 1
        try:
            done.write_text(json.dumps(made))
        except OSError:
            pass                                # the marker only spares a later run the work; its absence costs nothing
        # bad holds members left out (counted below) and ArchiveNotes, whose kind says what else each is: a member
        # kept with a caveat, damage of the archive as a whole, or an archive that ends early. Never read from text.
        kind = lambda b: getattr(b, 'kind', None)
        cut = [b for b in bad if kind(b) == 'cut']
        retained = [b for b in bad if kind(b) == 'retained']
        whole = [b for b in bad if kind(b) == 'archive']
        members_bad = [b for b in bad if kind(b) is None]
        if bad:
            from prepare.archive_recovery import ArchiveNote
            notes.append(ArchiveNote('Archive damage: ' + _and_words(cut + whole + members_bad + retained) + '.',
                                     'damage'))
        notes.append(f"Opened {a.name}: {wrote} files" + (f"; {skipped} left out (links, or names that could leave "
                                                            "the archive's folder)" if skipped else "")
                     + (f"; {len(members_bad)} left out because {'they' if len(members_bad) != 1 else 'it'} could "
                        f"not be unpacked: {_and_words(members_bad[:12])}"
                        + (f" and {len(members_bad) - 12} more" if len(members_bad) > 12 else "")
                        if members_bad else "") + "." + "".join(f" {c}." for c in cut))
        notes.extend(f"{a.name} holds {name}, which differs from the {name} already in the upload, so the archive's "
                     f"copy was read as an upload of its own, {folder}, which no other file describes."
                     for name, folder in conflicts)
    if root.is_file():
        return Path(dest), notes, apart
    return root, notes, apart


# ---------------------------------------------------------------- detection

def detect(root: Path) -> dict:
    """{"format": "lerobot" | "mcap" | "hdf5" | "video", ...} for an upload folder, or {"format": "mixed", "parts":
    [one such dict per format]} when it holds several, or raises with what was found. Every format present is read:
    an upload of plain videos beside an HDF5 file with a camera had been read as HDF5 alone, its videos never
    mentioned. Files inside a LeRobot dataset belong to it. MCAP and HDF5 files with no camera (arm joints, grippers, a
    glove's pressure and hand pose) are sensor files ("state"), read with the episodes of their folder (assign_sensors),
    never episodes of their own."""
    root = Path(root)
    files = files_under(root)
    roots = lerobot_roots(root, files)
    parts = [{"format": "lerobot", "roots": roots}] if roots else []
    rdirs = [Path(r) for r in roots]
    rest = [p for p in files if not any(r in p.parents for r in rdirs)]
    mcaps = [p for p in rest if p.suffix.lower() == ".mcap"]
    h5s = [p for p in rest if p.suffix.lower() in H5_EXT]
    vids = [p for p in rest if p.suffix.lower() in VIDEO_EXT]
    mcap_eps = [p for p in mcaps if mcap_has_camera(p)]
    h5_cams = [p for p in h5s if h5_has_camera(p)]
    sensors = [str(p) for p in mcaps + h5s if p not in mcap_eps and p not in h5_cams]
    if mcap_eps:
        parts.append({"format": "mcap", "files": [str(p) for p in mcap_eps]})
    if h5_cams:
        parts.append({"format": "hdf5", "files": [str(p) for p in h5_cams]})
    if vids:
        parts.append({"format": "video", "files": [str(p) for p in vids]})
    for part in parts:
        if part["format"] != "lerobot" and sensors:
            part["state"] = sensors
    if len(parts) == 1:
        return parts[0]
    if parts:
        return {"format": "mixed", "parts": parts, "state": sensors}
    seen = sorted({p.suffix.lower() or p.name for p in files})[:12]
    if sensors:
        # the board shows an episode beside its footage, so recorded data with no camera cannot be shown or labelled
        # yet: the refusal names every file and why, so the uploader knows what was found
        raise UploadInputError(no_camera_words(root, files, [Path(x) for x in sensors]))
    raise UploadInputError("the upload holds no LeRobot dataset, MCAP file, HDF5 file or video"
                     + (f" (only {', '.join(seen)} files)" if seen else " (it is empty)"))


NO_CAMERA_FILES_MAX = 200


def no_camera_words(root: Path, files: list[Path], sensors: list[Path]) -> str:
    """Why an upload of recorded data with no camera is refused: every file counted by kind, and each named with why it
    gives nothing to label (up to NO_CAMERA_FILES_MAX names)."""
    def why(p):
        if p in sensors:
            if p.suffix.lower() in H5_EXT:
                return "an HDF5 file with no image frames or encoded images"
            return "an MCAP file with no camera channel"
        return "not a recording" if p.suffix.lower() in NOTE_EXT else "not a kind of file a reader opens"
    named = [f"{p.relative_to(root).as_posix()} ({why(p)})" for p in files[:NO_CAMERA_FILES_MAX]]
    kinds = {"HDF5 file": 0, "MCAP file": 0, "other file": 0}
    for p in files:
        kinds["HDF5 file" if p.suffix.lower() in H5_EXT else "MCAP file" if p.suffix.lower() == ".mcap"
              else "other file"] += 1
    count = ", ".join(f"{k_} {name}{'s' if k_ != 1 else ''}" for name, k_ in kinds.items() if k_)
    more = f"; and {len(files) - NO_CAMERA_FILES_MAX} more" if len(files) > NO_CAMERA_FILES_MAX else ""
    return ("the upload holds recorded data but no camera, and an episode is shown and labelled beside its video, so "
            f"nothing could be labelled. It holds {len(files)} file{'s' if len(files) != 1 else ''} ({count}): "
            + "; ".join(named) + more)


V2_DATA = re.compile(r"^episode_(\d+)\.parquet$")
V3_DATA = re.compile(r"^file-(\d+)\.parquet$")
V2_VIDEO = re.compile(r"^episode_(\d+)\.(mp4|mkv|mov|webm|avi|m4v)$", re.I)
V3_VIDEO = re.compile(r"^file-(\d+)\.(mp4|mkv|mov|webm|avi|m4v)$", re.I)
CHUNK = re.compile(r"^chunk-(\d+)$")


def lerobot_roots(root: Path, files: list[Path]) -> list[str]:
    """Every folder holding a LeRobot dataset: the parent of each meta/info.json, and folders whose data/ and
    videos/ are laid out the LeRobot way without one. Nested datasets are separate roots."""
    found = set()
    for p in files:
        if p.name == "info.json" and p.parent.name == "meta":
            found.add(p.parent.parent)
    for p in files:
        parts = p.parts
        if V2_DATA.match(p.name) or V3_DATA.match(p.name):
            if p.parent.parent.name == "data" and CHUNK.match(p.parent.name):
                found.add(p.parent.parent.parent)
        elif V2_VIDEO.match(p.name) and CHUNK.match(p.parent.parent.name) and p.parent.parent.parent.name == "videos":
            found.add(p.parent.parent.parent.parent)          # videos/chunk-000/<camera>/episode_000000.mp4
        elif V3_VIDEO.match(p.name) and CHUNK.match(p.parent.name) and len(parts) >= 4 \
                and p.parent.parent.parent.name == "videos":
            found.add(p.parent.parent.parent.parent)          # videos/<camera>/chunk-000/file-000.mp4
    # a folder found only by layout that sits inside a dataset found by its info.json is part of it
    with_info = {r for r in found if (r / "meta" / "info.json").exists()}
    out = [r for r in found if r in with_info or not any(a in with_info for a in r.parents)]
    return [str(r) for r in sorted(out)]


# ---------------------------------------------------------------- shared helpers: opening videos and placing cameras

DEMUXER = {".mp4": "mov", ".mov": "mov", ".m4v": "mov", ".mkv": "matroska", ".webm": "matroska", ".avi": "avi"}


def sniff_container(path: Path) -> str | None:
    """The demuxer of the video containers we accept (DEMUXER) that a file's first bytes name: Matroska or WebM by
    its EBML header, MP4 or QuickTime by an atom type at byte 4, AVI by its RIFF header; None for anything else. Data
    Review's upload page reads a video's container by the same rule (read.js sniffContainer), so the page measures and
    sends the videos the reader opens."""
    with open(path, "rb") as fh:
        head = fh.read(12)
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"
    if head[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"):
        return "mov"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    return None


def open_video(path: Path):
    """A video opened only by the demuxer of a container we accept, so a file that is really a playlist or a
    concat script (which could make ffmpeg read other local files) fails instead of being followed. The extension
    names the demuxer; when that fails, the container its first bytes name is tried (sniff_container), so a valid
    Matroska file named .mp4 is read rather than refused."""
    import av
    from label import remote_video
    fmt = DEMUXER.get(Path(path).suffix.lower())
    if fmt is None:
        raise ValueError(f"{Path(path).name}: not a video type we accept")
    try:
        return remote_video.open_av(path, format=fmt)
    except av.error.FFmpegError:
        if remote_video.read(path):
            raise                   # a stand-in's container is its URL's; nothing local to sniff
        own = sniff_container(path)
        if own is None or own == fmt:
            raise
        return av.open(str(path), format=own)


def inside(root: Path, p: Path) -> Path:
    """p resolved, and required to be under root: dataset metadata may not point outside the upload."""
    r, q = Path(root).resolve(), Path(p).resolve()
    if q != r and r not in q.parents:
        raise ValueError(f"the dataset refers to a file outside the upload ({p})")
    return q


def rel_posix(p: Path, base: Path) -> str:
    """p as a POSIX path relative to base. inside() and the metadata sets give resolved paths, while a dataset's root
    stays as the caller named it, so the two differ when the upload's path holds a link (Modal mounts its volume at
    /data/jobs, a link to /__modal/volumes/<id>): then both are compared resolved."""
    p, base = Path(p), Path(base)
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return p.resolve().relative_to(base.resolve()).as_posix()


def video_stream(c, path: Path):
    """The container's first video stream, or a plain reason why there is none."""
    if not c.streams.video:
        raise ValueError("it has no video, only audio" if c.streams.audio else "it holds no video")
    return c.streams.video[0]


def open_checked(path: Path):
    if Path(path).stat().st_size == 0:
        raise ValueError("the file is empty")
    return open_video(path)


def display_rotation(path: Path) -> int:
    """The display rotation of a video's frames in degrees (a phone's portrait video is stored landscape with
    90 or 270), read from its first decoded frame; 0 when there is none."""
    try:
        with open_video(path) as c:
            fr = next(c.decode(c.streams.video[0]), None)
            return int(round(getattr(fr, "rotation", 0) or 0)) % 360 if fr is not None else 0
    except Exception:  # noqa: BLE001 - PyAV on upload bytes; a camera that does not open is named by open_cameras
        return 0


def probe(path: Path) -> dict:
    """Container facts for one video file: frame pts in decode order sorted, time base, size as shown (pixels
    that are not square made square, prepare/display.py; a display rotation of 90 or 270 degrees swaps the stored
    width and height; label/frames.py upright turns the decoded frames the same way), codec. A file stored with
    pixels that are not square, or mirrored, also says so ("sar", "mirror")."""
    from prepare import display
    with open_checked(path) as c:
        st = video_stream(c, path)
        if st.codec_context is None:
            raise ValueError('the recorded video stream has no decodable codec context')
        pts = presented_pts(c, st)
        rate = st.average_rate or st.guessed_rate
        w, h, tb, codec = st.codec_context.width, st.codec_context.height, st.time_base, st.codec_context.name
    geom = display.geometry(str(path))
    extra = {}
    if tuple(geom["stored"]) == (w, h) and display.needs_resample(geom):
        w, h = display.square_size(geom)
        extra["sar"] = f"{geom['sar'].numerator}:{geom['sar'].denominator}"
    if geom["mirror"]:
        extra["mirror"] = True
    rot = display_rotation(path)
    if rot in (90, 270):
        w, h = h, w
    return {"pts": np.asarray(pts, dtype=np.int64), "time_base": tb, "width": w, "height": h,
            "codec": codec, "fps": float(rate) if rate else None, "rotation": rot, **extra}


def has_readable_owned_picture(path: Path, facts: dict) -> bool:
    """A packet index is not footage. Prove at least one undamaged decoded picture inside the owned PTS set."""
    import av
    owned = {int(value) for value in facts['pts']}
    if not owned:
        return False
    last, reference_damaged = max(owned), False
    with open_video(path) as source:
        stream = video_stream(source, path)
        if stream.codec_context is None:
            return False
        stream.codec_context.thread_count = 1
        source.seek(min(owned), stream=stream, backward=True, any_frame=False)
        for packet in beating(source.demux(stream)):
            try:
                pictures = packet.decode()
            except av.error.FFmpegError:
                reference_damaged = True
                continue
            for picture in pictures:
                if picture.key_frame:
                    reference_damaged = False
                reference_damaged |= picture.is_corrupt
                if picture.pts in owned and not reference_damaged:
                    return True
                if picture.pts is not None and picture.pts > last:
                    return False
            if packet.dts is not None and packet.dts > last:
                break
    return False


def open_cameras(files: dict, extra: dict) -> dict:
    """{view: probe} of the cameras of one episode ({view: (camera name, path)}) that open, each probed on its own, so
    one camera that cannot be opened never costs the episode. A camera that cannot be opened, or holds no frame, is
    taken out of files and is a camera_not_decodable issue on extra naming it and why, and is listed among the unused
    cameras; the camera first in row order of the rest is the episode's anchor, as board/clips.py drop_cameras makes
    it when a main camera does not decode. Raises, naming every camera and why, only when none opens."""
    prs = {}
    broken = {}
    for v, (name, path) in list(files.items()):
        try:
            prs[v] = probe(Path(path))
            if not len(prs[v]["pts"]):
                raise ValueError("it holds no frame")
        except Exception as e:  # noqa: BLE001 - PyAV on upload bytes raises many types; named in broken
            broken[v] = (name, plain_error(e))
            prs.pop(v, None)
            del files[v]
    note_broken_cameras(extra, dict(broken.values()), bool(files))
    return prs


# A stretch at the start or end of an episode that one of its streams does not cover is a recorder starting up or
# stopping, no data issue, while it is within EDGE_SLACK_S and within EDGE_SLACK_SHARE of the episode: half a second is
# nothing in a minute of footage, but 40 percent of a 1 s episode is a stream that missed it, so a short episode still
# gets its issue.
EDGE_SLACK_S = 0.5
EDGE_SLACK_SHARE = 0.1


def edge_slack(span_s: float) -> float:
    """The lead or tail of an episode of span_s seconds that a stream may miss without a data issue: the smaller of
    EDGE_SLACK_S and EDGE_SLACK_SHARE of the episode. Cameras, depth, signals and arm state all use this boundary
    so no span called missing is shown as recorded stillness."""
    return min(EDGE_SLACK_S, EDGE_SLACK_SHARE * span_s)


def camera_span_issues(extra: dict, times: dict, anchor: str, names: dict, ctx: dict) -> None:
    """Record camera coverage relative to the reader-selected labeling anchor. The source need not declare that
    anchor primary or require all cameras to share its span. Anchor coverage differences are handling notes, with
    raw-clock spans retained; they do not establish a camera failure. Derived prose uses the explicit consumer origin
    when present, otherwise the anchor start. Other camera spans are preserved without shortening the anchor."""
    step = lambda t: float(np.median(np.diff(t))) if len(t) > 1 else 1 / 30
    span = {v: (float(t[0]), float(t[-1]) + step(t)) for v, t in times.items() if len(t)}
    if anchor not in span:
        return
    a0, a1 = span[anchor]
    origin = float(ctx.get("clock_zero_s", a0) or 0.0)
    found = {}
    slack = edge_slack(a1 - a0)
    label = lambda v: f"{(ctx.get('cameras') or {}).get(v, {}).get('key') or names[v]} camera"
    for v, (t0, t1) in span.items():
        if v == anchor:
            continue
        if t1 < a1 - slack:
            add_issue(found, "camera_coverage_partial", f"The {label(v)} video ends at {t1 - origin:.2f} s, before the episode ends at "
                                             f"{a1 - origin:.2f} s, so it shows nothing after that.",
                      camera=names[v], t0_s=t1 - origin, t1_s=a1 - origin)
        if t0 > a0 + slack:
            add_issue(found, "camera_coverage_partial", f"The {label(v)} video starts at {t0 - origin:.2f} s, after the episode "
                                             "starts, so it shows nothing before that.",
                      camera=names[v], t0_s=0.0, t1_s=t0 - origin)
    later = [v for v, (_, t1) in span.items() if t1 > a1 + slack]
    if later:
        end = max(span[v][1] for v in later)
        add_issue(found, "main_camera_short", f"The {label(anchor)} video selected as the labeling anchor ends at "
                                              f"{a1 - origin:.2f} s, while the {_and_words([label(v) for v in later])} "
                                              f"{'goes' if len(later) == 1 else 'go'} on to {end - origin:.2f} s; that "
                                              "part is shown on the board but not labelled.",
                  camera=names[anchor], t0_s=a1 - origin, t1_s=end - origin)
    earlier = [v for v, (t0, _) in span.items() if t0 < a0 - slack]
    if earlier:
        start = min(span[v][0] for v in earlier)
        add_issue(found, "main_camera_short", f"The {label(anchor)} video selected as the labeling anchor starts "
                                              f"{a0 - start:.2f} s after the {_and_words([label(v) for v in earlier])}"
                                              "; what was recorded before it is not labelled or shown.",
                  camera=names[anchor], t0_s=start - origin, t1_s=0.0)

    stored = shift_context_times(found, float(ctx.get("clock_zero_s") or 0.0))
    for issue in stored.get("reader_issues") or []:
        if issue not in extra.setdefault("reader_issues", []):
            extra["reader_issues"].append(issue)


def unshown_not_decodable(extra: dict, name: str) -> None:
    """A camera the model is not shown none of whose frames could be read, named as a camera_not_decodable issue on
    extra, since the board cannot show it either."""
    add_issue(extra, "camera_not_decodable", f"No frame of the camera {name}, which the model is not shown, could be "
                                             "decoded, so the board cannot show it.", camera=name)


def note_broken_cameras(extra: dict, broken: dict, any_left: bool) -> None:
    """The cameras ({camera name: why}) that could not be opened, each a camera_not_decodable issue on extra and an
    unused camera with its reason (open_cameras); raises, naming every one, when no camera of the episode is left."""
    if not any_left:
        raise ValueError("no camera of the episode could be opened ("
                         + "; ".join(f"{name}: {why}" for name, why in broken.items()) + ")")
    for name, why in broken.items():
        kind = "camera_not_aligned" if isinstance(why, PackedOwnershipError) else "camera_not_decodable"
        add_issue(extra, kind, f"The camera {name} could not be opened ({why}), so the episode is "
                                                 "labelled and shown without it.", camera=name)
        extra.setdefault("source", {}).setdefault("unused_cameras", []).append(f"{name} (could not be opened: {why})")


def seconds(pr: dict) -> np.ndarray:
    t = pr["pts"].astype(np.float64) * float(pr["time_base"])
    return t - t[0] if len(t) else t


def measured_fps(t: np.ndarray) -> float | None:
    """A clock's frame rate from its median step (seconds), or its frames' rate over their span when that median is no
    frame interval: stamps a few microseconds apart, or frames stamped 1, 2 or 3 intervals apart
    (frame_rate.measured_rate)."""
    from prepare.frame_rate import measured_rate
    return measured_rate(t, min_step=1e-6, digits=3)


def nearest(src_t: np.ndarray, q: np.ndarray) -> np.ndarray:
    if len(src_t) == 1:
        return np.zeros(len(q), dtype=np.int32)
    i = np.clip(np.searchsorted(src_t, q), 1, len(src_t) - 1)
    return np.where(np.abs(src_t[i - 1] - q) <= np.abs(src_t[i] - q), i - 1, i).astype(np.int32)


# Camera words, each matched whole (_names_word), so laptop_cam is not a top camera and handle_cam is not on a hand.
# ZED X and ZED Mini name themselves zedx, zedm and zedxm, a top-down camera topdown and a front one frontal.
SCENE_WORDS = (("top", "topdown"), "high", "head", "overhead", "exo", ("front", "frontal"), "scene", "main",
               ("cam", "camera"))
FIXED_WORDS = ("top", "topdown", "high", "overhead", "exterior", "front", "frontal", "scene", "exo", "zed", "zedm",
               "zedx", "zedxm", "stereo", "low", "static", "third")
MOUNTED_WORDS = ("wrist", "hand", "handheld", "gripper", "arm", "eef", "ee")
SIDE_WORDS = {"l": "left", "left": "left", "r": "right", "right": "right"}
# words that appear in camera, topic and field names glued to the words the matchers look for (jointpos, depthmap,
# wristview, cmdvel, leaderarm, zedmini, thirdperson, shoulderpan) without being looked for themselves; with every
# matcher's own words they are the vocabulary a glued run of letters is split into (name_vocabulary)
NAME_WORDS = ("state", "states", "observation", "robot", "base", "follower", "operator", "qpos", "flex", "pan",
              "lift", "width", "map", "img", "view", "eye", "mini", "person", "body", "odom", "info", "meta", "step",
              "ego")


def tokens(name: str) -> list[str]:
    """Words of a camera name: split on non-letters and camelCase (cam_left_wrist, leftCam, /robot0/wrist_l)."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return [t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t]


def name_vocabulary() -> frozenset:
    """Every word a name matcher looks for (the word sets of _names_word's callers and side words) and the
    common words of names (NAME_WORDS): the only words word_tokens splits a glued run of letters into."""
    global _NAME_VOCABULARY
    if _NAME_VOCABULARY is None:
        sets = (SCENE_WORDS, FIXED_WORDS, MOUNTED_WORDS, SIDE_WORDS, NAME_WORDS, SENSING_WORDS, TOUCH_WORDS,
                COMMAND_WORDS, ACTION_WORDS, NOT_RGB_WORDS, TEXT_WORDS, TIME_WORDS, STATE_GRIPPER_WORDS,
                STATE_JOINT_WORDS, STATE_POSITION_WORDS, STATE_NOT_POSITION_WORDS, STATE_FRAME_WORDS, STATE_AXIS_WORDS,
                GENERIC_VIDEO_WORDS, DEPTH_WORDS)
        flat = lambda ws: [x for w in ws for x in (w if isinstance(w, tuple) else (w,))]
        _NAME_VOCABULARY = frozenset(w for ws in sets for w in flat(ws))
    return _NAME_VOCABULARY


_NAME_VOCABULARY = None
_GLUED = {}
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)


def glued_words(run: str) -> tuple:
    """A run of letters as the known words it is glued from (leftwrist is left and wrist, jointcmd is joint and cmd),
    when the whole run is exactly a sequence of words of three or more letters of name_vocabulary (the last one may
    be plural), the fewest of them; otherwise the run itself, one word, so laptop never yields top, interaction never
    action and backstop never top. A run that is a known word stays whole (gripper is not grip and per). A piece is
    never longer than the longest known word and its plural, so the split takes time in proportion to the run's
    length (a run of 3000 cams is read in milliseconds, not the 22s that trying every split took)."""
    if run not in _GLUED:
        vocab = name_vocabulary()
        # the one rule on a piece's length: three letters or more, so posts is never pos and ts
        known = lambda w, last=True: len(w) >= 3 and (w in vocab or last and w.endswith("s") and w[:-1] in vocab)
        longest = max(map(len, vocab)) + 1
        # count[j], back[j]: the fewest words covering run[:j] and where the last of them starts
        count, back = {0: 0}, {}
        if not known(run):
            for i in range(len(run)):
                if i in count:
                    for j in range(i + 1, min(len(run), i + longest) + 1):
                        if known(run[i:j], j == len(run)) and (j not in count or count[i] + 1 < count[j]):
                            count[j], back[j] = count[i] + 1, i
        words, j = [], len(run)
        while j in back:
            words.append(run[back[j]:j])
            j = back[j]
        _GLUED[run] = tuple(reversed(words)) or (run,)
    return _GLUED[run]


def word_tokens(name) -> list[str]:
    """The words of a name that every name-word match reads (_names_word, side_of, recorded_state_identity). A name is
    split at separators (anything but a letter or digit) and camelCase (tokens), each piece again between letters and
    digits, and a glued run of letters into known words (glued_words: leftwrist, jointpos, RGBCamera). Digits are their
    own pieces and never form a word, and a word of one or two letters (l, r, ee) counts only when it stood alone
    between separators: l515 and r1_head_camera name no side, cam_3ee4f names no end effector. A uuid, or a run of
    eight or more hex digits, is an id, kept whole, so its letters never read as words (an eef1 group is not eef)."""
    out = []
    for t in tokens(UUID.sub(lambda m: m[0].replace("-", ""), str(name))):
        if re.fullmatch(r"[0-9a-f]{8,}", t) and re.search(r"[0-9]", t) and re.search(r"[a-f]", t):
            out.append(t)
            continue
        runs = re.findall(r"[a-z]+|[0-9]+", t)
        for run in runs:
            if run.isdigit():
                out.append(run)
            elif len(run) > 2:
                out += glued_words(run)
            elif len(runs) == 1:
                out.append(run)
    return out


def side_of(name: str) -> str | None:
    """left / right when a word of the name (word_tokens) is the side or its letter (left, leftCam, l), else None."""
    for tk in word_tokens(name):
        if tk in SIDE_WORDS:
            return SIDE_WORDS[tk]
    return None


JOINT_DIMS = 7                     # six joints and a gripper per arm, as state_layout and the checks read state


def recorded_state_identity(source=None, names=None) -> dict:
    """One native arm group's claims, distinguishing missing identity from conflicting recorded sides."""
    names = [str(n) for n in names] if names is not None else []
    def sides(name):
        return {SIDE_WORDS[tk] for tk in word_tokens(name) if tk in SIDE_WORDS}
    said = sides(source) if isinstance(source, str) else set()
    for name in names:
        said.update(sides(name))
    return {"status": "conflict" if len(said) > 1 else "known" if said else "absent",
            "side": next(iter(said)) if len(said) == 1 else None, "source": source, "names": names}


def recorded_state_side(source=None, names=None) -> str | None:
    """A single state's recorded side, from its source path or its value names, never its cameras."""
    return recorded_state_identity(source, names)["side"]


def state_contract_actors(ctx: dict, count: int) -> list[str] | None:
    """An explicit source schema can establish ordered sides when native value names do not.
    A saved actor list alone is not evidence for newly read groups with absent recorded identity."""
    contract = ctx.get("state_actor_contract") or {}
    names = contract.get("actors") if isinstance(contract, dict) else None
    if isinstance(names, list) and len(names) == count and all(name in ("left", "right") for name in names) \
            and len(set(names)) == count and isinstance(contract.get("source"), str) and contract["source"]:
        return names
    return None


def record_state_groups(ctx: dict, groups: list[tuple]) -> None:
    """Keep source claims in numeric group order before selected arrays or streams leave the signals.
    Each seven value group has its own identity. Conflicting claims never establish a wrist mapping, and
    repeated side labels identify separate groups without proving which one belongs to a mounted camera."""
    identities = []
    for source, names, dims, *width in groups:
        # a group is read by JOINT_DIMS values per arm, or by the width of its arms (state_arm_width) when it gives one
        width = width[0] if width and width[0] else JOINT_DIMS
        for start in range(0, dims, width):
            identities.append(recorded_state_identity(source, names[start:start + width] if names else None))
    ctx["state_identities"] = identities
    if len(identities) == 1:
        ctx.update(state_identity=identities[0], state_side=identities[0]["side"])
    for g, identity in enumerate(identities):
        source = identity["source"]
        claim = f"source {source!r}, value names {identity['names']!r}"
        if identity["status"] == "conflict":
            who = "The recorded state" if len(identities) == 1 else f"Recorded state group {g + 1}"
            actor = "its one actor" if len(identities) == 1 else "this actor"
            add_issue(ctx, "state_identity_conflict", f"{who} names conflicting left and right sides "
                      f"({claim}); {actor}'s side is unknown and it is assigned to no mounted camera.",
                      signal=str(source) if source is not None else None)
    sides = [i["side"] for i in identities]
    repeated = [side for side in ("left", "right") if sides.count(side) > 1]
    if repeated:
        claims = "; ".join(f"group {g + 1}, source {i['source']!r}, value names {i['names']!r}"
                           for g, i in enumerate(identities))
        ctx["state_identity_note"] = (
            f"Separate recorded state groups name the same side ({', '.join(repeated)}). Each keeps its group "
            f"number and values; no mounted camera can be assigned uniquely from these claims ({claims}).")
    elif len(identities) > 1 and all(i["status"] == "absent" for i in identities) \
            and state_contract_actors(ctx, len(identities)) is None:
        claims = "; ".join(f"group {g + 1}, source {i['source']!r}, value names {i['names']!r}"
                           for g, i in enumerate(identities))
        ctx["state_identity_note"] = (
            "The recorded state groups establish no left or right side and no explicit ordered side contract "
            f"({claims}). Each keeps its group number and values; no mounted camera is assigned to any group.")


def record_state_identity(ctx: dict, source=None, names=None, dims: int = JOINT_DIMS, width: int = JOINT_DIMS) -> None:
    """Record the ordered groups of one state vector, width values per arm, through the same rule as split source
    streams."""
    record_state_groups(ctx, [(source, names, dims, width)])


def is_mount_named(name: str) -> bool:
    return _names_word(name, MOUNTED_WORDS)


def mounted_side(name: str) -> str | None:
    """The side of a camera mounted on an arm or gripper: it names a side, and either names the mount
    (wrist, hand, gripper) or names nothing that says fixed (overhead_left, exterior_image_1_left and a
    stereo pair's /zed/left are fixed cameras with a side, not wrist cameras)."""
    side = side_of(name)
    if side is None:
        return None
    if is_mount_named(name):
        return side
    return None if _names_word(name, FIXED_WORDS) else side


def scene_rank(name: str) -> int:
    """Prefer an overhead / head / front camera as the scene camera when several are unnamed: the first of SCENE_WORDS
    the name says as a whole word."""
    for i, w in enumerate(SCENE_WORDS):
        if _names_word(name, w if isinstance(w, tuple) else (w,)):
            return i
    return 99


MAX_EXTRA_CAMERAS = 4  # cameras beyond the scene and two mounted ones, sent to the model too; more are listed unused
# a view whose name says it senses touch (a GelSight or DIGIT image, a tactile heatmap) is never the scene camera or the
# camera on a gripper: it is another view, named as the dataset names it, and the pair of them (left and right) are two
# sensors, not the two eyes of one stereo camera. A camera and a signal say touch with the words of TOUCH_CORE; a camera
# also with a tactile camera's brand or picture (gelsight, digit, xense, heatmap), and a signal with what it measures (a
# pressure, a contact flag, a force, a force-sensing resistor or a piezo pad). A signal never uses the camera words,
# since digit also names a finger in a hand pose (hand.digits, digit_1_tip).
TOUCH_CORE = ("tactile", "touch", "visuotactile", "haptic", "taxel", "skin")
SENSING_WORDS = TOUCH_CORE + ("gelsight", "digit", "xense", "heatmap")
TOUCH_WORDS = TOUCH_CORE + ("pressure", "contact", "force", "fsr", "piezo")
# a name with one of these words is a command, not a measurement (action.gripper_force, gripper_force_cmd)
COMMAND_WORDS = ("action", "cmd", "command", "commanded", "target", "setpoint", "goal", "desired")


def _names_word(name: str, words) -> bool:
    """Whether a word of a name (word_tokens) is one of words, alone, plural or numbered (tactile, tactiles, digit_0,
    fsr0), never as part of a longer word: digital is not digit, reinforcement is not force, laptop is not top and
    interaction is not action. Every match of a word in a camera, topic, field or file name goes through here."""
    for t in word_tokens(name):
        if t in words or (t.endswith("s") and t[:-1] in words):
            return True
    return False


def is_sensing(name: str) -> bool:
    """Whether a camera's name says it senses touch (SENSING_WORDS): a GelSight or DIGIT image, a tactile heatmap.
    A brand written in camel case (GelSight, GelSightLeft) splits into two words, so adjacent words are also read
    joined."""
    if _names_word(name, SENSING_WORDS):
        return True
    words = word_tokens(name)
    return any(a + b in SENSING_WORDS for a, b in zip(words, words[1:]))


def names_touch(name: str) -> bool:
    """Whether a signal's name says it measures touch (TOUCH_WORDS: right_pressure, tactile_left_raw, right_contact)
    and is not a command (COMMAND_WORDS): a commanded force is not a measured one."""
    return _names_word(name, TOUCH_WORDS) and not _names_word(name, COMMAND_WORDS)


def assign_views(names: list[str], rig: str, tactile=(), prefer=None) -> tuple[dict, list]:
    """{view: camera name}: one scene and two mounted cameras by role, then every other camera as extra1, extra2, ...
    (up to MAX_EXTRA_CAMERAS, in the scene cameras' rank order), and the names left unused. A camera whose name says
    it senses touch, and every name in tactile (the cameras label/camera_class.py classes as a tactile sensor's own
    image, prepare/camera_slots.py), is never a scene or mounted camera, so never the anchor. prefer(name), when given,
    ranks the scene cameras before their names do (the anchor evidence, prepare/camera_slots.py)."""
    out = {}
    tactile = set(tactile)
    sensing = [nm for nm in names if is_sensing(nm) or nm in tactile]
    # names that also say wrist/hand/gripper take a side before names that only carry a side
    for nm in sorted((n for n in names if n not in sensing), key=lambda n: (0 if is_mount_named(n) else 1, n)):
        v = mounted_side(nm)
        if v and v not in out:
            out[v] = nm
    rest = sorted((nm for nm in names if nm not in out.values() and nm not in sensing),
                  key=lambda s: ((prefer(s),) if prefer else ()) + (scene_rank(s), s))
    if rest:
        out["exo"] = rest[0]
    if rig == "handheld_gripper" and list(out) == ["exo"]:
        # one camera on a handheld rig is the gripper's own camera (FastUMI single_arm), not a scene camera
        out = {"right": out["exo"]}
    # the other eye of a stereo camera already shown (/zed/left/image and /zed/right/image) adds a near-copy of its
    # picture, so it is left out; every other camera is sent
    for nm in rest[1:] + sorted(sensing):
        n_extra = sum(1 for k in out if k.startswith("extra"))
        if n_extra < MAX_EXTRA_CAMERAS and (nm in sensing or not any(_stereo_twin(nm, c) for c in out.values())):
            out[f"extra{n_extra + 1}"] = nm
    unused = [nm for nm in names if nm not in out.values()]
    return out, unused


def unshown_why(name: str, rig: str, shown: list[str]) -> str:
    """Why the model is not shown a camera pick_cameras left unused, in words for the board."""
    if not_rgb(name):
        return "not a colour camera (depth, infrared, thermal or a mask), so the model is not shown it"
    if rig == "ego_head":
        return "the model is shown one head camera"
    if any(_stereo_twin(name, c) for c in shown):
        return "the other eye of a stereo camera the model is shown"
    return f"beyond the {MAX_EXTRA_CAMERAS} extra cameras the model is shown"


def unshown_entry(name: str, path: Path, why: str, base_s: float = 0.0, n_frames: int | None = None,
                  start_s: float = 0.0, fps: float | None = None) -> dict | None:
    """One camera the model is not shown, as context.json's unshown_cameras holds it (the module docstring); its frame
    count and rate from the file when not given. None when the file cannot be read."""
    if n_frames is None or fps is None:
        try:
            pr = probe(Path(path))
        except Exception:  # noqa: BLE001 - PyAV on upload bytes raises many types; a None entry is named by set_unshown
            return None
        n_frames = len(pr["pts"]) if n_frames is None else n_frames
        fps = fps or measured_fps(seconds(pr)) or declared_fps(pr, required=True)
    if not n_frames:
        return None
    return {"name": str(name), "why": why, "packed": str(Path(path).resolve()), "base_s": round(float(base_s), 6),
            "n_frames": int(n_frames), "start_s": round(float(start_s), 6),
            "fps": round(float(fps), 3) if fps else None}


UNSHOWN_NOT_READ = "unshown_camera_not_decodable"   # board/clips.py UNSHOWN_NOT_DECODABLE, the same problem


def set_unshown(ctx: dict, found: list[tuple[str, dict | None]]) -> None:
    """ctx's unshown_cameras from [(camera, its unshown_entry)]. A camera whose entry is None (its file does not read
    or holds no frame) is a reader issue naming it, so it is never only counted among the videos left out."""
    kept = [e for _, e in found if e]
    if kept:
        ctx["unshown_cameras"] = kept
    for name, e in found:
        if e and e.get("camera_clock"):
            add_camera_clock_issue(ctx, e["camera_clock"], f"{name} frames. {e['camera_clock']['what']}", camera=name)
        if not e:
            add_issue(ctx, UNSHOWN_NOT_READ, f"The camera {name}, which the model is not shown, could not be read, so "
                                             "the board cannot play it either.", camera=name)


def _stereo_twin(a: str, b: str) -> bool:
    """True when two camera names differ only by a left/right word (the two eyes of one stereo camera)."""
    swap = lambda s: re.sub(r"left|right", lambda m: {"left": "right", "right": "left"}[m.group(0).lower()], s,
                            flags=re.I)
    return a != b and swap(a).lower() == b.lower()


# a camera whose name says it is not a colour picture: depth, confidence, disparity, a mask or segmentation, thermal,
# infrared, or a visualisation. Matched by whole words (not_rgb): the pattern it replaced matched inside words, so
# segway_cam, a conference room and visual_top were taken for masks and confidence maps. A RealSense infra1 stream is
# a grey picture of the scene the model has been shown as a camera, and stays one
NOT_RGB_WORDS = ("depth", "conf", "confidence", "disparity", "mask", "seg", "segmentation", "thermal", "infrared",
                 "ir", "vis")


def not_rgb(name: str) -> bool:
    """Whether a camera's name says it is not a colour picture (NOT_RGB_WORDS), by whole words (_names_word)."""
    return _names_word(name, NOT_RGB_WORDS)


# a topic of notes names one of these words (/task, /language_instruction, /annotations), whole (_names_word)
TEXT_WORDS = ("instruction", "task", "subtask", "annotation", "language", "prompt")


def names_text(topic: str) -> bool:
    return _names_word(topic, TEXT_WORDS)


def names_annotation(file_name: str) -> bool:
    """Whether a file's name says it holds annotations (annotations.parquet, task_annotation_v2.json, auto_annotated)."""
    return _names_word(file_name, ("annotate", "annotated", "annotation"))


TEXT_MSGS_MAX = 50           # a text topic with more distinct messages than this is a log (a heartbeat), not notes
# a topic named for the task itself (/task, /instruction), which a sub-topic (/task/subtask, /task/health) is not
TASK_TOPIC_NAME = re.compile(r"(language_)?(instruction|task|task_description|prompt|goal)", re.I)
# a topic named for the task's timed steps (MicroAGI's /task/subtask)
STEP_TOPIC_NAME = re.compile(r"sub_?tasks?|steps?", re.I)


def _is_step(topic: str) -> bool:
    return bool(STEP_TOPIC_NAME.fullmatch(topic.rstrip("/").rsplit("/", 1)[-1]))


def add_text(texts: dict, counts: dict, topic: str, t_ns: int, x) -> None:
    """One text message into texts[topic], (log time ns, text) in time order. A step topic keeps every message as the
    dataset sent it (MicroAGI sends one per short window, so ten windows of the same step are ten steps); any other
    topic keeps a message repeated until the next one (a re-sent instruction, a heartbeat) once."""
    seq = texts.setdefault(topic, [])
    counts[topic] = counts.get(topic, 0) + 1
    if not seq or seq[-1][1] != x or _is_step(topic):
        seq.append((t_ns, x))
# camera channels: compressed images or video (Foxglove, ROS CompressedImage), and raw images, which ROS 2 records
# by default (sensor_msgs/Image, foxglove.RawImage). read.js mcapSummary, the same schemas.
RAW_IMAGE_SCHEMA = re.compile(r"(^|/)(msg/)?Image$|RawImage$", re.I)
CAMERA_SCHEMA = re.compile(r"compressedvideo|compressedimage|(^|/)(msg/)?Image$|RawImage$", re.I)


def raw_image(msg):
    """A raw image message (sensor_msgs/Image, foxglove.RawImage) as an RGB PIL image, or None for an encoding that
    is not a colour or grey picture (depth, 16-bit)."""
    from PIL import Image
    w, h = mcap_image_uint(msg, 'width'), mcap_image_uint(msg, 'height')
    enc = str(_field(msg, "encoding") or "").lower()
    data = mcap_camera_bytes(msg)
    step = mcap_image_uint(msg, 'step')
    ch = {"rgb8": 3, "bgr8": 3, "8uc3": 3, "rgba8": 4, "bgra8": 4, "8uc4": 4, "mono8": 1, "8uc1": 1}.get(enc)
    if not (w and h):
        raise McapPayloadError('Raw image dimensions must be positive')
    if ch:
        step = step or w * ch
        if step < w * ch or len(data) < step * h:
            raise McapPayloadError('Raw image stride or byte count does not cover its dimensions')
        a = np.frombuffer(data, np.uint8, count=step * h).reshape(h, step)[:, :w * ch].reshape(h, w, ch)
        if enc in ("bgr8", "8uc3", "bgra8", "8uc4"):
            a = a[:, :, [2, 1, 0]]
        elif ch == 4:
            a = a[:, :, :3]
        return Image.fromarray(np.ascontiguousarray(a if ch != 1 else a[:, :, 0]), "RGB" if ch != 1 else "L").convert("RGB")
    if enc in ("yuv422", "uyvy", "yuyv", "yuv422_yuy2"):
        import av
        fmt = "uyvy422" if enc in ("yuv422", "uyvy") else "yuyv422"
        step = step or w * 2
        if w % 2 or step < w * 2 or len(data) < step * h:
            raise McapPayloadError('YUV422 image dimensions, stride or byte count are invalid')
        a = np.frombuffer(data, np.uint8, count=step * h).reshape(h, step)[:, :w * 2]
        return av.VideoFrame.from_ndarray(np.ascontiguousarray(a).reshape(h, w, 2), format=fmt).to_image()
    return None


def names_depth(name: str) -> bool:
    """Whether a camera, topic or field name says depth as a word (/camera/depth/image_raw, observation.images.depth;
    never depthai_rgb)."""
    return _names_word(name, ("depth",))


def depth_image(msg) -> tuple[np.ndarray, float | None] | None:
    """Decode recorded depth pixels. ROS 16UC1 and 32FC1 declare millimetres and metres respectively.
    A generic mono16 or PNG image does not establish physical units."""
    import io
    enc = str(_field(msg, "encoding") or _field(msg, "format") or "").lower()
    data = mcap_camera_bytes(msg)
    w, h = mcap_image_uint(msg, 'width'), mcap_image_uint(msg, 'height')
    step = mcap_image_uint(msg, 'step')
    if w or h or enc in ('16uc1', 'mono16', '32fc1'):
        if not (w and h):
            raise McapPayloadError('Raw depth dimensions must be positive')
        if enc in ('16uc1', 'mono16', '32fc1'):
            dtype = np.dtype(('>' if _field(msg, 'is_bigendian') else '<') + ('f4' if enc == '32fc1' else 'u2'))
            step = step or w * dtype.itemsize
            if step < w * dtype.itemsize or len(data) < h * step:
                raise McapPayloadError('Raw depth stride or byte count does not cover its dimensions')
            a = np.ndarray((h, w), dtype=dtype, buffer=data, strides=(step, dtype.itemsize)).copy()
            return a, 1.0 if enc == '32fc1' else 0.001 if enc == '16uc1' else None
        return None
    i = data.find(b"\x89PNG")
    if i < 0:
        return None
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(data[i:]))
        a = np.asarray(im)
    except (OSError, ValueError):
        return None
    if a.ndim != 2:
        return None
    if enc.startswith('32fc1;') and 'compresseddepth' in enc:
        # ROS codec reconstruction, retaining decoded floats rather than treating inverse readings as depth.
        # https://github.com/ros-perception/image_transport_plugins/blob/rolling/compressed_depth_image_transport/src/codec.cpp
        import struct
        if i != 12 or data[i + 24] != 16:
            return None
        format_id, quant_a, quant_b = struct.unpack('<iff', data[:12])
        if format_id != 0 or not np.isfinite([quant_a, quant_b]).all() or quant_a <= 0:
            return None
        depth = np.full(a.shape, np.nan, dtype=np.float32)
        valid = a != 0
        denominator = a.astype(np.float32) - np.float32(quant_b)
        np.divide(np.float32(quant_a), denominator, out=depth, where=valid)
        return depth, 1.0
    metric = enc.startswith("16uc1;") and "compresseddepth" in enc and data[i + 24] == 16
    return a.astype(np.uint16), (0.001 if metric else None)


def depth_picture(got, topic: str, ranges: dict):
    """A depth image (depth_image's (array, metres per unit), or None) drawn as a colour picture of near and far, as
    the board draws depth (label/depth.py picture): metric depth on its one fixed scale, depth of unknown unit on the
    range of the topic's first frame (kept in ranges, so a colour means the same reading in every frame). None when
    there is no depth image."""
    if got is None:
        return None
    from label import depth as dp
    a, scale = got
    if not scale and topic not in ranges:
        ranges[topic] = dp.scale_range([a])
    return dp.picture(a, {"scale_m": scale, "kind": "depth"}, ranges.get(topic))


def depth_partner(depth_topic: str, cams: dict) -> str | None:
    """Pair a uniquely named camera family, without treating topic names as pixel registration."""
    parts = [x for x in depth_topic.split("/") if x]
    scores = {}
    for v, t in cams.items():
        q = [x for x in t.split("/") if x]
        k = 0
        while k < min(len(parts), len(q)) and parts[k] == q[k]:
            k += 1
        scores[v] = k
    best = max(scores.values(), default=0)
    winners = [v for v, score in scores.items() if score == best]
    if best and len(winners) == 1:
        return winners[0]
    # Flat names such as /left-depth and /left-camera also declare a family.
    # Require the same complete location tokens, not merely a shared side word.
    roles = {'depth', 'color', 'colour', 'rgb', 'camera', 'image', 'images', 'raw',
             'compressed', 'aligned', 'to'}
    family = lambda topic: tuple(word for word in tokens(topic) if word not in roles)
    identity = family(depth_topic)
    matched = [view for view, topic in cams.items() if identity and family(topic) == identity]
    return matched[0] if len(matched) == 1 else None


def pick_cameras(topics: list[str], rig: str, all_topics: list[str] | None = None) -> tuple[dict, list]:
    """{view: topic} among an episode's cameras. A head-camera rig gets exactly one camera: the one the
    recording computes depth for when there is one (its primary camera), else the best-named one."""
    rgb = [t for t in topics if not not_rgb(t)] or list(topics)
    skipped = [t for t in topics if t not in rgb]
    if rig != "ego_head":
        vm, unused = assign_views(rgb, rig)
        return vm, unused + skipped

    def rank(t):
        base = t.rsplit("/", 1)[0] if "/" in t else ""
        has_depth = bool(base) and any(o != t and o.startswith(base + "/") and names_depth(o)
                                       for o in (all_topics if all_topics is not None else topics))
        return (0 if has_depth else 1, scene_rank(t), t)
    best = sorted(rgb, key=rank)[0]
    return {"exo": best}, [t for t in topics if t != best]


def camera_entry(view: str, name: str, pr: dict, rig: str) -> dict:
    return describe({"key": name, "name": _short(name, view), "width": pr["width"], "height": pr["height"],
                     "codec": pr["codec"]}, view, name, rig)


def camera_role_provenance(cam: dict, view: str, rig: str) -> str:
    """Separate camera-role claims from presentation slots, including older generated descriptions."""
    provenance = cam.get('role_provenance')
    if provenance in ('presentation', 'recorded_name', 'recorded', 'human', 'adapter'):
        return provenance
    desc = cam.get('desc')
    defaults = {EGO_DESC, 'the camera carried on the handheld gripper, looking along its fingers',
                'the camera carried on the LEFT-hand gripper, looking along its fingers',
                'the camera carried on the RIGHT-hand gripper, looking along its fingers'}
    unknown = str(desc or '').startswith('recorded camera ') and cam.get('mounting') == 'unspecified'
    if desc and desc not in defaults and not unknown:
        # Older specialized readers supplied descriptions checked on their native recordings.
        return 'adapter'
    identifier = cam.get('key') or cam.get('name') or ''
    if identifier in ('left', 'right', 'head', 'gripper', 'exo'):
        identifier = ''
    if view in ('left', 'right') and is_mount_named(identifier):
        return 'recorded_name'
    return 'presentation'


def camera_mounting(cam: dict, view: str, rig: str) -> str:
    """Descriptions are not structural mount proofs; keep affirmative source identities separately."""
    mounting = cam.get('mounting')
    if mounting in ('actor', 'gripper', 'wrist', 'head', 'fixed', 'scene'):
        return mounting
    if mounting == 'unspecified':
        return mounting
    identifier = cam.get('key') or cam.get('name') or ''
    if identifier in ('left', 'right', 'head', 'gripper', 'exo'):
        identifier = ''
    if view in ('left', 'right') and is_mount_named(identifier):
        return 'actor'
    return 'unspecified'


def describe(cam: dict, view: str, name: str, rig: str) -> dict:
    """Keep profile aliases separate from mount identities explicitly named by the source."""
    if view in ("left", "right") and rig != "ego_head":
        cam["name"] = view          # the side, as our boards name mounted cameras; the dataset's key stays in "key"
    if rig == "ego_head" and view == "exo":
        cam['name'] = 'head'
    elif rig == "handheld_gripper" and view in ("left", "right"):
        if view == "right" and side_of(name) != "right":
            cam['name'] = 'gripper'
    provenance = 'recorded_name' if view in ('left', 'right') and is_mount_named(name) else 'presentation'
    cam['role_provenance'] = provenance
    if provenance == 'presentation':
        cam.update(mounting='unspecified', desc=f'recorded camera {name}; its presentation slot does not establish camera mounting or viewpoint')
    else:
        cam['mounting'] = 'actor'
    return cam


def _short(name: str, view: str) -> str:
    base = re.sub(r"^(observation\.images\.|observation\.image\.|/)", "", name)
    base = re.sub(r"[^A-Za-z0-9_]+", "_", base).strip("_")
    # the words every video file of a camera carries (exo_cam-images-rgb is the camera exo_cam)
    words = [w for w in base.split("_") if w]
    kept = [w for w in words if w.lower() not in GENERIC_VIDEO_WORDS]
    return "_".join(kept or words)[:32] or view


# ---------------------------------------------------------------- shared helpers: notes and the task

def set_uploader_notes(ctx: dict, obj, files: bool = False) -> None:
    """The uploader's notes for an episode, as text for the prompt (uploader_annotation) and as sent (uploader_notes,
    which the board shows beside the labels). files: obj holds several note files, {file name: notes}."""
    text = annotation_text(obj, files)
    if not text:
        return
    ctx["uploader_annotation"] = text
    try:
        json.dumps(obj)
        ctx["uploader_notes"] = obj
    except (TypeError, ValueError):
        ctx["uploader_notes"] = text


def annotation_text(obj, files: bool = False) -> str | None:
    """The uploader's notes for an episode as text for the prompt (label/episode.py shows them as claims). Text over
    ANNOTATION_MAX_CHARS is cut; when obj holds several note files ({file name: notes}, files=True) the cut names the
    files whose notes it shortens or leaves out."""
    if obj in (None, "", {}, []):
        return None
    txt = (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)).strip()
    if len(txt) > ANNOTATION_MAX_CHARS:
        cut = "truncated"
        if files and isinstance(obj, dict):
            # where each file's notes sit in the text, from the pieces json.dumps joins: "{", then each '"name": notes'
            # with ", " between, then "}"
            at, ends, pos = [], [], 1
            for k, v in obj.items():
                n = len(json.dumps(str(k), ensure_ascii=False) + ": " + json.dumps(v, ensure_ascii=False))
                at.append(pos)
                ends.append(pos + n)
                pos += n + 2
            part = [k for k, a, e in zip(obj, at, ends) if a < ANNOTATION_MAX_CHARS < e]
            out = [k for k, a in zip(obj, at) if a >= ANNOTATION_MAX_CHARS]
            said = ([f"the end of {part[0]}"] if part else []) + ([f"all of {_and_words(out)}"] if out else [])
            if said:
                cut += ", " + " and ".join(said) + " left out"
        txt = txt[:ANNOTATION_MAX_CHARS] + f" [{cut}]"
    return txt or None


def instruction_from(obj) -> str | None:
    """A task text from an uploaded annotation, if it names one plainly."""
    if isinstance(obj, str):
        s = obj.strip()
        return s if s and len(s) < 400 and "\n" not in s else None
    if isinstance(obj, dict):
        for k in ("instruction", "task", "task_description", "language_instruction", "prompt", "goal"):
            v = obj.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    return None


def read_note(p: Path) -> tuple[object, str | None]:
    """Keep readable note claims even when their structure fails, with a separate reason that cannot become a task."""
    try:
        text = p.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as error:
        return None, plain_error(error)
    try:
        if p.suffix.lower() == ".json":
            return json.loads(text), None
        if p.suffix.lower() == ".jsonl":
            rows, bad = [], []
            for n, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    bad.append({"line": n, "text": line})
            if bad:
                lines = _and_words([str(row["line"]) for row in bad])
                return {"rows": rows, "unparsed_lines": bad}, f"JSON Lines {lines} did not parse; readable text was kept"
            return rows, None
    except ValueError as error:
        return text, plain_error(error)
    return text, None


NOTE_OWN_EXT = (".json", ".txt", ".jsonl", ".md")
# Shared text needs a note name; arbitrary dataset documentation does not establish an episode claim.
RECORDER_NOTE_WORDS = frozenset({"note", "notes", "annotation", "annotations", "meta", "metadata"})
# the plain text files named for the episode's task, and every note file read in an episode's folder by its name
TASK_NOTE_NAMES = ("instruction.txt", "task.txt")
NOTE_NAMES = ("annotations.json", "annotation.json", "meta.json") + TASK_NOTE_NAMES + ("annotations.jsonl", "notes.txt")
# the largest .json of an episode's folder read for its task or a depth scale: a recorder's metadata is small, and Data
# Review's page sends such a file only up to this size (read.js FOLDER_JSON_MAX) and names a larger one as not sent,
# so the reader never weighs a file the page would not have sent
NOTE_JSON_MAX_BYTES = 1_000_000


def files_by_name(d: Path) -> dict[str, list[Path]]:
    """The files of folder d by their lower case names, hidden files left out (hidden_part) as every reader leaves
    them. A note is looked up by its name in any case (Instruction.TXT is instruction.txt), one rule whether the
    filesystem tells case apart or not; on one that does not, a lookup by the lower case name had found the file while
    the listing of what was read held the other spelling. Lower case, not casefold, as read.js can only lowercase.
    While convert runs, a folder of the upload is listed once (upload_listings); callers only read the result."""
    kept = _UPLOAD_LISTINGS.get()
    if kept is not None and (got := kept["files"].get(Path(d))) is not None:
        return got
    out: dict[str, list[Path]] = {}
    if Path(d).is_dir():
        for p in sorted(Path(d).iterdir()):
            if p.is_file() and not hidden_part(p.name):
                out.setdefault(p.name.lower(), []).append(p)
    if kept is not None and _keepable(kept, d):
        kept["files"][Path(d)] = out
    return out


# What convert has learned about the upload's folders: their files (files_by_name), the trees under its metadata
# folders (_tree) and where each path resolves to (_resolved). The upload is not written to while convert reads it
# (readers write into out, and staging happens before), so each is looked up once per convert rather than once per
# episode per look: a LeRobot episode's notes are looked for in every camera folder of its chunk, each of about a
# thousand videos, five times while planning and once more when its notes are added, which made planning and finishing
# grow with the square of the upload's episodes. Folders at or under out, and out's own parent, are never kept: those
# are written while convert runs.
import contextlib  # noqa: E402
import contextvars  # noqa: E402
import functools  # noqa: E402

_UPLOAD_LISTINGS = contextvars.ContextVar("upload_listings", default=None)


@contextlib.contextmanager
def upload_listings(out: Path):
    """Keep the upload's folder listings, file trees and resolved paths for the duration of the block (one convert)."""
    out = Path(out).absolute()
    token = _UPLOAD_LISTINGS.set({"out": out, "files": {}, "trees": {}, "resolved": {}, "owners": {}})
    try:
        yield
    finally:
        _UPLOAD_LISTINGS.reset(token)


def _keepable(kept: dict, path) -> bool:
    """Whether what is learned about path may be kept: it is not where convert writes."""
    p = Path(path)
    p = p if p.is_absolute() else p.absolute()
    out = kept["out"]
    return not (p == out.parent or p == out or out in p.parents)


def _tree(d: Path) -> list[Path]:
    """sorted(d.rglob("*")), listed once per convert (upload_listings)."""
    kept = _UPLOAD_LISTINGS.get()
    if kept is not None and (got := kept["trees"].get(Path(d))) is not None:
        return got
    got = sorted(Path(d).rglob("*"))
    if kept is not None and _keepable(kept, d):
        kept["trees"][Path(d)] = got
    return got


def _resolved(p: Path) -> Path:
    """p.resolve(), looked up once per convert (upload_listings)."""
    kept = _UPLOAD_LISTINGS.get()
    if kept is None:
        return p.resolve()
    got = kept["resolved"].get(p)
    if got is None:
        got = p.resolve()
        if _keepable(kept, p):
            kept["resolved"][p] = got
    return got


def folder_json(d: Path) -> list[Path]:
    """The .json files of folder d in name order, the extension in any case (ep2.JSON)."""
    return [p for ps in files_by_name(d).values() for p in ps if p.suffix.lower() == ".json"]


def note_files(item: dict) -> list[Path]:
    """The note files of a video item that exist, in the order their notes are given: in the episode's note folder
    (note_folder) the notes named for the episode, then NOTE_NAMES, then each video's own .json, .txt, .jsonl and .md
    (top.txt beside top.mp4, or ep1.txt beside each camera folder's ep1.mp4); a video with no note folder (one of
    several episodes of its folder) has only its own. Names are compared in lower case (files_by_name)."""
    fs = [Path(f) for f in item["files"]]
    camera_files = [Path(f) for f in item.get("camera_files") or []]
    cands = [(f.parent, f.stem + x) for f in fs + camera_files for x in NOTE_OWN_EXT]
    nf = item.get("note_folder")
    if nf:
        named = [f"{name}{x}" for name in nf.get("aliases", [nf["name"]]) if name for x in (".json", ".txt")]
        cands = [(nf["dir"], n) for n in named + list(NOTE_NAMES)] + cands
    listing: dict[Path, dict] = {}
    out, seen = [], set()
    for d, n in cands:
        if d not in listing:
            listing[d] = files_by_name(d)
        for p in listing[d].get(n.lower(), []):
            if _resolved(p) not in seen:
                seen.add(_resolved(p))
                out.append(p)
    return out


def video_annotation_paths(item: dict, original_files: set[Path] | None = None) -> list[Path]:
    """Nested annotation folders belong to a sole video, including an original omitted source."""
    files = [Path(p) for p in item.get("files", [])]
    if len(files) != 1:
        return []
    home = files[0].parent
    candidates = original_files if original_files is not None else {
        p for p in home.rglob("*") if p.is_file() and not hidden(p, home)}
    videos = [p for p in candidates if p.parent == home and p.suffix.lower() in VIDEO_EXT]
    if len(videos) != 1:
        return []
    return sorted(p for p in candidates if home in p.parents and p.suffix.lower() == ".json"
                  and len(p.relative_to(home).parts) > 1
                  and set(tokens(p.relative_to(home).parts[0])) & {"annotation", "annotations"})


# What OpenAoE's atomic-action annotation (ego_annotation/ego_action_annotation.json: start_ts, end_ts and
# atomic_action rows) is, and what its clips are, said once for its dataset adapter (prepare/openaoe.py) and for the
# generic reader, which reads the same files in an upload (recorded_video_notes, video_views_episode)
ATOMIC_ACTION_NOTE = ("these action segments were generated automatically on a whole-second grid, many as fixed "
                      "5-second windows, so a boundary a second or two from the visible change is that resolution. A "
                      "wrong action, object or hand, or segments that stop following what the hands do, is what would "
                      "mislead someone training on them")
SEGMENT_CLIP_NOTE = ("crowd contributors record their own activities on a phone worn at the head; each clip is one "
                     "numbered segment of a longer recording, so a clip can start or end in the middle of an "
                     "activity, which is how the dataset is packaged")
# OpenAoE's clip folders, raw_<recording>_seg_<n>: one numbered segment of a longer recording
SEGMENT_CLIP_NAME = re.compile(r"raw_.+_seg_\d+")


def declares_openaoe(root, scope: dict) -> bool:
    """Whether an upload's own metadata names OpenAoE: the dataset description it declares (info.json, metadata.json
    or dataset.json, prepare/annotations.py) or the README at its root. Row fields (start_ts, end_ts) and folder names
    are shared by other uploads and establish nothing."""
    texts = [str(scope.get("collection_note") or "")]
    for name in ("README.md", "README.txt", "README"):
        path = Path(root) / name if root is not None and Path(root).is_dir() else None
        if path is not None and path.is_file() and path.stat().st_size <= NOTE_JSON_MAX_BYTES:
            texts.append(path.read_text(errors="replace"))
    return any("openaoe" in text.casefold() for text in texts)


def openaoe_notes(ctx: dict, folder: str = "") -> None:
    """OpenAoE's notes on an episode its upload establishes as OpenAoE (declares_openaoe): what its atomic action
    segments are, and, for a clip folder named as one numbered segment, how its clips are packaged."""
    if not (ctx.get("source") or {}).get("atomic_action_spans"):
        return
    if ATOMIC_ACTION_NOTE not in str(ctx.get("annotation_note") or ""):
        ctx["annotation_note"] = ATOMIC_ACTION_NOTE + ". " + str(ctx.get("annotation_note") or "")
    if SEGMENT_CLIP_NAME.fullmatch(str(folder)) and \
            SEGMENT_CLIP_NOTE not in str(ctx.get("collection_note") or ""):
        ctx["collection_note"] = "; ".join(x for x in (SEGMENT_CLIP_NOTE, ctx.get("collection_note")) if x)


def recorded_video_notes(item: dict) -> dict:
    """Read owned atomic action spans and device objects by structure, retaining every source field."""
    files = [Path(p) for p in item.get("files", [])]
    out = {"notes": {}, "read": [], "spans": [], "unresolved": [], "issues": [], "source": {}}
    if len(files) != 1:
        return out
    home = files[0].parent
    annotation_paths = video_annotation_paths(item)
    candidates = sorted(set(annotation_paths + folder_json(home)))
    for path in candidates:
        key = path.relative_to(home).as_posix()
        nf = item.get("note_folder")
        if nf and path.parent == home:
            owners, gone = named_for(path, nf["names"])
            if (gone or owners) and nf["episode"] not in owners:
                continue
        if path.stat().st_size > NOTE_JSON_MAX_BYTES:
            if path in annotation_paths:
                out["issues"].append({"kind": "metadata_limit", "text": f"{key} exceeds the "
                                      f"{NOTE_JSON_MAX_BYTES} byte note limit."})
            continue
        obj, error = read_note(path)
        if error:
            if path in annotation_paths:
                out["notes"][key] = obj
                out["read"].append(path)
                out["issues"].append({"kind": "metadata_unreadable", "text": f"{key} could not be parsed: "
                                      f"{error}. Its original text stays an attributed note."})
            continue
        rows = obj if isinstance(obj, list) else None
        atomic = rows is not None and (path in annotation_paths or any(
            isinstance(row, dict) and "atomic_action" in row for row in rows))
        device = isinstance(obj, dict) and isinstance(obj.get("deviceInfo"), dict)
        if not atomic and not device:
            continue
        out["notes"][key] = obj
        out["read"].append(path)
        if device:
            dev = obj["deviceInfo"]
            claim = {"source": key, "device": " ".join(
                dev[k] for k in ("brand", "model") if isinstance(dev.get(k), str) and dev[k])}
            params = obj.get("cameraParams")
            if isinstance(params, dict) and "resolution" in params:
                claim["resolution"] = params["resolution"]
            out["source"].setdefault("device_claims", []).append(claim)
        if not atomic:
            continue
        out["source"]["annotation_segments"] = out["source"].get("annotation_segments", 0) + len(rows)
        for index, row in enumerate(rows):
            claim = {"source": key, "row": index, "notes": row}
            if not isinstance(row, dict):
                out["unresolved"].append({**claim, "timing_reason": "annotation row is not an object"})
                continue
            raw = [row.get("start_ts"), row.get("end_ts")]
            claim["raw_times"] = raw
            try:
                if any(isinstance(t, bool) or not isinstance(t, (str, int, float)) for t in raw):
                    raise ValueError
                start, end = map(float, raw)
                if not np.isfinite([start, end]).all() or end < start:
                    raise ValueError
            except (ValueError, TypeError, OverflowError):
                out["unresolved"].append({**claim, "timing_reason": "missing or invalid recorded boundaries"})
                continue
            actions = row.get("atomic_action") or []
            if not isinstance(actions, list) or any(not isinstance(a, dict) for a in actions):
                out["unresolved"].append({**claim, "timing_reason": "atomic action fields are malformed"})
                continue
            labels = []
            for action in actions:
                text = " ".join(action[k] for k in ("verb", "object")
                                if isinstance(action.get(k), str) and action[k])
                hand = action.get("hand")
                if isinstance(hand, str) and hand:
                    text += " (" + ("both hands" if hand == "both" else hand + " hand") + ")"
                if text:
                    labels.append(text)
            scene = row.get("scene")
            label = "; ".join(labels) or (scene if isinstance(scene, str) and scene else "segment")
            step = {**claim, "t0": start, "t1": end, "label": label,
                    "timing_reason": "recorded start_ts and end_ts; no separate clock relation or precision claim"}
            if isinstance(row.get("success"), bool):
                step["ok"] = row["success"]
            out["spans"].append(step)
    claims = out["source"].get("device_claims", [])
    for key in ("device", "resolution"):
        values = [row[key] for row in claims if key in row]
        if values and all(value == values[0] for value in values):
            out["source"][key] = values[0]
        elif values:
            out["issues"].append({"kind": "device_metadata_disagree", "text":
                                  f"Recorded {key} claims disagree; each source remains attributed without "
                                  "choosing one claim."})
    return out


def episode_notes(item: dict) -> dict:
    """What an episode's note files give (note_files): "notes", each file's notes as sent under its path from the
    episode's note folder (ep1.txt, or top/ep1.txt in camera folders, whose folder names the camera);
    "instruction", the task text; "repeats", the notes whose whole text is the task, which need not be given again;
    "camera_notes", the notes that are about one of several cameras; "read", every file read; and "disagree", the
    folder .json files that name different tasks.

    The task comes from the first source that gives one, in this order: a JSON note's task keys (instruction_from),
    then instruction.txt or task.txt (TASK_NOTE_NAMES), then the text file named for the episode (ep1.txt), then a
    video's own .txt; a plain text file gives the task only as the whole of one line, and any other note is never the
    task. A video's own note (top.txt beside top.mp4) is the episode's when the episode is that one video. Beside
    several cameras it is about its camera: never the task beside differently named cameras (top.txt beside top.mp4
    and wrist.mp4), and in camera folders (top/ep1.txt, wrist/ep1.txt) the task only when every camera's own note gives
    the same one. A lower source is a note under its file name. When none gives a task, the note folder's other .json
    files (up to NOTE_JSON_MAX_BYTES) are searched for one that names it. A file named for nothing (named_for:
    session_meta.json) is a recorder's, which the folder's episodes share; one named for episodes that include this
    one (ep1_meta.json, ep1_ep2_summary.json) is theirs; one named for anything else (ep2_meta.json, an infrared
    video's file, top.json beside takes that each have a top camera, ep2.json beside the subfolder ep2 holding an
    episode) is never this episode's task, and one named for a take that is not in the upload (ep3.json beside ep1
    and ep2) is "absent". Its uploaded owners still read it, and its absent take is reported separately. A file
    named for this episode outranks a shared one, as a source
    more about the episode. When several of one rank name different tasks (task_key), none is guessed to be the task:
    each is a note under its file name, and "disagree" names them for a data issue. One that gives none, or is
    outranked, is not read (opened_notes) and is listed. A folder's own JSON remains shared even when a container or
    video in that folder has the same basename. A folder that is itself the sole episode keeps its primary note."""
    files = note_files(item)
    fs = [Path(f) for f in item["files"]]
    nf = item.get("note_folder")
    one_name = len({f.stem for f in fs}) == 1
    own_names = {f"{name}{x}".lower() for name in nf.get("aliases", [nf["name"]]) if name
                 for x in (".json", ".txt")} if nf else set()
    named = {p for p in files if p.parent == nf["dir"] and p.name.lower() in own_names} if nf else set()
    owned = {p for p in files for f in fs if p.parent == f.parent and p.stem.lower() == f.stem.lower()} - named
    camera_owned = {p for p in files for f in item.get("camera_files") or []
                    if p.parent == Path(f).parent and p.stem.lower() == Path(f).stem.lower()}
    # An actual episode folder keeps its primary note; a container alias cannot give a shared folder that rank.
    folder_episode = nf and not item.get("side_metadata") and _folder_owners(nf["names"]) == {nf["episode"]}
    folder_shared = {p for p in files if nf and not folder_episode
                     and p.parent == nf["dir"] and p.suffix.lower() == ".json"
                     and nf["names"].own and name_words(p.stem, nf["names"].takes) == nf["names"].own}
    owned |= camera_owned
    cams = (owned if len(fs) > 1 else set()) | camera_owned
    keys = [p.relative_to(nf["dir"]).as_posix() if nf and nf["dir"] in p.parents else p.name for p in files]
    notes, got, read, issues, attributed = [], {}, [], [], []
    for key, p in zip(keys, files):
        obj, error = read_note(p)
        got[p] = obj
        if error:
            issues.append({"kind": "metadata_unreadable", "text": f"{key} could not be fully parsed: {error}. "
                           "It supplies no task; readable text stays an attributed note."})
            attributed.append(key)
        if obj is not None or not error:
            notes.append((key, obj))
            read.append(p)

    def task_of(p: Path | None) -> str | None:
        # a JSON object's task keys, or a plain text file's one line
        if p is None:
            return None
        o, ext = got.get(p), p.suffix.lower()
        if (ext == ".json" and isinstance(o, dict)) or (ext == ".txt" and isinstance(o, str)):
            return instruction_from(o)
        return None

    def own_note(f: Path, ext: str) -> Path | None:
        return next((p for p in files if p not in folder_shared and p.parent == f.parent
                     and p.name.lower() == (f.stem + ext).lower()), None)

    sources = []                          # (rank, position, task), the ranks of task_rank
    for i, p in enumerate(files):
        if p in owned or p in folder_shared:
            continue                      # own and shared folder notes are weighed below
        rank = task_rank(p, named=p in named)
        if rank is not None and (x := task_of(p)):
            sources.append((rank, i, x))
    if one_name:
        # a video's own note gives the episode's task when every video's own note gives the same one
        owns = []
        for f in fs:
            own = [q for q in (own_note(f, ".json"), own_note(f, ".txt")) if task_of(q)]
            owns.append((task_rank(own[0], own=True), task_of(own[0])) if own else None)
        if all(owns) and len({task_key(t) for _, t in owns}) == 1:
            sources.append((max(rank for rank, _ in owns), len(files), owns[0][1]))
    instr = min(sources)[2] if sources else None
    disagree, absent = [], []
    named_here, shared = [], []           # (file, task) of the folder .json files named for this episode, or for none
    weighed = {_resolved(p) for p in files if p not in folder_shared}
    extra_dirs = item.get("metadata_dirs") or []
    candidates = [p for d in ([nf["dir"]] + extra_dirs if nf else [])
                  for p in (_tree(d) if d in extra_dirs else
                            [p for ps in files_by_name(d).values() for p in ps])
                  if p.suffix.lower() in NOTE_OWN_EXT and p.is_file() and not hidden(p, d)
                  and _resolved(p) not in item.get("metadata_reserved", ())]
    for p in candidates:
        if _resolved(p) in weighed:
            continue
        owners, gone = named_for(p, nf["names"])
        if gone:
            absent.append(p)              # named for a take that is not in the upload
        camera_names = nf.get("camera_names")
        camera_owners = named_for(p, camera_names)[0] if camera_names else frozenset()
        camera_owner = None in owners and nf["episode"] in camera_owners
        shared_note = p.suffix.lower() == ".json" or bool(set(tokens(p.stem)) & RECORDER_NOTE_WORDS)
        side_owner = item.get("side_metadata") and not gone and (nf["episode"] in owners or not owners and shared_note)
        known_owner = gone and nf["episode"] in owners
        eligible = not owners and not gone or None not in owners and nf["episode"] in owners
        if not (camera_owner or side_owner or known_owner or eligible and p.suffix.lower() == ".json"):
            continue
        key = p.relative_to(nf["dir"]).as_posix()
        if p.stat().st_size > NOTE_JSON_MAX_BYTES:
            issues.append({"kind": "metadata_limit", "text": f"{key} was not read because it exceeds "
                           f"the {NOTE_JSON_MAX_BYTES} byte note limit."})
            continue
        obj, error = (got[p], None) if p in got else read_note(p)
        got[p] = obj
        if error:
            issues.append({"kind": "metadata_unreadable", "text": f"{key} could not be fully parsed: {error}. "
                           "It supplies no task; readable text stays an attributed note."})
            if obj is not None:
                notes.append((key, obj))
                read.append(p)
                attributed.append(key)
            continue
        if camera_owner:
            # filename ownership identifies this camera, without making its task the episode's instruction
            notes.append((key, obj))
            read.append(p)
            attributed.append(key)
            continue
        if not instr and p.suffix.lower() == ".json" and isinstance(obj, dict) and (x := instruction_from(obj)):
            if not owners and not gone:
                shared.append((p, x))
            elif None not in owners and nf["episode"] in owners:
                named_here.append((p, x))
                if not item.get("side_metadata"):
                    continue
        if known_owner or side_owner:
            # a known owner keeps the file as a note when it does not supply the task
            if obj is not None:
                notes.append((key, obj))
                read.append(p)
                attributed.append(key)
    if not instr:
        # a file named for this episode outranks the folder's shared ones; only files of one rank can disagree
        found = named_here or shared
        read += [p for p, _ in found]
        if len({task_key(x) for _, x in found}) == 1:
            instr = found[0][1]
        elif found:
            # files that name different tasks: none is guessed to be the task, and each is a note under its name
            notes += [(p.relative_to(nf["dir"]).as_posix(), got[p]) for p, _ in found]
            disagree = [p.relative_to(nf["dir"]).as_posix() for p, _ in found]
    notes = list(dict(notes).items())
    read = list(dict.fromkeys(read))
    return {"notes": notes, "instruction": instr, "read": read, "disagree": disagree, "absent": absent,
            "issues": issues,
            "attributed_notes": attributed,
            "repeats": [k for k, o in notes if instr and isinstance(o, str) and o.strip() == instr],
            "camera_notes": [k for k, p in zip(keys, files) if p in cams]}


# the take words after which a number written together is the take's number (ep1 is ep 1, take3 is take 3) in every
# folder, beside those a folder's own episodes are named with (TAKE_WORD: demo3, seq_2); after any other letters a
# number stays part of its word (v2, rs2, robot1), so a version or a device number never reads as a take
TAKE_NUMBER_WORDS = frozenset({"ep", "episode", "take", "run", "trial"})


def name_words(name: str, take_words=TAKE_NUMBER_WORDS, by_value: bool = True) -> tuple[str, ...]:
    """The words a file's name is compared by (named_for): its words as tokens gives them (lower case letters and
    digits, any other character a separator, camelCase split), each cut where letters follow digits (ep2meta of
    topEp2Meta is ep2 and meta) and a number cut from the letters before it only when they are a take word (ep2 is ep
    and 2, while v2, rs2 and robot1 stay one word), and a number read by its value (01 is 1) unless by_value is false.
    read.js nameWords."""
    out = []
    for t in tokens(name):
        for run in re.findall(r"[a-z]+[0-9]*|[0-9]+", t):
            m = re.fullmatch(r"([a-z]+)([0-9]+)", run)
            words = [m[1], m[2]] if m and m[1] in take_words else [run]
            out += [str(int(w)) if by_value and w.isdigit() else w for w in words]
    return tuple(out)


@dataclasses.dataclass(frozen=True)
class FolderNames:
    """What a .json file of a folder episodes read their notes in can be named for (note_folder_names), each name as
    name_words with the episodes it belongs to (None for something that is no episode). "names" are matched anywhere
    in a file's name as a run of its words, "whole" only as the file's whole name, "own" is the folder's own name,
    "takes" the folder's take words and "bare_digits" the digit counts of its takes named by a bare number."""
    takes: frozenset
    names: dict
    whole: dict
    own: tuple
    bare_digits: frozenset


def _folder_owners(fn: FolderNames) -> set:
    """Every episode a name of the folder belongs to. A folder's names are shared by all its episodes, so while convert
    runs (upload_listings) they are gathered once per folder, not once per episode, which grew with the square of a
    folder's episodes."""
    kept = _UPLOAD_LISTINGS.get()
    key = (id(fn), id(fn.names), len(fn.names))
    if kept is not None and (got := kept["owners"].get(key)) is not None and got[0] is fn:
        return got[1]
    owners = {owner for owners in fn.names.values() for owner in owners if owner is not None}
    if kept is not None:
        kept["owners"][key] = (fn, owners)
    return owners


def named_for(p: Path, fn: FolderNames) -> tuple[frozenset, bool]:
    """(the episodes a .json of an episode's folder is named for, whether it names a take that is not in the upload).

    A name of the folder (FolderNames) counts where its words appear in a row among the file's words (ep1_meta.json is
    named for ep1 and never for ep10). A name inside a longer name the file holds counts as the longer one
    (top_ep1_meta.json is the video top_ep1's), and a bare number beside other numbers is a date or a time, never a
    take's (2024_01_02_session.json beside the takes 01 and 02). A file named as its folder is the folder's, and a
    camera every episode there has names a file only as its whole name (top.json; scene_description.json beside the
    cameras scene_1 and scene_2 names nothing). A take word with a number no episode there has (ep3_meta.json beside
    ep1 and ep2), or beside takes named by bare numbers a number of their digit count not beside another number
    (3.json beside 1 and 2), names a take that is not in the upload. A file named for nothing (session_meta.json) is a
    recorder's, which the folder's episodes share. read.js namedFor, the same rule."""
    w = name_words(p.stem, fn.takes)
    if fn.own and w == fn.own:
        return frozenset(), False
    if w in fn.whole:
        return fn.whole[w], False
    raw = name_words(p.stem, fn.takes, by_value=False)
    num = [x.isdigit() for x in w]

    def beside(i: int, j: int) -> bool:
        return (i > 0 and num[i - 1]) or (j < len(w) and num[j])
    hits = [(i, j) for i in range(len(w)) for j in range(i + 1, len(w) + 1)
            if w[i:j] in fn.names and not (all(num[i:j]) and beside(i, j))]
    longest = [(i, j) for i, j in hits if not any(a <= i and j <= b and (a, b) != (i, j) for a, b in hits)]
    named = {i for a, b in hits for i in range(a, b)}
    taken = [i + 1 for i in range(len(w) - 1) if w[i] in fn.takes and num[i + 1] and not beside(i + 1, i + 2)]
    bare = [i for i in range(len(w)) if num[i] and not beside(i, i + 1) and len(raw[i]) in fn.bare_digits]
    absent = any(i not in named for i in taken + bare)
    return frozenset(who for i, j in longest for who in fn.names[w[i:j]]), absent


def task_key(text: str) -> str:
    """A task text as two folder .json files are compared by (episode_notes): lower case, its spaces collapsed, so
    "Pick the cup" and "pick  the cup" name one task."""
    return " ".join(text.lower().split())


def task_rank(p: Path, named: bool = False, own: bool = False) -> int | None:
    """Where a note file of an episode stands among the sources of its task (episode_notes, the lower the first): a
    JSON note's task keys 0 (a video's own .json too), a task file (TASK_NOTE_NAMES) 1, the text file named for the
    episode (named) 2, and a video's own .txt (own) 3. None for a note that never gives the task (notes.txt, a .jsonl
    or .md)."""
    ext = p.suffix.lower()
    if ext == ".json":
        return 0
    if own:
        return 3 if ext == ".txt" else None
    if named:
        return 2
    return 1 if p.name.lower() in TASK_NOTE_NAMES else None


# ---------------------------------------------------------------- shared helpers: recorded state layout

# Generic physical state requires named joints and a gripper, or ordered Cartesian pose axes and an opening.
# Layout classification is separate from unit qualification. Unsupported readings remain signals.
# a state value's name says a gripper or a joint by one of these words, whole (_names_word), or a joint by j and its
# number (j1, arm_j2)
STATE_GRIPPER_WORDS = ("grip", "gripper", "gripping", "finger", "fingertip", "jaw", "claw", "opening")
STATE_JOINT_WORDS = ("joint", "waist", "shoulder", "elbow", "forearm", "wrist")


def names_gripper(name: str) -> bool:
    return _names_word(name, STATE_GRIPPER_WORDS)


def names_joint(name: str) -> bool:
    """Whether a state value's name says a joint: a word of STATE_JOINT_WORDS (_names_word), or j with its number as
    one piece or the next (j1, arm_j2, j_3), which is a joint's index rather than a word."""
    words = tokens(name)
    return _names_word(name, STATE_JOINT_WORDS) or any(
        re.fullmatch(r"j[0-9]+", a) or a == "j" and b.isdigit() for a, b in zip(words, words[1:] + [""]))

STATE_QUAT_NAME = re.compile(r"(^|[._/ -])q[._/ -]?[wxyz]$|(^|[^a-z])quat", re.I)
STATE_WORD_SPLIT = re.compile(r"[._/ -]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])")
STATE_UNIT_WORDS = {"m", "mm", "cm", "rad", "deg", "degree", "degrees"}
# STATE_AXIS_WORDS is not read here; Data Review's upload tests (upload/test_formats.py) build state-name cases from it
STATE_AXIS_WORDS = {"x", "y", "z", "roll", "pitch", "yaw", "rx", "ry", "rz"}
STATE_POSITION_AXES = {"x", "y", "z"}
STATE_POSITION_WORDS = {"pos", "position", "positions"}
STATE_NOT_POSITION_WORDS = {"vel", "velocity", "velocities", "speed", "effort", "efforts", "torque", "torques",
                            "current", "currents", "force", "forces", "acc", "accel", "acceleration"}
STATE_FRAME_WORDS = {"cartesian", "eef", "ee", "tcp", "pose", "effector", "flange", "tool", "rot", "rotation",
                     "orientation"}
STATE_PART_POSE_NOTE = ("Kinematic checks unavailable: the recorded state's value names give a position for some values "
                        "({}) but not a pose our checks read, and our checks read named joints and then a gripper per "
                        "arm or a 6D pose and an opening per gripper.")
STATE_UNAXED_NOTE = ("Kinematic checks unavailable: the recorded state's value names give a position or a pose without the "
                     "axes our checks read ({}), not named joints and then a gripper per arm.")
# x y z, then r and each axis (rx ry rz), is how UR controllers and UMI name a pose whose rotation is a rotation vector
# (axis times angle in radians), and how other arms (Piper, Dobot) name Euler angles, so the names alone settle neither.
# The dataset's own documentation settles it (documented_rotation_vectors).
STATE_ROTVEC_AXES = ["x", "y", "z", "rx", "ry", "rz"]
STATE_ROTATION_UNDECLARED_NOTE = (
    "Kinematic checks unavailable: the recorded state's value names give a position and rx, ry and rz ({}), which "
    "some datasets use for a rotation vector and others for Euler angles, and the dataset's documentation does not "
    "declare rotation vectors in metres and radians.")
ROTATION_VECTOR_TEXT = re.compile(r"rotation[ _-]?vectors?|axis[ _-]?angle|axis (?:x|times) angle|\brotvecs?\b", re.I)
EULER_TEXT = re.compile(r"\beuler\b|\broll\W+(?:and\W+)?pitch\W+(?:and\W+)?yaw\b", re.I)
METRE_TEXT = re.compile(r"\b(?:metres?|meters?)\b|\(m\)", re.I)
RADIAN_TEXT = re.compile(r"\bradians?\b|\(rad\)", re.I)
ROTVEC_CONVERSION = {"from": "rotation_vector", "to": "euler_xyz"}


def state_parts(name: str) -> list[str]:
    """A state value's name split at . _ / space and hyphen, at a camelCase boundary and before a number, lowercased,
    and a glued run of known words split as every name is (glued_words: jointvel is joint and vel). Unlike word_tokens
    it keeps a one letter axis cut off its number (x1 is x and 1), since state_layout reads axes."""
    out = []
    for w in STATE_WORD_SPLIT.split(str(name)):
        w = w.lower()
        out += glued_words(w) if len(w) > 2 and w.isalpha() else [w] if w else []
    return out


def state_words(name: str) -> list[str]:
    """The words of a state value's name for state_layout (state_parts), with a unit word after the last word dropped
    (x_m is x, eefPosX is eef pos x)."""
    words = state_parts(name)
    return words[:-1] if len(words) > 1 and words[-1] in STATE_UNIT_WORDS else words




class StateNote(str):
    """A state note, the sentence that says why an episode has no arm state, carrying that reason in one word (why,
    one of STATE_WHY), so the reason travels with the sentence from the rule that decided it to no_state."""

    def __new__(cls, text: str, why: str):
        if why not in STATE_WHY:
            raise ValueError(f"{why!r} is not one of {sorted(STATE_WHY)}")
        note = super().__new__(cls, text)
        note.why = why
        return note


def no_state(ctx: dict, note: StateNote) -> None:
    """An episode with no arm state: its state_note, and its state_why (STATE_WHY), always written together."""
    ctx["state_note"] = str(note)
    ctx["state_why"] = note.why



# The sentence a state note gains when the checks still read the values it says they cannot read by name: what each of
# those checks needs is the values alone (label/episode.py unread_state), never which one is a joint or the gripper.
NAME_FREE_NOTE = ("The checks that need no value names still read these values: missing or infinite readings, a state "
                  "that stops changing, one-frame leaps against each value's own range "
                  "and the delay behind an action of the same width. The gripper and angle checks stay off, "
                  "because they need the layout described above.")


def mark_unread_state(extra: dict, note, kind: str, state, rig: str, state_columns, names=None,
                      roles=None) -> object:
    """A LeRobot observation.state with numbers on every frame row whose layout the kinematic checks cannot read
    (kind "none" with a layout note): the context names its signal and the action signal beside it
    (context.json unread_state), and the note says which checks still read the values (NAME_FREE_NOTE). A state
    split over several columns, or on a head camera, is left as it was, and so is one whose names and roles do give a
    layout (arm_layout) and that is left out for another reason, such as joints that read in degrees under a radian
    unit: its values are named, so the name-free checks are not the ones that apply."""
    if (kind != "none" or note is None or getattr(note, "why", None) != "layout" or state is None
            or rig == "ego_head" or state_columns or np.ndim(state) != 2 or not np.shape(state)[1]
            or arm_layout(int(np.shape(state)[1]), rig, names, value_roles=roles)[0] != "none"):
        return note
    extra["unread_state"] = {"signal": "observation.state", "action": "action"}
    return StateNote(f"{note} {NAME_FREE_NOTE}", "layout")


def drop_no_state(ctx: dict) -> None:
    """An episode whose arm state was read after all: neither its state_note nor its state_why stays."""
    ctx.pop("state_note", None)
    ctx.pop("state_why", None)


def seven_value_layout(dims: int, rig: str, names: list[str] | None = None, *, value_roles=None) -> tuple[str, str | None]:
    """Classify explicitly named physical roles and canonical axis order, without guessing from width: seven values per
    arm or gripper, as the prepared state holds them. A recorded state is read by arm_layout.

    This identifies layout only. Generic producers also require physical_state_layout's unit proof.
    """
    if rig == "ego_head":
        return "none", None
    per = "arm (named joints and then a gripper)." if rig == "teleop_arms" else "gripper (a 6D pose and an opening)."
    if dims not in (7, 14) or not names or len(names) != dims:
        return "none", unread_layout_note(dims, rig, names, value_roles)
    unknown = unread_layout_note(dims, rig, names, value_roles)
    names = [str(x) for x in names]
    if any(re.search(r"[\u3400-\u9fff]", name) for name in names):
        return "none", ("Kinematic checks unavailable because the recorded Chinese value names are outside the joint "
                        "and Cartesian vocabulary our checks read. Original names and values remain signals.")
    if all(re.fullmatch(r"position[_./-]\d+", name, re.I) for name in names):
        return "none", ("Kinematic checks unavailable because indexed position names declare neither joint meanings nor "
                        "Cartesian axes. Every original value is retained as a signal.")
    words = {x: state_words(x) for x in names}
    # a name with no words ("" or "_") has no last word, so it says neither an axis, a joint nor a gripper
    last = {x: words[x][-1] if words[x] else "" for x in names}
    groups = [names[i:i + 7] for i in range(0, dims, 7)]
    if any(len(set(group)) != 7 for group in groups):
        return "none", unknown
    roles = value_roles if isinstance(value_roles, list) and len(value_roles) == dims else [None] * dims
    grippers = {name for name, role in zip(names, roles) if role == "gripper"}
    joints = {name for name, role in zip(names, roles) if role == "joint"}
    grip = lambda name: names_gripper(name) or name in grippers
    if any(last[x] in STATE_POSITION_AXES and (x in joints or "base" in words[x]) for x in names):
        return "none", ("Kinematic checks unavailable because recorded joint positions or base axes do not establish "
                        "an end effector Cartesian pose. Original names and values remain signals.")
    if any(STATE_QUAT_NAME.search(x) for x in names):
        return "none", ("Kinematic checks unavailable: the recorded state's value names give a quaternion, and our checks "
                        "read a position, a roll, pitch and yaw and an opening per gripper.")
    # a word for a present position (current_pos) is not a current
    other = next((x for x in names if set(words[x]) & STATE_NOT_POSITION_WORDS
                  and not set(words[x]) & STATE_POSITION_WORDS), None)
    if other:
        return "none", (f"Kinematic checks unavailable: the recorded state's value names ({other}) give a velocity, an "
                        "effort or another quantity that is not a position, and our checks read the positions of each "
                        + per)
    # Numbered pose fields do not establish the Cartesian axes on any rig.
    framed = next((x for x in names if set(words[x]) & STATE_FRAME_WORDS and last[x].isdigit()
                   and not names_gripper(x)), None)
    unaxed = framed is not None
    seventh = all(grip(g[6]) for g in groups)
    if seventh and not any(grip(x) for g in groups for x in g[:6]):
        if all([last[x] for x in g[:6]] == ["x", "y", "z", "roll", "pitch", "yaw"] for g in groups):
            return "ee_pose", None
        if all([last[x] for x in g[:6]] == STATE_ROTVEC_AXES for g in groups):
            return "none", STATE_ROTATION_UNDECLARED_NOTE.format(groups[0][3])
        if unaxed:
            return "none", STATE_UNAXED_NOTE.format(framed)
        if all((names_joint(x) or x in joints) and last[x] not in STATE_POSITION_AXES
               for g in groups for x in g[:6]):
            return "joints", None
        if any(g[6] in grippers and not names_gripper(g[6]) for g in groups):
            return "none", ("Recorded scalar gripper columns do not establish six named arm joints or a "
                            "complete Cartesian pose; every original value remains a signal.")
        # a name of a position axis (x, y or z) in a group that is no full pose is never read by width
        placed = next((x for g in groups for x in g[:6] if last[x] in STATE_POSITION_AXES), None)
        if placed:
            return "none", STATE_PART_POSE_NOTE.format(placed)
        return "none", unknown
    if any(grip(x) for x in names):
        return "none", ("Kinematic checks unavailable: the recorded state's value names put a gripper elsewhere than "
                        "last in each arm's values, and our checks read an arm's joints and then its gripper.")
    if unaxed:
        return "none", STATE_UNAXED_NOTE.format(framed)
    if all(names_joint(x) for x in names):
        return "none", (f"Kinematic checks unavailable: the recorded state's value names give {dims} joints and no gripper, "
                        "and our checks read named joints and then a gripper per arm.")
    placed = next((x for g in groups for x in g[:6] if last[x] in STATE_POSITION_AXES), None)
    if placed:
        return "none", STATE_PART_POSE_NOTE.format(placed)
    return "none", unknown


def _name_span(names: list[str]) -> str:
    """A list of value names as a reader is shown it: all of up to four, else the first and the last."""
    return ", ".join(names) if len(names) <= 4 else f"{names[0]} to {names[-1]}"


def unread_layout_note(dims: int, rig: str, names=None, value_roles=None) -> str:
    """Why a recorded state of dims values is no layout the checks read, naming what the recording leaves out: value
    names, a name that says a joint, a gripper or a pose axis, a gripper, or the same joints and then a gripper for
    each arm. Original values remain signals."""
    per = ("named joints and then a gripper per arm" if rig == "teleop_arms"
           else "a 6D pose and an opening per gripper")
    head = f"Kinematic checks unavailable: the recorded state has {dims} values per frame"
    tail = f"; our checks read {per}. Original values remain signals."
    if not names or len(names) != dims:
        return head + " and names none of them, so nothing says which values are joints and which is the gripper" + tail
    names = [str(x) for x in names]
    roles = value_roles if isinstance(value_roles, list) and len(value_roles) == dims else [None] * dims
    words = {x: state_words(x) for x in names}
    axis = lambda x: bool(words[x]) and words[x][-1] in STATE_AXIS_WORDS | {"w", "qx", "qy", "qz", "qw", "rw"}
    grippers = [x for x, r in zip(names, roles) if names_gripper(x) or r == "gripper"]
    joints = [x for x, r in zip(names, roles) if (names_joint(x) or r == "joint") and x not in grippers]
    if not grippers and not joints and not any(axis(x) for x in names):
        return (head + f", and its value names ({_name_span(names)}) name no joint, gripper or pose axis, so nothing "
                "says which values are joints and which is the gripper" + tail)
    # a w component (qw, rw, q_w) makes the rotation values a quaternion, x y z w by their names
    quaternion = [x for x in names if STATE_QUAT_NAME.search(x) or words[x][-1:] in (["qw"], ["rw"])]
    if quaternion:
        quaternion = [x for x in names if STATE_QUAT_NAME.search(x)
                      or words[x][-1:] in (["qx"], ["qy"], ["qz"], ["qw"], ["rx"], ["ry"], ["rz"], ["rw"])]
    if quaternion and not joints:
        return (head + f", and its value names give a quaternion ({', '.join(quaternion)}); our checks read a "
                "position, a roll, pitch and yaw and an opening per gripper, or named joints and then a gripper per "
                "arm. Original values remain signals.")
    if joints and not grippers:
        return head + f", and its value names give {len(joints)} joints and no gripper" + tail
    return (head + f", and its value names ({_name_span(names)}) do not give the same named joints and then one "
            "gripper for each of one or two arms" + tail)


# An arm of any number of joints other than six (a Franka's seven, a WidowX's six is the layout the checks read as
# recorded) joins the checks with its own width: each arm's values are its joints, then its gripper, J + 1 values per
# arm, which the state contract records as arm_width (declared_contract) and every reader of the prepared state takes
# from it (state_arm_width). Only names settle it: every value but the last of each arm names a joint by
# STATE_JOINT_WORDS (or its joint_names role), the last names a gripper, and one or two arms have the same joints.
MIN_ARM_JOINTS, MAX_ARM_JOINTS = 2, 12
JOINT_ARM_ARMS = (1, 2)            # the canonical layout the checks fill (checks/capture_qc.py) holds two actors


def joint_arms(dims: int, rig: str, names, value_roles=None) -> int | None:
    """How many arms (one or two) a state of dims values holds when its value names give, per arm, the same number of
    named joints (MIN_ARM_JOINTS to MAX_ARM_JOINTS) and then a named gripper, read by the same words as
    seven_value_layout's joints (no position axis, no velocity, effort or other quantity, no quaternion, no numbered
    pose field); None for any other layout, or unnamed or repeated names."""
    if rig != "teleop_arms" or not names or len(names) != dims or len(set(map(str, names))) != dims:
        return None
    names = [str(x) for x in names]
    if any(re.search(r"[㐀-鿿]", name) for name in names):
        return None
    roles = value_roles if isinstance(value_roles, list) and len(value_roles) == dims else [None] * dims
    grip = [names_gripper(x) or r == "gripper" for x, r in zip(names, roles)]
    arms = sum(grip)
    if arms not in JOINT_ARM_ARMS or dims % arms:
        return None
    width = dims // arms
    if not MIN_ARM_JOINTS <= width - 1 <= MAX_ARM_JOINTS:
        return None
    for i, (name, role) in enumerate(zip(names, roles)):
        words = state_words(name)
        last = words[-1] if words else ""
        if i % width == width - 1:
            if not grip[i]:
                return None
            continue
        if grip[i] or not (names_joint(name) or role == "joint") or last in STATE_POSITION_AXES \
                or STATE_QUAT_NAME.search(name) or "base" in words \
                or (set(words) & STATE_NOT_POSITION_WORDS and not set(words) & STATE_POSITION_WORDS) \
                or (set(words) & STATE_FRAME_WORDS and last.isdigit()):
            return None
    return arms


def arm_groups(dims: int, rig: str, names=None, *, value_roles=None) -> tuple[str, str | None, int]:
    """(kind, note, width): a recorded or prepared state's layout by seven_value_layout's reading of seven values per
    arm or gripper (width JOINT_DIMS), or, when that reads none, arms of named joints and a gripper of another width
    (joint_arms, kind "joints"). The note is seven_value_layout's when neither reads it."""
    kind, note = seven_value_layout(dims, rig, names, value_roles=value_roles)
    if kind != "none":
        return kind, note, JOINT_DIMS
    arms = joint_arms(dims, rig, names, value_roles)
    if arms is not None:
        return "joints", None, dims // arms
    return kind, note, JOINT_DIMS


def state_arm_width(ctx: dict) -> int:
    """The values per arm or gripper of an episode's prepared state: the arm_width its state contract records for arms
    of joints and a gripper of another width than JOINT_DIMS (declared_contract), else JOINT_DIMS. Every reader of the
    prepared state (label/state.py, label/episode.py, checks/capture_qc.py, checks/stream_pairing.py) steps through the
    arms by it."""
    contract = ctx.get("state_contract") if isinstance(ctx, dict) else None
    width = contract.get("arm_width") if isinstance(contract, dict) else None
    if ctx.get("state_kind") == "joints" and type(width) is int and MIN_ARM_JOINTS + 1 <= width <= MAX_ARM_JOINTS + 1:
        return width
    return JOINT_DIMS


# An arm of five joints and a gripper (SO-100, SO-101 and Koch name theirs shoulder_pan, shoulder_lift, elbow_flex,
# wrist_flex, wrist_roll and gripper) joins the checks in their layout of six joints and a gripper per arm: a sixth joint
# column, named ABSENT_JOINT and held at 0 wherever the arm has a reading, goes after its fifth joint. A joint held still
# never moves, so it adds no motion, no still-span range and no finding; the contract names it and records where it went.
ABSENT_JOINT = "absent_joint"
FIVE_JOINT_WIDTH = 6               # five joints and a gripper


def _absent_joint_names(names: list[str]) -> list[str]:
    """names, a group of five joints and a gripper per arm, with ABSENT_JOINT inserted after each arm's fifth joint,
    named with the arm's own prefix (left_) when its names share one, and numbered when two arms would share a name."""
    groups = [names[i:i + FIVE_JOINT_WIDTH] for i in range(0, len(names), FIVE_JOINT_WIDTH)]
    out, taken = [], set(names)
    for g, group in enumerate(groups):
        prefix = os.path.commonprefix(group)
        prefix = prefix[:max(prefix.rfind(c) for c in "._/ -") + 1] if prefix else ""
        name = prefix + ABSENT_JOINT
        if name in taken:
            name = f"{prefix}{ABSENT_JOINT}_{g + 1}"
        taken.add(name)
        out += group[:5] + [name, group[5]]
    return out


def arm_layout(dims: int, rig: str, names=None, *, value_roles=None) -> tuple[str, str | None, int | None]:
    """The one reading of a recorded state's layout from its width and value names, which the convert path
    (with_absent_joints) and state_layout share, so a quote's note and a prepared episode never disagree: (kind, note,
    five_joint), where five_joint is how many arms record five joints and a gripper (SO-100, SO-101, Koch), read as
    joints with a held sixth joint (five_joint_arms), and None for every other layout, read by arm_groups."""
    arms = five_joint_arms(dims, rig, names, value_roles)
    if arms is not None:
        return "joints", None, arms
    kind, note, _ = arm_groups(dims, rig, names, value_roles=value_roles)
    return kind, note, None


def state_layout(dims: int, rig: str, names=None, *, value_roles=None) -> tuple[str, str | None]:
    """A recorded state's layout as a reader is told it before preparation (the data site's quote and board notes):
    arm_layout's kind and note."""
    return arm_layout(dims, rig, names, value_roles=value_roles)[:2]


def five_joint_arms(dims: int, rig: str, names, value_roles=None) -> int | None:
    """How many arms a teleop state holds when its own value names give five joints and then a gripper per arm (one or
    two arms), read by seven_value_layout's rule for six joints and a gripper once each arm's held sixth joint is in place;
    None for any other layout, which keeps its own reading."""
    if rig != "teleop_arms" or dims not in (FIVE_JOINT_WIDTH, 2 * FIVE_JOINT_WIDTH) or not names \
            or len(names) != dims or len(set(map(str, names))) != dims:
        return None
    names = [str(x) for x in names]
    roles = value_roles if isinstance(value_roles, list) and len(value_roles) == dims else [None] * dims
    padded = _absent_joint_names(names)
    held = [None] * len(padded)
    for g in range(dims // FIVE_JOINT_WIDTH):
        held[7 * g:7 * g + 5] = roles[6 * g:6 * g + 5]
        held[7 * g + 5] = "joint" if any(r == "joint" for r in roles[6 * g:6 * g + 5]) else None
        held[7 * g + 6] = roles[6 * g + 5]
    if seven_value_layout(len(padded), rig, padded, value_roles=held)[0] != "joints":
        return None
    return dims // FIVE_JOINT_WIDTH


def with_absent_joints(readings, names, roles, units, rig):
    """(readings, names, roles, units, record) with each five-joint arm's held sixth joint in place (five_joint_arms),
    or None when the state is not five joints and a gripper per arm. The held joint reads 0 where any of its arm's
    joints has a reading and has no reading where none does, and takes the unit its arm's joints share. The record
    says which prepared columns were added, for the contract."""
    dims = readings.shape[1] if readings is not None and getattr(readings, "ndim", 0) == 2 else 0
    arms = arm_layout(dims, rig, names, value_roles=roles)[2]
    if arms is None:
        return None
    a = np.asarray(readings, dtype=np.float64)
    units = list(units) if units is not None and len(units) == dims else [None] * dims
    roles = list(roles) if isinstance(roles, list) and len(roles) == dims else [None] * dims
    cols, out_units, out_roles, added = [], [], [], []
    for g in range(arms):
        arm = a[:, 6 * g:6 * g + 6]
        joint_units = set(units[6 * g:6 * g + 5])
        cols += [arm[:, :5], np.where(np.isfinite(arm[:, :5]).any(axis=1), 0.0, np.nan)[:, None], arm[:, 5:6]]
        out_units += units[6 * g:6 * g + 5] + [next(iter(joint_units)) if len(joint_units) == 1 else None,
                                               units[6 * g + 5]]
        out_roles += roles[6 * g:6 * g + 5] + ["joint" if "joint" in roles[6 * g:6 * g + 5] else None,
                                               roles[6 * g + 5]]
        added.append(7 * g + 5)
    padded = np.concatenate(cols, axis=1).astype(np.result_type(readings, np.float32))
    record = {"columns": added, "held_at": 0.0, "source_width": dims,
              "why": "each arm records five joints and a gripper; its sixth joint is held still at 0"}
    return padded, _absent_joint_names([str(x) for x in names]), out_roles, out_units, record


# The held joint exists only so the checks can read seven values per arm. Everything a reader sees (the data
# dictionary, the fields and context the labelling model inspects, and so the labels and downloads built from them)
# describes the arm as recorded, five joints and a gripper: these views leave the held columns out.
def absent_columns(contract, kind: str = "state") -> list[int]:
    """The prepared columns with_absent_joints inserted into the state (kind "state") or into its action (kind
    "action", the same columns when the action was padded with it), read from the state contract; [] for none."""
    held = contract.get("absent_joints") if isinstance(contract, dict) else None
    columns = held.get("columns") if isinstance(held, dict) else None
    if not isinstance(columns, list) or not all(type(c) is int and c >= 0 for c in columns):
        return []
    if kind == "state":
        return sorted(set(columns))
    names, action = contract.get("names"), contract.get("action")
    own = action.get("names") if isinstance(action, dict) else None
    if not isinstance(names, list) or not isinstance(own, list):
        return []
    return sorted({c for c in columns if c < len(own) and c < len(names) and own[c] == names[c]})


def _recorded_columns(part: dict, held: list[int]) -> None:
    """Drop the held columns from one contract part's per-column lists and renumber its unit conversion, in place."""
    width = len(part.get("names") or [])
    kept = [c for c in range(width) if c not in held]
    for key in ("names", "units", "value_roles"):
        if isinstance(part.get(key), list) and len(part[key]) == width:
            part[key] = [part[key][c] for c in kept]
    conversion = part.get("unit_conversion")
    if isinstance(conversion, dict) and isinstance(conversion.get("columns"), list):
        conversion["columns"] = [kept.index(c) for c in conversion["columns"] if c in kept]


def recorded_contract(contract):
    """The state contract as the recording has it: no absent_joints record, and no held column in the per-column lists
    or unit conversion of the state or its action. A contract with no held column is returned unchanged."""
    held = absent_columns(contract)
    if not held:
        return contract
    out = json.loads(json.dumps(contract))
    out.pop("absent_joints", None)
    _recorded_columns(out, held)
    action_held = absent_columns(contract, "action")
    if isinstance(out.get("action"), dict) and action_held:
        _recorded_columns(out["action"], action_held)
    return out


def recorded_context(ctx: dict) -> dict:
    """A copy of ctx as a reader sees the recording: its state contract by recorded_contract, and the held joints'
    names gone from its state identities and value names. ctx itself when no column was held."""
    contract = ctx.get("state_contract")
    held = absent_columns(contract)
    if not held:
        return ctx
    names = contract.get("names") or []
    absent = {names[c] for c in held if c < len(names)}
    def without(value):
        return [n for n in value if n not in absent] if isinstance(value, list) else value
    def identity(item):
        return {**item, "names": without(item["names"])} if isinstance(item, dict) and "names" in item else item
    out = {**ctx, "state_contract": recorded_contract(contract)}
    for key in ("state_names", "action_names"):
        if key in out:
            out[key] = without(out[key])
    if "state_identity" in out:
        out["state_identity"] = identity(out["state_identity"])
    if isinstance(out.get("state_identities"), list):
        out["state_identities"] = [identity(item) for item in out["state_identities"]]
    return out


def state_units(metadata: dict, names: list[str] | None, dims: int) -> list[str | None]:
    """Resolve per-value declared units, retaining conflicts as unsupported units."""
    aliases = {"radian": "rad", "radians": "rad", "meter": "m", "meters": "m",
               "metre": "m", "metres": "m"}
    def canonical(value):
        text = str(value).strip().lower() if value is not None else None
        return aliases.get(text, text)
    columns = []
    for key in ("unit", "units"):
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            columns.append([canonical(value)] * dims)
        elif isinstance(value, (list, tuple)) and len(value) == dims:
            columns.append([canonical(unit) for unit in value])
        else:
            columns.append(["invalid unit declaration"] * dims)
    suffixes = []
    for name in names or [""] * dims:
        parts = state_parts(name)
        suffixes.append(canonical(parts[-1]) if parts and parts[-1] in STATE_UNIT_WORDS else None)
    columns.append(suffixes)
    result = []
    for index in range(dims):
        values = {column[index] for column in columns if column[index] is not None}
        result.append(next(iter(values)) if len(values) == 1 else "conflicting units" if values else None)
    return result


def physical_state_layout(dims: int, rig: str, names=None, *, metadata=None, value_roles=None, conversion=None):
    """Canonical physical state needs units as well as explicit roles and ordered axes. conversion is the record of
    columns converted from degrees (joint_degrees), whose names may still say their source unit (unit_names), or of
    rotation vectors converted to roll, pitch and yaw (rotation_vectors), whose names still say rx, ry and rz
    (rotation_names)."""
    names = rotation_names(names, conversion)
    kind, note, width = arm_groups(dims, rig, names, value_roles=value_roles)
    if kind == "none":
        return kind, note
    units = state_units(metadata or {}, unit_names(names, conversion), dims)
    # joints in LeRobot's motor range (motor_range_state) are read in that range, never as angles
    joint_unit = MOTOR_RANGE_UNIT if (conversion or {}).get("from") == MOTOR_RANGE_UNIT else "rad"
    expected = [joint_unit] * (width - 1) if kind == "joints" else ["m"] * 3 + ["rad"] * 3
    found = [units[offset + i] for offset in range(0, dims, width) for i in range(len(expected))]
    if any(unit != want for unit, want in zip(found, expected * (dims // width))):
        return "none", units_note(kind, width, found, names)
    return kind, None


def units_note(kind: str, width: int, found: list, names) -> str:
    """Why a state whose names give a layout the checks read is still left out for its units: which values have no
    declared unit, conflicting ones, or another unit than the radians (and metres) the checks read."""
    what = (f"{width - 1} joints and then a gripper per arm" if kind == "joints"
            else "a position, a roll, pitch and yaw and an opening per gripper")
    values = "joint positions" if kind == "joints" else "pose values"
    wanted = "radians" if kind == "joints" else "metres and radians"
    other = sorted({str(u) for u in found if u is not None and u not in ("rad", "m")})
    if all(u is None for u in found):
        why = (f"no unit is declared for the {values} and their readings show neither radians nor degrees"
               if kind == "joints" else f"no unit is declared for the {values}")
    elif "conflicting units" in other:
        why = f"the declared units of the {values} conflict"
    elif any(u is None for u in found):
        why = f"a unit is declared for only some of the {values}"
    else:
        why = f"the {values} are declared in {', '.join(other) or 'other units'}, not {wanted}"
    return (f"Kinematic checks unavailable: the recorded state's value names give {what}, but {why}; our checks read "
            f"{wanted}, so a unit declared in the dataset's metadata (units) lets them run. Original readings remain "
            "signals without rescaling.")


DEGREE_UNITS = {"deg", "degree", "degrees"}
DEGREE_EVIDENCE_JOINTS = 3     # of an arm's joints that must read past one turn in radians
STATE_UNIT_CONTRADICTED = "state_unit_contradicted"     # reader issue: readings only degrees explain, declared radians


def rotation_names(names, conversion):
    """The names a state's layout is read from: a column converted from a rotation vector to roll, pitch and yaw
    (rotation_vectors) is read by the angle it now holds (left_rx is read as left_roll), which the conversion records.
    Anything but a well formed rotation conversion changes nothing."""
    if not names or not isinstance(conversion, dict) or {k: conversion.get(k) for k in ROTVEC_CONVERSION} \
            != ROTVEC_CONVERSION or not isinstance(conversion.get("columns"), list):
        return names
    angle = dict(zip(STATE_ROTVEC_AXES[3:], ("roll", "pitch", "yaw")))
    converted = {c for c in conversion["columns"] if type(c) is int}
    out = []
    for i, name in enumerate(names):
        parts = state_parts(name)
        unit = parts[-1:] if len(parts) > 1 and parts[-1] in STATE_UNIT_WORDS else []
        axis = parts[-1 - len(unit)] if len(parts) > len(unit) else None
        out.append("_".join(parts[:-1 - len(unit)] + [angle[axis]] + unit)
                   if i in converted and axis in angle else name)
    return out


def rotation_vector_columns(dims: int, rig: str, names, roles=None) -> list[int] | None:
    """The rotation columns of a state named x y z rx ry rz and a gripper per group of seven (state_layout gives
    STATE_ROTATION_UNDECLARED_NOTE for it), else None."""
    if not names or len(names) != dims or dims not in (7, 14):
        return None
    if seven_value_layout(dims, rig, names, value_roles=roles)[1] != STATE_ROTATION_UNDECLARED_NOTE.format(names[3]):
        return None
    return [offset + i for offset in range(0, dims, 7) for i in range(3, 6)]


def documented_rotation_vectors() -> str | None:
    """The file of the episode's documentation (value_names.documentation_texts) that declares its rotations rotation
    vectors (axis angle) in metres and radians, or None: when no file does, or any file names Euler angles or roll,
    pitch and yaw, since the documentation then does not settle which the state holds."""
    from prepare.value_names import documentation_texts
    texts = documentation_texts()
    if any(EULER_TEXT.search(text) for _, text in texts):
        return None
    return next((label for label, text in texts if ROTATION_VECTOR_TEXT.search(text) and METRE_TEXT.search(text)
                 and RADIAN_TEXT.search(text)), None)


def rotation_vectors(readings, names, roles, units, rig) -> dict | None:
    """The record of a pose state's rotation vectors to convert to roll, pitch and yaw: names x y z rx ry rz and a
    gripper per group (rotation_vector_columns), documentation that declares rotation vectors in metres and radians
    (documented_rotation_vectors), and no value of the pose declared in another unit. None otherwise."""
    if readings is None or getattr(readings, "ndim", 0) != 2:
        return None
    columns = rotation_vector_columns(readings.shape[1], rig, names, roles)
    if columns is None:
        return None
    pose = [offset + i for offset in range(0, readings.shape[1], 7) for i in range(6)]
    if any(units[c] not in (None, "m" if c % 7 < 3 else "rad") for c in pose):
        return None
    source = documented_rotation_vectors()
    if source is None:
        return None
    return {**ROTVEC_CONVERSION, "columns": columns, "basis": "declared", "source": source}


def in_euler(readings, units, rotation):
    """The readings with each rotation vector rotation_vectors found converted to roll, pitch and yaw (scipy's
    extrinsic "xyz", the order label/state reads ee_pose by), and the units of each pose value: metres and radians as
    documented. A rotation with a missing value has no angles."""
    from scipy.spatial.transform import Rotation
    readings = np.array(readings, dtype=np.result_type(readings, np.float32), copy=True)
    columns = rotation["columns"]
    for i in range(0, len(columns), 3):
        block = columns[i:i + 3]
        values = readings[:, block].astype(np.float64)
        ok = np.isfinite(values).all(axis=1)
        out = np.full(values.shape, np.nan)
        if ok.any():
            out[ok] = Rotation.from_rotvec(values[ok]).as_euler("xyz")
        readings[:, block] = out
    rot = set(columns)
    pose = {c - 3 + k for c in columns[::3] for k in range(3)}
    return readings, ["rad" if i in rot else "m" if i in pose else unit for i, unit in enumerate(units)]


def unit_names(names, conversion):
    """The names a state's units are read from (state_units): a column converted from degrees (joint_degrees) may say
    its source unit in its name (joint1_deg), which the conversion records, so its unit is read from its converted unit
    alone. Anything but a well formed degree conversion changes nothing."""
    if not names or not isinstance(conversion, dict) or conversion.get("from") != "deg" \
            or conversion.get("to") != "rad" or not isinstance(conversion.get("columns"), list):
        return names
    converted = {c for c in conversion["columns"] if type(c) is int}
    return ["" if i in converted and state_units({}, [name], 1)[0] in DEGREE_UNITS else name
            for i, name in enumerate(names)]


def _joint_columns(readings, names, roles, rig) -> list[int] | None:
    """The joint columns of each arm of a joint state (arm_groups "joints"), every value of an arm but its gripper,
    else None."""
    if readings is None or getattr(readings, "ndim", 0) != 2:
        return None
    dims = readings.shape[1]
    if not names or len(names) != dims:
        return None
    kind, _, width = arm_groups(dims, rig, names, value_roles=roles)
    if kind != "joints":
        return None
    return [offset + i for offset in range(0, dims, width) for i in range(width - 1)]


def _arm_joints(columns: list[int]) -> list[list[int]]:
    """The joint columns of _joint_columns, arm by arm: a run of consecutive columns is one arm's joints."""
    arms = []
    for c in columns:
        if arms and c == arms[-1][-1] + 1:
            arms[-1].append(c)
        else:
            arms.append([c])
    return arms


def _joint_peaks(readings, columns) -> list[np.ndarray] | None:
    """Each arm's largest reading of each joint (_arm_joints), or None when some joint has no finite reading."""
    values = np.abs(np.asarray(readings, dtype=float)[:, columns])
    values[~np.isfinite(values)] = np.nan
    if not len(values) or np.isnan(values).all(axis=0).any():
        return None
    peak = dict(zip(columns, np.nanmax(values, axis=0)))
    return [np.array([peak[c] for c in arm]) for arm in _arm_joints(columns)]


def degree_evidence(readings, columns) -> list[int] | None:
    """How many of each arm's joints read beyond one turn, when the readings prove degrees, else None. Radians are
    never more than one turn for most of an arm's joints, so at least DEGREE_EVIDENCE_JOINTS of each arm's joints (all
    of an arm of fewer) reading beyond 2 pi, with every joint within two turns of degrees (720), tells degrees from
    radians."""
    peaks = _joint_peaks(readings, columns)
    if peaks is None:
        return None
    beyond = []
    for arm in peaks:
        if int(np.sum(arm > 2 * np.pi)) < min(DEGREE_EVIDENCE_JOINTS, len(arm)) or bool(np.any(arm > 720)):
            return None
        beyond.append(int(np.sum(arm > 2 * np.pi)))
    return beyond


# Joint positions with no declared unit are read as radians when the readings leave no other unit: no joint of any arm
# beyond one turn (2 pi), which degrees, a 0 to 100 or -100 to 100 range and encoder counts pass on an arm that moves
# through a task, and some joint of each arm beyond RADIAN_EVIDENCE_MIN, which a value normalised to -1 to 1 or 0 to 1
# (or a count of turns) never reaches. Degrees stay possible only for an arm whose every joint stays within 6 degrees
# of zero for the whole episode. Measured 2026-12-09 on one data file of DROID (1,074 Franka episodes, largest joint
# 2.04 to 4.25 per episode) and all 50 episodes of ALOHA static cups open (1.17 to 1.49 per arm): every arm passes.
RADIAN_EVIDENCE_MIN = 1.05


def radian_evidence(readings, columns) -> float | None:
    """The largest joint reading (radians) when the readings prove radians by the rule above, else None."""
    peaks = _joint_peaks(readings, columns)
    if peaks is None:
        return None
    if any(bool(np.any(arm > 2 * np.pi)) or not bool(np.any(arm > RADIAN_EVIDENCE_MIN)) for arm in peaks):
        return None
    return round(float(max(float(arm.max()) for arm in peaks)), 4)


RADIAN_UNITS = {"rad", "radian", "radians"}


def winds_past_one_turn(column: np.ndarray) -> bool:
    """Whether a value keeps turning one way past one turn, as a wheel or a continuous joint recorded in radians does:
    its finite readings end more than 2 pi from where they start, every step between them is under half a turn, and
    at least 90% of the steps that move go the way the whole travel goes. A degree-valued joint that reaches out and
    back does not wind."""
    v = np.asarray(column, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return False
    steps = np.diff(v)
    travel = v[-1] - v[0]
    moving = steps[steps != 0]
    if abs(travel) <= 2 * np.pi or not len(moving) or bool(np.any(np.abs(steps) >= np.pi)):
        return False
    return float(np.mean(np.sign(moving) == np.sign(travel))) >= 0.9


def radians_contradicted(name: str, a: np.ndarray, meta: dict) -> str | None:
    """The reader issue sentence when a signal's values declared in radians (its unit or units, whoever declared them)
    read as only degrees explain, by the rule qualified_state holds a state to: at least half of them, and at least
    one, beyond one turn (2 pi), and none beyond 720. A value that winds (winds_past_one_turn), a wheel or a
    continuous joint, reads past one turn in radians too, so it counts toward neither side. None otherwise. The
    declared unit is kept and named as contradicted; it never rescales the readings."""
    from prepare.value_names import recorded_units
    a = np.asarray(a, dtype=float)
    a = a.reshape(len(a), -1) if a.ndim != 2 else a
    units = recorded_units(meta, a.shape[1]) if len(a) else None
    columns = [i for i, u in enumerate(units or []) if str(u).strip().lower() in RADIAN_UNITS
               and not winds_past_one_turn(a[:, i])]
    if not columns:
        return None
    values = np.abs(a[:, columns])
    values[~np.isfinite(values)] = np.nan
    if np.isnan(values).all(axis=0).any():
        return None
    peak = np.nanmax(values, axis=0)
    beyond = int(np.sum(peak > 2 * np.pi))
    if beyond == 0 or 2 * beyond < len(columns) or bool(np.any(peak > 720)):
        return None
    return (f"{name} declares {len(columns)} value{'s' if len(columns) != 1 else ''} in radians, but {beyond} read "
            "beyond one turn (2 pi) and none beyond 720, which only degrees explain; the declared unit is kept and "
            "named as contradicted, and the readings are not rescaled.")


def joint_degrees(readings, names, roles, units, rig) -> dict | None:
    """The joint columns of a joint state (state_layout "joints") that hold degrees, and why: declared as degrees by the
    column metadata or by the names themselves (joint1_deg; units are state_units', which read both), or declared in
    no unit with readings only degrees explain (degree_evidence). Readings that do not, a radian or other declared
    unit, or conflicting units leave the state as it was (None)."""
    columns = _joint_columns(readings, names, roles, rig)
    if columns is None:
        return None
    declared = [units[c] for c in columns]
    if all(unit in DEGREE_UNITS for unit in declared):
        return {"from": "deg", "to": "rad", "columns": columns, "basis": "declared"}
    if any(unit is not None for unit in declared):
        return None
    beyond = degree_evidence(readings, columns)
    if beyond is None:
        return None
    return {"from": "deg", "to": "rad", "columns": columns, "basis": "readings", "joints_beyond_one_turn": beyond}


def joint_radians(readings, names, roles, units, rig) -> dict | None:
    """The record of a joint state whose joint columns declare no unit and whose readings prove radians
    (radian_evidence): no conversion, the unit read from the readings, for the contract. None otherwise."""
    columns = _joint_columns(readings, names, roles, rig)
    if columns is None or any(units[c] is not None for c in columns):
        return None
    largest = radian_evidence(readings, columns)
    if largest is None:
        return None
    return {"from": "undeclared", "to": "rad", "columns": columns, "basis": "readings", "largest_reading": largest}


def qualified_state(readings, names, roles, units, rig, source: str, issues: list | None = None):
    """The one rule every reader (LeRobot, HDF5, MCAP) qualifies a recorded state or command array by, before it may
    join kinematic checks: (kind, note, readings, units, conversion). units are the array's declared units
    (state_units, which reads the metadata and the names). Joints in degrees, declared or proven by the readings
    (joint_degrees), are converted to radians, and a pose's rotation vectors its documentation declares
    (rotation_vectors) to roll, pitch and yaw, joints declared in no unit whose readings prove radians (joint_radians)
    take radians unchanged, and the conversion or that record is returned for the contract; the layout and units are
    then checked (physical_state_layout). Joints declared in radians whose readings meet the degree evidence
    (degree_evidence) keep their declared unit, but the readings contradict it, so the array is left out of
    kinematic checks (kind "none") and a reader issue saying so goes into issues, named by source. A kind of "none"
    returns the readings and units as recorded."""
    dims = readings.shape[1] if readings is not None and getattr(readings, "ndim", 0) == 2 else len(units or [])
    degrees = joint_degrees(readings, names, roles, units, rig)
    converted, converted_units = in_radians(readings, units, degrees)
    if degrees is None:
        degrees = rotation_vectors(readings, names, roles, units, rig)
        if degrees is not None:
            converted, converted_units = in_euler(readings, units, degrees)
    if degrees is None:
        degrees = joint_radians(readings, names, roles, units, rig)
        if degrees is not None:
            read = set(degrees["columns"])
            converted_units = ["rad" if i in read else unit for i, unit in enumerate(units)]
    kind, note = physical_state_layout(dims, rig, names, value_roles=roles, metadata={"units": converted_units},
                                       conversion=degrees)
    if kind == "none":
        return kind, note, readings, units, None
    if kind == "joints" and degrees is None:
        columns = _joint_columns(readings, names, roles, rig)
        beyond = degree_evidence(readings, columns) if columns and all(units[c] == "rad" for c in columns) else None
        if beyond is not None:
            whose = "each arm" if len(beyond) > 1 else "the arm"
            what = (f"{source} declares its joints in radians, but {' and '.join(str(b) for b in beyond)} of {whose}'s "
                    "joints read beyond one turn (2 pi) and none beyond 720, which only degrees explain; the "
                    "declared unit is kept and the state is left out of kinematic checks.")
            if issues is not None:
                issues.append({"kind": STATE_UNIT_CONTRADICTED, "signal": source, "what": what})
            return ("none", f"Kinematic checks unavailable: {what} Original readings remain signals without rescaling.",
                    readings, units, None)
    return kind, None, converted, converted_units, degrees


def joined_conversion(conversions: list, widths: list[int]) -> dict | None:
    """One record of the columns converted from degrees across arrays joined side by side (each widths wide, in
    order), from each array's own (qualified_state), or None when none was converted."""
    columns, bases, beyond, offset = [], [], [], 0
    read, largest = [], []          # joints in no declared unit whose readings prove radians (joint_radians)
    for conversion, width in zip(conversions, widths):
        if conversion and conversion.get("from") == "deg":
            columns += [offset + c for c in conversion["columns"]]
            bases.append(conversion["basis"])
            beyond += conversion.get("joints_beyond_one_turn") or []
        elif conversion and conversion.get("from") == "undeclared":
            read += [offset + c for c in conversion["columns"]]
            largest.append(conversion["largest_reading"])
        offset += width
    if not columns:
        return {"from": "undeclared", "to": "rad", "columns": read, "basis": "readings",
                "largest_reading": max(largest)} if read else None
    out = {"from": "deg", "to": "rad", "columns": columns, "basis": " and ".join(sorted(set(bases)))}
    if beyond:
        out["joints_beyond_one_turn"] = beyond
    if read:
        out["radians_by_readings"] = read
    return out


def add_state_issues(ctx: dict, issues: list[dict]) -> None:
    """The reader issues qualified_state found, in ctx's reader_issues (add_issue)."""
    for issue in issues:
        add_issue(ctx, issue["kind"], issue["what"], signal=issue.get("signal"))


def in_radians(readings, units, degrees):
    """The readings and units with the joint columns joint_degrees found in degrees converted to radians."""
    if degrees is None:
        return readings, units
    readings = np.array(readings, dtype=np.result_type(readings, np.float32), copy=True)
    readings[:, degrees["columns"]] = np.deg2rad(readings[:, degrees["columns"]])
    converted = set(degrees["columns"])
    return readings, ["rad" if i in converted else unit for i, unit in enumerate(units)]


def lerobot_state_units(features: dict, columns=(), prefix="observation.state") -> dict:
    """Read units from the exact vector or split columns that supply canonical state."""
    if not columns:
        return features.get(prefix) or {}
    units = []
    for column in columns:
        feature = features.get(column) or {}
        dims = int(np.prod(feature.get("shape") or []))
        names = value_names(feature.get("names"), dims)
        units.extend(state_units(feature, names, dims))
    return {"units": units}


def qualified_lerobot_action(action, features, columns, rig, kind):
    """Commands join physical state checks only when their own layout and units agree. Returns the action, with joints
    recorded in degrees converted to radians (joint_degrees), its units and the conversion, or (None, None, None)."""
    if action is None or kind == "none":
        return None, None, None
    names, roles = [], []
    for column in columns or ["action"]:
        feature = features.get(column) or {}
        dims = int(np.prod(feature.get("shape") or []))
        named = value_names(feature.get("names"), dims)
        if named is None:
            return None, None, None
        names.extend(named)
        roles.extend(["gripper" if dims == 1 and column.endswith("_gripper") else None] * dims)
    units = state_units(lerobot_state_units(features, columns, "action"), names, action.shape[1])
    absent = with_absent_joints(action, names, roles, units, rig)
    if absent is not None:
        action, names, roles, units, _ = absent
    action_kind, _, action, units, degrees = qualified_state(action, names, roles, units, rig, "action")
    return (action, units, degrees) if action_kind == kind else (None, None, None)


def lerobot_preparation_contract(kind, names, roles, features, columns, action, action_columns, units=None,
                                 action_units=None, degrees=None, action_degrees=None):
    """Persist the exact generic state facts checked before source columns leave the signal inventory: the units of
    the prepared columns, and how any were converted from degrees (joint_degrees) and on what evidence."""
    from prepare.state_contract import declared_contract, source_action_semantics
    command = None
    if action is not None:
        action_names, action_roles = [], []
        for column in action_columns or ["action"]:
            feature = features.get(column) or {}
            dims = int(np.prod(feature.get("shape") or []))
            action_names.extend(value_names(feature.get("names"), dims))
            action_roles.extend(["gripper" if dims == 1 and column.endswith("_gripper") else None] * dims)
        if action.shape[1] != len(action_names) and five_joint_arms(len(action_names), "teleop_arms", action_names,
                                                                    action_roles):
            action_roles = with_absent_joints(np.zeros((1, len(action_names))), action_names, action_roles, None,
                                              "teleop_arms")[2]
            action_names = _absent_joint_names(action_names)
        command = declared_contract("prepare.formats:lerobot", kind, action_names,
                                    action_units if action_units is not None else
                                    state_units(lerobot_state_units(features, action_columns, "action"),
                                                action_names, len(action_names)), action_roles,
                                    unit_conversion=action_degrees)
        semantics = [source_action_semantics(features.get(column), 'prepare.formats:lerobot')
                     for column in action_columns or ['action']]
        if semantics and semantics[0] is not None and all(item == semantics[0] for item in semantics):
            command['action_semantics'] = semantics[0]
    contract = declared_contract("prepare.formats:lerobot", kind, names,
                                 units if units is not None else
                                 state_units(lerobot_state_units(features, columns), names, len(names)), roles, command,
                                 unit_conversion=degrees)
    return contract



# LeRobot's motor bus (the "<motor>.pos" names) records an arm's joints in degrees, or as -100 to 100 across the range
# the arm was calibrated over, clamped at both ends: SO-100 and SO-101 arms used that range by default until
# huggingface/lerobot#2968 (2026-02-13). The range has no fixed angle without the arm's calibration file, which a
# dataset does not carry, and its readings pass degree_evidence, so joint_degrees alone reads it as degrees (#298).
# Measured 2026-12-09 on the per-episode statistics of a sample of 880 SO-100/SO-101 datasets on the Hub with
# "<motor>.pos" names: all 175 well formed ones in the v2.x format keep their state within 101.2 (165 within 100,
# which this reading requires), and of 704 in v3.0, 221 of 226 made before
# 2026-02-13 stay within 100 against 133 of 478 made after it, so a reading exactly at 100 (the clamp) or the v2.x
# format decides the range, and readings within 100 that neither decides fit both. Only the state rules the range out:
# a policy's commands are not clamped, and 98 of those 880 datasets hold commands past 100 beside a state within it.
LEROBOT_MOTOR_RANGE = 100.0
LEROBOT_MOTOR_CLAMP_TOLERANCE = 1e-4      # far below the 0.088 degree step of a 4096-count encoder


def lerobot_recorded_extremes(root: dict, feature: str) -> list[np.ndarray]:
    """Every per-episode min and max of a LeRobot vector feature that the dataset's own episode metadata records
    (stats/<feature>/min in a v3.0 meta/episodes row, the nested stats object of a v2.1 episodes_stats.jsonl row)."""
    from prepare.annotations import EpisodeMetadata
    out = []
    metadata = root.get("episode_metadata") or {}
    if isinstance(metadata, EpisodeMetadata):
        every = metadata.fields(("stats", f"stats/{feature}/min", f"stats/{feature}/max"))
    else:
        every = (claim.get("fields") if isinstance(claim, dict) else None
                 for files in metadata.values() for rows in files.values() for claim in rows)
    for fields in every:
        if not isinstance(fields, dict):
            continue
        nested = ((fields.get("stats") or {}).get(feature) or {}) if isinstance(fields.get("stats"), dict) else {}
        for stat in ("min", "max"):
            value = fields.get(f"stats/{feature}/{stat}", nested.get(stat) if isinstance(nested, dict) else None)
            try:
                array = np.asarray(value, dtype=float).reshape(-1)
            except (TypeError, ValueError):
                continue
            if array.size:
                out.append(array)
    return out


def lerobot_motor_range(state, names, roles, units, rig, *, action=None, action_names=None, extremes=(),
                        action_extremes=(), version: str = "") -> dict | None:
    """Whether joints that joint_degrees reads as degrees from their readings alone are LeRobot's -100 to 100 motor
    range instead (the comment above). Every state reading of the joints, in this episode and in every recorded
    episode extreme of the same width (lerobot_recorded_extremes), must stay within 100. Then a joint exactly at 100
    (the clamp) in the state or in a command with the same names decides the range ("clamped"), or else motor names in
    the v2.x format do ("format"), and motor names with neither fit both readings ("undecided"). A command alone may
    pass 100, as a policy's output does. None when the joints are not read as degrees from readings, or the state rules
    the range out."""
    degrees = joint_degrees(state, names, roles, units, rig)
    if degrees is None or degrees["basis"] != "readings":
        return None
    # every recorded episode's extremes are read only here: a callable defers that read for the joints it decides
    extremes = extremes() if callable(extremes) else extremes
    action_extremes = action_extremes() if callable(action_extremes) else action_extremes

    def peaks(readings, recorded):
        values = [np.asarray(readings, dtype=float)[:, columns]] if readings is not None else []
        values += [e[columns][None] for e in recorded if len(e) == len(names)]
        values = np.abs(np.concatenate(values)) if values else np.zeros((0, len(columns)))
        values[~np.isfinite(values)] = 0
        return values.max(axis=0) if len(values) else np.zeros(len(columns))

    columns = degrees["columns"]
    state_peak = peaks(state, extremes)
    if bool(np.any(state_peak > LEROBOT_MOTOR_RANGE + LEROBOT_MOTOR_CLAMP_TOLERANCE)):
        return None
    same = action is not None and getattr(action, "ndim", 0) == 2 and action_names == names
    command = [np.abs(np.asarray(action, dtype=float)[:, columns])] if same else []
    command += [np.abs(e[columns])[None] for e in action_extremes if len(e) == len(names)] if action_names == names else []
    clamped = [c for i, c in enumerate(columns)
               if abs(state_peak[i] - LEROBOT_MOTOR_RANGE) <= LEROBOT_MOTOR_CLAMP_TOLERANCE
               or any(bool(np.any(np.abs(v[:, i] - LEROBOT_MOTOR_RANGE) <= LEROBOT_MOTOR_CLAMP_TOLERANCE))
                      for v in command)]
    motor_names = all(re.fullmatch(r".+\.pos", str(names[c])) for c in columns)
    basis = ("clamped" if clamped else "format" if motor_names and version.startswith("v2")
             else "undecided" if motor_names else None)
    if basis is None:
        return None
    return {"range": [-LEROBOT_MOTOR_RANGE, LEROBOT_MOTOR_RANGE], "columns": columns, "basis": basis,
            "clamped_joints": [names[c] for c in clamped], "version": version}


# Readings in that range join the checks as recorded, in the unit MOTOR_RANGE_UNIT, and every check of a joint reads them
# as a share of the range (state_joint_span): still spans, sudden jumps, a camera frozen while the arm moves, the
# follower's lag behind its commands, and the gripper never moving. No check here needs a joint's real angle: the
# gripper's position would need the angles and the arm's kinematics, and it is computed for no joint state. The motion
# the labeller is shown is in percent of each joint's range, never degrees.
MOTOR_RANGE_UNIT = "lerobot_motor_range"
JOINT_RANGE_ISSUE = "joint_range_not_angles"      # reader issue: joints read as a share of LeRobot's range


def state_joint_span(ctx: dict) -> float | None:
    """The full span (200) of an episode's joint readings when they are LeRobot's -100 to 100 motor range (its state
    contract converted nothing and records the range, motor_range_state), else None for radians."""
    contract = ctx.get("state_contract") if isinstance(ctx, dict) else None
    record = contract.get("unit_conversion") if isinstance(contract, dict) else None
    if ctx.get("state_kind") == "joints" and isinstance(record, dict) and record.get("from") == MOTOR_RANGE_UNIT:
        return 2 * LEROBOT_MOTOR_RANGE
    return None


def motor_range_state(readings, names, roles, units, rig, found: dict):
    """(readings, names, roles, units, record, held) of a state or command lerobot_motor_range found in the range:
    each five-joint arm's held sixth joint in place (with_absent_joints, held its record or None), the joint columns'
    unit MOTOR_RANGE_UNIT, and the record of that for the contract (no value converted). None when the joints are not
    a layout the checks read."""
    held = None
    absent = with_absent_joints(readings, names, roles, units, rig)
    if absent is not None:
        readings, names, roles, units, held = absent
    columns = _joint_columns(readings, names, roles, rig)
    if columns is None:
        return None
    units = [MOTOR_RANGE_UNIT if i in set(columns) else unit for i, unit in enumerate(units)]
    record = {"from": MOTOR_RANGE_UNIT, "to": MOTOR_RANGE_UNIT, "columns": columns,
              "range": [-LEROBOT_MOTOR_RANGE, LEROBOT_MOTOR_RANGE], "basis": found["basis"]}
    if found.get("clamped_joints"):
        record["clamped_joints"] = list(found["clamped_joints"])
    if found.get("version"):
        record["version"] = found["version"]
    return readings, list(names), roles, units, record, held


def motor_range_note(found: dict) -> str:
    """The reader's note on joints lerobot_motor_range found in LeRobot's -100 to 100 motor range, or undecided between
    it and degrees: why, and which checks read them how."""
    arms = _arm_joints(found["columns"])
    what = f"{len(arms[0])} joints" if len({len(a) for a in arms}) == 1 else "the joints"
    run = (" Every joint check reads them as a share of that range: still spans, sudden jumps, a camera frozen while "
           "the arm moves, the arm's lag behind its commands and a gripper that never moves. The gripper's position, "
           "which needs real angles and the arm's kinematics, is not computed, and the recorded motion is given in "
           "percent of each joint's range, not degrees.")
    if found["basis"] == "undecided":
        return (f"The recorded positions of the {what} declare no unit and stay within -100 to 100, which fits both "
                "degrees and LeRobot's -100 to 100 motor range, so they are read as that range and never as "
                "angles." + run)
    if found["basis"] == "clamped":
        joints = found["clamped_joints"]
        why = (f"{', '.join(joints)} read{'s' if len(joints) == 1 else ''} exactly -100 or 100, where LeRobot clamps "
               "that range, and no reading goes past it")
    else:
        why = (f"LeRobot writes its {found['version']} format with motor-named joints in that range by default, and "
               "no reading goes past 100")
    return (f"The recorded positions of the {what} are LeRobot's -100 to 100 motor range, not degrees: {why}. Angles "
            "need the arm's calibration, which the dataset does not include." + run)


def lerobot_physical_state(state, action, rig, names, roles, features, columns, action_columns, native_adapter=None,
                           issues: list | None = None, *, root: dict | None = None):
    """Use the selected producer's native contract or qualify the original generic column metadata (qualified_state);
    the reader issues that finds go into issues. Joints in LeRobot's -100 to 100 motor range, or undecided between
    it and degrees (lerobot_motor_range, read against root's recorded episode extremes), stay out of kinematic
    checks."""
    if native_adapter is not None:
        # HABIT's writer knows its two seven-value Cartesian arm blocks and matching native commands.
        # This argument comes from the selected adapter, never source dataset/robot strings.
        if native_adapter != "habit":
            raise ValueError("Unsupported native LeRobot preparation contract")
        from prepare.state_contract import native_contract
        if state is None or state.ndim != 2 or state.shape[1] != 14:
            return "none", "The native HABIT state does not have its supported two-arm layout.", state, None, None
        action = action if action is not None and action.shape == state.shape else None
        return "ee_pose", None, state, action, native_contract("habit", "ee_pose", features.get('action'))
    dims = state.shape[1] if state is not None else 0
    units = state_units(lerobot_state_units(features, columns), names, dims)
    recorded = state, names, roles, units
    if state is not None and names is not None:
        action_names = None
        if action is not None and not action_columns:
            action_names = value_names((features.get("action") or {}).get("names"), action.shape[1])
        root = root or {}
        motor = lerobot_motor_range(
            state, names, roles, units, rig, action=action, action_names=action_names,
            extremes=[] if columns else (lambda: lerobot_recorded_extremes(root, "observation.state")),
            action_extremes=[] if action_columns else (lambda: lerobot_recorded_extremes(root, "action")),
            version=str(root.get("version") or ""))
        prepared = motor_range_state(state, names, roles, units, rig, motor) if motor is not None else None
        if prepared is not None:
            return motor_range_physical_state(prepared, motor, action, action_names == names and action_names,
                                              rig, roles, features, columns, action_columns, issues)
    absent = with_absent_joints(state, names, roles, units, rig)
    if absent is not None:
        state, names, roles, units, held = absent
    kind, note, state, units, degrees = qualified_state(state, names, roles, units, rig, "observation.state", issues)
    if kind == "none" and absent is not None:
        # a state the checks do not read stays as it was recorded, with no held joint
        state, names, roles, units = recorded
        absent = None
    action, action_units, action_degrees = qualified_lerobot_action(action, features, action_columns, rig, kind)
    proof = lerobot_preparation_contract(kind, names, roles, features, columns, action, action_columns, units,
                                         action_units, degrees, action_degrees) if kind != "none" else None
    if proof is not None and absent is not None:
        proof["absent_joints"] = held
    return kind, note, state, action, proof


def motor_range_physical_state(prepared, found, action, action_names, rig, roles, features, columns, action_columns,
                               issues):
    """lerobot_physical_state's result for joints in LeRobot's -100 to 100 motor range (motor_range_state): kind
    "joints" with the readings as recorded, the command when its own values have the state's names and read in the
    same range (a policy's command may pass 100), and the contract recording the range; the note goes into issues."""
    state, names, state_roles, units, record, held = prepared
    command = None
    if action is not None and action_names:
        # a command read with the state: its values have the state's own names (lerobot_physical_state passes them
        # only then)
        command = motor_range_state(action, action_names, list(roles) if roles else [None] * len(action_names),
                                    state_units(lerobot_state_units(features, action_columns, "action"), action_names,
                                                action.shape[1]), rig, found)
        if command is not None and command[1] != names:
            command = None
    action, action_units, action_record = (command[0], command[3], command[4]) if command else (None, None, None)
    proof = lerobot_preparation_contract("joints", names, state_roles, features, columns, action, action_columns,
                                         units, action_units, record, action_record)
    if held is not None:
        proof["absent_joints"] = held
    if issues is not None:
        issues.append({"kind": JOINT_RANGE_ISSUE, "signal": "observation.state", "what": motor_range_note(found)})
    return "joints", None, state, action, proof


def state_value_names(feats: dict, state) -> list[str] | None:
    """The names a LeRobot dataset gives observation.state's values in meta/info.json, one per value, for
    state_layout; None when there is no state or the names do not give one per value."""
    if state is None:
        return None
    return value_names((feats.get("observation.state") or {}).get("names"), state.shape[1])


def recorded_value_roles(features, names, columns):
    """Only literal joint_names membership and selected scalar gripper columns establish value roles."""
    if not names or len(set(names)) != len(names):
        return [], []
    roles, sources = [None] * len(names), [None] * len(names)
    for column in columns or ["observation.state"]:
        feature = features.get(column) or {}
        named = value_names(feature.get("names"), int(np.prod(feature.get("shape") or [])))
        if named is None or any(name not in names for name in named):
            continue
        joint_names = feature.get("joint_names")
        declared = joint_names if isinstance(joint_names, list) and all(isinstance(name, str) for name in joint_names) \
            and len(set(joint_names)) == len(joint_names) \
            and all(name in named for name in joint_names) else []
        for name in declared:
            roles[names.index(name)], sources[names.index(name)] = "joint", column + " joint_names"
        if re.fullmatch(r"observation\.state\.(left|right)_gripper", column) and len(named) == 1:
            index = names.index(named[0])
            if roles[index] == "joint":
                continue
            roles[index], sources[index] = "gripper", column
    return roles, sources


# ---------------------------------------------------------------- shared helpers: signals

# Per-frame columns that are the table's bookkeeping, not a recording: never kept as a signal
SIGNAL_SKIP = re.compile(r"(^|\.)(index|timestamp)$|_index$")
# A per-frame array of more values than this (a point cloud, a flattened image) is a picture, not numbers a person or a
# model reads one by one; it is listed among the signals left out, never dropped without a word. A tactile pressure map
# of 64 x 64 cells is still a signal.
SIGNAL_MAX_VALUES = 4096
# An array wider than SIGNAL_MAX_VALUES is still kept, as a map the prompt summarises (label/signals.py), read and
# placed in float32 so it is never copied as float64. What is bounded is the signals a reader keeps: as they are read,
# a signal that would take the running total of an episode's kept signals (as float32) past SIGNAL_EPISODE_BYTES is
# kept as a summary per frame (summarise_rows), a data issue (Signals.add, merge_signals), and an HDF5 array that
# would is summarised a block of rows at a time without being read whole (h5_signals); write_signals applies the same
# bound once more to what it writes. Not bounded: the source a reader already holds to read it (a LeRobot table, an
# MCAP channel's messages before they are placed), nor one signal's own size while it is placed (a few times its
# float32 size at most).
SIGNAL_EPISODE_BYTES = 1_000_000_000
SUMMARY_NAMES = ["lowest", "mean", "highest"]
SUMMARY_CHUNK_ROWS = 256
SUMMARY_CHUNK_VALUES = 1 << 20


def float_rows(a) -> np.ndarray:
    """Rows of numbers as floats without a copy when they already are: float64 for a signal of up to SIGNAL_MAX_VALUES
    values, float32 for a wider one."""
    a = np.asarray(a)
    wide = a.ndim > 1 and int(np.prod(a.shape[1:])) > SIGNAL_MAX_VALUES
    if a.dtype.kind == "f" and (wide or a.dtype == np.float64):
        return a
    return a.astype(np.float32 if wide else np.float64)


def summarise_rows(a) -> np.ndarray:
    """(n, 3) float32: each row's lowest, mean and highest finite value (SUMMARY_NAMES), NaN where a row has none,
    computed a block of rows at a time."""
    n = len(a)
    width = max(1, int(np.prod(a.shape[1:])))
    chunk_rows = max(1, min(SUMMARY_CHUNK_ROWS, SUMMARY_CHUNK_VALUES // width))
    out = np.full((n, 3), np.nan, dtype=np.float32)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in beating(range(0, n, chunk_rows)):
                b = np.asarray(a[i:i + chunk_rows], dtype=np.float32)
                b = b.reshape(len(b), -1)
                b = np.where(np.isfinite(b), b, np.nan)
                out[i:i + len(b)] = np.stack([np.nanmin(b, 1), np.nanmean(b, 1), np.nanmax(b, 1)], axis=1)
    return out


def summary_issue(name: str, values: int) -> dict:
    return {"kind": "signal_summarised", "signal": name,
            "what": f"{name} has {values:,} values per frame, more than an episode's signals hold together, so it is "
                    "kept as its lowest, mean and highest value at each frame"}


SIGNAL_METADATA_KEYS = ('unit', 'units', 'response_direction', 'calibration', 'coordinate_frame',
                        'sensor_type', 'description', 'action_semantics', 'sensor_semantics')


def signal_metadata(metadata) -> dict:
    """Preserve explicitly supplied field metadata, including a JSON-encoded sensor descriptor."""
    metadata = metadata or {}
    info = metadata.get('info')
    combined = {**(info if isinstance(info, dict) else {}), **metadata}
    out = {k: v for k, v in combined.items() if k in SIGNAL_METADATA_KEYS}
    value = out.get('sensor_semantics')
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], (str, bytes)):
        value = value[0]
    if isinstance(value, bytes):
        value = value.decode('utf-8', 'replace')
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            pass                        # not JSON: the recorded text is kept as it is
    if 'sensor_semantics' in out:
        # Validation belongs to consumers. Unknown versions and invalid source declarations stay auditable.
        out['sensor_semantics'] = value
    return out


def summary_metadata(metadata: dict) -> dict:
    """Pooled values retain common units and source notes, without original channel semantics."""
    return {k: v for k, v in metadata.items()
            if k not in ('shape', 'response_direction', 'calibration', 'coordinate_frame', 'sensor_semantics',
                         'regions', 'valid_indices', 'positions', 'normalization_pair', 'chains', 'geometry')
            and (k not in ('unit', 'units') or isinstance(v, str))}


class Signals(dict):
    """{name: (n, values) array} of the numbers a recording keeps beside its cameras and arm state, under the dataset's
    own names, with what is known about each (meta[name]: "shape", the array's own shape per frame when it is not a flat
    vector, such as a 16 x 16 pressure map; "names", one per value, when the dataset names them; "source", where it was
    read) and the numbers that were not kept (left_out: [(name, why)]). What the recording declares elsewhere about its
    arrays' value names (an MCAP file's metadata, an HDF5 group's attributes) is kept as claims (prepare/value_names.py),
    which write_signals attaches. A plain dict of arrays is read the same way."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.meta: dict[str, dict] = {}
        self.left_out: list[tuple[str, str]] = []
        self.clocks: dict[str, np.ndarray] = {}      # per-frame clocks the recording keeps (write_signals)
        self.clock_metadata: dict[str, dict] = {}
        self.native_table_fields: list[dict] = []
        self.claims: list[dict] = []                  # declared value names (prepare/value_names.py claims_in)
        self.native_table_frames: np.ndarray | None = None
        self.native_table_bytes = 0
        self.issues: list[dict] = []                 # problems with what was kept, as add_issue's entries
        self.no_gaps: set[str] = set()               # signals whose frames with no reading are no issue (write_signals)
        self.bytes = 0                               # the kept signals' size as float32, for SIGNAL_EPISODE_BYTES
        self._sizes: dict[str, int] = {}             # what keep counted for each name, given back when it leaves
        self.origins: dict[str, str] = {}            # the file each signal was read from, when one file holds it
        self.fields: dict[str, str] = {}             # the name each signal was read under, before any rename

    def fits(self, rows: int, values: int) -> bool:
        """Whether a signal of rows x values keeps the running total within SIGNAL_EPISODE_BYTES."""
        return self.bytes + self.native_table_bytes + int(rows) * int(values) * 4 <= SIGNAL_EPISODE_BYTES

    def keep(self, name: str, a: np.ndarray, m: dict, origin: str | None = None, field: str | None = None) -> str:
        """a kept under name with its meta m, as its summary per frame (summarise_rows, a data issue) when it would take
        the running total past SIGNAL_EPISODE_BYTES; origin is the file it was read from, when known, and field the
        name it was read under (its identity, with origin, whatever name it is later kept under). Returns the name it
        is kept under. A name already held is decided by its evidence (relate): the same values are kept once,
        pieces of one recording are joined, each piece's values lined up with the held piece's by name (piece_order),
        and anything else, including pieces whose shapes or value names differ, is a second source, kept beside the
        first (distinct_name). One never replaces the other."""
        a = np.asarray(a)
        field = field or name
        if name in self:
            how = relate((self.meta.get(name) or {}).get("span_s"), m.get("span_s"), same_values(self[name], a))
            if how == "same":
                return name
            order = piece_order((self.meta.get(name) or {}).get("names"), m.get("names"),
                                int(np.prod(np.shape(a)[1:], dtype=int))) if how == "pieces" else None
            if order is not None and np.shape(self[name]) == np.shape(a):
                self._join(name, a, m, origin, order)
                return name
            # pieces in time whose layouts differ: nothing says they are one recording
            name = self.distinct_name(name, origin, "unknown" if how == "pieces" else how)
        if origin:
            self.origins[name] = origin
        self.fields[name] = field
        width = int(a.shape[1]) if a.ndim > 1 else 1
        if not self.fits(len(a), width) and width > len(SUMMARY_NAMES):
            a = summarise_rows(a)
            m = summary_metadata(m)
            m.update(names=list(SUMMARY_NAMES), summary_of=width)
            self.issues.append(summary_issue(name, width))
            width = len(SUMMARY_NAMES)
        self._sizes[name] = len(a) * width * 4
        self.bytes += self._sizes[name]
        self[name] = a
        self.meta[name] = m
        return name

    def _join(self, name: str, a: np.ndarray, m: dict, origin: str | None, order: list[int]) -> None:
        """A later piece of the recording held under name, its values taken in order (piece_order) so each falls
        under the held piece's name and unit for it, filled into the frames the held pieces leave without a reading;
        the joined signal spans both pieces and lists the files it was joined from."""
        held, meta = np.asarray(self[name]), self.meta[name]
        held2, a2 = held.reshape(len(held), -1), a.reshape(len(a), -1)[:, order]
        empty = ~np.isfinite(held2).any(axis=1)
        joined = np.where(empty[:, None], a2, held2).reshape(held.shape)
        self[name] = joined
        (s0, s1), (t0, t1) = meta["span_s"], m["span_s"]
        rates = [(x.get("rate_hz"), y1 - y0) for x, (y0, y1) in ((meta, (s0, s1)), (m, (t0, t1)))]
        if all(isinstance(r, (int, float)) for r, _ in rates) and sum(d for _, d in rates) > 0:
            meta["rate_hz"] = round(sum(r * d for r, d in rates) / sum(d for _, d in rates), 2)
        meta["span_s"] = [min(s0, t0), max(s1, t1)]
        finite = np.flatnonzero(np.isfinite(joined.reshape(len(joined), -1)).any(axis=1))
        if "gaps" in meta and len(finite):
            meta["gaps"] = int(finite[-1] - finite[0] + 1 - len(finite))
        files = meta.get("joined_from") or ([self.origins[name]] if self.origins.get(name) else [])
        if origin and origin not in files:
            files = files + [origin]
        if files:
            meta["joined_from"] = files

    def distinct_name(self, name: str, origin: str | None, relation: str = "unknown") -> str:
        """The name a second signal called name is kept under, beside the one already held (apart_names), with a data
        issue (collision_note) saying which source each name holds and why they were kept apart (relation, relate)."""
        held = self.origins.get(name)
        first, new = apart_names(name, held, origin, self)
        if first != name:
            self.rename(name, first)
        self.issues.append(collision_note(name, held, origin, first, new, relation))
        return new

    def note(self, kind: str, what: str, name: str, **more) -> dict:
        """A data issue about the kept signal name, carrying its identity (signal_source, signal_field) as well as its
        name, so it follows the signal through any rename (rename, merge_signals) to the episode's reader_issues."""
        source, field = self.identity(name)
        issue = {"kind": kind, "what": what, "signal": name, **({"signal_source": source} if source else {}),
                 "signal_field": field, **more}
        if issue not in self.issues:
            self.issues.append(issue)
        return issue

    def identity(self, name: str) -> tuple:
        """What a signal is, whatever name it is kept under: the file it was read from and the field it was read as."""
        return self.origins.get(name), self.fields.get(name, name)

    def rename(self, old: str, new: str) -> None:
        """The signal old, with its meta, size, file and every issue about it, kept under new instead. An issue is
        about it when it carries its identity (signal_source and signal_field), or, carrying none, names it."""
        source, field = self.identity(old)
        self[new] = dict.pop(self, old)
        for store in (self.meta, self._sizes, self.origins, self.fields):
            if old in store:
                store[new] = store.pop(old)
        self.fields.setdefault(new, field)
        if old in self.no_gaps:
            self.no_gaps.discard(old)
            self.no_gaps.add(new)
        for issue in self.issues:
            if about(issue, old, source, field):
                follow(issue, old, new)

    def _release(self, name: str) -> None:
        """The size keep counted for name given back to the running total."""
        self.bytes -= self._sizes.pop(name, 0)

    def pop(self, name, *default):
        """A signal taken out (h5_state reads it as the state) gives its size back to the running total."""
        self._release(name)
        return super().pop(name, *default)

    def __delitem__(self, name) -> None:
        self._release(name)
        super().__delitem__(name)

    def add(self, name: str, a: np.ndarray, shape=None, names=None, source: str | None = None, metadata=None,
            origin: str | None = None) -> str:
        """a kept under name (keep) with its shape, its values' names and where it was read; returns the name it is
        kept under."""
        m = signal_metadata(metadata)
        if shape is not None and tuple(int(x) for x in shape) != (a.shape[1],):
            m["shape"] = [int(x) for x in shape]
        if names is not None and len(names) == a.shape[1]:
            m["names"] = [str(x) for x in names]
        if source:
            m["source"] = source
        return self.keep(name, a, m, origin)


def piece_order(held_names, new_names, width: int) -> list[int] | None:
    """The order to take a later piece's width values in so each lines up with the held piece's value of its name
    (Signals.keep): as they are when both pieces give the same names in the same order, or neither names its values;
    by name when both name every value once and the same set in another order (a log split in files that list its
    joints in different orders); None when the names say the layouts differ (another set, names on one side only,
    or a name given twice in another order), so the pieces are not joined."""
    held = [str(x) for x in held_names] if held_names is not None else None
    new = [str(x) for x in new_names] if new_names is not None else None
    if held == new:
        return list(range(width))
    if held is None or new is None or not len(held) == len(new) == len(set(held)) == width or set(held) != set(new):
        return None
    at = {x: j for j, x in enumerate(new)}
    return [at[x] for x in held]


def relate(span_a, span_b, same: bool) -> str:
    """How two sources recorded under one name relate, decided from what they recorded. The one rule for every reader
    that gathers a name from several sources: the signals (Signals.keep) and an arm's joint and pose streams
    (merge_streams). "same" when they hold the same values (kept once); "pieces" when both give the span of their
    readings, on one clock, and the spans do not overlap, as the files of one recording split in time do (joined);
    "overlap" when the spans overlap with other values, two recordings (kept apart and named); "unknown" when a span
    is not recorded, so nothing tells the two cases apart (kept apart, and the note says so)."""
    if same:
        return "same"
    spans = [span_a, span_b]
    if not all(isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float, np.floating))
                                                                  and bool(np.isfinite(v)) for v in x) for x in spans):
        return "unknown"
    (a0, a1), (b0, b1) = spans
    return "pieces" if a1 < b0 or b1 < a0 else "overlap"


def apart_names(name: str, held: str | None, origin: str | None, taken) -> tuple[str, str]:
    """(the held one's name, the new one's name) for two sources of name kept apart, neither taken. When both files
    are known and differ, each takes its file's name first ("left_log glove/pressure", "right_log glove/pressure"), so
    the order the files were read in names neither; otherwise the held one keeps name and the new one takes its file's
    name first, or a number."""
    first = name
    if held and origin and held != origin and f"{Path(held).stem} {name}" not in taken:
        first = f"{Path(held).stem} {name}"
    new = f"{Path(origin).stem} {name}" if origin and Path(origin).stem != Path(held or "").stem else None
    number = 2
    while new is None or new in taken or new == first:
        new, number = f"{name} ({number})", number + 1
    return first, new


def collision_note(name: str, held: str | None, origin: str | None, first: str, new: str, relation: str) -> dict:
    """The data issue (signal_name_collision) for two sources of name kept apart as first and new, carrying the new
    one's identity, with why they were kept apart (relation, relate)."""
    why = ("their readings overlap in time and differ" if relation == "overlap"
           else "nothing recorded shows whether they are one recording")
    return {"kind": "signal_name_collision", "signal": new, **({"signal_source": origin} if origin else {}),
            "signal_field": name,
            "what": f"{name} is recorded by two sources ({held or 'the first read'} and {origin or 'a second'}) and "
                    f"{why}; both are kept, as {first} and {new}, and neither replaces the other"}


def merge_streams(per_file: list, *, values: str, combine, rename=lambda key, name: name) -> tuple[dict, list]:
    """Raw message streams read file by file ([(file name, {key: stream with "t", seconds on the recording's clock,
    and values rows})]) gathered into one {key: stream}, by the same rule as the signals (relate): a key one file
    records is kept; the same stream twice is kept once; pieces of one recording are joined (combine(held, new));
    streams that overlap with other values, or that cannot be told apart (also pieces combine refuses, returning None),
    are kept apart under names that say their file (apart_names, rename(key, name) builds a key from a name), each
    stream saying its file ("source"), with a note (collision_note) per pair. Returns (streams, notes)."""
    out, notes = {}, []
    for file, streams in per_file:
        for key, stream in streams.items():
            stream = {**stream, "source": file}
            held = out.get(key)
            if held is None:
                out[key] = stream
                continue
            def span(x):
                t = np.asarray(x["t"], dtype=np.float64)
                return [float(t.min()), float(t.max())] if len(t) else None
            same = (np.array_equal(np.asarray(held["t"]), np.asarray(stream["t"]))
                    and np.array_equal(np.asarray(held[values]), np.asarray(stream[values])))
            how = relate(span(held), span(stream), same)
            if how == "same":
                continue
            joined = combine(held, stream) if how == "pieces" else None
            if joined is not None:
                out[key] = {**joined, "source": held["source"],
                            "joined_from": list(dict.fromkeys(held.get("joined_from", [held["source"]]) + [file]))}
                continue
            if how == "pieces":
                how = "unknown"          # pieces in time whose layouts differ: nothing says they are one recording
            label = key if isinstance(key, str) else key[-1]
            first, new = apart_names(label, held["source"], file,
                                     {k if isinstance(k, str) else k[-1] for k in out})
            del out[key]
            out[rename(key, first)] = held
            out[rename(key, new)] = stream
            notes.append(collision_note(label, held["source"], file, first, new, how))
    return out, notes


def about(issue: dict, name: str, source: str | None, field: str) -> bool:
    """Whether an issue is about the signal whose identity is (source, field) and that is now called name: an issue
    carrying an identity (signal_source, signal_field) matches by it, one carrying none by the name."""
    if "signal_field" in issue:
        return issue.get("signal_source") == source and issue["signal_field"] == field
    return issue.get("signal") == name


def follow(issue: dict, old: str, new: str) -> None:
    """An issue about a signal renamed from old to new names it as new, in its signal and in its sentence."""
    issue["signal"] = new
    if str(issue.get("what", "")).startswith(old):
        issue["what"] = new + issue["what"][len(old):]


def merge_signals(into: Signals, more: Signals) -> Signals:
    """more's signals, notes and clocks added to into (a plain dict of arrays is read as Signals), each counting toward
    into's running total (Signals.keep). A name both hold with other values is two sources, and both are kept under
    names that tell them apart (Signals.distinct_name); so is a clock both hold."""
    origins, fields, kept = getattr(more, "origins", {}) or {}, getattr(more, "fields", {}) or {}, {}
    issues = list(getattr(more, "issues", []) or [])
    for issue in issues:
        # an issue about a signal of more carries that signal's identity, so a later rename finds it by what it is
        if issue.get("signal") in more and "signal_field" not in issue and origins.get(issue["signal"]):
            issue.update(signal_source=origins[issue["signal"]], signal_field=fields.get(issue["signal"], issue["signal"]))
    for k, v in more.items():
        source, field = origins.get(k), fields.get(k, k)
        kept[k] = into.keep(k, v, dict((getattr(more, "meta", {}) or {}).get(k) or {}), source, field)
        if kept[k] != k:
            for issue in issues:
                if about(issue, k, source, field):
                    follow(issue, k, kept[k])
    into.left_out += [x for x in getattr(more, "left_out", []) or [] if x not in into.left_out]
    for k, v in (getattr(more, "clocks", {}) or {}).items():
        meta = (getattr(more, "clock_metadata", {}) or {}).get(k)
        if k in into.clocks and not same_values(into.clocks[k], v):
            number = 2
            while f"{k} ({number})" in into.clocks:
                number += 1
            into.issues.append({"kind": "clock_name_collision",
                                "what": f"the clock {k} is recorded by two sources; both are kept, the second as "
                                        f"{k} ({number})"})
            k = f"{k} ({number})"
        into.clocks[k] = v
        if meta is not None:
            into.clock_metadata[k] = meta
    into.native_table_fields += list(getattr(more, "native_table_fields", []) or [])
    into.claims += list(getattr(more, "claims", []) or [])
    into.native_table_bytes += getattr(more, "native_table_bytes", 0)
    if getattr(more, "native_table_frames", None) is not None:
        into.native_table_frames = more.native_table_frames
    into.issues += [issue for issue in issues if issue not in into.issues]
    into.no_gaps |= {kept.get(k, k) for k in getattr(more, "no_gaps", ()) or ()}
    return into


def same_values(a, b) -> bool:
    """Whether two arrays hold the same values in the same shape, a missing reading (NaN) matching a missing one."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f" == b.dtype.kind))


def is_clock(x: np.ndarray) -> bool:
    """Whether a column rises like a clock: it never falls, rises at 90% of its rows or more, and by a steady step (the
    spread of its steps under half their median). A base driving at a steady speed rises the same way, so a column is a
    clock only when its name says time as well (is_named_clock)."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) < COUNTER_MIN_MESSAGES:
        return False
    d = np.diff(x)
    if (d < 0).any() or (d > 0).mean() < 0.9:
        return False
    up = d[d > 0]
    return float(np.std(up)) < 0.5 * float(np.median(up))


TIME_WORDS = {"time", "times", "timestamp", "timestamps", "stamp", "stamps", "ts", "t", "epoch"}
TIME_UNITS = {"s", "ns", "us", "ms", "sec", "secs", "nsec", "nsecs", "usec", "usecs", "msec", "msecs", "nanos",
              "micros", "millis", "nanosec", "nanosecs", "utc"}


def is_time_name(name) -> bool:
    """Whether a name says it holds times: its last word is a time word (sensorTimestamp, recv_time, t), or a unit
    after one (epoch_ns, stamp.nanosec, timestampUtc)."""
    words = tokens(str(name))
    if words and words[-1] in TIME_UNITS:
        words = words[:-1]
    return bool(words) and words[-1] in TIME_WORDS


def short_rising(values) -> bool:
    """Whether a column too short to be judged a counter (under COUNTER_MIN_MESSAGES readings) never falls and rises."""
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    return 2 <= len(x) < COUNTER_MIN_MESSAGES and bool((np.diff(x) >= 0).all()) and x[-1] > x[0]


def is_named_clock(name, values, row_clock: bool = False) -> bool:
    """Whether a column is a clock: its name says time (is_time_name) and it rises like one (is_clock), or, with too
    few readings to judge, never falls and rises (a slow sensor's own stamp at 1.7 Hz). Repeated stamps in a
    monotonic placement clock are coarse timing (coarse_rows) only when row_clock says this field places rows.
    A multiplexed device stamp stays bookkeeping within its own sensor group."""
    return is_time_name(name) and (is_clock(values) or short_rising(values)
                                   or (row_clock and coarse_rows(values)[1] is not None))


COUNTER_NOTE = "counts rows one by one, so it is bookkeeping"


def is_counter(values) -> bool:
    """Whether a column counts rows one by one (a sequence number, seq, frame_id): whole numbers that never fall and
    step by exactly 1 at 90% of its rows or more, since a recorder can stamp a row twice. Such a column is bookkeeping,
    as an MCAP channel's counters are (_counters), so it is left out with COUNTER_NOTE."""
    x = np.asarray(values).ravel()
    if x.dtype.kind not in 'iu':
        x = np.asarray(x, dtype=np.float64)
        x = x[np.isfinite(x)]
    if len(x) < COUNTER_MIN_MESSAGES or (x.dtype.kind not in 'iu' and not np.all(x == np.round(x))):
        return False
    return bool((x[1:] >= x[:-1]).all() and ((x[1:] - x[:-1]) == 1).mean() >= 0.9)


def value_names(names, dims: int) -> list[str] | None:
    """One name per value from a dataset's own naming of a feature: a list (["x", "y", "z"]), a dict holding one list
    ({"motors": [...]}), or nested lists in the feature's shape; None when they do not give exactly dims names."""
    if isinstance(names, dict):
        vals = [v for v in names.values() if isinstance(v, (list, tuple))]
        names = vals[0] if len(vals) == 1 else None
    if not isinstance(names, (list, tuple)):
        return None
    flat = []

    def walk(x):
        if isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        else:
            flat.append(str(x))
    walk(names)
    return flat if len(flat) == dims else None


def recorded_signals(df, used, n: int, features: dict | None = None) -> Signals:
    """Every other numeric per-frame column of an episode's table, under the dataset's own name, as (n, values) arrays:
    the columns that are not bookkeeping (SIGNAL_SKIP) and not already read (used: the state, the action, the
    cameras), each row on its frame (frame_rows, on_frames), so a table shorter than the video is NaN past its last
    row (a data issue, table_issue) rather than dropped. A reading missing at some frames is still a reading, NaN at
    those frames, however few frames have one (the 2026-10-03 audit found a column dropped for reading at fewer than
    half), and a cell or image that cannot be read is NaN at its frame (_cells_rows, _image_cells, a data issue).
    An array per frame keeps its shape (a pressure map is 16 x 16, not 256 numbers in a row) and the names the dataset
    gives its values (features: meta/info.json's, with "shape" and "names"). The harness shows them to the model as
    they are (label/episode.py), so nothing a dataset records is dropped because our checks do not know what it means:
    a mobile robot's base and torso, joint velocities, forces, a tactile glove's pressure map. A column left out
    (wider than SIGNAL_MAX_VALUES, with no reading at all, a counter) is listed in left_out with the reason."""
    out = Signals()
    if df is None:
        return out
    features = features or {}
    at = frame_rows(df, n)
    if "frame_index" in df:
        frames = np.asarray(df["frame_index"].to_numpy())
        if frames.dtype.kind in "biuf":
            out.native_table_frames = frames
    if n and len(df):
        table_issue(out, df, at, n)
    for c in df.columns:
        if c in used or SIGNAL_SKIP.search(str(c)):
            continue
        f = features.get(c) or {}
        declared_bookkeeping = any(f.get(key) in ('bookkeeping', 'counter', 'sequence_number', 'clock')
                                   for key in ('role', 'recorded_role', 'sensor_type') if isinstance(f.get(key), str))
        if f.get("dtype") == "video":
            continue
        if f.get("dtype") == "image":
            cells = _image_values(df[c])
            got = _image_cells(df[c], cells)
            if got is None:
                out.left_out.append((str(c), "none of its images could be decoded"))
                continue
            a, shape, bad = got
            if declared_bookkeeping:
                if bad:
                    bad_cells_issue(out, str(c), bad, len(a), "images that could not be decoded")
                out.left_out.append((str(c), 'declared bookkeeping by source metadata'))
            else:
                for name, plane, plane_shape, channels in image_planes(str(c), a, shape):
                    if bad:
                        bad_cells_issue(out, name, bad, len(a), "images that could not be decoded")
                    kept = out.add(name, on_frames(plane, at, n), shape=plane_shape, source="image column " + str(c),
                                   metadata=f)
                    if channels is not None:
                        out.meta[kept]["image_channels"] = channels
            _retain_table_native(out, str(c), cells, f, bookkeeping=declared_bookkeeping)
            continue
        cells = [_native_table_cell(x) for x in df[c].to_numpy()]
        a, bad = _cells_rows(df[c])
        if a is None or not a.shape[1]:
            continue                      # text (a task, a note): read by the task and note readers, not a signal
        if bad:
            bad_cells_issue(out, str(c), bad, len(a), "cells that are empty or not of its "
                                                      f"{a.shape[1]} value{'s' if a.shape[1] != 1 else ''}")
        inf = int(np.isinf(a).any(axis=1).sum())
        if inf:
            bad_cells_issue(out, str(c), inf, len(a), "cells holding a value that is not a finite number")
        lossy = _table_projection_loses_values(cells, a.dtype)
        variants = {(cell.shape, cell.dtype.str) for cell in cells if cell is not None}
        needs_native = lossy or bad or inf or np.isnan(a).any() or len(variants) > 1 or (n and len(df) != n)
        a = on_frames(a, at, n)
        # a row has a reading when any of its values does, as checks/sensors.py counts it: a pressure map with one dead
        # cell still reads at every frame. A column with few readings is kept, NaN where it has none (write_signals
        # records the gaps); only one with no reading at all says nothing
        has_reading = np.isfinite(a).any(axis=1)
        if not has_reading.any():
            out.left_out.append((str(c), "no reading at any frame"))
            if needs_native:
                _retain_table_native(out, str(c), cells, f)
            continue
        a = np.where(np.isfinite(a), a, np.nan)
        if a.shape[1] == 1 and is_named_clock(c, a[:, 0]):
            # a clock: kept for the sync check, not shown
            out.clocks[str(c)] = a[:n, 0] if n else a[:, 0]
            out.clock_metadata[str(c)] = f
            _retain_table_native(out, str(c), cells, f, bookkeeping=True)
            continue
        words = tokens(str(c))
        counter_name = bool(words) and (words[-1] in {'seq', 'sequence', 'counter'}
                                      or words[-2:] in [['sequence', 'number'], ['frame', 'id'], ['sample', 'id'], ['message', 'id']])
        declared = any(key in signal_metadata(f) for key in
                       ('unit', 'units', 'response_direction', 'calibration', 'coordinate_frame', 'sensor_semantics')) \
            or sensor_representation(f) == 'signal'
        raw = df[c].to_numpy()
        counter_values = raw if raw.dtype.kind in 'iu' else a[:, 0]
        if declared_bookkeeping or (counter_name and a.shape[1] == 1 and is_counter(counter_values) and not declared):
            out.left_out.append((str(c), 'declared bookkeeping by source metadata' if declared_bookkeeping else COUNTER_NOTE))
            if needs_native:
                _retain_table_native(out, str(c), cells, f, bookkeeping=True)
            continue
        if lossy:
            retained = _retain_table_native(out, str(c), cells, f)
            reason = ("inspect the retained typed source rows" if retained else
                      "the typed retention limit withholds its originals; exact prepared inspection is unavailable")
            out.left_out.append((str(c), "floating point projection cannot retain its readings exactly; " + reason))
            continue
        shape = f.get("shape") if isinstance(f.get("shape"), (list, tuple)) and int(np.prod(f["shape"])) == a.shape[1] \
            else _cell_shape(df[c], a.shape[1])
        out.add(str(c), a[:n] if n else a, shape=shape, names=value_names(f.get("names"), a.shape[1]),
                source="column " + str(c), metadata=f)
        if len(variants) == 1:
            out.meta[str(c)]['source_dtype'] = str(np.dtype(next(iter(variants))[1]))
        if needs_native:
            _retain_table_native(out, str(c), cells, f)
    return out


def frame_rows(df, n: int) -> np.ndarray | None:
    """The frame each row of an episode's table belongs to, from its frame_index when that numbers frames once each
    (a LeRobot table, where a row is a frame), else None (rows are frames in order)."""
    if not n or df is None or "frame_index" not in df.columns:
        return None
    try:
        fi = np.asarray(df["frame_index"].to_numpy(), dtype=np.int64)
    except (TypeError, ValueError):
        return None
    # as given: a table whose first rows are missing starts at a later frame, never moved to frame 0
    return fi if len(np.unique(fi)) == len(fi) else None


def on_frames(a: np.ndarray, at: np.ndarray | None, n: int) -> np.ndarray:
    """A table's rows on n frames: each at its frame (frame_rows) or in order, a frame no row reaches NaN, and rows past
    the last frame not shown. n 0 keeps the rows as they are."""
    if not n:
        return a
    out = np.full((n, a.shape[1]), np.nan)
    if at is None:
        out[:min(n, len(a))] = a[:n]
    else:
        keep = (at >= 0) & (at < n)
        out[at[keep]] = a[keep]
    return out


def table_issue(out: Signals, df, at: np.ndarray | None, n: int) -> None:
    """A data issue when an episode's table and its video do not cover the same frames: a table shorter than the video
    (table_short), whose signals are NaN where it has no row, or longer (table_long), whose rows past the video's last
    frame have no picture to show them with."""
    rows = np.arange(len(df)) if at is None else at
    have = len(np.unique(rows[(rows >= 0) & (rows < n)]))
    past = int(np.count_nonzero((rows >= n) | (rows < 0)))
    if have < n:
        out.issues.append({"kind": "table_short", "what": f"The episode's data table has rows for {have} of its {n} "
                                                          "video frames, so its signals have no reading at the "
                                                          f"other {n - have}."})
    if past:
        out.issues.append({"kind": "table_long", "what": f"The episode's data table has {past} row"
                                                         f"{'s' if past != 1 else ''} past the video's last frame, "
                                                         "which have no picture to be shown with."})


def bad_cells_issue(out: Signals, name: str, bad: int, rows: int, what: str) -> None:
    out.issues.append({"kind": "signal_bad_cells", "signal": name,
                       "what": f"{name} has {bad} of {rows} {what}; those frames are kept as missing readings"})


def _image_value(cell):
    """One original raster, without a visual conversion or a whole-column allocation."""
    import io
    from PIL import Image
    payload = cell.get("bytes") if isinstance(cell, dict) else cell
    try:
        with Image.open(io.BytesIO(bytes(payload))) as image:
            return np.asarray(image)
    except Exception:  # noqa: BLE001 - PIL on upload bytes; a None cell is counted as unreadable by its caller
        return None


def _image_values(col):
    """Decode original image channels and bit depth, without a display conversion."""
    return [_image_value(cell) for cell in col.to_numpy()]


def _native_table_cell(value):
    try:
        array = np.asarray(_nested(value))
        return array if array.size and array.dtype.kind in "biuf" else None
    except (TypeError, ValueError):
        return None


def _native_table_rows(name, cells, metadata, budget):
    """Owned typed source rows. Different recorded shapes or types stay separate, with explicit presence."""
    groups = {}
    for row, cell in enumerate(cells):
        if cell is not None and cell.dtype.kind in "biuf":
            groups.setdefault((cell.shape, cell.dtype.str), []).append((row, cell))
    fields = []
    for (shape, dtype), rows in sorted(groups.items(), key=lambda item: -len(item[1])):
        size = len(rows) * (int(np.prod(shape)) * np.dtype(dtype).itemsize + 8)
        if size > budget:
            fields.append({"name": name, "metadata": dict(metadata), "source_shape": list(shape),
                           "source_row_count": len(cells), "dtype": str(np.dtype(dtype)),
                           "reason": f"typed source retention limit: {size} bytes exceed {max(0, budget)} available bytes"})
            continue
        values = np.stack([value for _, value in rows])
        source_rows = np.array([row for row, _ in rows], dtype=np.int64)
        budget -= size
        fields.append({"name": name, "values": values, "source_rows": source_rows, "source_row_count": len(cells),
                       "metadata": dict(metadata), "source_shape": list(shape)})
    return fields


def _retain_table_native(out, name, cells, metadata, *, bookkeeping=False):
    frames_retained = any('values' in field for field in out.native_table_fields)
    frame_bytes = out.native_table_frames.nbytes if not frames_retained and out.native_table_frames is not None else 0
    budget = SIGNAL_EPISODE_BYTES - out.bytes - out.native_table_bytes - frame_bytes
    fields = _native_table_rows(name, cells, metadata, budget)
    retained = False
    for field in fields:
        field['bookkeeping'] = bookkeeping
        if field.get('reason'):
            out.issues.append({'kind': 'native_retention_limit', 'signal': name,
                               'what': field['reason'] + '; original source values are not copied or claimed as exact prepared evidence.'})
        else:
            out.native_table_bytes += field['values'].nbytes + field['source_rows'].nbytes
            retained = True
    if retained:
        out.native_table_bytes += frame_bytes
    out.native_table_fields.extend(fields)
    return retained


def _table_projection_loses_values(cells, dtype):
    """Check casts in bounded vector chunks. Small integer and non-narrowing float types are already exact."""
    precision = np.finfo(dtype).nmant + 1
    for cell in cells:
        if cell is None or cell.dtype.kind == 'b':
            continue
        if cell.dtype.kind in 'iu':
            limits = np.iinfo(cell.dtype)
            if limits.min >= -(2**precision) and limits.max <= 2**precision:
                continue
        elif cell.dtype.kind == 'f' and np.finfo(cell.dtype).nmant <= np.finfo(dtype).nmant:
            continue
        flat = cell.ravel()
        for start in range(0, len(flat), 65536):
            values = flat[start:start + 65536]
            with np.errstate(invalid='ignore', over='ignore'):
                restored = values.astype(dtype).astype(cell.dtype)
            if not np.array_equal(values, restored, equal_nan=True):
                return True
    return False


def _image_cells(col, decoded=None):
    """(rows, (h, w), how many images could not be read) of a column of small encoded images (PNG bytes, as LeRobot
    stores an image feature), retaining its channels and bit depth at the size most of them have; an image that does not decode
    or has another size is a row of NaN, never a reason to drop the column. None when no image decodes."""
    got = _image_values(col) if decoded is None else decoded
    shapes = [a.shape for a in got if a is not None]
    if not shapes:
        return None
    shape = max(set(shapes), key=shapes.count)
    rows = np.full((len(got), int(np.prod(shape))), np.nan)
    for i, a in enumerate(got):
        if a is not None and a.shape == shape:
            rows[i] = a.ravel()
    return rows, list(shape), sum(1 for a in got if a is None or a.shape != shape)


def image_planes(name: str, rows: np.ndarray, shape: list) -> list[tuple]:
    """The planes the decoded rows of an image column are kept as, each a height x width map: [(name, rows, shape,
    channels)]. An image of one channel is kept as it is (channels None). The channels of a colour image (height x
    width x channels) are compared at every pixel of every frame: channels that hold the same values are one plane,
    kept once, which loses nothing, and channels that differ are each a plane of their own, named for their channel.
    So a pad stored as a grey RGB image is one map of its cells, never three copies of each cell side by side, and a
    channel is never read as a neighbouring cell. channels says which stored channels a plane holds:
    {"stored": channels in the image, "channels": [indices], "identical": whether they hold the same values}."""
    if len(shape) != 3 or shape[2] < 2:
        return [(name, rows, shape, None)]
    h, w, c = (int(x) for x in shape)
    cube = np.asarray(rows).reshape(len(rows), h, w, c)
    groups: list[list[int]] = []
    for k in range(c):
        same = next((g for g in groups if np.array_equal(cube[..., g[0]], cube[..., k], equal_nan=True)), None)
        if same is None:
            groups.append([k])
        else:
            same.append(k)
    planes = []
    for g in groups:
        label = name if len(groups) == 1 else f"{name} channel{'s' if len(g) > 1 else ''} {','.join(map(str, g))}"
        planes.append((label, np.ascontiguousarray(cube[..., g[0]]).reshape(len(rows), h * w), [h, w],
                       {"stored": c, "channels": g, "identical": len(g) > 1}))
    return planes


def stored_planes(metas: list[dict], arrays: dict, issues: list | None = None) -> tuple[list[dict], dict]:
    """The signals of a prepared episode as every reader of signals.npz uses them: (descriptors, {name: rows}) from
    context.json's descriptors and {key: stored rows}. An image column an older preparation stored with its colour
    channels (a descriptor whose source is an image column, shape height x width x channels, and no image_channels) is
    read as the planes image_planes gives a new preparation, so an episode prepared before that rule reads the same
    as one prepared after it, without preparing it again. A plane keeps the stored key and says the shape it was
    stored in (stored_shape), so a reader of the stored file knows its columns are not the plane's. The first plane
    keeps the descriptor's place and the others follow the last descriptor, so every other descriptor keeps its index
    (a data dictionary binds a field by it). Each issue in issues (the episode's reader_issues) about a split image
    is repeated for every plane it became. Every other descriptor and its rows are returned as they are."""
    out_metas, extra, rows = [], [], {}
    for meta in metas:
        a = arrays[meta["key"]]
        shape = meta.get("shape") or []
        if (meta.get("image_channels") is not None or len(shape) != 3
                or not str(meta.get("source") or "").startswith("image column ")):
            out_metas.append(meta)
            rows[meta["name"]] = a
            continue
        planes = image_planes(meta["name"], np.asarray(a).reshape(len(a), -1), list(shape))
        for i, (name, plane, plane_shape, channels) in enumerate(planes):
            m = {k: v for k, v in meta.items() if k not in ("names", "units") or not isinstance(v, list)}
            m.update(name=name, shape=plane_shape, image_channels=channels, stored_shape=list(shape),
                     dims=int(np.prod(plane_shape)))
            (out_metas if i == 0 else extra).append(m)
            rows[name] = plane
        if len(planes) > 1 and issues is not None:
            about_image = [x for x in issues if isinstance(x, dict) and x.get("signal") == meta["name"]]
            for issue in about_image:
                issues.remove(issue)
                for name, *_ in planes:
                    copy_ = dict(issue)
                    follow(copy_, meta["name"], name)
                    issues.append(copy_)
    return out_metas + extra, rows


def _cell_shape(col, dims: int):
    """The shape of one cell of a table column (a 16 x 16 list of lists), when it holds exactly dims numbers."""
    try:
        s = np.asarray(_nested(col.iloc[0]), dtype=np.float64).shape
    except (TypeError, ValueError, IndexError, OverflowError):  # a cell that is not numbers has no shape
        return None
    return s if s and int(np.prod(s)) == dims else None


def _nested(x):
    """A cell as nested lists: parquet gives a list of lists as an object array of arrays."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return [_nested(y) for y in x]
    return x


def covers_footage(t0: float, t1: float, q: np.ndarray) -> bool:
    """Whether readings from t0 to t1 cover the footage whose frames are at times q (the same clock): they start and
    end within the edge slack (edge_slack) of its first and last frame."""
    span = float(q[-1] - q[0]) if len(q) > 1 else 0.0
    return span > 0 and t0 <= q[0] + edge_slack(span) and t1 >= q[-1] - edge_slack(span)


def span_on_footage(t0: float, t1: float, zero: float, length: float) -> tuple[float, float]:
    """Readings from t0 to t1 as seconds of the footage, whose first frame is at zero on their clock and which lasts
    length seconds, held within it: a reading before the first frame starts the span at 0, one after the last frame
    ends it at the footage's end, so a data issue never names a time the footage does not have."""
    return min(max(t0 - zero, 0.0), length), min(max(t1 - zero, 0.0), length)


def signal_gaps(name: str, a: np.ndarray, t: np.ndarray) -> list[dict]:
    """Record where the camera-aligned signal has no finite reading. These are coverage notes, not proof of lost
    source messages: sparse or event-driven sources need not publish near every camera frame. Lead/tail spans beyond
    edge_slack become signal_partial_span; internal uncovered rows become signal_gap with the longest run. Native bad
    cells and nonfinite values are reported separately by their source readers and write_signals."""
    none = ~np.isfinite(np.asarray(a)).any(axis=1)
    n = len(none)
    if not none.any() or none.all() or len(t) != n:
        return []
    t = np.asarray(t, dtype=np.float64) - float(t[0])
    slack = edge_slack(float(t[-1]))
    read = np.flatnonzero(~none)
    first, last = int(read[0]), int(read[-1])
    out = []
    if first and t[first] > slack:
        out.append({"kind": "signal_partial_span", "signal": name, "t0_s": 0.0, "t1_s": float(t[first]),
                    "what": f"{name} has no aligned reading before {t[first]:.1f} s of the footage; expected source "
                            "coverage is not established"})
    none[:first] = False
    if last < n - 1 and t[-1] - t[last] > slack:
        out.append({"kind": "signal_partial_span", "signal": name, "t0_s": float(t[last]), "t1_s": float(t[-1]),
                    "what": f"{name} has no aligned reading after {t[last]:.1f} s of the footage; expected source "
                            "coverage is not established"})
    none[last + 1:] = False
    if none.any():
        edges = np.diff(np.concatenate([[0], none.astype(np.int8), [0]]))
        runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))
        a0, a1 = max(runs, key=lambda r: r[1] - r[0])
        k = int(none.sum())
        out.append({"kind": "signal_gap", "signal": name, "t0_s": float(t[a0]), "t1_s": float(t[a1]),
                    "what": f"{name} has no aligned reading at {k} of its {n} frames on the camera clock"
                            + (f"; the longest gap runs from {t[a0]:.2f} s to {t[a1]:.2f} s" if a1 > a0 else "")})
    return out


# These field names identify process diagnostics rather than observations of the robot or its surroundings.
PROCESS_FIELDS = frozenset({"pid", "process_id", "processid", "rss", "rss_kb", "rss_bytes", "memory_kb",
                            "memory_bytes", "memory_percent", "cpu_percent", "cpu_usage", "io_read_bytes_per_sec",
                            "io_write_bytes_per_sec"})
LOG_CHANNELS = frozenset({"rosout", "rosout_agg"})       # standard ROS log channels, not sensor names containing log


def bookkeeping_columns(name: str, meta: dict, width: int) -> tuple[list[int], str]:
    """Columns whose names identify process diagnostics or a standard log channel. A mixed record keeps its other
    sensor columns. A system or status topic alone is not proof that its readings are process diagnostics."""
    topic = name.split(" ", 1)[0].lower().rstrip("/").rsplit("/", 1)[-1]
    if topic in LOG_CHANNELS:
        return list(range(width)), "bookkeeping log fields, retained with the recording"
    fields = meta.get("names") or ([name.rsplit("/", 1)[-1].rsplit(" ", 1)[-1]] if width == 1 else [])
    normalized = ["_".join(tokens(str(field))) for field in fields]
    # PID can name a robot controller output. A plain pid column needs another process diagnostic as evidence.
    evidence = any(field in PROCESS_FIELDS - {"pid"} for field in normalized)
    cols = [i for i, field in enumerate(normalized) if field in PROCESS_FIELDS and (field != "pid" or evidence)]
    return cols, "bookkeeping process diagnostics, retained with the recording"


def write_signals(ep: Path, ctx: dict, signals: dict | None, t: np.ndarray | None = None) -> None:
    """signals.npz beside the state (keys s0, s1, ...) and ctx["signals"], [{name, key, dims, shape, names, source}],
    trimmed to the episode's n_state_frames; nothing when there are none. What a reader read but did not keep
    (Signals.left_out) is written to ctx["source"]["unused_signals"], so the report names it, and the problems with
    what it kept (Signals.issues) to ctx["reader_issues"] (add_issue).
    Every reader's arrays pass through here, so this is where value names declared anywhere in the recording or a rig
    description beside it are attached (prepare/value_names.py resolve, with names_source saying where they were
    declared), and where an array of two or more values that nothing names is marked unnamed, with the description
    files that were searched (names_searched)."""
    n = int(ctx.get("n_state_frames") or 0)
    native = getattr(signals, "native_table_fields", []) or []
    if native:
        arrays, inventory = {}, []
        frames = getattr(signals, "native_table_frames", None)
        if frames is not None and any('values' in field for field in native):
            arrays["frame_index"] = frames
        for i, field in enumerate(native):
            key, source_rows = f"f{i}", f"r{i}"
            if field.get('reason'):
                inventory.append({'name': field['name'], 'reason': field['reason'], 'bookkeeping': field['bookkeeping'],
                                  'source_shape': field['source_shape'], 'dtype': field['dtype'],
                                  'descriptor': field['metadata'], 'source_row_count': field['source_row_count']})
                continue
            arrays[key], arrays[source_rows] = field["values"], field["source_rows"]
            inventory.append({"name": field["name"], "array": key, "source_rows": source_rows,
                              "bookkeeping": field['bookkeeping'],
                              "source_row_count": field["source_row_count"],
                              "shape": list(field["values"].shape), "dtype": str(field["values"].dtype),
                              "source_shape": field["source_shape"], "descriptor": field["metadata"],
                              "source_frame_index": "frame_index" if frames is not None else None})
        np.savez_compressed(ep / "recorded_table_fields.npz", **arrays)
        ctx.update(recorded_table_fields="recorded_table_fields.npz", table_field_inventory=inventory)
    meta = getattr(signals, "meta", {}) or {}
    left = list(getattr(signals, "left_out", []) or [])
    keep = {}
    for k, v in (signals or {}).items():
        if n and len(v) >= n:
            keep[k] = v
        else:
            left.append((k, f"{len(v)} samples, fewer than the episode's {n} frames"))
    if left:
        ctx.setdefault("source", {})["unused_signals"] = [f"{k} ({why})" for k, why in left]
    for i in getattr(signals, "issues", []) or []:
        add_issue(ctx, **i)
    clocks = getattr(signals, "clocks", None) or {}
    if len(clocks) >= 2 and n:
        # each clock's offset from the first, its median and spread in milliseconds (checks/sensors.py reads them)
        valid, scales = {}, {}
        for key, values in clocks.items():
            scale, error = declared_clock_unit((getattr(signals, "clock_metadata", {}) or {}).get(key, {}))
            if error:
                add_issue(ctx, "clock_units_unresolved", f"{key}: {error}; clock comparison is not assigned.", signal=key)
            else:
                valid[key] = np.asarray(values[:n], dtype=np.float64)
                if scale is not None:
                    scales[key] = scale
        doubts = {}
        normalized = _clocks_in_seconds(valid, declared_scales=scales, doubts=doubts)
        for key, doubt in doubts.items():
            issue = clock_doubt_issue(key, doubt)
            add_issue(ctx, issue["kind"], issue["what"], signal=key)
        if normalized:
            base = next(iter(normalized.values()))
            ctx["clocks"] = [{"name": key, "offset_ms": round(float(np.nanmedian(values - base)) * 1000, 2),
                              "spread_ms": round(float(np.nanstd(values - base)) * 1000, 2)}
                             for key, values in normalized.items()]
    if not keep:
        ctx.pop("signals", None)
        return
    t = np.asarray(t, dtype=np.float64)[:n] if t is not None and len(t) >= n else \
        np.arange(n) / float(episode_fps(ctx, ep_dir=ep)[0])
    # past SIGNAL_EPISODE_BYTES together, the widest signals are kept as a summary per frame, a data issue each
    meta = {k: dict(m) for k, m in meta.items()}
    from prepare import value_names as vn
    described, searched = vn.description_claims()
    claims = list(getattr(signals, "claims", []) or []) + described
    for k in keep:
        meta.setdefault(k, {})
    for issue in vn.resolve({k: meta[k] for k in keep}, {k: int(np.prod(np.shape(v)[1:])) for k, v in keep.items()},
                            claims, getattr(signals, "origins", None), getattr(signals, "fields", None)):
        add_issue(ctx, **issue)
    for k, v in keep.items():
        what = radians_contradicted(k, np.asarray(v[:n]), meta[k])
        if what:
            meta[k]["units_contradicted"] = True
            # a state the reader already found contradicted (qualified_state) keeps that one issue
            if not any(i.get("kind") == STATE_UNIT_CONTRADICTED and i.get("signal") == k
                       for i in ctx.get("reader_issues") or []):
                add_issue(ctx, STATE_UNIT_CONTRADICTED, what, signal=k)
    size = lambda v: int(np.prod(np.shape(v)[1:])) * n * np.asarray(v).dtype.itemsize
    while sum(size(v) for v in keep.values()) + getattr(signals, 'native_table_bytes', 0) > SIGNAL_EPISODE_BYTES:
        k = max((k for k in keep if np.shape(keep[k])[1] > len(SUMMARY_NAMES)), key=lambda k: np.shape(keep[k])[1],
                default=None)
        if k is None:
            break
        width = int(np.shape(keep[k])[1])
        keep[k] = summarise_rows(keep[k][:n])
        m = meta[k] = summary_metadata(meta.get(k, {}))
        m.update(names=list(SUMMARY_NAMES), summary_of=width)
        add_issue(ctx, **summary_issue(k, width))
    arrays, readings, bookkeeping = {}, [], []
    quiet = set(getattr(signals, "no_gaps", ()) or ())
    for i, (k, v) in enumerate(keep.items()):
        key, a, m = f"s{i}", np.asarray(v[:n]), dict(meta.get(k) or {})
        inf = np.isinf(a)
        if inf.any():
            a = np.where(inf, np.float32(np.nan), a)
            rows = np.flatnonzero(inf.reshape(n, -1).any(axis=1))
            add_issue(ctx, "signal_not_finite", f"{k} has {int(inf.sum())} value{'s' if inf.sum() != 1 else ''} that "
                                                f"{'are' if inf.sum() != 1 else 'is'} not a finite number in "
                                                f"{len(rows)} frame{'s' if len(rows) != 1 else ''}; read as missing",
                      signal=k, t0_s=float(t[rows[0]] - t[0]), t1_s=float(t[rows[-1]] - t[0]))
        arrays[key] = a                    # every original array keeps its key and values, including bookkeeping
        cols, why = bookkeeping_columns(k, m, a.shape[1])
        if cols:
            names = m.get("names")
            bookkeeping.append({"name": k, "key": key, "file": "signals.npz", "columns": cols, "why": why,
                                **({"names": [names[c] for c in cols], "record_names": list(names)} if names else {}),
                                "record_shape": m.get("shape") or [int(a.shape[1])],
                                **({"source": m["source"]} if m.get("source") else {})})
            selected = [c for c in range(a.shape[1]) if c not in cols]
            if not selected:
                continue
            key += "_readings"
            a = a[:, selected]
            arrays[key] = a
            m.pop("shape", None)
            m.pop('sensor_semantics', None)  # Original indices do not describe the filtered component order.
            if names:
                m["names"] = [names[c] for c in selected]
            for unit_key in ("unit", "units"):
                units = m.get(unit_key)
                if isinstance(units, (list, tuple)) and len(units) == v.shape[1]:
                    m[unit_key] = [units[c] for c in selected]
        if int(a.shape[1]) > 1 and not (m.get("names") and len(m["names"]) == a.shape[1]):
            m["unnamed"] = True
            if searched:
                m["names_searched"] = searched
        readings.append({"name": k, "key": key, "dims": int(a.shape[1]), **m})
        if k not in quiet:
            for issue in signal_gaps(k, a, t):
                if m.get("camera_aligned_by") == ALIGNED_CAMERA:
                    issue["what"] += ". These times use the assumed camera presentation clock."
                add_issue(ctx, **issue)
    np.savez(ep / "signals.npz", **arrays)
    if readings:
        ctx["signals"] = readings
    else:
        ctx.pop("signals", None)
    if bookkeeping:
        ctx.setdefault("source", {})["bookkeeping"] = bookkeeping
        previous = ctx["source"].get("unused_signals") or []
        ctx["source"]["unused_signals"] = list(dict.fromkeys(previous + [f"{s['name']} ({s['why']})" for s in bookkeeping]))


# ---------------------------------------------------------------- depth

# A depth stream is a per-pixel distance picture on its own clock, kept beside the colour camera it belongs to: never a
# camera of its own, never re-encoded when it is already a file (a RealSense FFV1 16-bit video), and in metres only when
# the recording says what one unit is (ROS 16UC1 is millimetres and 32FC1 metres by the message's own definition, or a
# depth_scale the recorder wrote). Otherwise its values are relative distances, and everything downstream says so.
DEPTH_SCALE_KEY = re.compile(r"depth[_ ]?(scale|units?)$", re.I)


def depth_scales(folder: Path) -> dict[Path, list[float]]:
    """{JSON file: the depth scales it gives} for every JSON file (at most NOTE_JSON_MAX_BYTES) in a folder holding a
    number under a key named depth_scale or depth_units (a RealSense's 0.001)."""
    out = {}

    def walk(x, found):
        if isinstance(x, dict):
            for k, v in x.items():
                if DEPTH_SCALE_KEY.search(str(k)) and isinstance(v, (int, float)) and 0 < v < 10:
                    found.append(float(v))
                walk(v, found)
        elif isinstance(x, list):
            for v in x[:200]:
                walk(v, found)
    for p in folder_json(folder):
        if p.stat().st_size <= NOTE_JSON_MAX_BYTES:
            found = []
            walk(_read_json(p) or {}, found)
            if found:
                out[p] = found
    return out


def depth_scale_from(folder: Path) -> float | None:
    """Metres per depth unit from a recorder's metadata in the episode's folder (depth_scales). None when nothing
    says, or when the files say different scales."""
    found = [v for vs in depth_scales(folder).values() for v in vs]
    return found[0] if found and len(set(found)) == 1 else None


def depth_camera(depth_name: str, cameras: dict[str, str], scene: str) -> tuple[str, str]:
    """(view, source note) for a depth stream of an HDF5 file or a LeRobot dataset: the one camera ({view: name}) whose
    name has every word of the depth's name, leaving out the words for what a file holds (depth, images) and, when
    there are several cameras, the words every camera's name shares (the dataset's own prefix, observation). So
    observations/depth/cam_high goes with observations/images/cam_high, and observation.depth.left_wrist with
    observation.images.cam_left_wrist. A depth stream whose words fit no camera or several (observation.depth.wrist
    beside a left and a right wrist camera) goes with the scene camera, with the reason added to the note, as
    depth_videos asks for exactly one match."""
    names = {v: set(tokens(name)) for v, name in cameras.items()}
    shared = set.intersection(*names.values()) if len(names) > 1 else set()
    words = set(tokens(depth_name)) - NON_COLOUR - GENERIC_VIDEO_WORDS - shared
    fits = [v for v, name in names.items() if words and words <= name]
    if len(fits) == 1:
        return fits[0], depth_name
    return scene, f"{depth_name} (its words name no one camera, so it goes with the scene camera)"


def depth_kmap(t_depth: np.ndarray, t_anchor: np.ndarray) -> np.ndarray:
    """For each anchor frame, the depth frame recorded nearest it, or -1 when none is within one frame of it (the
    longer of a depth and an anchor frame's step): there the camera has no depth reading, so a depth stream that ends
    early never gives its last frame to the instants after it."""
    td, ta = np.asarray(t_depth, dtype=np.float64), np.asarray(t_anchor, dtype=np.float64)
    km = nearest(td, ta)
    if len(td) and len(ta):
        step = lambda t: float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        far = np.abs(td[km] - ta) > max(step(td), step(ta), 1e-3) + 1e-6
        km = np.where(far, -1, km).astype(np.int32)
    return km


def available_depth_view(view: str, depth: dict) -> str:
    """Keep additional depth streams without assigning another stream's RGB camera."""
    if view not in depth:
        return view
    index = 1
    while f'depth_stream{index}' in depth:
        index += 1
    return f'depth_stream{index}'


def depth_gap_issues(extra: dict, name: str, km: np.ndarray, t_anchor: np.ndarray) -> None:
    """The stretches of the anchor's frames with no depth reading (depth_kmap -1) as depth_partial issues on extra,
    one per stretch, on the episode's clock (t_anchor, the anchor's frame times on it). A stretch at the episode's
    start or end within the edge slack (edge_slack) is a recorder starting or stopping, no issue."""
    miss = np.flatnonzero(np.asarray(km) < 0)
    if not len(miss):
        return
    ta = np.asarray(t_anchor, dtype=np.float64)
    step = float(np.median(np.diff(ta))) if len(ta) > 1 else 1 / 30
    slack = edge_slack(float(ta[-1] - ta[0]) + step)
    for run in np.split(miss, np.flatnonzero(np.diff(miss) > 1) + 1):
        t0, t1 = float(ta[run[0]]), float(ta[run[-1]])
        if (run[0] == 0 or run[-1] == len(ta) - 1) and t1 - t0 + step <= slack:
            continue
        add_issue(extra, "depth_partial", f"The {name} camera's depth has no frame from {t0:.2f} s to {t1:.2f} s, so "
                                          "there is no depth reading for that part of the episode.",
                  camera=name, t0_s=t0, t1_s=t1)


def depth_entry(ep: Path, view: str, path: Path, t_depth: np.ndarray, t_anchor: np.ndarray, pts: np.ndarray,
                scale_m: float | None, source: str, extra: dict | None = None, name: str | None = None) \
        -> tuple[dict, dict]:
    """(depth.json entry, times) for one camera's depth stream: its file, its frame for each anchor frame (nearest in
    time within a frame, else -1, depth_kmap, in depth_kmap_<view>.npy), its frame times and exact pts, and metres per
    unit when known. The anchor frames with no depth reading are depth_partial issues on extra, naming the camera
    (name, else the view)."""
    ep.mkdir(parents=True, exist_ok=True)     # a LeRobot episode writes depth before finish_episode makes its folder
    km = depth_kmap(t_depth, t_anchor)
    np.save(ep / f"depth_kmap_{view}.npy", km)
    if extra is not None:
        depth_gap_issues(extra, name or view, km, t_anchor)
    entry = {"packed": str(Path(path).resolve()), "base_s": 0.0, "n_frames": int(len(t_depth)),
             "kmap": f"depth_kmap_{view}.npy", "scale_m": scale_m, "source": source,
             # a disparity (or inverse depth) stream reads larger where nearer; label/depth.py draws it reversed
             "kind": "disparity" if _names_word(source or "", ("disparity", "disparities", "inverse")) else "depth"}
    return entry, {f"depth_{view}": np.asarray(t_depth, dtype=np.float64), f"depth_{view}_pts": np.asarray(pts)}


def write_depth(ep: Path, ctx: dict, depth: dict | None, times: dict | None = None) -> None:
    """depth.json ({view: entry}), depth_times.npz (each stream's frame times and pts, depth_entry) and ctx["depth"]
    ({view: {units, source}}); nothing when there is no depth."""
    if not depth:
        ctx.pop("depth", None)
        return
    (ep / "depth.json").write_text(json.dumps(depth, indent=1))
    if times:
        np.savez(ep / "depth_times.npz", **times)
    ctx["depth"] = {v: {"units": ("metres" if d.get("scale_m") else "relative"), "scale_m": d.get("scale_m"),
                        "kind": d.get("kind", "depth"), "source": d.get("source"),
                        **{k: d[k] for k in ('storage', 'paired_camera', 'source_key', 'source_dtype', 'source_shape',
                                             'source_units', 'source_descriptor', 'source_row_count', 'encoding_clock',
                                             'calibration', 'calibration_note') if k in d}} for v, d in depth.items()}


def probe_depth(path: Path) -> dict:
    """A depth video's frame pts, time base and pixel format (gray16le for a 16-bit depth stream)."""
    with open_checked(path) as c:
        st = video_stream(c, path)
        pts = presented_pts(c, st)
        return {"pts": np.asarray(pts, dtype=np.int64), "time_base": st.time_base, "width": st.codec_context.width,
                "height": st.codec_context.height, "pix_fmt": st.codec_context.pix_fmt}


class DepthWriter:
    """Stream original depth bits through lossless FFV1. Wider values use stacked uint16 planes.
    The storage descriptor restores their dtype and image shape; physical units never change."""

    def __init__(self, out: Path):
        self.out, self.pts, self.dst, self.st, self.scale_m = out, [], None, None, None
        self.storage = {}

    def add(self, t_s: float, a: np.ndarray, scale_m: float | None) -> None:
        import av
        a = np.asarray(a)
        if a.ndim == 3:
            a = a[..., 0]
        if a.ndim != 2:
            raise ValueError('Depth frames must be two dimensional')
        storage = {}
        if a.dtype != np.uint16 and a.dtype != np.uint8:
            dtype = a.dtype.newbyteorder('<')
            if dtype.kind not in 'iuf' or dtype.itemsize not in (2, 4, 8):
                raise ValueError(f'Unsupported depth dtype {a.dtype}')
            storage = {'encoding': 'uint16_bitplanes', 'dtype': dtype.str, 'shape': list(a.shape)}
            height, width = a.shape
            words = np.ascontiguousarray(a.astype(dtype, copy=False)).view('<u2').reshape(height, width, -1)
            a = np.ascontiguousarray(words.transpose(2, 0, 1).reshape(-1, width))
        else:
            a = a.astype(np.uint16)
        if self.dst is None:
            self.storage = storage
            self.scale_m = scale_m
            # bitexact: Matroska otherwise writes random segment and track UIDs, so the same depth packed to other
            # bytes every time it was written
            self.dst = av.open(str(self.out), "w", format="matroska", container_options={"fflags": "+bitexact"})
            self.st = self.dst.add_stream("ffv1", rate=30)
            self.st.width, self.st.height = a.shape[1], a.shape[0]
            self.st.pix_fmt = "gray16le"
            self.st.time_base = Fraction(1, TIME_BASE_DEN)
            self.st.codec_context.time_base = Fraction(1, TIME_BASE_DEN)
        if storage != self.storage or scale_m != self.scale_m:
            raise ValueError('Depth dtype, shape or units changed within one stream')
        if a.shape != (self.st.height, self.st.width):
            return                        # a frame of another size cannot join this stream
        p = int(round(t_s * TIME_BASE_DEN))
        if self.pts and p <= self.pts[-1]:
            p = self.pts[-1] + 1
        fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(a), format="gray16le")
        fr.pts, fr.time_base = p, Fraction(1, TIME_BASE_DEN)
        self.pts.append(p)
        for pkt in self.st.encode(fr):
            self.dst.mux(pkt)

    def close(self) -> int:
        if self.dst is not None:
            for pkt in self.st.encode():
                self.dst.mux(pkt)
            self.dst.close()
        return len(self.pts)


# ---------------------------------------------------------------- finishing an episode

# Stored context times and capture arrays share one raw clock. Consumers subtract clock_zero_s (default zero).
# The fields of context.json that hold times on that clock, {field: the time keys of each entry}. A step that
# moves the clock (board/clips.py reanchor, when the camera the clock was measured from is taken out) moves every one of
# them, so a reader that writes a new timed field registers it here, where the context is written.
CLOCK_TIME_KEYS = {"annotation_subtasks": ("t0", "t1"), "contacts": ("start_s", "end_s", "peak_s"),
                   "reader_issues": ("t0_s", "t1_s"), "unshown_cameras": ("start_s",)}


def clock_context(ctx: dict) -> dict:
    """Read stored raw times on the request and display clock by subtracting clock_zero_s once. The returned context
    retains the origin for reading capture arrays, so it must never replace the stored context. Writers keep raw
    fields or use shift_context_times to convert newly derived consumer times back before saving them."""
    return shift_context_times(ctx, -float(ctx.get("clock_zero_s") or 0.0))


def shift_context_times(ctx: dict, delta_s: float) -> dict:
    """Move registered scalar times and contact dips by delta_s without changing the input, origin or unknown fields.
    Prose stays attributed evidence on its original clock; only typed fields are converted."""
    if not delta_s:
        return ctx
    out = dict(ctx)
    for key, fields in CLOCK_TIME_KEYS.items():
        if key not in ctx:
            continue
        out[key] = []
        for item in ctx[key] or []:
            x = dict(item) if isinstance(item, dict) else item
            if isinstance(x, dict):
                if key == 'unshown_cameras' and x.get('clock_alignment') == 'unverified':
                    out[key].append(x)
                    continue
                for field in fields:
                    if isinstance(x.get(field), (int, float)):
                        x[field] += delta_s
                if key == "contacts" and x.get("dips_s"):
                    x["dips_s"] = [float(t) + delta_s for t in x["dips_s"]]
            out[key].append(x)
    return out


def qualify_camera_signals(ctx: dict, signals: dict | None, state=None, action=None) -> Signals:
    """Keep recorded arrays as signals when their camera placement cannot establish measured state timing.
    Existing sensor clock qualifications and arbitrary metadata remain beside the camera qualification."""
    if signals is None:
        signals = Signals()
    elif not isinstance(signals, Signals):
        signals = Signals(signals)
    for name, values in (("recorded state", state), ("recorded action", action)):
        if values is not None:
            base, i = name, 2
            while name in signals:
                name, i = f"{base} ({i})", i + 1
            signals[name] = values
    for name in signals:
        meta = signals.meta.setdefault(name, {})
        meta["camera_aligned_by"] = ALIGNED_CAMERA
        meta.setdefault("aligned_by", ALIGNED_CAMERA)
    if state is not None and ctx.get("state_kind") != "none":
        ctx["state_kind"] = "none"
        from label import episode as me
        anchor = next(iter(me.order_views(ctx.get("cameras") or {})), None)
        problem = (ctx.get("camera_clock") or {}).get(anchor, {}).get("clock_problem")
        if problem:
            no_state(ctx, StateNote("Labelled from the cameras, because the anchor camera has an unusable recorded "
                                   "capture clock. Its assumed presentation clock cannot establish measured arm "
                                   "state timing; the recorded readings remain signals.", "assumed_clock"))
            return signals
        no_state(ctx, StateNote("Labelled from the cameras, because the anchor camera has tied capture "
                               "timestamps. Its assumed presentation clock cannot establish measured arm "
                               "state timing; the recorded state and action remain signals.", "assumed_clock"))
    return signals


def add_camera_clock_issue(ctx: dict, note: dict, what: str, camera: str) -> None:
    """Use the closed catalog kind for the actual recorded clock problem."""
    if note.get("clock_problem"):
        add_issue(ctx, "camera_timestamp_invalid", what, camera=camera)
    else:
        add_issue(ctx, "camera_timestamp_repeated", what, camera=camera)


def keep_container_clocks(ep: Path, extra: dict, clocks: dict, cameras: dict, metadata: dict) -> None:
    """Keep native source values and their declared units before any seconds conversion or encoder adjustment.
    These full source arrays are provenance, not a part's shifted or trimmed presentation clock."""
    name = "recorded_container_times.npz"
    np.savez(ep / name, **clocks)
    extra["recorded_container_times"] = {"file": name, "cameras": cameras,
        "clocks": {k: {"dtype": str(a.dtype), **metadata.get(k, {})} for k, a in clocks.items()}}


def keep_unshown_clock(ep: Path, entry: dict | None, capture: np.ndarray, pts: list,
                       nominal_fps: float | None = None) -> dict | None:
    """A board camera's explicit assumed presentation, beside its unchanged capture and packet clocks."""
    if entry is None or len(capture) != len(pts):
        return entry
    shown, note = presentation_clock(capture, nominal_fps)
    if note:
        name = Path(entry["packed"]).stem + "_times.npz"
        np.savez(ep / name, capture=capture, pts=np.asarray(pts, dtype=np.int64), presentation=shown)
        entry.update(camera_times=name, camera_clock=note, fps=measured_fps(shown), start_s=float(shown[0]),
                     why=entry["why"] + ". " + note["what"])
    return entry


def finish_episode(ep: Path, ctx: dict, sources: dict, state=None, action=None, times: dict | None = None,
                   signals: dict | None = None, nominal_fps: float | None = None) -> dict:
    ep.mkdir(parents=True, exist_ok=True)
    # damage to the episode's optional parts, collected by its reader (part)
    add_part_issues(ctx, ctx.pop("_parts", None) or [])
    if state is not None and ctx.get("state_kind") != "none":
        from label import episode as me
        # Resolve once before clipping or reanchoring can remove a mounted camera. Context copies retain this
        # identity, while the numeric state and its order remain as recorded.
        ctx.setdefault("state_actors", me.actors({"context": ctx, "state": state, "sources": sources}))
        arrs = {"state": np.asarray(state, dtype=np.float32)}
        if action is not None and np.shape(action) == np.shape(state):
            arrs["action"] = np.asarray(action, dtype=np.float32)
        np.savez(ep / "state.npz", **arrs)
    from label import episode as me
    anchor = next(iter(me.order_views(ctx.get("cameras") or sources or {})), None)
    presentation, notes = {}, {}
    for view in sources:
        if times and view in times:
            placed, note = presentation_clock(times[view], nominal_fps)
            if note:
                clock = (ctx.get('recorded_container_times') or {}).get('cameras', {}).get(view)
                unit_issue = next((i for i in ctx.get('reader_issues') or []
                                   if i.get('kind') == 'clock_units_unresolved' and i.get('signal') == clock), None)
                if unit_issue:
                    note = {**note, 'clock_problem': 'unresolved units',
                            'what': unit_issue['what'] + f" Frames use {note['nominal_fps']:g} Hz from "
                                    f"{note['cadence_source']}; these are assumed presentation times."}
                if note.get("clock_problem") and ctx.get("clock_start_assumed"):
                    note = {**note, "origin_assumed": True,
                            "what": note["what"] + " " + ctx["clock_origin_note"]}
                presentation[view], notes[view] = placed, note
    if presentation:
        ctx.update(presentation_times="presentation_times.npz", camera_clock=notes)
        np.savez(ep / ctx["presentation_times"], **presentation)
        placed = {v: presentation.get(v, times[v]) for v in sources if v in times}
        if anchor in placed:
            ta = placed[anchor]
            step = float(np.median(np.diff(ta))) if len(ta) > 1 else 1 / UNKNOWN_CAMERA_FPS
            ctx.update(fps=round(1 / step, 3), duration_s=round(float(ta[-1]) + step, 3))
            for view in placed:
                if view != anchor:
                    km = nearest(placed[view], ta)
                    if len(km) == len(placed[view]) and np.array_equal(km, np.arange(len(km))):
                        sources[view].pop("kmap", None)
                    else:
                        np.save(ep / f"kmap_{view}.npy", km)
                        sources[view]["kmap"] = f"kmap_{view}.npy"
        for view, note in notes.items():
            name = sources[view].get("camera_key") or view
            ctx["reader_issues"] = [x for x in ctx.get("reader_issues") or []
                                    if x.get("kind") != camera_issue_kind(note) or x.get("camera") != name]
            add_camera_clock_issue(ctx, note, f"{name} has {note['what']}", camera=name)
        if anchor in notes:
            signals = qualify_camera_signals(ctx, signals, state, action)
    write_signals(ep, ctx, signals, presentation.get(anchor, (times or {}).get(anchor)))
    if times:
        np.savez(ep / "times.npz", **times)
        ctx["real_times"] = "times.npz"
    (ep / "sources.json").write_text(json.dumps(sources, indent=1))
    (ep / "instruction.txt").write_text((ctx.get("instruction") or "") + "\n")
    write_atomic(ep / "context.json", ctx, indent=1, default=str)
    return ctx


def video_views_episode(ep: Path, files: dict, rig: str, dataset: str, extra: dict, shared_clock: bool = False,
                        prs: dict | None = None, real: dict | None = None, state=None, action=None,
                        descs: dict | None = None, signals: dict | None = None, depth: dict | None = None,
                        state_names: list | None = None, placeholders: dict | None = None,
                        nominal_fps: float | None = None, real_origin_s: float | None = None) -> dict:
    """An episode made of video files {view: (camera name, path)}: real frame times from each file's pts,
    the first view in harness order as the anchor, the others paired by nearest time. Separate video files
    have no common clock, so each starts at its own first frame; cameras written from one MCAP
    (shared_clock) keep their offsets and are measured from the anchor's first frame. real gives every view's
    capture times on one recorder clock (frame_times), which then place the cameras against each other; state and
    action are rows on the anchor's frames (joint_state). descs {view: text} describes a camera the reader knows
    more about than its slot says (the prompt's camera line). depth {view: {"path", "real" (its own capture times on
    the same recorder clock, or None), "scale_m", "source"}} is each camera's depth stream (depth_entry), timed as its
    colour camera is. state_names gives the state's value names for state_layout. placeholders {view: its frames that
    are placeholders} (FrameWriter.placeholders) are recorded on the anchor's frames (placeholder_frames)."""
    from label import episode as me
    if prs is None:
        files = dict(files)
        prs = open_cameras(files, extra)
    order = me.order_views(files)
    anchor = order[0]
    use_real = bool(real) and all(real.get(v) is not None for v in order)
    zero = (float(real[anchor][0]) if np.isfinite(real[anchor][0]) else 0.0) if use_real else \
        float(prs[anchor]["pts"][0] * prs[anchor]["time_base"]) if shared_clock else None
    # the recorder's time of the episode's first frame, so times the uploader gives on that clock land on the episode's
    origin = extra.pop("clock_origin_s", None)
    if use_real:
        extra["clock_start_s"] = zero + (real_origin_s or 0.0)
    elif shared_clock and origin is not None:
        extra["clock_start_s"] = origin + zero

    def seconds_of(v):
        if use_real:
            return np.asarray(real[v], dtype=np.float64) - zero
        t = prs[v]["pts"].astype(np.float64) * float(prs[v]["time_base"])
        return t - (zero if shared_clock else t[0])
    ta = seconds_of(anchor)
    unverified_axis = (extra.get('source') or {}).get('presentation_clock', {}).get('basis') == 'unresolved'
    pairing = {}
    for v in order:
        raw = seconds_of(v)
        shown, note = presentation_clock(raw, nominal_fps)
        pairing[v] = shown if note and note.get("clock_problem") else raw
    ep.mkdir(parents=True, exist_ok=True)
    sources, times, cams, kmaps = {}, {}, {}, {}
    for v in order:
        name, path = files[v]
        pr = prs[v]
        t = seconds_of(v)
        times[v], times[f"{v}_pts"] = t, pr["pts"]
        sources[v] = {"packed": str(Path(path).resolve()), "base_s": 0.0, "n_frames": int(len(pr["pts"])),
                      "camera_key": name}
        if v != anchor:
            km = np.full(len(ta), -1, dtype=np.int64) if unverified_axis else nearest(pairing[v], pairing[anchor])
            if not (len(t) == len(ta) and np.array_equal(km, np.arange(len(ta)))):
                np.save(ep / f"kmap_{v}.npy", km)
                sources[v]["kmap"] = f"kmap_{v}.npy"
                kmaps[v] = km
        cams[v] = camera_entry(v, name, pr, rig)
        if (descs or {}).get(v):
            cams[v]["desc"] = descs[v]
            cams[v]['role_provenance'] = 'adapter'
            cams[v].pop('mounting', None)
    checked: list = []
    for v in order:
        name, path = files[v]
        if Path(ep).resolve() in Path(path).resolve().parents:
            continue                     # written here by a FrameWriter, which flags what it could not decode
        with part(checked, f"the decoding check of the camera {name}"):
            skip_when_cameras_only()
            damaged_frames_issues(extra, name, decoded_damage(Path(path)), prs[v]["pts"], times[v])
    add_part_issues(extra, checked)
    placed = {v: presentation_clock(times[v], nominal_fps)[0] for v in order}
    if not unverified_axis:
        camera_span_issues(extra, placed, anchor, {v: files[v][0] for v in order},
                           {"profile": rig, "cameras": cams})
    dep, dtimes, depth_placement, depth_notes = {}, {}, {}, {}
    for v, d in (depth or {}).items():
        try:
            pd_ = probe_depth(Path(d["path"]))
        except Exception:  # noqa: BLE001 - PyAV on upload bytes raises many types; named in unused_depth
            extra.setdefault("source", {}).setdefault("unused_depth", []).append(
                f"{Path(d['path']).name} (could not be read)")
            continue
        if not len(pd_["pts"]):
            continue
        if use_real and d.get("real") is not None and len(d["real"]) == len(pd_["pts"]):
            td = np.asarray(d["real"], dtype=np.float64) - zero
        else:
            # no capture times of its own: the depth stream is timed by its file, from the colour camera's first frame
            td = pd_["pts"].astype(np.float64) * float(pd_["time_base"])
            td = (td - (zero if shared_clock and zero is not None else td[0])
                  + (times.get(v, times[anchor])[0] if not shared_clock else 0.0))
        display_td, depth_note = presentation_clock(td, nominal_fps) if d.get("capture_clock") else (td, None)
        owned = None
        if d.get('owned_times') is not None:
            owned = np.asarray(d['owned_times'], dtype=np.float64)
            if (use_real or shared_clock) and zero is not None:
                owned = owned - zero
            display_td = owned[d['retained_rows']]
        display_ta = placed[anchor]
        entry, tz = depth_entry(ep, v, Path(d["path"]), display_td, display_ta, pd_["pts"], d.get("scale_m"), d.get("source") or "",
                                extra, files[v][0] if v in files else d.get('source') or v)
        if owned is not None:
            # Pair the original source rows first, so a damaged row cannot borrow a healthy neighbor.
            source_rows = depth_kmap(owned, display_ta)
            encoded_rows = np.full(len(owned), -1, dtype=np.int64)
            encoded_rows[d['retained_rows']] = np.arange(len(d['retained_rows']))
            km = np.full(len(source_rows), -1, dtype=np.int64)
            valid = source_rows >= 0
            km[valid] = encoded_rows[source_rows[valid]]
            np.save(ep / entry['kmap'], km)
            depth_gap_issues(extra, d.get('source_key') or v, km, display_ta)
        if d.get('kind') in ('depth', 'disparity'):
            entry['kind'] = d['kind']
        tz[f"depth_{v}"] = td
        if depth_note:
            depth_placement[f"depth_{v}"], depth_notes[v] = display_td, depth_note
            name = d.get("source") or f"{v} depth"
            add_camera_clock_issue(extra, depth_note, f"{name} depth frames. {depth_note['what']}", camera=name)
        if d.get('alignment_unverified'):
            np.save(ep / entry['kmap'], np.full(len(display_ta), -1, dtype=np.int64))
        if d.get('alignment_note'):
            depth_placement[f'depth_{v}'] = display_td
            depth_notes[v] = {**(depth_notes.get(v) or {}),
                              'what': ' '.join(x for x in ((depth_notes.get(v) or {}).get('what'), d['alignment_note']) if x)}
        entry.update(width=pd_["width"], height=pd_["height"], pix_fmt=pd_["pix_fmt"])
        entry['paired_camera'] = None if d.get('alignment_unverified') else d.get('paired_camera', v if v in files else None)
        if d.get('calibration'):
            entry['calibration'] = d['calibration']
        if d.get('source_key'):
            entry['source_key'] = d['source_key']
        if d.get('storage'):
            entry['storage'] = d['storage']
            entry['height'], entry['width'] = d['storage']['shape']
        dep[v] = entry
        dtimes.update(tz)
    # the rate is measured from the frame times (a header can claim any rate); the length is the span of
    # the frames plus one frame, so it matches what the labeller samples
    display_ta = pairing[anchor]
    step = float(np.median(np.diff(display_ta))) if len(display_ta) > 1 else 1 / 30
    fps = 1.0 / step if step > 0 else 30.0
    ctx = {"dataset": dataset, "profile": rig, "state_kind": "none", "episode_id": ep.name,
           "robot_type": None, "fps": round(float(fps), 3), "n_state_frames": int(len(ta)),
           "duration_s": round(float(display_ta[-1]) + step, 3) if len(ta) else 0.0, "cameras": cams, **extra}
    held = placeholder_frames({v: js for v, js in (placeholders or {}).items() if v in order}, kmaps)
    if held:
        ctx["placeholder_frames"] = held
    if state is not None:
        ctx["state_kind"] = (ctx.get("state_contract") or {}).get("kind") or arm_groups(
            state.shape[1], rig, state_names, value_roles=ctx.get("state_value_roles"))[0]
        width = state_arm_width(ctx)
        if state.shape[1] in (width, 2 * width) and "state_identities" not in ctx:
            record_state_identity(ctx, (ctx.get("source") or {}).get("state"), state_names, state.shape[1], width)
    write_depth(ep, ctx, dep, dtimes)
    if depth_placement:
        ctx.update(depth_presentation_times="depth_presentation_times.npz", depth_camera_clock=depth_notes)
        np.savez(ep / ctx["depth_presentation_times"], **depth_placement)
    return finish_episode(ep, ctx, sources, state=state, action=action, times=times, signals=signals,
                          nominal_fps=nominal_fps)


def finish_views(ep: Path, files: dict, rig: str, dataset: str, extra: dict, **kw) -> dict:
    """video_views_episode, and when writing the episode's recorded state, signals or depth fails, the episode again
    with its cameras alone, the failure recorded as damage to those parts (part): an episode is never lost to a part
    it is not shown by."""
    try:
        return video_views_episode(ep, files, rig, dataset, extra, **kw)
    except Exception as error:  # noqa: BLE001 - recorded as part_unreadable, or raised when nothing optional is left to drop
        if not any(kw.get(key) is not None and len(kw[key]) for key in ('signals', 'depth', 'state', 'action')
                   if hasattr(kw.get(key), '__len__')):
            raise
        detail = str(error).strip().splitlines()[0][:200] if str(error).strip() else ''
        add_issue(extra, 'part_unreadable', "The episode's recorded state, signals and depth could not be written "
                  f"({type(error).__name__}{': ' + detail if detail else ''}); the episode keeps its cameras "
                  "without them.")
        return video_views_episode(ep, files, rig, dataset, extra,
                                   **{**kw, 'signals': Signals(), 'depth': {}, 'state': None, 'action': None,
                                      'state_names': None})


def episode_name(s: str) -> str:
    # an accented letter keeps its base letter (Día -> Dia), so a name in Spanish or French stays readable; other
    # letters and symbols (CJK, emoji) have no ASCII form and are dropped like any other separator
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return "episode_" + (re.sub(r"^episode_", "", s)[:120] or "0")


def episode_dirs(out: Path, names: list[str]) -> list[Path]:
    """One episode folder per source name, in list order. run-1.mp4 and run_1.mp4 both clean to
    episode_run_1: the later one gets _2 (then _3, ...), so no episode overwrites another and a rerun over
    the same list maps every source to the same folder."""
    seen: set[str] = set()
    dirs = []
    for x in names:
        base = episode_name(x)
        d, k = base, 2
        while d in seen:
            d, k = f"{base}_{k}", k + 1
        seen.add(d)
        dirs.append(Path(out) / d)
    return dirs


def unique_dir(out: Path, name: str) -> Path:
    """run-1.mp4 and run_1.mp4 both clean to episode_run_1: the second gets a suffix, never overwrites."""
    d, k = out / name, 2
    while d.exists():
        d, k = out / f"{name}_{k}", k + 1
    return d


def _duration(p: Path) -> float:
    with open_checked(p) as c:
        st = video_stream(c, p)
        if st.duration and st.time_base:
            return float(st.duration * st.time_base)
        return float(c.duration or 0) / 1e6


def _frame_count(p: Path) -> int:
    with open_video(p) as c:
        st = c.streams.video[0]
        return sum(1 for _ in presented(c, st))


# ---------------------------------------------------------------- plain video

CAMERA_TOKENS = {"top", "front", "side", "back", "rear", "wrist", "head", "high", "low", "exo", "overhead", "scene", "rgb",
                 "color", "colour", "gripper", "hand", "third", "ego", "zed", "realsense", "depth", "fisheye", "external",
                 "exterior"}
MAX_CAMERAS = 6
# the parts of a file name that number a take rather than name a camera: bare numbers (dates and times included),
# and a take word with or without its number (take1, ep_3, trial, run2)
TAKE_WORD = re.compile(r"^(take|ep|episode|trial|run|demo|seq|sequence|clip|part|seg|segment|shot|rec|recording|"
                       r"session|chunk)(\d*)$")
SAME_LENGTH_S, SAME_LENGTH_FRAC = 1.5, 0.03       # cameras of one take stop within this of each other


def camera_named(name: str) -> bool:
    return any(re.fullmatch(r"(cam|camera|view)\d*", t) or t in CAMERA_TOKENS for t in tokens(name))


def name_parts(stem: str) -> dict:
    """A video's name split into what names its camera and what numbers its take: cam_high_ep3 gives the camera
    "cam_high" and the take "ep3"; top_2 gives "top" and "2"; cam0 is a camera on its own. read.js nameParts."""
    cam, take, explicit = [], [], False
    for t in tokens(stem):
        if t.isdigit():
            take.append(t)
        elif TAKE_WORD.match(t):
            take.append(t)
            explicit = True
        else:
            cam.append(t)
    return {"cam": "_".join(cam), "take": "_".join(take), "explicit": explicit}


def _says_cameras(cams: list[str]) -> bool:
    return any(side_of(c) is not None for c in cams) or all(camera_named(c) for c in cams)


def one_take(stems: list[str]) -> bool:
    """Whether videos with these names, in one folder, are the cameras of one episode by their names alone: two to
    six of them, one take number (or none), every camera named differently, and the names say cameras (a side, or
    every name a camera's: cam0, cam_high, top, wrist)."""
    parts = [name_parts(s) for s in stems]
    return 2 <= len(stems) <= MAX_CAMERAS and len({p["take"] for p in parts}) == 1 \
        and len({p["cam"] for p in parts}) == len(parts) and _says_cameras([p["cam"] for p in parts])


def many_cameras(stems: list[str], lengths: list | None = None) -> bool:
    """Whether more than MAX_CAMERAS videos (or camera folders, lengths None) in one folder are the cameras of one take:
    one take number (or none), every name a camera's (camera_named: cam_front, wrist_left, zed_left) and each named
    differently, and, for videos, lengths that are all known and agree (_same_length), as cameras of one take stop
    together. A folder of many single camera episodes fails one of these (takes numbered, names that are not
    cameras', or lengths that differ), so it stays one episode per file. read.js manyCameras, the same rule."""
    parts = [name_parts(s) for s in stems]
    if len(stems) <= MAX_CAMERAS or len({p["take"] for p in parts}) != 1 or len({p["cam"] for p in parts}) != len(parts):
        return False
    if not all(p["cam"] and camera_named(p["cam"]) for p in parts):
        return False
    return lengths is None or (all(x is not None for x in lengths) and _same_length(lengths))


def _same_length(lengths: list) -> bool:
    if not lengths or any(x is None for x in lengths):
        return True                       # unknown: the lengths cannot tell takes from cameras
    lo, hi = min(lengths), max(lengths)
    return hi - lo <= max(SAME_LENGTH_S, SAME_LENGTH_FRAC * hi)


def group_videos(rels: list[str], length_of=None, grouping: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Plain videos (paths relative to the upload) grouped into episodes, as their names and folders say:
    [{"name", "dir", "cams": [(camera name, path)]}] in episode order, and the folders the files cannot settle,
    [{"dir", "files", "camera"}]. read.js groupVideos, the same rules:

    - Camera folders (top/ep1.mp4, wrist_left/ep1.mp4): two to six sibling folders named as cameras, or more when
      every folder's name is a camera's (many_cameras), sharing file names, give one episode per shared name, with
      the folders as its cameras.
    - A folder's own videos group by take number (top_ep1, wrist_left_ep1, top_ep2, ...); a group of two to six whose
      cameras are all named differently and named as cameras is one episode (top, wrist_left, wrist_right; cam0,
      cam1), and so is a larger group that many_cameras says is one take (every name a camera's, lengths that
      agree).
    - The same camera name numbered (cam0_take1, cam0_take2; top_1, top_2) is separate takes when a take word says
      so or their lengths differ. When the numbers are bare and the lengths agree, the files cannot tell takes from
      cameras: the folder is returned as unsettled, and read as grouping[folder] says ("takes" or "cameras"), or as
      separate takes, which never merges footage that is not one take.
    - Anything else (IMG_1234, GX010042, episode_000) is one episode per file.

    length_of(path) gives a file's length in seconds (or None); it is asked only for unsettled folders."""
    grouping = grouping or {}
    by_dir: dict[str, list[str]] = {}
    for r in rels:
        d = r.rsplit("/", 1)[0] if "/" in r else ""
        by_dir.setdefault(d, []).append(r)
    stem = lambda r: r.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    base = lambda r: r.rsplit("/", 1)[-1]
    parent = lambda d: d.rsplit("/", 1)[0] if "/" in d else ""
    eps, unsettled, used = [], [], set()
    # camera folders
    kids: dict[str, list[str]] = {}
    for d in by_dir:
        if d:
            kids.setdefault(parent(d), []).append(d)
    for p, ds in kids.items():
        names = [base(d) for d in ds]
        if not (one_take(names) or many_cameras(names)):
            continue
        by_stem: dict[str, list[tuple[str, str]]] = {}
        for d in ds:
            for r in by_dir[d]:
                by_stem.setdefault(stem(r), []).append((base(d), r))
        if not any(len(v) > 1 for v in by_stem.values()):
            continue                          # no file name shared across the folders: not camera folders
        for st, cams in by_stem.items():
            if len({c for c, _ in cams}) != len(cams):
                continue                      # the same name twice in one folder (top.mp4 and top.mov): read below
            eps.append({"name": f"{p}/{st}" if p else st, "dir": p, "cams": sorted(cams)})
            used.update(r for _, r in cams)
    for d, fs in by_dir.items():
        fs = sorted(r for r in fs if r not in used)
        if not fs:
            continue
        single = lambda r: {"name": r.rsplit(".", 1)[0], "dir": None, "cams": [(stem(r), r)]}
        parts = {r: name_parts(stem(r)) for r in fs}
        takes: dict[str, list[str]] = {}
        for r in fs:
            takes.setdefault(parts[r]["take"], []).append(r)
        # a take of more than MAX_CAMERAS cameras is one episode too when many_cameras says so
        many = {k for k, g in takes.items() if len(g) > MAX_CAMERAS
                and many_cameras([stem(r) for r in g], [length_of(r) if length_of else None for r in g])}
        good = [g for k, g in takes.items() if k in many or (2 <= len(g) <= MAX_CAMERAS
                                                             and _says_cameras([parts[r]["cam"] for r in g]))]
        distinct = all(len({parts[r]["cam"] for r in g}) == len(g) for g in takes.values())
        if good and distinct and all(len(g) <= MAX_CAMERAS or k in many for k, g in takes.items()):
            for k, g in takes.items():
                nm = d or "episode_1"
                eps.append({"name": f"{nm}/{k}" if len(takes) > 1 and k else nm, "dir": d,
                            "cams": [(stem(r), r) for r in g]})
            continue
        cams = {parts[r]["cam"] for r in fs}
        if 2 <= len(fs) <= MAX_CAMERAS and len(cams) == 1 and all(len(g) == 1 for g in takes.values()) \
                and camera_named(next(iter(cams))) and not any(parts[r]["explicit"] for r in fs) \
                and _same_length([length_of(r) if length_of else None for r in fs]):
            unsettled.append({"dir": d, "files": fs, "camera": next(iter(cams))})
            if grouping.get(d) == "cameras":
                eps.append({"name": d or "episode_1", "dir": d, "cams": [(stem(r), r) for r in fs]})
                continue
        eps += [single(r) for r in fs]
    eps.sort(key=lambda e: tuple(e["name"].split("/")))
    return eps, unsettled


NON_COLOUR = {"depth", "disparity", "confidence", "conf", "mask", "infrared", "ir", "thermal"}
GENERIC_VIDEO_WORDS = {"images", "image", "video", "videos", "rgb", "color", "colour", "raw"}


DEPTH_WORDS = {"depth", "disparity"}


def colour_videos(rels: list[str]) -> tuple[list[str], list[str]]:
    """(kept, left out): depth, infrared and mask videos are not cameras of their own when the upload holds a colour
    video, beside them (exo_cam-images-depth.mkv beside exo_cam-images-rgb.mp4) or in another folder: a depth video
    goes with its colour camera (depth_videos), and the rest are left out, to the board (plan_video). Only an upload
    with no colour video at all is labelled from them. read.js colourVideos, the same rule."""
    non = lambda r: bool(set(tokens(r.rsplit("/", 1)[-1].rsplit(".", 1)[0])) & NON_COLOUR)
    out = [r for r in rels if non(r)] if any(not non(r) for r in rels) else []
    return [r for r in rels if r not in out], out


def camera_words(rel: str) -> frozenset:
    """The words of a video's name that name its camera, not what the file holds (exo_cam-images-depth gives exo, cam).
    Only a video extension is taken off the name: a LeRobot feature key's dots are part of it
    (observation.images.cam_high gives cam, high)."""
    name = Path(rel)
    words = tokens(name.stem if name.suffix.lower() in VIDEO_EXT else name.name)
    return frozenset(set(words) - NON_COLOUR - GENERIC_VIDEO_WORDS)


def depth_videos(rels: list[str]) -> dict[str, str]:
    """{colour video: its depth video} for each depth video in a folder whose camera words (camera_words) match exactly
    one colour video beside it (exo_cam-images-depth.mkv goes with exo_cam-images-rgb.mp4). read.js depthVideos, the
    same rule."""
    dirs = lambda r: r.rsplit("/", 1)[0] if "/" in r else ""
    kind = lambda r: set(tokens(r.rsplit("/", 1)[-1].rsplit(".", 1)[0]))
    colour = [r for r in rels if not kind(r) & NON_COLOUR]
    out = {}
    for d in (r for r in rels if kind(r) & DEPTH_WORDS):
        match = [c for c in colour if dirs(c) == dirs(d) and camera_words(c) == camera_words(d)]
        if len(match) == 1 and match[0] not in out:
            out[match[0]] = d
    return out


def says_frame_times(stem: str) -> bool:
    """Whether a .npy's name may hold a video's frame times (exo_cam-rgb-timestamp, timesteps): a word of it begins
    time or stamp. frame_times opens every such file beside a video and keeps one only when its numbers fit, so
    unread_files counts the same files as read."""
    return any(t.startswith(('time', 'stamp')) for t in tokens(stem))


def frame_time_files(video: Path, depth: bool = False) -> list[Path]:
    """Timestamp sidecars named for this camera, shared by reading and direct-file ownership."""
    cam = set(tokens(video.stem)) - GENERIC_VIDEO_WORDS - (NON_COLOUR if depth else set())
    return [p for p in sorted(video.parent.glob('*.npy'))
            if p.is_file() and (tk := set(tokens(p.stem))) and says_frame_times(p.stem) and cam <= tk]


def frame_times(video: Path, n: int, depth: bool = False, native: bool = False,
                ctx: dict | None = None) -> np.ndarray | tuple | None:
    """A video's frames' capture times in seconds on its recorder's clock, from the per-frame timestamp array a
    recorder writes beside it (exo_cam-rgb-timestamp.npy beside exo_cam-images-rgb.mp4): a .npy in its folder whose
    name says time and has the video's camera words, holding n rising numbers (seconds, or ms, us or ns, read
    by _seconds, the unit rule of every clock). Colour over depth when both fit, and depth over colour for a depth video (depth=True, whose
    stamps exo_cam-depth-timestamp.npy are its own). None when there is none. With ctx (the episode's context), a
    camera left with no frame times although stamp files sit beside it has each of them named on the episode as a
    camera_timestamp_invalid issue (it does not load, holds another number of stamps or runs backwards), so a clock
    the recorder wrote is never dropped unseen. A file passed over while another fits, or one of the other kind of
    stream (depth stamps beside a colour video), is another stream's and is not named."""
    cands, rejected = [], []

    def unused(path, why):
        if bool(set(tokens(path.stem)) & NON_COLOUR) == depth:   # a stamp file of this camera's own kind of stream
            rejected.append((path, why))

    for p in frame_time_files(video, depth):
        tk = set(tokens(p.stem))
        try:
            a = np.load(p, allow_pickle=False)
        except Exception as error:  # noqa: BLE001 - numpy's loader on upload bytes; the file is named as unused below
            unused(p, f"it does not load ({plain_error(error)})")
            continue
        if a.ndim != 1 or not np.issubdtype(a.dtype, np.number):
            unused(p, "it is not one list of numbers")
            continue
        if len(a) != n:
            unused(p, f"it holds {len(a)} stamps for {n} frames")
            continue
        if n > 1 and not (np.isfinite(a).all() and np.all(np.diff(a) >= 0)):
            unused(p, "its stamps are not all finite and in order")   # never backwards; two frames may share one
            continue
        cands.append((bool(tk & NON_COLOUR) != depth, -len(os.path.commonprefix([p.stem, video.stem])), p.name, a, p))
    if not cands:
        for path, why in rejected if ctx is not None else ():
            add_issue(ctx, "camera_timestamp_invalid", f"{path.name} beside {video.name} is not used as its frame "
                                                       f"times: {why}.", camera=video.stem, clock_problem=why)
        return None
    chosen = min(cands, key=lambda c: c[:3])
    if native:
        return chosen[4], chosen[3]
    # the unit is read by the rule every clock of a recording is read by (_seconds): its size when that is an epoch
    # time, else its step between distinct stamps, so stamps counted from the recording's start (0, 33.3, 66.7 ms)
    # read as well as stamps since 1970, and frames that share a stamp of a coarse clock never shrink the step
    return _seconds(chosen[3])


TABLE_CHUNK_ROWS = 200_000
TABLE_STREAM_MAX_ROWS = 2_000_000   # a table longer than this keeps every so many rows, still finer than the frames


TABLE_SEPARATORS = (",", ";", "\t", "|")    # in the order a tie between them is settled
TABLE_SNIFF_LINES = 20       # a table's separator is judged on its header and the lines after it, up to this many
DECIMAL_COMMA = re.compile(r"^\s*[-+]?\d*,\d+\s*$")                       # a number with a decimal comma: 0,033
# Thousands grouped by dots (1.234,56). A first group of 0 is a decimal point (0.896), never thousands, and one dot
# group alone (1.234) can be a decimal point too, so a column's dots are thousands only when one of its cells has dots
# that cannot be one (THOUSANDS_PROOF: 1.234,56 or 1.234.567; column_numbers).
GROUPED_NUMBER = re.compile(r"^\s*[-+]?[1-9]\d{0,2}(\.\d{3})+(,\d+)?\s*$")
THOUSANDS_PROOF = re.compile(r"^\s*[-+]?[1-9]\d{0,2}((\.\d{3}){2,}(,\d+)?|(\.\d{3})+,\d+)\s*$")


def table_format(p: Path) -> tuple[str, str]:
    """(separator, decimal mark) of a CSV or TSV table, judged on its first TABLE_SNIFF_LINES lines split as a CSV
    reader splits them, so a separator inside a quoted name ("force [N; x]") splits nothing. A .tsv whose header
    splits on tabs is tab separated. Otherwise the separator is the one of TABLE_SEPARATORS that
    splits every one of those lines into the same number of fields, the most fields when several do (a table written
    with semicolons, as spreadsheets in many locales write it, had been read as one column of text, and counting
    separators in the header alone split a .tsv whose names hold commas on its commas), or when none does, the one
    that splits its header into the most fields; a comma (a tab for a .tsv) for a table of one column. A semicolon
    table whose cells are numbers written with a decimal comma (0,033 or 1.234,56) reads them with it, as those
    spreadsheets write them, or none of its numbers would read as one. Dots between thousands are a column's, not
    the table's (column_numbers)."""
    import csv
    with open(p, newline="", errors="replace") as fh:
        lines = [line for line in (fh.readline() for _ in range(TABLE_SNIFF_LINES)) if line.strip()]
    rows = {s: [r for r in csv.reader(lines, delimiter=s) if r] for s in TABLE_SEPARATORS}
    tsv = Path(p).suffix.lower() == ".tsv"
    widths = {s: {len(r) for r in rs} for s, rs in rows.items()}
    steady = [s for s in TABLE_SEPARATORS if len(widths[s]) == 1 and min(widths[s]) > 1]
    if tsv and rows["\t"] and len(rows["\t"][0]) > 1:
        sep = "\t"
    elif steady:
        sep = max(steady, key=lambda s: min(widths[s]))
    else:
        head = {s: len(rs[0]) if rs else 0 for s, rs in rows.items()}
        sep = max(TABLE_SEPARATORS, key=lambda s: head[s])
        if head[sep] < 2:
            sep = "\t" if tsv else ","
    cells = [c for r in rows[sep][1:] for c in r]
    return sep, "," if any(DECIMAL_COMMA.match(c) or GROUPED_NUMBER.match(c) and "," in c for c in cells) else "."


def table_separator(p: Path) -> str:
    """The separator of a CSV or TSV table (table_format)."""
    return table_format(p)[0]


# A column is numbers when at least this share of its filled cells read as numbers. A stray cell of text among them
# (an "ERR" a logger wrote for a dropped reading) is a bad cell of a column of numbers, flagged where it is.
NUMBER_COLUMN_SHARE = 0.9
# A column whose only text is one mark repeated ("-", "ERR") is a reading with that mark where a reading is missing,
# however often it drops out, unless its numbers take at most this many values: then it is a column of codes, a phase
# written as 1, 2 or "grasp", text and never a signal of numbers with bad cells.
CODE_VALUES_MAX = 8
UNNAMED_COLUMN = re.compile(r"^Unnamed: \d+$")      # pandas' name for a column whose header cell is blank


def number_syntax(col) -> tuple[bool, bool, bool, bool]:
    """Proof of thousands, contradicting dot decimals, ambiguous dot groups, and decimal commas in a column.
    A decimal such as 1.5 or 0.896 prevents a grouped cell from reinterpreting its neighbours as thousands.
    Comma syntax across the whole file names single dot groups as inferred, even when it occurs late."""
    cells = col.astype(str).str.strip()
    grouped = cells.str.match(GROUPED_NUMBER)
    proof = cells.str.match(THOUSANDS_PROOF)
    dotted = cells.str.match(r"^[-+]?(\d+\.\d*|\d*\.\d+)([eE][-+]?\d+)?$")
    comma = cells.str.match(DECIMAL_COMMA) | (grouped & cells.str.contains(",", regex=False))
    return bool(proof.any()), bool((dotted & ~grouped).any()), bool((grouped & ~proof).any()), bool(comma.any())


def proves_thousands(col) -> bool:
    """Whether the whole column proves thousands without contradictory dot decimals (number_syntax)."""
    proof, decimal, _, _ = number_syntax(col)
    return proof and not decimal


def column_numbers(col, decimal: str = ".", thousands: bool | None = None):
    """Cells as numbers, NaN for unreadable cells. Explicit grouped syntax and decimal commas are always read.
    Single dot groups take thousands only when the whole column proves that syntax without a contradicting decimal;
    otherwise they keep their decimal point. A caller streaming a file passes the whole column's decision."""
    import pandas as pd
    x = pd.to_numeric(col, errors="coerce")
    if pd.api.types.is_numeric_dtype(col):
        return x
    cells = col.astype(str).str.strip()
    if thousands is None:
        thousands = proves_thousands(col)
    grouped = cells.str.match(GROUPED_NUMBER) if thousands else cells.str.match(THOUSANDS_PROOF)
    fix = grouped | (cells.str.match(DECIMAL_COMMA) & x.isna())
    plain = cells.where(~grouped, cells.str.replace(".", "", regex=False)).str.replace(",", ".", regex=False)
    return x.where(~fix, pd.to_numeric(plain, errors="coerce"))


def number_inferences(syntax: dict) -> list[str]:
    """Columns with ambiguous dot groups read as decimals, and why. Explicit proof cells still read as grouped."""
    comma = any(flags[3] for flags in syntax.values())
    return [f"{c} has single dot groups that could be decimals or thousands; they were read as decimals"
            + (" because other cells use dot decimals, though grouped cells also occur" if proof and conflict else
               " because no cell proves thousands")
            for c, (proof, conflict, ambiguous, _) in syntax.items()
            if ambiguous and ((proof and conflict) or (comma and not proof))]


def number_columns(df, decimal: str = ".") -> tuple:
    """(the columns of a table that hold numbers, as floats, [(name, cells that are not numbers, filled cells)] of
    each filled column that does not), its cells read by column_numbers with the table's decimal mark. A column holds
    numbers when its filled cells read as numbers at least NUMBER_COLUMN_SHARE of the time, or when its only text is
    one mark repeated and its numbers take more than CODE_VALUES_MAX values (a sensor's "-" where it dropped out); each
    cell that is not a number (a stray "ERR", the mark, an empty cell) is NaN, so a text cell never drops its column
    (the table's bad cells are flagged where it is placed, table_signals). A column of text or codes (a task, a note, a
    phase) is left to annotation_tables, and returned so the reader can name it. A named column with no cell filled
    stays, as one with no reading, flagged where it is placed. A column with neither a name nor a filled cell is no
    column of the data: a separator at the end of every line, as some writers put one, leaves it, so it is ignored
    without a word."""
    import pandas as pd
    keep, text = {}, []
    for c in df.columns:
        col = df[c]
        filled = col.notna() & (col.astype(str).str.strip() != "")
        if not filled.any() and UNNAMED_COLUMN.match(str(c)):
            continue
        if pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col):
            keep[c] = col.astype(np.float64)
            continue
        x = column_numbers(col, decimal)
        words = col[filled & x.isna()].astype(str).str.strip()
        n_filled = int(filled.sum())
        mark = words.nunique() == 1 and x.nunique() > CODE_VALUES_MAX
        if not n_filled or n_filled - len(words) >= NUMBER_COLUMN_SHARE * n_filled or mark:
            keep[c] = x.astype(np.float64)
        else:
            text.append((str(c), len(words), n_filled))
    return pd.DataFrame(keep, index=df.index), text


def read_number_table(p: Path):
    """Number columns, text column counts, kept stride and total rows of a table. Syntax is judged across the
    entire file before any value is interpreted, so chunk boundaries cannot change decimal or grouped readings.
    Large files need two bounded passes: syntax flags, then numeric rows and column counts. Once more than
    TABLE_STREAM_MAX_ROWS rows are kept, every other row is dropped and the stride doubles."""
    import pandas as pd
    sep, decimal = table_format(p)
    big = Path(p).stat().st_size > TABLE_MAX_BYTES
    kwargs = {"sep": sep, "dtype": str}
    if not big:
        raw = pd.read_csv(p, **kwargs)
        df, text = number_columns(raw, decimal)
        df.attrs["number_inferences"] = number_inferences({c: number_syntax(raw[c]) for c in raw})
        return df, text, 1, len(df)
    syntax = {}
    for ch in beating(pd.read_csv(p, chunksize=TABLE_CHUNK_ROWS, **kwargs)):
        for c in ch:
            flags = number_syntax(ch[c])
            syntax[c] = tuple(a or b for a, b in zip(syntax.get(c, (False,) * len(flags)), flags))
    parts, totals, stride, rows, kept = [], {}, 1, 0, 0
    for ch in beating(pd.read_csv(p, chunksize=TABLE_CHUNK_ROWS, **kwargs)):
        nums = {}
        for c in ch:
            x = column_numbers(ch[c], decimal, syntax[c][0] and not syntax[c][1])
            filled = ch[c].notna() & (ch[c].str.strip() != "")
            words = ch.loc[filled & x.isna(), c].str.strip()
            total = totals.setdefault(c, {"filled": 0, "bad": 0, "words": set(), "values": set()})
            total["filled"] += int(filled.sum())
            total["bad"] += len(words)
            if len(total["words"]) < 2:
                total["words"].update(words.unique()[:2])
            if len(total["values"]) <= CODE_VALUES_MAX:
                total["values"].update(x.dropna().unique()[:CODE_VALUES_MAX + 1])
            nums[c] = x.astype(np.float64)
        start = (-rows) % stride
        rows += len(ch)
        part = pd.DataFrame(nums, index=ch.index).iloc[start::stride]
        parts.append(part)
        kept += len(part)
        while kept > TABLE_STREAM_MAX_ROWS:
            joined = pd.concat(parts, ignore_index=True).iloc[::2]
            parts, kept, stride = [joined], len(joined), stride * 2
    cols, text = [], []
    for c, total in totals.items():
        n, bad = total["filled"], total["bad"]
        if not n and UNNAMED_COLUMN.match(str(c)):
            continue
        mark = len(total["words"]) == 1 and len(total["values"]) > CODE_VALUES_MAX
        if not n or n - bad >= NUMBER_COLUMN_SHARE * n or mark:
            cols.append(c)
        else:
            text.append((str(c), bad, n))
    df = pd.concat(parts, ignore_index=True)[cols] if parts else pd.DataFrame()
    df.attrs["number_inferences"] = number_inferences(syntax)
    return df, text, stride, rows


def table_seconds(raw: np.ndarray, real_anchor, t_vid: np.ndarray) -> np.ndarray:
    """A table's time column in seconds. Beside capture times (real_anchor, seconds on the recorder's clock) it is read
    against them as the clocks of one recording are (_clocks_in_seconds: the unit under which its range overlaps
    theirs), so a table on the epoch clock at 0.5 Hz, whose step alone says milliseconds, is read in seconds. Without
    them it is read by its own unit (_seconds), unless that puts its span more than SPAN_MATCH away from the
    footage's (t_vid) and another of CLOCK_SCALES puts it within: the units are 1000 apart, so at most one can."""
    raw = np.asarray(raw, dtype=np.float64)
    if real_anchor is not None:
        return _clocks_in_seconds({"table": raw, "camera": np.asarray(real_anchor, dtype=np.float64)}, "camera")["table"]
    t = _seconds(raw)
    ok = raw[np.isfinite(raw)]
    span, vspan = (float(ok[-1] - ok[0]) if len(ok) > 1 else 0.0), float(t_vid[-1] - t_vid[0]) if len(t_vid) > 1 else 0.0
    if span > 0 and vspan > 0 and abs(np.log(span * _seconds_scale(raw) / vspan)) > np.log(SPAN_MATCH):
        fits = [s for s in CLOCK_SCALES if abs(np.log(span * s / vspan)) <= np.log(SPAN_MATCH)]
        if fits:
            return raw * fits[0]
    return t


ROWS_ASSUMED = ("{} (from {}) has as many rows as the video has frames, so each row was placed on one frame; its "
                "timing assumes one row per frame")
SPAN_DIFFERS_MIN_S = 0.5         # a table placed one row per frame whose own times span this much more or less than
SPAN_DIFFERS_SHARE = 0.05        # the footage, and this share of it, is said to disagree with the footage's frame rate


def table_signals(paths: list[Path], real_anchor, pr_anchor: dict, extra: dict) -> Signals:
    """The numbers of CSV tables beside an episode's videos as signals, one per table under its own name (the file's
    name without its take: "traj"), its number columns (number_columns) as the named values. A table is placed:
    - by its time column (a rising column named for time, read in seconds by table_seconds) on the recorder's clock,
      when the videos carry capture times on a recorder's clock (recorder_clock) and its own times are on one too and
      overlap them: recorded timing;
    - otherwise, when it has as many rows as the video has frames, one row per frame, whatever its time column says:
      a recorder that writes a row as it writes each frame stamps the row on its own clock, which may run at another
      rate than the video's nominal one (rows that span 10.3 s beside 8 s of video at 30 fps), and placed by those
      stamps its readings drift from the motion they record; a time column that counts frames reads as one second
      per row the same way. The placement is assumed, marked (ALIGNED_ROWS) and a data issue, and a time column whose
      span disagrees with the footage's is a data issue too (table_span_differs: by its own times the video plays
      fast or slow);
    - otherwise by its time column from the videos' start, an alignment that is assumed: marked (mark_assumed) and a
      data issue. A row with no time is left out of this placement and said.
    A table placed by its time records its rate (rate_hz), so a slow one is said to be held between readings. Every
    value's bad cells (empty, not a number, not finite) are missing readings and a data issue each (signal_bad_cells),
    and a value with no reading at all is left out and flagged. A table that cannot be placed, or has a single row (a
    setting, not a reading over time), is left out with the reason."""
    out = Signals()
    n = int(len(pr_anchor["pts"]))
    t_vid = pr_anchor["pts"].astype(np.float64) * float(pr_anchor["time_base"])
    t_vid = t_vid - t_vid[0]
    for p in paths:
        try:
            num, text, stride, rows = read_number_table(p)
            out.issues += [{"kind": "table_number_ambiguous", "what": f"{p.name}: {why}"}
                           for why in num.attrs.get("number_inferences", [])]
        except Exception:  # noqa: BLE001 - any table that does not read is named in left_out
            out.left_out.append((p.name, "could not be read as a table"))
            continue
        if stride > 1:
            out.issues.append({"kind": "table_downsampled", "what": f"{p.name} has {rows:,} rows, more than the "
                                                                    f"{TABLE_STREAM_MAX_ROWS:,} read whole, so every "
                                                                    f"{stride}th row was read"})
        if num.shape[1] == 0:
            continue                      # text only: the uploader's notes, read by annotation_tables
        # a column of text or codes beside the numbers is named, never dropped without a word (number_columns)
        out.left_out += [(f"{c} in {p.name}", f"{k} of its {m} filled cells are not numbers, so it is not read as a "
                                              "signal") for c, k, m in text]
        if len(num) < 2:
            vals = ", ".join(f"{c} {x:g}" for c, x in zip(num.columns[:8], num.iloc[0, :8])) if len(num) else ""
            out.left_out.append((p.name, f"one row ({vals}), so a setting or a report rather than a reading over time"
                                 if len(num) else "no rows"))
            continue
        clocks = [c for c in num.columns if is_named_clock(c, num[c].to_numpy(), row_clock=True)]
        tcol = clocks[0] if clocks else None
        skip = [c for c in num.columns if c in clocks or SIGNAL_SKIP.search(str(c))]
        counters = [c for c in num.columns if c not in skip and is_counter(num[c].to_numpy())]
        out.left_out += [(f"{c} in {p.name}", COUNTER_NOTE) for c in counters]
        vals = num.drop(columns=skip + counters)
        if vals.shape[1] == 0:
            continue
        parts = name_parts(p.stem)
        name = parts["cam"] or p.stem
        pending = []                  # issues about this table, given the name it is kept under once it is kept
        v = vals.to_numpy(dtype=np.float64)
        t = timed = coarse = None
        if tcol is not None:
            raw = num[tcol].to_numpy(dtype=np.float64)
            timed = np.isfinite(raw)
            t = table_seconds(raw[timed], real_anchor, t_vid) if timed.sum() > 1 else None
            if t is not None:
                t, coarse = coarse_rows(t)
                if coarse is not None:
                    pending.append(coarse_issue(name, coarse))
        # recorded timing only when both are on a recorder's clock, as split_sensors places a sensor file: capture times
        # and a time column that both count from 0 overlap whatever they are (a frame count read as 1 Hz)
        on_clock = (t is not None and real_anchor is not None and recorder_clock(real_anchor) and recorder_clock(t)
                    and t[0] < real_anchor[-1] and t[-1] > real_anchor[0])
        assumed, aligned, rate, span_note = False, None, None, None
        if not on_clock and len(v) == n:
            a, gaps, row_t, aligned = v, 0, t_vid, ALIGNED_ROWS
            span, vspan = (float(t[-1] - t[0]) if t is not None else 0.0), float(t_vid[-1])
            if t is not None and abs(span - vspan) > max(SPAN_DIFFERS_MIN_S, SPAN_DIFFERS_SHARE * vspan):
                span_note = (f"{p.name} was placed one row per video frame, but its time column {tcol} says its {n} "
                             f"rows span {span:.1f} s, not the video's {vspan:.1f} s; by its own times the video "
                             f"plays {'fast' if span > vspan else 'slow'}, unless {tcol} does not count seconds")
        elif t is not None:
            if not timed.all():
                # a row with no time cannot be placed by time: left out, and said
                out.issues.append({"kind": "signal_bad_cells", "signal": name,
                                   "what": f"{name} has {int((~timed).sum())} of {len(timed)} rows with no time in "
                                           f"its time column {tcol}, so those rows could not be placed"})
                v = v[timed]
            if on_clock:
                a, var, gaps = place_on_frames(t, v, np.asarray(real_anchor, dtype=np.float64))
                row_t = t - float(real_anchor[0])
            else:
                a, var, gaps = place_on_frames(t - t[0], v, t_vid)
                row_t = t - t[0]
                assumed = True
            if len(t) > 1 and t[-1] > t[0]:
                rate = (len(t) - 1) / float(t[-1] - t[0])
        else:
            out.left_out.append((p.name, f"{len(v)} rows and no time column, while the video has {n} frames"))
            continue
        names = [str(c) for c in vals.columns]
        # every value's bad cells, where they are in the episode; a value with no reading at all is left out
        bad = ~np.isfinite(v)
        empty = [j for j in range(v.shape[1]) if bad[:, j].all()]
        for j in range(v.shape[1]):
            k = int(bad[:, j].sum())
            if not k:
                continue
            if j in empty:
                what = f"{name} {names[j]} has no reading in any of its {len(v)} rows, so it is left out"
                pending.append({"kind": "signal_bad_cells", "signal": name, "what": what})
                continue
            rows_bad = np.flatnonzero(bad[:, j])
            pending.append({"kind": "signal_bad_cells", "signal": name,
                               "what": f"{name} {names[j]} has {k} of {len(v)} cells that are empty, not a number or "
                                       "not finite; they are read as missing",
                               "t0_s": float(row_t[rows_bad[0]]), "t1_s": float(row_t[rows_bad[-1]])})
        if empty:
            out.left_out += [(f"{names[j]} in {p.name}", "no reading in any row") for j in empty]
            keep = [j for j in range(v.shape[1]) if j not in empty]
            if not keep:
                out.issues += pending
                continue
            a = np.asarray(a)[:, keep]
            names = [names[j] for j in keep]
        a = np.where(np.isfinite(a), a, np.nan)
        kept = out.add(name, a, names=names, source=f"table {p.name}", origin=p.name)
        for issue in pending:
            if issue.get("signal") == name:
                if kept != name:
                    follow(issue, name, kept)
                issue.update(signal_source=p.name, signal_field=name)
        out.issues += pending
        name = kept
        if coarse is not None:
            out.meta[name]["aligned_by"] = COARSE_CLOCK
        if gaps:
            out.meta[name]["gaps"] = gaps
        if rate:
            out.meta[name]["rate_hz"] = round(rate, 2)
        if assumed:
            # its time column shares no clock with the videos: placed from both starts, marked and flagged
            mark_assumed(out, p.name, [name])
        if aligned:
            out.meta[name]["aligned_by"] = aligned
            out.note("signal_alignment_assumed", ROWS_ASSUMED.format(name, p.name), name)
        if span_note:
            out.note("table_span_differs", span_note, name)
    return out


def episode_home(e: dict) -> str:
    """The folder of an episode of group_videos, relative to the upload: its episode folder, or its one video's."""
    return e["dir"] if e["dir"] is not None else e["cams"][0][1].rpartition("/")[0]


def episode_note_name(e: dict) -> str | None:
    """The name an episode's own note files carry (ep1.json and ep1.txt, note_files): its take or shared file name in a
    folder of several (ep1 of top_ep1.mp4 or of top/ep1.mp4), the name of its folder when it is the folder's episode
    (ep1 of ep1/top.mp4); none for a video at the top of the upload."""
    if e["dir"] is not None:
        return e["name"].rsplit("/", 1)[-1]
    return episode_home(e).rsplit("/", 1)[-1] or None


def note_folder_names(eps: list[dict], homes: list[str], pairs: dict, root: Path,
                      original_rels: list[str] | None = None) -> dict[str, FolderNames]:
    """{folder: FolderNames} for each folder an episode sits in (episode_home): what a .json there can be named for
    (named_for). Each episode there by its note name (episode_note_name) and its videos' names; each camera name by
    the episodes that have it, matched only as a file's whole name when every episode there has it (top, or the camera
    folder top); any other video there by its name, a depth video belonging to its colour camera's episode and an
    infrared or mask video to none; and each subfolder that is or holds an episode's folder (ep2 of ep1/ep2/top.mp4
    and ep1/ep2/wrist.mp4), or that holds a lone video and carries a number as a take's name does (ep2 of
    ep1/ep2/top.mp4 alone), by the episodes in it. A subfolder named in words alone that holds only lone videos
    (raw/full.mp4, session/clip.mp4) names nothing. Hidden files are never read for names (hidden_part). read.js
    noteNames, the same rule."""
    owner = {r: e["name"] for e in eps for _, r in e["cams"]}
    owner.update({dep: owner[col] for col, dep in pairs.items() if col in owner})
    by_home, subs = collections.defaultdict(list), collections.defaultdict(list)
    for e, h in zip(eps, homes):
        by_home[h].append(e)
        parts = h.split("/") if h else []
        for i, sub in enumerate(parts):
            # each folder above the episode's own: (its subfolder toward the episode, the episode, an episode folder)
            subs["/".join(parts[:i])].append((sub, e["name"], e["dir"] is not None))
    out = {}
    for d, here in by_home.items():
        spelt = [episode_note_name(e) or "" for e in here] + [Path(r).stem for e in here for _, r in e["cams"]]
        takes = set(TAKE_NUMBER_WORDS)
        for x in spelt:
            words = tokens(x)
            for i, t in enumerate(words):
                if (m := TAKE_WORD.match(t)) and (m[2] or (i + 1 < len(words) and words[i + 1].isdigit())):
                    takes.add(m[1])
        names, cams = collections.defaultdict(set), collections.defaultdict(set)
        for e in here:
            for x in [episode_note_name(e) or ""] + [Path(r).stem for _, r in e["cams"]]:
                names[name_words(x, takes)].add(e["name"])
            aliases = {name_words(name_parts(Path(r).stem)["take"], takes) for _, r in e["cams"]}
            if len(aliases) == 1:
                alias = next(iter(aliases))
                # the videos agree on one explicit numbered take even when the episode is named by its folder
                if len(alias) == 2 and alias[0] in takes and alias[1].isdigit():
                    names[alias].add(e["name"])
            for c, _ in e["cams"]:
                for x in (c, name_parts(c)["cam"]):
                    cams[name_words(x, takes)].add(e["name"])
        every = {e["name"] for e in here}
        whole = {w: frozenset({None}) for w, who in cams.items() if who == every}
        for w, who in cams.items():
            if w not in whole:
                names[w] |= who
        for sub, who, episode_folder in subs.get(d, []):
            if episode_folder or any(x.isdigit() for x in name_words(sub, takes)):
                names[name_words(sub, takes)].add(who)
        files = ((root / d).iterdir() if original_rels is None else
                 (root / r for r in original_rels if (root / r).parent == root / d))
        for p in files:
            if (original_rels is not None or p.is_file()) and not hidden_part(p.name) and p.suffix.lower() in VIDEO_EXT:
                names[name_words(p.stem, takes)].add(owner.get(p.relative_to(root).as_posix()))
        bare = frozenset(len(x) for e in here if (x := episode_note_name(e) or "").isdigit())
        out[d] = FolderNames(frozenset(takes), {w: frozenset(who) for w, who in names.items() if w},
                             {w: who for w, who in whole.items() if w},
                             name_words(d.rsplit("/", 1)[-1], takes) if d else (), bare)
    return out


def plan_video(det: dict, root: Path, grouping: dict | None = None,
               declared_lengths: dict | None = None) -> list[dict]:
    """One item per episode, grouped as group_videos says. Files are never split. Fixed-length packaging (a
    recorder that cuts continuous footage into files of one length) is found here and recorded on every item it
    applies to. MCAP files of recorded state (det["state"]) go with the episode of their folder, when the folder
    holds one episode."""
    root = Path(root)
    all_rels = [Path(f).relative_to(root).as_posix() for f in det["files"]]
    rels, left_out = colour_videos(all_rels)
    pairs = depth_videos(all_rels)
    with_colour = set(pairs.values())
    if with_colour:
        det.setdefault("used", []).append(
            f"{len(with_colour)} depth video{'s were' if len(with_colour) != 1 else ' was'} read with the colour "
            f"camera {'they belong' if len(with_colour) != 1 else 'it belongs'} to.")
    left_out = [r for r in left_out if r not in with_colour]
    durations = {}

    def length_of(r):
        if r not in durations:
            if declared_lengths is not None:
                durations[r] = declared_lengths.get(r)
            else:
                try:
                    durations[r] = _duration(root / r)
                except Exception:  # noqa: BLE001 - PyAV on upload bytes; a length unknown here is measured on conversion
                    durations[r] = None
        return durations[r]
    eps, unsettled = group_videos(rels, length_of, grouping)
    for u in unsettled:
        choice = (grouping or {}).get(u["dir"])
        what = f"{u['dir']}: " if u["dir"] else ""
        det.setdefault("used", []).append(
            f"{what}{', '.join(r.rsplit('/', 1)[-1] for r in u['files'])} share one camera name and one length; "
            + ("they were read as the cameras of one episode, as chosen." if choice == "cameras" else
               "they were read as separate episodes" + (", as chosen." if choice == "takes" else
                                                        ", since nothing said they are one take.")))
    # the folder whose notes each episode reads (note_files): its episode folder, or the folder of a video that is the
    # only episode there (ep1/top.mp4 alone); a video beside others that are episodes of their own has none. "names"
    # are what a file there can be named for, so one named for another episode is never this one's task (episode_notes)
    homes = [episode_home(e) for e in eps]
    held = collections.Counter(homes)
    names = note_folder_names(eps, homes, pairs, root, all_rels if declared_lengths is not None else None)
    items = []
    for e, d in zip(eps, homes):
        files = [root / r for _, r in e["cams"]]
        items.append({"kind": "video", "name": e["name"], "files": files,
                      "dir": (root / e["dir"]) if e["dir"] is not None else None,
                      "cams": {c: root / r for c, r in e["cams"]},
                      "note_folder": {"dir": root / d, "name": episode_note_name(e), "episode": e["name"],
                                      "names": names[d]} if e["dir"] is not None or held[d] == 1 else None,
                      "depth": {str(root / r): root / pairs[r] for _, r in e["cams"] if r in pairs}, "unshown": []})
    # an infrared, thermal, mask or unmatched depth video goes to the board with the episodes of its folder, never to
    # the model: the ones whose take its name gives, or every episode there when its name gives no take, as a sensor
    # file shared by the folder does; one whose name gives a take that no episode there has goes with none and is
    # named. A folder with no episode of its own takes the episodes of the nearest folder above it that holds any.
    # Data Review's upload page sends it by the same rule (read.js inspectVideos)
    shown, takeless = 0, []
    for r in left_out:
        near = episodes_near(items, (root / r).parent, root)
        take = name_parts(Path(r).stem)["take"]
        mine = [it for it in near if item_take(it) == take] if take else near
        if take and not mine:
            takeless.append(f"{r} (its name gives take {take}, which no episode of its folder has)")
        for it in mine:
            it["unshown"].append(root / r)
        shown += bool(mine)
    if shown:
        det.setdefault("used", []).append(
            f"{shown} infrared, mask or unmatched depth video{' is' if shown == 1 else 's are'} shown on the board, "
            "and not to the model, since the labeller reads the colour video of each camera.")
    if takeless:
        det.setdefault("missing", []).append("Not read: " + "; ".join(takeless) + ".")
    # Notes for selected and unshown cameras use the same proven episode assignments as the board's camera files.
    # Shared camera labels match only a whole filename; longer video stems identify their own camera and take.
    for d in set(homes):
        here = [it for it, home in zip(items, homes) if home == d]
        camera_names, labels = collections.defaultdict(set), collections.defaultdict(set)
        for it in here:
            for label in it["cams"]:
                for alias in (label, name_parts(label)["cam"]):
                    labels[name_words(alias, names[d].takes)].add(it["name"])
            paths = list(it["files"]) + list(it.get("unshown") or []) + list(it["depth"].values())
            for path in paths:
                if path.parent == root / d:
                    camera_names[name_words(path.stem, names[d].takes)].add(it["name"])
        registry = FolderNames(names[d].takes, {w: frozenset(v) for w, v in camera_names.items() if w},
                               {w: frozenset(v) for w, v in labels.items() if w}, (), frozenset())
        for it in here:
            if it.get("note_folder"):
                it["note_folder"]["camera_names"] = registry
    for it in items:
        try:
            it["seconds"] = (max(length_of(Path(f).relative_to(root).as_posix()) for f in it["files"])
                             if declared_lengths is not None else
                             max((durations.get(Path(f).relative_to(root).as_posix()) or _duration(f)) for f in it["files"]))
        except Exception:  # noqa: BLE001 - PyAV on upload bytes; measured on conversion, or reported as unreadable
            it["seconds"] = None          # unreadable header: measured on conversion, or reported as unreadable
    # a table of numbers beside an episode's videos (FreeTacMan's Hold_10_traj.csv beside Hold_10_camera1.mp4): the CSVs
    # in a folder of one episode, or the CSVs whose name gives the same take as the episode's videos (name_parts)
    csvs = {}
    for it in items:
        d = Path(it["files"][0]).parent
        csvs.setdefault(d, sorted(p for p in d.glob("*") if p.suffix.lower() in (".csv", ".tsv")))
    eps_in = {}
    for it in items:
        eps_in[Path(it["files"][0]).parent] = eps_in.get(Path(it["files"][0]).parent, 0) + 1
    for it in items:
        d = Path(it["files"][0]).parent
        take = name_parts(Path(it["files"][0]).stem)["take"]
        it["series"] = [p for p in csvs.get(d, []) if eps_in[d] == 1 or (take and name_parts(p.stem)["take"] == take)]
    return items


def fixed_window(lengths: list) -> float | None:
    """The file length a recorder cuts continuous footage into, when at least FIXED_WINDOW_MIN_FILES files
    and at least half of all files share one length (within the tolerance); else None."""
    ls = sorted(float(x) for x in lengths if x)
    if len(ls) < FIXED_WINDOW_MIN_FILES:
        return None
    best, best_n = None, 0
    for x in ls:
        n = sum(1 for y in ls if abs(y - x) <= FIXED_WINDOW_TOLERANCE_S)
        if n > best_n:
            best, best_n = x, n
    if best_n >= FIXED_WINDOW_MIN_FILES and best_n * 2 >= len(ls) and best >= 30:
        near = [y for y in ls if abs(y - best) <= FIXED_WINDOW_TOLERANCE_S]
        return round(float(np.median(near)), 1)
    return None


def packaging_note(window: float) -> str:
    return (f"the recorder cuts continuous footage into consecutive files of about {window:g} seconds wherever "
            "the clock falls; a file is a window of ongoing work, so starting or ending in the middle of an "
            "activity is how the footage is packaged, not a fault of the episode.")


def convert_video(item: dict, rig: str, out: Path, dataset: str) -> dict:
    parts: list = []             # damage to the episode's optional parts (part), recorded on it
    fs = item["files"]
    if item["dir"] is None:
        f = fs[0]
        view = {"ego_head": "exo", "teleop_arms": "exo", "handheld_gripper": "right"}[rig]
        files = {view: (f.stem, f)}
    else:
        by = item.get("cams") or {f.stem: f for f in fs}
        vmap, unused = pick_cameras(list(by), rig, list(by))
        files = {v: (nm, by[nm]) for v, nm in vmap.items()}
    extra = {"task_label": [item.get("recorded_episode_name") or item["name"]],
             "source": {"format": "video files", "upload": item["name"]}}
    if item.get("recorded_episode_name"):
        extra["source"]["clip"] = item["recorded_episode_name"]
    if item["dir"] is not None:
        extra["source"]["unused_cameras"] = list(unused)
    # every note file of the episode (episode_notes): one is given as sent, several each under its file name, and a
    # note whose whole text is the task is given once, as the instruction
    with part(parts, "the episode's note files"):
        skip_when_cameras_only()
        got = episode_notes(item)
        structured = recorded_video_notes(item)
        got["read"] = list(dict.fromkeys(got["read"] + structured["read"]))
        got["issues"] += structured["issues"]
        if structured["notes"]:
            got["notes"] = list({**dict(got["notes"]), **structured["notes"]}.items())
            got["attributed_notes"] += list(structured["notes"])
        extra["source"].update(structured["source"])
        if structured["spans"]:
            extra["annotation_subtasks"] = structured["spans"]
            extra["annotation_note"] = ("These are recorded atomic action claims. start_ts and "
                                        "end_ts are displayed as seconds from the video start; their unit, clock "
                                        "relation and accuracy were not separately recorded. Original fields and "
                                        "boundaries remain in the attributed notes.")
            # what OpenAoE's segments and clips are is added only where the upload names OpenAoE (openaoe_notes)
            extra["source"]["atomic_action_spans"] = True
        if structured["unresolved"]:
            extra["annotation_unresolved"] = structured["unresolved"]
            add_issue(extra, "annotation_unresolved", "Some recorded action claims have invalid boundaries or "
                      "structure; they remain attributed notes without a precise span.")
        for issue in got["issues"]:
            add_issue(extra, issue["kind"], issue["text"])
        if got["read"]:
            home = item["note_folder"]["dir"] if item.get("note_folder") else Path(fs[0]).parent
            extra["source"]["note_files"] = [p.relative_to(home).as_posix() for p in got["read"]]
        instr = got["instruction"]
        if instr:
            extra["instruction"] = instr
            extra["instruction_note"] = "This instruction is the task text the uploader sent with the episode."
        if got["disagree"]:
            add_issue(extra, "task_files_disagree", f"{_and_words(got['disagree'])} name different tasks, so none of them "
                                                    "is given as the task and each is given as a note")
        notes = [(k, o) for k, o in got["notes"] if k not in got["repeats"]]
        # a camera's own note (top.txt beside top.mp4 and wrist.mp4) keeps its file name, which says the camera it is about
        if (len(notes) == 1 and len(got["notes"]) == 1
                and notes[0][0] not in got["camera_notes"] + got["attributed_notes"]):
            set_uploader_notes(extra, notes[0][1])
        elif notes:
            set_uploader_notes(extra, dict(notes), files=True)
    if item.get("fixed_window_s"):
        extra["collection_note"] = packaging_note(item["fixed_window_s"])
        extra["packaging"] = {"fixed_window_s": item["fixed_window_s"]}
    # each camera opened on its own: one that cannot be opened is left out and flagged, never the episode
    chosen = dict(files)
    prs = open_cameras(files, extra)
    for v, (nm, p) in chosen.items():
        dp = (item.get("depth") or {}).get(str(p))
        if v not in files and dp is not None:
            add_issue(extra, "depth_not_read", f"The depth video {Path(dp).name} is not used: its colour camera {nm} "
                                               "could not be opened.", camera=Path(dp).stem)
            extra["source"].setdefault("unused_depth", []).append(
                f"{Path(dp).name} (its colour camera could not be opened)")
    real = {v: frame_times(Path(p), len(prs[v]["pts"]), ctx=extra) for v, (_, p) in files.items()}
    native = {v: frame_times(Path(p), len(prs[v]["pts"]), native=True) for v, (_, p) in files.items()}
    native = {v: source for v, source in native.items() if source is not None}
    state = action = state_names = None
    descs = {}
    signals = Signals()
    from label import episode as me
    anchor = me.order_views(files)[0]
    # sensor files of the episode's folder (assign_sensors): by their clock on the capture times, from both starts when
    # they share no clock with the footage, or listed (split_sensors)
    by_clock, assumed, unplaced = [], [], []
    with part(parts, "the episode's sensor files and recorded state") as sensing:
        skip_when_cameras_only()
        by_clock, assumed, unplaced = split_sensors(item, real[anchor], real[anchor] is not None)
        note_sensors(extra, signals, by_clock, assumed, unplaced, q=real[anchor])
        mcap_files = [p for p in by_clock if p.suffix.lower() == ".mcap"]
        h5_files = [p for p in by_clock if p.suffix.lower() in H5_EXT]
        arm_rig = rig == "teleop_arms"
        # an arm state only when every arm the sensor files may hold was read on the footage's clock (state_blockers): a
        # file that could not be read, or was damaged where the footage needs it, and an arm placed from both starts
        # beside files on the footage's clock leave the episode with no arm state, every channel a signal
        lost, collided = [], []
        streams = mcap_joint_streams(mcap_files, real[anchor], lost, notes=collided) if arm_rig and mcap_files else {}
        bad = unreadable_sensors(unplaced) + damaged_files(lost) if rig != "ego_head" else []
        others = "the other sensor files" if len(by_clock) + len(assumed) + len(unplaced) > len(bad) else None
        blocked = state_blockers(bad, assumed_arms(assumed, streams) if arm_rig and by_clock else [], others,
                                 unplaced_arms(unplaced, streams) if arm_rig else []) or collided_arms(extra, collided)
        if by_clock:
            if not arm_rig or not mcap_files:
                # a glove's pressure and hand pose beside a head camera, a handheld gripper's IMU: every number the MCAP
                # files record, on the videos' clock (mcap_signals); an MCAP arm channel is read as the state on an arm rig
                # only, and an HDF5 array named as the state below (h5_state)
                merge_signals(signals, mcap_signals(mcap_files, real[anchor]) if mcap_files else Signals())
            else:
                state_issues = []
                state, action, note = joint_state(streams, real[anchor], issues=state_issues) if not blocked \
                    else (None, None, None)
                add_state_issues(extra, state_issues)
                merge_signals(signals, mcap_signals(mcap_files, real[anchor], state_fields(streams, state, action)))
                signals.left_out += joint_left_out(streams, state, action)
                if note:
                    no_state(extra, note)
                elif state is not None:
                    record_joint_state_identity(extra, streams)
                    extra["source"]["state"] = [Path(p).name for p in mcap_files]
                    third = third_arms(streams)
                    if third:
                        extra["state_note"] = (f"The recording has a third arm ({', '.join(third)}) beside the left and "
                                               "right arms; it is read as neither working arm.")
                        # a scene camera whose name says it is on an arm, beside a third arm, is carried by that arm
                        if "exo" in files and is_mount_named(files["exo"][0]):
                            descs["exo"] = third_arm_camera_desc(third)
            if h5_files:
                more = h5_file_signals(h5_files, real[anchor], len(real[anchor]))
                if state is None and rig != "ego_head" and not blocked:
                    # an HDF5 array named as the state (a robot.h5's qpos beside the videos) is read by the rule an HDF5
                    # episode's is (h5_state), and leaves the signals when it is read
                    state, action, state_names, state_src, h5_note = h5_state(
                        more, rig, real[anchor], [p.stem for p in h5_files] if len(h5_files) > 1 else None, extra)
                    if state is not None:
                        extra["source"]["state"] = state_src
                        drop_no_state(extra)                 # a note on the MCAP arm channels, which are not the state
                    elif h5_note and "state_note" not in extra:
                        no_state(extra, h5_note)
                merge_signals(signals, more)
        if blocked:
            no_state(extra, blocked)
        if assumed:
            t_rel = (np.asarray(real[anchor], dtype=np.float64) - float(real[anchor][0])) if real[anchor] is not None \
                else seconds(prs[anchor])
            if arm_rig and state is None and "state_note" not in extra:
                # no sensor file on the footage's clock: an arm the files record has nothing to place it against
                no_state(extra, StateNote(
                    "Labelled from the cameras, because the sensor files share no clock with the videos to place a "
                    "recorded arm state against; their channels are kept as signals.", "assumed_clock")
                    if assumed_arms(assumed, {}) else StateNote(
                    "Labelled from the cameras, because the sensor files beside the videos record no arm state; their "
                    "channels are kept as signals.", "not_recorded"))
            merge_signals(signals, sensors_from_start(assumed, t_rel, extra))
        if item.get("series"):
            more = table_signals(item["series"], real.get(anchor), prs[anchor], extra)
            if not hasattr(signals, "meta"):
                signals = Signals(signals)
            merge_signals(signals, more)
    if sensing.failed is not None:
        state = action = state_names = None
        signals = Signals()
    # each camera's depth video, when the folder has one beside its colour video (depth_videos), on the same clock. A
    # depth video stored as an ordinary 8-bit picture (yuv, rgb) holds the recorder's shading, not distances: it is
    # shown as a camera of its own and never decoded as depth
    depth = {}
    for v, (_, p) in list(files.items()):
        with part(parts, 'the depth video beside a camera'):
            dp = (item.get("depth") or {}).get(str(p))
            if dp is None:
                continue
            skip_when_cameras_only()
            try:
                pr_d = probe_depth(dp)
                n_d = len(pr_d["pts"])
            except Exception:  # noqa: BLE001 - PyAV on upload bytes; named when probed again (unused_depth)
                pr_d, n_d = None, 0
            if pr_d is not None and not str(pr_d["pix_fmt"] or "").startswith("gray"):
                k = 1 + sum(1 for x in files if x.startswith("extra"))
                files[f"extra{k}"] = (Path(dp).stem, Path(dp))
                descs[f"extra{k}"] = (f"the depth of {files[v][0]}, stored by the recorder as an ordinary picture, with "
                                      "its own shading of near and far")
                prs[f"extra{k}"] = probe(Path(dp))
                real[f"extra{k}"] = frame_times(Path(dp), len(prs[f"extra{k}"]["pts"]), depth=True, ctx=extra)
                continue
            depth[v] = {"path": dp, "real": frame_times(Path(dp), n_d, depth=True, ctx=extra) if n_d else None,
                        "scale_m": depth_scale_from(Path(dp).parent), "source": Path(dp).name}
    # the cameras the model is not shown go to the board (unshown_cameras), timed on the recorder's clock when the
    # videos carry capture times, else from their own first frame as every separate video file is
    zero = real.get(anchor)[0] if real.get(anchor) is not None else None

    def start_of(path):
        if zero is None:
            return 0.0
        try:
            t = frame_times(Path(path), _frame_count(Path(path)))
        except Exception:  # noqa: BLE001 - PyAV on upload bytes; an unshown camera without stamps starts with the episode
            t = None
        return float(t[0] - zero) if t is not None and len(t) else 0.0
    shown = [nm for nm, _ in files.values()]
    unshown = [(nm, unshown_entry(nm, by[nm], unshown_why(nm, rig, shown), start_s=start_of(by[nm])))
               for nm in (unused if item["dir"] is not None else [])]
    unshown += [(Path(q).stem, unshown_entry(Path(q).stem, q, unshown_why(Path(q).stem, rig, shown)
                                             if not_rgb(Path(q).stem) else "an infrared, mask or unmatched depth "
                                             "video, not the colour picture the model reads", start_s=start_of(q)))
                for q in item.get("unshown") or []]
    ep = unique_dir(out, item.get("output_name") or episode_name(item["name"]))
    ep.mkdir(parents=True, exist_ok=True)
    with part(parts, "the unshown cameras' clocks"):
        if unshown:
            skip_when_cameras_only()
        for index, (name, entry) in enumerate(unshown):
            if entry is None:
                continue
            path = Path(entry["packed"])
            original = frame_times(path, entry["n_frames"], native=True)
            if original is None:
                continue
            pr = probe(path)
            recorded = frame_times(path, len(pr["pts"]))
            native[f"unshown{index + 1}"] = original
            if recorded is not None:
                unshown[index] = (name, keep_unshown_clock(ep, entry, recorded - (zero if zero is not None else recorded[0]),
                                                           pr["pts"].tolist()))
    set_unshown(extra, unshown)
    # named by its files (the sidecars of a folder of videos), so a read with the cameras alone says which it left
    with part(parts, "the videos' recorded clocks" + (f" ({_and_words(sorted({p.name for p, _ in native.values()}))})"
                                                      if native else "")):
        if native:
            skip_when_cameras_only()
            home = Path(os.path.commonpath([str(p.parent) for p, _ in native.values()]))
            key = lambda p: p.relative_to(home).as_posix()
            clocks = {key(p): a for p, a in native.values()}
            keep_container_clocks(ep, extra, clocks, {v: key(p) for v, (p, _) in native.items()},
                                  {key(p): {"source": str(p.resolve()), "units": None} for p, _ in native.values()})
    add_part_issues(extra, parts)
    return finish_views(ep, files, rig, dataset, extra, prs=prs, real=real, state=state, action=action,
                        descs=descs, signals=signals, depth=depth, state_names=state_names)


# ---------------------------------------------------------------- LeRobot: reading a dataset root

def lerobot_metadata_paths(root: Path) -> set[Path]:
    """Official metadata is reserved only at its format path, leaving recorder notes elsewhere usable."""
    meta = root / "meta"
    return {(meta / name).resolve() for name in
            ("info.json", "stats.json", "tasks.jsonl", "tasks.parquet", "episodes.jsonl", "episodes_stats.jsonl")} \
        | {p.resolve() for p in meta.glob("*annotat*") if p.is_file() and p.suffix in (".parquet", ".jsonl")} \
        | {p.resolve() for p in (meta / "episodes").rglob("*.parquet")}


def metadata_failure(reads: dict, p: Path, reason: str) -> None:
    """A failed metadata read stays named even when other rows or files can still be used."""
    key = rel_posix(p, reads["dir"])
    text = f"{key} could not be fully read: {reason}."
    if text not in reads["missing"]:
        reads["missing"].append(text)
        reads["metadata_issues"].append({"kind": "metadata_unreadable", "text": text})


def read_jsonl(p: Path, reads: dict | None = None) -> list[dict]:
    out = []
    if not p.exists():
        return out
    bad = []
    try:
        text = p.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as error:
        if reads is not None:
            metadata_failure(reads, p, plain_error(error))
        return out
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    out.append(row)
                else:
                    bad.append(n)
            except json.JSONDecodeError:
                bad.append(n)
                continue            # one damaged line never loses the rest of the metadata
    if reads is not None:
        reads["metadata_read"].add(p.resolve())
        if bad:
            lines = _and_words([str(n) for n in bad])
            metadata_failure(reads, p, f"lines {lines} were not JSON objects; valid rows were kept")
    return out


def scalar(v):
    return v[0] if hasattr(v, "__len__") and not isinstance(v, str) else v


def recorded_index(v) -> int:
    """A recorded owner index must be a nonnegative integer; truncation cannot identify an episode or task."""
    if isinstance(v, (list, tuple, np.ndarray)):
        if len(v) != 1:
            raise ValueError(f"index must hold one integer, got {v!r}")
        v = v[0]
    if not isinstance(v, (bool, np.bool_)):
        if isinstance(v, (int, np.integer)) and v >= 0:
            return int(v)
        if isinstance(v, str) and re.fullmatch(r"[0-9]+", v):
            return int(v)
        if isinstance(v, (float, np.floating)) and np.isfinite(v) and v >= 0 and v == int(v):
            return int(v)
    raise ValueError(f"index must be a nonnegative integer, got {v!r}")


def episode_row_fields(root: dict, p: Path, row: dict, eidx: int) -> dict:
    """Keep a known episode owner while rejecting lengths and tasks that are not recorded facts.

    Invalid fields stay attributed claims. A missing valid length leaves sizing to the readable episode
    data and footage, including the recorded window of a packed video.
    """
    length, tasks, bad = None, [], {}
    if row.get("length") is not None:
        try:
            length = recorded_index(row["length"])
            if length == 0:
                raise ValueError("an episode length must be positive")
        except (TypeError, ValueError):
            length = None
            bad["length"] = row["length"]
            metadata_failure(root, p, f"episode {eidx} length is not a positive integer; "
                                     "its original claim is kept and its readable footage determines the window")
    value = row.get("tasks")
    if value is not None:
        values = list(value) if isinstance(value, (list, tuple, np.ndarray)) else [value]
        tasks = [t for t in values if isinstance(t, str) and t.strip()]
        if len(tasks) != len(values):
            bad["tasks"] = value
            metadata_failure(root, p, f"episode {eidx} tasks include values that are not nonempty text; "
                                     "valid task text and the original claims were kept")
    out = {"length": length, "tasks": tasks}
    if bad:
        claims = json.loads(json.dumps({"episode_index": eidx, **bad},
                            default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
        out["metadata_notes"] = {rel_posix(p, root["dir"]): claims}
    return out


def _read_json(p: Path, reads: dict | None = None) -> dict | None:
    try:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        if not isinstance(d, dict):
            raise ValueError("metadata must be a JSON object")
        if reads is not None:
            reads["metadata_read"].add(p.resolve())
        return d
    except (OSError, ValueError, RecursionError) as error:
        if reads is not None and p.exists():
            metadata_failure(reads, p, plain_error(error))
        return None


ANNOT_TEXT_COLS = ("instruction", "language_instruction", "task", "annotation", "prompt", "description")


def annotated_instructions(meta: Path, reads: dict | None = None) -> tuple[dict, str | None]:
    """Admit agreeing owned instruction claims across every supplied annotation table."""
    from prepare.annotations import episode_metadata
    owned, unassigned = episode_metadata(meta, read_jsonl)
    out, sources, conflicts = {}, set(), set()
    if reads is not None:
        reads["episode_metadata"] = owned
        reads["unassigned_metadata"] = unassigned
        for claim in unassigned:
            metadata_failure(reads, Path(claim["source"]), claim["why"])
    from prepare.annotations import owner_fields, owner_sources
    for owner in owned:
        values, malformed = [], False
        files = owner_sources(owned, owner)
        # only an annotation table's instruction columns are read: building every owner's whole claims took 170s
        # for lerobot/droid_1.0.1's first meta/episodes table, none of whose 331 columns this reads
        notes = [path for path in files if "annotat" in Path(path).name]
        texts = owner_fields(owned, owner, ANNOT_TEXT_COLS) if notes else {}
        for path in files:
            if reads is not None:
                reads["metadata_read"].add(Path(path).resolve())
        for path in notes:
            for fields in texts[path]:
                for col in ANNOT_TEXT_COLS:
                    if col not in fields:
                        continue
                    value = scalar(fields[col])
                    if isinstance(value, str) and value.strip():
                        values.append(value.strip())
                        sources.add(rel_posix(path, meta.parent))
                    else:
                        malformed = True
        if len(set(values)) == 1 and not malformed:
            out[owner] = values[0]
        elif values or malformed:
            conflicts.add(owner)
            if reads is not None:
                for path in files:
                    if names_annotation(Path(path).name):
                        metadata_failure(reads, Path(path), f"episode {owner} has competing or malformed "
                                         "instruction claims; all claims are retained without an instruction")
    if reads is not None:
        reads["instruction_conflicts"] = conflicts
    return out, ", ".join(sorted(sources)) or None


def lerobot_depth_flag(feature: dict) -> bool:
    """Whether a LeRobot video feature's info marks it a depth map. LeRobot's depth format writes the flag as
    is_depth_map (CarolinePascal/depth_dataset_video_20260628_201813), and earlier exports as video.is_depth_map, so a
    depth video whose name does not say depth was read as a colour camera. Older conversions keep it under video_info."""
    info = {**(feature.get("video_info") or {}), **(feature.get("info") or {})}
    return bool(info.get("video.is_depth_map") or info.get("is_depth_map"))


def read_root(rdir: Path, rel: str) -> dict:
    """One LeRobot dataset folder, normalised: cameras, frame rate, and one row per episode with its video
    paths (or packed windows), its data file and its task text, plus plain-words notes on what was read and
    what was missing."""
    used, missing = [], []
    reads = {"dir": rdir, "metadata_read": set(), "metadata_issues": [], "missing": missing}
    info = _read_json(rdir / "meta" / "info.json", reads)
    where = f" in {rel}" if rel else ""
    data_v2 = sorted(p for p in (rdir / "data").glob("chunk-*/episode_*.parquet")) if (rdir / "data").is_dir() else []
    data_v3 = sorted(p for p in (rdir / "data").glob("chunk-*/file-*.parquet")) if (rdir / "data").is_dir() else []
    vids_v2 = sorted(p for p in (rdir / "videos").glob("chunk-*/*/episode_*.*") if p.suffix.lower() in VIDEO_EXT) \
        if (rdir / "videos").is_dir() else []
    vids_v3 = sorted(p for p in (rdir / "videos").glob("*/chunk-*/file-*.*") if p.suffix.lower() in VIDEO_EXT) \
        if (rdir / "videos").is_dir() else []
    version = str((info or {}).get("codebase_version") or "")
    if not version:
        version = "v3.0" if (data_v3 or vids_v3) and not (data_v2 or vids_v2) else "v2.1"
    v3 = version.startswith("v3")
    feats = (info or {}).get("features") or {}
    if info is None:
        missing.append(f"No meta/info.json{where}, so the episodes were found from its folders (LeRobot {version[:2]}) and the "
                       "frame rate from its timestamps.")
    else:
        used.append(f"LeRobot {version} metadata{where} (meta/info.json).")
    feats = {k: dict(f) for k, f in feats.items()}
    # an array's shape stated elsewhere in info.json (OpenTouch's export: "tactile": {"key": ..., "shape": [16, 16]})
    def shapes(x):
        if isinstance(x, dict):
            if isinstance(x.get("key"), str) and isinstance(x.get("shape"), list):
                feats.setdefault(x["key"], {}).setdefault("shape", x["shape"])
            for y in x.values():
                shapes(y)
    shapes({k: v for k, v in (info or {}).items() if k != "features"})
    def side(f):
        """The shorter side of an image feature, its channel axis (1, 3 or 4, first or last) left out; 0 when
        unknown."""
        sh = [int(x) for x in (f.get("shape") or [])]
        if len(sh) == 3:
            sh = sh[1:] if sh[0] in (1, 3, 4) else sh[:2] if sh[2] in (1, 3, 4) else sh[:2]
        return min(sh) if len(sh) == 2 else 0
    # an image feature smaller than CAMERA_MIN_PX on a side is a reading, not a camera (the Inspire hand's per-pad
    # pressure images of 3 x 3 to 14 x 8 cells): it is kept as a signal (recorded_signals)
    image_depths = [k for k, f in feats.items() if f.get("dtype") == "image"
                    and sensor_representation(f) in ('depth', 'disparity')]
    image_signals = [k for k, f in feats.items() if f.get("dtype") == "image" and k not in image_depths
                     and (sensor_representation(f) == 'signal' or 0 < side(f) < CAMERA_MIN_PX)]
    is_depth = lambda k, f: lerobot_depth_flag(f) or names_depth(k)
    depth_cams = [k for k, f in feats.items() if f.get("dtype") == "video" and is_depth(k, f)]
    audio = [k for k, f in feats.items() if f.get("dtype") == "audio"]
    cams = [k for k, f in feats.items() if f.get("dtype") == "video" and k not in depth_cams]
    image_cams = [k for k, f in feats.items() if f.get("dtype") == "image" and k not in image_signals and k not in image_depths]
    if not cams:
        on_disk = sorted({p.parent.name for p in vids_v2} if not v3 else {p.parent.parent.name for p in vids_v3})
        if on_disk:
            if feats:
                missing.append(f"meta/info.json{where} lists no video cameras, so the cameras in its videos folder were used.")
            cams = on_disk
    fps = None
    if info and declared_fps(info) is not None:
        try:
            candidate = float(declared_fps(info))
            if isinstance(declared_fps(info), bool) or not np.isfinite(candidate) or candidate <= 0:
                raise ValueError('fps must be finite and positive')
        except (TypeError, ValueError, OverflowError):
            metadata_failure(reads, rdir / 'meta/info.json',
                             'fps is not a finite positive frame rate; readable source clocks determine timing')
        else:
            fps = candidate
    from prepare.annotations import index_issue_text, resolved_labels
    from prepare.lerobot_labels import scoped_index_tables
    task_tables = scoped_index_tables(rdir / "meta", ["task_index"], lambda p: read_jsonl(p, reads)
                               if p.name == "tasks.jsonl" else read_jsonl(p))
    for (column, path), table in task_tables.items():
        if column is not None:
            reads["metadata_read"].add(Path(path).resolve())
        for issue in table["issues"]:
            metadata_failure(reads, Path(path), index_issue_text(column, issue))
    task_labels = resolved_labels(task_tables, "task_index")
    tasks_by_index = {k: v["label"] for k, v in task_labels.items() if v["label"]}
    for path in (rdir / "meta" / "tasks.jsonl", rdir / "meta" / "tasks.parquet"):
        if path.exists() and ("task_index", str(path)) not in task_tables and (None, str(path)) not in task_tables:
            metadata_failure(reads, path, "a recorded task_index is required")
    annotated, annot_src = annotated_instructions(rdir / "meta", reads)
    root = {"dir": str(rdir), "rel": rel, "info": info, "version": version, "v3": v3, "fps": fps,
            "robot_type": (info or {}).get("robot_type"), "features": feats, "cams": cams, "image_cams": image_cams,
            "image_signals": image_signals, "image_depths": image_depths, "depth_cams": depth_cams, "audio": audio,
            "tasks_by_index": tasks_by_index, "annotated": annotated, "annot_src": annot_src,
            "used": used, "missing": missing, "episodes": [], "recordings": [],
            "metadata_read": reads["metadata_read"], "metadata_issues": reads["metadata_issues"],
            "episode_metadata": reads["episode_metadata"], "unassigned_metadata": reads["unassigned_metadata"],
            "instruction_conflicts": reads["instruction_conflicts"]}
    if v3:
        _episodes_v3(root, rdir, data_v3, vids_v3)
    else:
        _episodes_v2(root, rdir, data_v2, vids_v2)
    from prepare.annotations import owner_fields, owner_sources
    for episode in root["episodes"]:
        claims = [fields["tasks"] for path, rows in owner_fields(root["episode_metadata"], episode["eidx"], ("tasks",)).items()
                  if not names_annotation(Path(path).name) for fields in rows if "tasks" in fields]
        if len(claims) > 1:
            tasks = [[t.strip() for t in (x if isinstance(x, list) else [x]) if isinstance(t, str) and t.strip()]
                     for x in claims]
            if any(x != tasks[0] for x in tasks[1:]):
                episode["tasks"] = []
                root["instruction_conflicts"].add(episode["eidx"])
                for path in owner_sources(root["episode_metadata"], episode["eidx"]):
                    metadata_failure(root, Path(path), f"episode {episode['eidx']} has competing tasks; "
                                     "all original claims are retained without an inferred instruction")
    if annotated and root["episodes"]:
        used.append(f"Per-episode instructions{where} from {annot_src}.")
    return root


def chunk_size(info: dict) -> int | None:
    """The episodes per chunk folder a LeRobot info.json gives (chunks_size, 1000 when it gives none), which fills its
    path templates (data_path, video_path); None when it is not a whole number above 0. The browser mirror is
    read.js chunkSize."""
    x = info.get("chunks_size", 1000)
    if isinstance(x, (bool, np.bool_)):
        return None
    try:
        n = int(x)
        # Recorded integers and integer text keep their exact path arithmetic above float precision.
        if not isinstance(x, (int, np.integer, str)) and float(x) != n:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n > 0 else None


def _episodes_v2(root: dict, rdir: Path, data_files: list[Path], vids: list[Path]) -> None:
    info, where = root["info"] or {}, (f" in {root['rel']}" if root["rel"] else "")
    # a chunks_size that cannot fill the path templates leaves the episodes found by their file names, and says so
    chunk = chunk_size(info)
    if chunk is None and (info.get("video_path") or info.get("data_path")):
        root["missing"].append(f"meta/info.json{where} gives chunks_size {info.get('chunks_size')!r}, which is not a "
                               "whole number of episodes, so its path templates were not used and each episode's "
                               "files were found by their names.")
    rows = {}
    episode_file = rdir / "meta" / "episodes.jsonl"
    for n, e in enumerate(read_jsonl(episode_file, root), 1):
        try:
            rows[recorded_index(e["episode_index"])] = e
        except (KeyError, TypeError, ValueError) as error:
            metadata_failure(root, episode_file, f"episode record {n}: {plain_error(error)}; other records were kept")
    data_by = {int(V2_DATA.match(p.name).group(1)): p for p in data_files}
    vid_by: dict[int, dict] = {}
    for p in vids:
        vid_by.setdefault(int(V2_VIDEO.match(p.name).group(1)), {})[p.parent.name] = p
    if rows:
        root["used"].append(f"Episode list{where} from meta/episodes.jsonl ({len(rows)} listed).")
    elif info:
        root["missing"].append(f"No meta/episodes.jsonl{where}, so each uploaded episode file is one episode.")
    idx = sorted(set(rows) | set(data_by) | set(vid_by))
    absent, no_video = [], []
    for e in idx:
        row = rows.get(e, {})
        vids_e = {}
        for key in root["cams"] + root["depth_cams"]:
            p = vid_by.get(e, {}).get(key)
            if p is None and info.get("video_path") and chunk:
                try:
                    cand = rdir / info["video_path"].format(episode_chunk=e // chunk, video_key=key, episode_index=e)
                    p = inside(rdir, cand) if cand.exists() else None
                except (KeyError, IndexError, ValueError):
                    p = None
            if p is not None:
                vids_e[key] = p
        data = data_by.get(e)
        if data is None and info.get("data_path") and chunk:
            try:
                cand = rdir / info["data_path"].format(episode_chunk=e // chunk, episode_index=e)
                data = inside(rdir, cand) if cand.exists() else None
            except (KeyError, IndexError, ValueError):
                data = None
        if not vids_e and not (root["image_cams"] and data):
            if data is not None:
                no_video.append(data)
            elif e in rows:
                absent.append(e)
            continue
        fields = episode_row_fields(root, episode_file, row, e)
        audio_e = {}
        for key in root.get("audio") or ():
            try:
                cand = rdir / info.get("audio_path", LEROBOT_V2_AUDIO).format(
                    episode_chunk=e // (chunk or 1000), audio_key=key, episode_index=e)
                p = inside(rdir, cand) if cand.exists() else None
            except (KeyError, IndexError, ValueError):
                p = None
            if p is not None:
                audio_e[key] = (p, 0.0, None)
        root["episodes"].append({"eidx": e, **fields, "data": data, "videos": vids_e,
                                 **({"audio": audio_e} if audio_e else {})})
    absent_note(root, absent)
    no_video_note(root, rdir, no_video)


def absent_note(root: dict, absent: list[int]) -> None:
    """The episodes the metadata lists with neither a video nor a data file uploaded, named in the report by the names
    their episodes would have had (plan_lerobot), as no_video_note names those with data and no video. They had been
    counted among the files used, so which episodes were missing was never said."""
    if not absent:
        return
    where = f" in {root['rel']}" if root["rel"] else ""
    prefix = f"{root['rel']}/" if root["rel"] else ""
    names = [f"{prefix}{e:06d}" for e in sorted(absent)]
    shown = ", ".join(names[:20]) + (f" and {len(names) - 20} more" if len(names) > 20 else "")
    root["missing"].append(f"{len(names)} episode{'s' if len(names) != 1 else ''}{where} listed in the metadata "
                           f"{'have' if len(names) != 1 else 'has'} no uploaded video or data file ({shown}), so "
                           f"{'they were' if len(names) != 1 else 'it was'} not labelled; the uploaded episodes were.")


def no_video_note(root: dict, rdir: Path, data_files: list[Path]) -> None:
    """The episodes of a LeRobot dataset with a data file but no video, named by their data files in the report: an
    episode is shown and labelled beside its footage, so these cannot be yet, and had been dropped without a word."""
    if not data_files:
        return
    where = f" in {root['rel']}" if root["rel"] else ""
    names = sorted({rel_posix(p, rdir) for p in data_files})
    shown = ", ".join(names[:20]) + (f" and {len(names) - 20} more" if len(names) > 20 else "")
    root["missing"].append(f"{len(data_files)} episode{'s' if len(data_files) != 1 else ''}{where} "
                           f"{'have' if len(data_files) != 1 else 'has'} a data file but no video ({shown}); an "
                           "episode is shown and labelled beside its video, so "
                           f"{'they were' if len(data_files) != 1 else 'it was'} not labelled.")


PACKED_UNALIGNED = "its packed videos could not be lined up with this episode's frames"


def _episode_list_columns(p: Path) -> list[str] | None:
    """The columns of a v3 meta/episodes table that the episode list reads: all but the per-episode statistics
    (stats/...), which are most of the table (310 of lerobot/droid_1.0.1's 331 columns) and which annotations reads
    itself. None (every column) when the schema does not read, so the whole read names the error as before."""
    import pyarrow.parquet as pq
    try:
        names = pq.read_schema(p).names
    except Exception:  # noqa: BLE001 - the read that follows names it
        return None
    return [c for c in names if not c.startswith("stats/")]


def _episodes_v3(root: dict, rdir: Path, data_files: list[Path], vids: list[Path]) -> None:
    import pandas as pd
    info, where = root["info"] or {}, (f" in {root['rel']}" if root["rel"] else "")
    parts = sorted((rdir / "meta" / "episodes").glob("chunk-*/*.parquet")) if (rdir / "meta" / "episodes").is_dir() else []
    eps = []
    for p in parts:
        try:
            with allow_quiet(quiet_allowance(p.stat().st_size)):     # one native read of the whole file
                rows = pd.read_parquet(p, columns=_episode_list_columns(p)).to_dict("records")
            root["metadata_read"].add(p.resolve())
        except Exception as error:  # noqa: BLE001 - pyarrow on upload bytes raises many types; named by metadata_failure
            metadata_failure(root, p, plain_error(error))
            continue
        for n, row in enumerate(rows, 1):
            try:
                recorded_index(row["episode_index"])
                eps.append((row, p))
            except (KeyError, TypeError, ValueError) as error:
                metadata_failure(root, p, f"episode row {n}: {plain_error(error)}; other rows were kept")
    if eps:
        root["used"].append(f"Episode list{where} from meta/episodes ({len(eps)} listed).")
        rel_tpl = info.get("video_path", "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4")
        data_tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
        skipped, no_video, unlocated = [], [], {}
        for e, p in sorted(eps, key=lambda r: recorded_index(r[0]["episode_index"])):
            eidx = int(scalar(e["episode_index"]))
            vids_e, unplaced = {}, {}
            for key in root["cams"] + root["depth_cams"]:
                try:
                    mp4 = inside(rdir, rdir / rel_tpl.format(video_key=key, chunk_index=int(scalar(e[f"videos/{key}/chunk_index"])),
                                                             file_index=int(scalar(e[f"videos/{key}/file_index"]))))
                except (KeyError, ValueError) as error:
                    # the camera stays named on the episode with this reason (convert_lerobot's unplaced)
                    unplaced[key] = ("its place in meta/episodes could not be read ("
                                     + (f"no {error.args[0]}" if isinstance(error, KeyError) else plain_error(error))
                                     + ")")
                    continue
                if mp4.exists():
                    vids_e[key] = (mp4, float(scalar(e[f"videos/{key}/from_timestamp"])), float(scalar(e[f"videos/{key}/to_timestamp"])))
            data = None
            try:
                dp = inside(rdir, rdir / data_tpl.format(chunk_index=int(scalar(e["data/chunk_index"])),
                                                         file_index=int(scalar(e["data/file_index"]))))
                data = dp if dp.exists() else None
            except (KeyError, ValueError) as error:
                why = f"no {error.args[0]}" if isinstance(error, KeyError) else plain_error(error)
                unlocated.setdefault(p, []).append((eidx, why))
            if not vids_e:
                if data is not None:
                    no_video.append(data)
                else:
                    skipped.append(eidx)
                continue
            fields = episode_row_fields(root, p, e, eidx)
            audio_e = {}
            for key in root.get("audio") or ():
                try:
                    a = inside(rdir, rdir / info.get("audio_path", LEROBOT_V3_AUDIO).format(
                        audio_key=key, chunk_index=int(scalar(e[f"audio/{key}/chunk_index"])),
                        file_index=int(scalar(e[f"audio/{key}/file_index"]))))
                    if a.exists():
                        audio_e[key] = (a, float(scalar(e[f"audio/{key}/from_timestamp"])),
                                        float(scalar(e[f"audio/{key}/to_timestamp"])))
                except (KeyError, ValueError, TypeError):
                    pass             # the signal is named as not read, with why (lerobot_audio)
            root["episodes"].append({"eidx": eidx, **fields, "data": data, "videos": vids_e,
                                     **({"unplaced": unplaced} if unplaced else {}),
                                     **({"audio": audio_e} if audio_e else {})})
        for p, bad in unlocated.items():
            # an episode whose data file cannot be located is read from its video alone; the metadata says why
            shown = ", ".join(f"episode {i} ({why})" for i, why in bad[:20]) + (
                f" and {len(bad) - 20} more" if len(bad) > 20 else "")
            metadata_failure(root, p, f"the data file of {shown} could not be located")
        absent_note(root, skipped)
        no_video_note(root, rdir, sorted(set(no_video)))
        return
    # no episode metadata: recover episodes from the data files, accepted only on an exact frame-count match
    root["missing"].append(f"No meta/episodes{where}, which says where each episode sits in the packed videos.")
    by_key: dict[str, list[Path]] = {}
    for p in vids:
        by_key.setdefault(p.parent.parent.name, []).append(p)
    keys = [k for k in root["cams"] if k in by_key] or sorted(by_key)
    if not keys:
        return
    order = lambda p: (int(CHUNK.match(p.parent.name).group(1)), int(V3_VIDEO.match(p.name).group(1)))
    for k in keys:
        by_key[k].sort(key=order)
    lengths, tasks_of, data_of, fps_ts = {}, {}, {}, []
    for dp in data_files:
        try:
            import pyarrow.parquet as pq
            have = pq.ParquetFile(dp).schema_arrow.names
            with allow_quiet(quiet_allowance(Path(dp).stat().st_size)):
                df = pd.read_parquet(dp, columns=[c for c in ("episode_index", "frame_index", "timestamp",
                                                              "task_index") if c in have])
        except Exception as error:  # noqa: BLE001 - pyarrow on upload bytes raises many types; named below
            # its episodes cannot be found without it: the data file is named with why, the others are still read
            metadata_failure(root, dp, f"{plain_error(error)}; its episodes could not be found")
            continue
        if "episode_index" not in df.columns:
            continue
        for e, g in df.groupby("episode_index"):
            try:
                eidx = recorded_index(e)
            except ValueError as error:
                metadata_failure(root, dp, f"episode_index: {plain_error(error)}; its footage stays a recording")
                continue
            lengths[eidx] = len(g)
            data_of[eidx] = dp
            if "task_index" in g.columns:
                try:
                    tasks_of[eidx] = constant_index_task(g["task_index"], root["tasks_by_index"])
                except ValueError as error:
                    metadata_failure(root, dp, f"task_index: {plain_error(error)}; no task was inferred")
            if "timestamp" in g.columns and len(g) > 2:
                fps_ts.append(measured_fps(np.sort(g["timestamp"].to_numpy(dtype=np.float64))))
    if declared_fps(root) is None and fps_ts:
        root["fps"] = float(np.median([x for x in fps_ts if x]))
    fps = declared_fps(root)
    places = {k: _place_episodes(by_key[k], sorted(lengths.items())) for k in keys} if lengths else {}
    # an episode is kept with the cameras whose packed videos place it frame for frame; a camera that does not place it
    # is listed on the episode with the reason (convert_lerobot), never the reason to drop the episode
    placed = sorted(set().union(*[set(p) for p in places.values()])) if places else []
    if placed and fps:
        part = 0
        for eidx in placed:
            have = [k for k in keys if eidx in places[k]]
            vids_e = {k: (places[k][eidx][0], places[k][eidx][1] / fps, (places[k][eidx][1] + lengths[eidx]) / fps)
                      for k in have}
            part += len(have) < len(keys)
            root["episodes"].append({"eidx": eidx, "length": lengths[eidx], "tasks": tasks_of.get(eidx, []),
                                     "data": data_of.get(eidx), "videos": vids_e,
                                     "unplaced": {k: PACKED_UNALIGNED for k in keys if k not in have}})
        root["used"].append(f"{len(placed)} episodes{where} found in the data files and matched to the packed videos "
                            "frame for frame" + (f"; {part} of them by only some of the cameras, and each lists the "
                                                 "cameras that could not be lined up." if part else "."))
        return
    # no certain placement: each packed video of the scene camera is one recording; another camera joins it only
    # when its file has the same name and the same number of frames (otherwise its footage is not the same time)
    root["missing"].append(f"The episodes{where} could not be matched to the packed videos exactly, so each packed video "
                           "was labelled as one recording.")
    vm, _ = assign_views(keys, "teleop_arms")
    lead = vm.get("exo") or keys[0]
    counts = {}
    dropped, joined = set(), set()
    for p in by_key[lead]:
        files, unaligned = {lead: p}, {}
        for k in keys:
            if k == lead:
                continue
            q = next((x for x in by_key[k] if x.parent.name == p.parent.name and x.name == p.name), None)
            if q is not None:
                a = counts.setdefault(p, _frame_count(p))
                b = counts.setdefault(q, _frame_count(q))
                if abs(a - b) <= 2:
                    files[k] = q
                    joined.add(q)
                    continue
                unaligned[k] = f"its packed file has {b} frames and the {lead} file {a}, so the two cannot be lined up"
            else:
                unaligned[k] = f"it has no packed file of the same name as the {lead} file"
            dropped.add(k)
        # the data file packed under the same name, read when it holds one row per frame (convert_recording)
        dp = rdir / "data" / p.parent.name / (p.stem + ".parquet")
        root["recordings"].append({"name": p.relative_to(rdir).with_suffix("").as_posix(), "files": files,
                                   "unaligned": unaligned, "data": dp if dp.exists() else None})
    # a camera's packed file that joins no scene recording is footage all the same: it is a recording of its own,
    # never dropped because the episode list that would place it is missing or damaged
    for k in keys:
        if k == lead:
            continue
        for q in by_key[k]:
            if q not in joined:
                root["recordings"].append({"name": q.relative_to(rdir).with_suffix("").as_posix(), "files": {k: q},
                                           "unaligned": {}, "data": None})
    if dropped:
        root["missing"].append(f"The {', '.join(sorted(dropped))} videos{where} are packed differently from the {lead} "
                               "videos and, without the episode list, cannot be lined up with them in time, so each "
                               "of their packed files was labelled as a recording of its own.")


def _place_episodes(files: list[Path], lengths: list[tuple[int, int]]) -> dict:
    """{episode_index: (file, first_frame)} for the data's episodes inside one camera's packed files (in file
    order), or {} when the placement is not certain. LeRobot v3 never splits an episode across files, so every
    file boundary (the stream's start and end included) that falls inside the run of consecutive episodes must
    fall exactly on an episode boundary, and at least two must. An offset is accepted only when exactly one does; the data
    may hold episodes outside the uploaded videos and the videos episodes outside the data."""
    counts = [_frame_count(p) for p in files]
    bounds = [int(b) for b in np.cumsum([0] + counts)]
    total = bounds[-1]
    idx = [e for e, _ in lengths]
    runs, cur = [], []
    for e in idx:
        if cur and e == cur[-1] + 1:
            cur.append(e)
        else:
            if cur:
                runs.append(cur)
            cur = [e]
    if cur:
        runs.append(cur)
    n_of = dict(lengths)
    best = {}
    for run in runs:
        cum = [int(c) for c in np.cumsum([0] + [n_of[e] for e in run])]
        cset, span = set(cum), cum[-1]
        ok = []
        for o in sorted({b - c for b in bounds for c in cum}):
            inside = [b for b in bounds if o <= b <= o + span]
            if len(inside) < 2:            # one boundary pins nothing: any episode edge could sit on it
                continue
            if all((b - o) in cset for b in inside):
                ok.append(o)
        if len(ok) != 1:
            continue
        o = ok[0]
        out = {}
        for e, c in zip(run, cum[:-1]):
            a, z = o + c, o + c + n_of[e]
            if a < 0 or z > total:
                continue
            fi = max(k for k in range(len(files)) if bounds[k] <= a)
            if z > bounds[fi + 1]:
                continue                   # an episode across a file boundary is not placed; the others are
            out[e] = (files[fi], a - bounds[fi])
        if len(out) > len(best):
            best = out
    return best


def plan_lerobot(det: dict, root: Path) -> tuple[list[dict], list[str], list[str], list[dict]]:
    """Items for every episode of every dataset root, and the used / missing notes."""
    roots_dirs = [Path(r) for r in det["roots"]]
    base = Path(root)
    if len(roots_dirs) > 1:
        import os
        base = Path(os.path.commonpath([str(r) for r in roots_dirs]))
    items, used, missing, roots = [], [], [], []
    if len(roots_dirs) > 1:
        used.append(f"A collection of {len(roots_dirs)} LeRobot datasets, one per folder; each was read on its own.")
    for rdir in roots_dirs:
        rel = rdir.relative_to(base).as_posix() if len(roots_dirs) > 1 and rdir != base else ""
        r = read_root(rdir, rel)
        roots.append(r)
        used += r["used"]
        missing += r["missing"]
        prefix = (r["rel"] + "/") if r["rel"] else ""
        for e in r["episodes"]:
            fps = declared_fps(r)
            secs = e["length"] / fps if e.get("length") and fps else None
            if secs is None and e["videos"]:
                v = next(iter(e["videos"].values()))
                secs = (v[2] - v[1]) if isinstance(v, tuple) else _safe_duration(v)
            items.append({"kind": "lerobot", "name": f"{prefix}{e['eidx']:06d}", "root": r, "row": e, "seconds": secs})
        for rec in r["recordings"]:
            items.append({"kind": "recording", "name": prefix + rec["name"], "root": r, "files": rec["files"],
                          "unaligned": rec.get("unaligned") or {}, "data": rec.get("data"),
                          "seconds": max((_safe_duration(p) or 0) for p in rec["files"].values()) or None})
    return items, used, missing, roots


def _safe_duration(p: Path) -> float | None:
    try:
        return _duration(p)
    except Exception:  # noqa: BLE001 - PyAV on upload bytes; a length unknown here is measured on conversion
        return None


# ---------------------------------------------------------------- LeRobot: converting one episode

class TableSourceError(ValueError):
    """The source parquet footer or schema cannot be opened."""


def _read_episode_table(path: Path, eidx: int, columns: list[str] | None, exclude=()):
    """The episode's rows of a LeRobot data file, in frame order: the named columns, or every column but exclude."""
    import pandas as pd
    import pyarrow.parquet as pq
    import pyarrow as pa
    try:
        source = pq.ParquetFile(path)
        have = source.schema_arrow.names
    except (pa.ArrowException, OSError) as error:
        raise TableSourceError(plain_error(error)) from error
    cols = [c for c in have if c not in exclude] if columns is None else [c for c in columns if c in have]
    groups, damage = [], []
    for group in range(source.num_row_groups):
        try:
            decoded = source.read_row_group(group, columns=cols or None)
        except (pa.ArrowException, OSError) as error:
            # The unit of damage is one column of one row group: read the group's columns one by one, so a damaged
            # optional column (a state vector) costs that column alone, never the cameras and frame ownership
            # beside it. Only a group none of whose columns decode is lost whole.
            wanted, arrays, lost = cols or have, {}, []
            for column in wanted:
                try:
                    arrays[column] = source.read_row_group(group, columns=[column]).column(0)
                except (pa.ArrowException, OSError):
                    lost.append(column)
            if not arrays:
                damage.append({'row_group': group, 'source': str(path), 'error_type': type(error).__name__,
                               'what': plain_error(error)})
                continue
            rows = len(next(iter(arrays.values())))
            decoded = pa.table([arrays[c] if c in arrays else pa.nulls(rows, type=source.schema_arrow.field(c).type)
                                for c in wanted], names=wanted)
            damage.append({'row_group': group, 'source': str(path), 'error_type': type(error).__name__,
                           'what': plain_error(error), 'columns': lost})
        groups.append(decoded)
    metadata_damage = []
    table = pa.concat_tables(groups) if groups else None
    if table is not None:
        metadata = table.schema.metadata or {}
        if b'pandas' in metadata:
            try:
                json.loads(metadata[b'pandas'])
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                # These optional formatting hints do not own Arrow's typed rows or episode boundaries.
                metadata_damage.append({'source': str(path), 'error_type': type(error).__name__,
                                        'what': plain_error(error)})
                table = table.replace_schema_metadata({k: v for k, v in metadata.items() if k != b'pandas'})
    # Conversion to pandas is outside the source decoder boundary; programming errors remain visible.
    with pd.option_context("future.infer_string", False):
        df = table.to_pandas() if table is not None else pd.DataFrame(columns=cols)
    if table is not None:
        for field, column in zip(table.schema, table.columns):
            if column.null_count and (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                # Missing publisher text remains a null claim, regardless of pandas string formatting hints.
                df[field.name] = df[field.name].astype(object).where(df[field.name].notna(), None)
    df.attrs['argus_row_group_damage'] = damage
    df.attrs['argus_metadata_damage'] = metadata_damage
    if "episode_index" in df.columns:
        df = df[df["episode_index"] == eidx]
    if "frame_index" in df.columns:
        df = df.sort_values("frame_index")
    return df


def constant_index_task(values, labels) -> list[str]:
    """Only one valid recorded code across every row can supply the existing episode task fallback."""
    indices = {recorded_index(x) for x in values}
    if len(indices) == 1:
        text = labels.get(next(iter(indices)))
        if text:
            return [text]
    return []


# info.json members that describe the dataset's files rather than any episode, and each video feature's encoder
# settings. A depth video's calibration (depth_unit, video.depth_min, video.depth_max, video.shift, video.use_log) is
# not encoding: it says how stored values map to distance, so it stays evidence the prompt does not carry.
LEROBOT_INFO_BOOKKEEPING = ('total_episodes', 'total_frames', 'total_tasks', 'total_chunks', 'total_videos',
                            'data_files_size_in_mb', 'video_files_size_in_mb', 'splits')
LEROBOT_VIDEO_ENCODING = ('video.codec', 'video.is_depth_map', 'is_depth_map', 'has_audio', 'video.height',
                          'video.width', 'video.pix_fmt', 'video.fps', 'video.channels', 'video.g', 'video.crf',
                          'video.preset', 'video.fast_decode', 'video.video_backend', 'video.extra_options')
LEROBOT_EPISODE_KEYS = ('episode_index', 'tasks', 'length', 'dataset_from_index', 'dataset_to_index')
LEROBOT_VIDEO_SPAN = ('chunk_index', 'file_index', 'from_timestamp', 'to_timestamp')


def json_token(key) -> str:
    return str(key).replace('~', '~0').replace('/', '~1')


def lerobot_episode_bookkeeping(key, features) -> bool:
    """A LeRobot per-episode metadata column the prepared episode already holds: its index, task text and length, the
    data and video spans it was cut by, or a summary statistic of a declared feature (stats/<feature>/<statistic>)."""
    key = str(key)
    if key in LEROBOT_EPISODE_KEYS or key.startswith(('data/', 'meta/episodes/')):
        return True
    if key.startswith('videos/'):
        return key.rsplit('/', 1)[-1] in LEROBOT_VIDEO_SPAN
    if key.startswith('stats/') and key.count('/') >= 2:
        return key[len('stats/'):].rsplit('/', 1)[0] in features
    return False


# LeRobot itself writes these fields into an episode's metadata row; the uploader never chose them. stats are the
# per-episode statistics of every recorded column (stats/<column>/min, max, mean, std, count, q01 to q99 in a v3
# meta/episodes row, one nested stats object in a v2.1 episodes_stats.jsonl row), and the recorded signals section
# already gives each column's range and values. The rest say where the episode's rows and frames sit in the storage
# files. Dropping them from the prompt notes keeps a long row from pushing the uploader's own fields (tasks, tags,
# success flags, custom columns) past ANNOTATION_MAX_CHARS. context.json keeps every row whole in recorded_metadata.
LEROBOT_DERIVED_FIELD = re.compile(r"stats(/.*)?|dataset_(from|to)_index|(data|meta/episodes)/(chunk|file)_index"
                                   r"|videos/.+/((chunk|file)_index|(from|to)_timestamp)")
# Dataset totals in meta/info.json are the same in every episode's request and describe none of them.
LEROBOT_DATASET_TOTALS = frozenset({"total_episodes", "total_frames", "total_tasks", "total_chunks", "total_videos",
                                    "data_files_size_in_mb", "video_files_size_in_mb", "splits"})


def lerobot_note_claims(value, info: bool):
    """One recorded metadata source as the prompt notes show it: without LeRobot's own derived fields, and without a
    row left holding nothing but its episode_index."""
    if info:
        if not isinstance(value, dict):
            return value
        return {k: v for k, v in value.items() if k not in LEROBOT_DATASET_TOTALS} or None
    if not isinstance(value, list):
        return value
    kept = []
    for claim in value:
        fields = claim.get("fields") if isinstance(claim, dict) else None
        if not isinstance(fields, dict):
            kept.append(claim)
            continue
        own = {k: v for k, v in fields.items() if not LEROBOT_DERIVED_FIELD.fullmatch(str(k))}
        if set(own) - {"episode_index"}:
            kept.append({**claim, "fields": own})
    return kept or None


def lerobot_metadata(ctx, root):
    """Keep only matching owned rows, plus explicitly unassigned source claims and dataset calibration."""
    from prepare.annotations import original
    owner = ctx.get("episode_index")
    recorded = {path: original(rows) for path, rows in root.get("episode_metadata", {}).get(owner, {}).items()}
    if root.get("info") is not None:
        recorded[str(Path(root["dir"]) / "meta" / "info.json")] = original(root["info"])
    unassigned = original(root.get("unassigned_metadata", []))
    if not recorded and not unassigned:
        return
    ctx["recorded_metadata"] = recorded
    from label.source_eligibility import mark_json, unrepresented_json
    represented = ctx.setdefault('represented_source_members', {})
    info_path = str(Path(root['dir']) / 'meta' / 'info.json')
    info = root.get('info') or {}
    for key in ('codebase_version', FPS_KEY, 'robot_type', 'data_path', 'video_path', 'chunks_size'):
        if key in info:
            mark_json(represented, info_path, '/' + key)
    for key in LEROBOT_INFO_BOOKKEEPING:
        if key in info:
            mark_json(represented, info_path, '/' + key)
    features = info.get('features') or {}
    for feature, descriptor in features.items():
        if not isinstance(descriptor, dict):
            continue
        token = json_token(feature)
        for key in ('dtype', 'shape', 'names', FPS_KEY):
            if key in descriptor:
                mark_json(represented, info_path, '/features/' + token + '/' + key)
        # LeRobot writes a video's encoder settings under 'info'; older conversions (lerobot/droid_100) under
        # 'video_info'. Either is encoding, never evidence about the episode.
        for where in ('info', 'video_info'):
            details = descriptor.get(where) or {}
            for key in LEROBOT_VIDEO_ENCODING:
                if key in details:
                    mark_json(represented, info_path, '/features/' + token + '/' + where + '/' + json_token(key))
    # LeRobot's own per-episode rows (meta/episodes.jsonl, episodes_stats.jsonl, v3's meta/episodes parquet) hold the
    # task text the instruction is read from, the row and video spans the reader cuts the episode by, and summary
    # statistics of declared columns that reach the prompt as rows; none of it is evidence beyond the prepared episode.
    for path, claims in recorded.items():
        if path == info_path or not isinstance(claims, list):
            continue
        for number, claim in enumerate(claims):
            if not isinstance(claim, dict) or not isinstance(claim.get('fields'), dict):
                continue
            for key in ('source', 'row'):
                mark_json(represented, path, f'/{number}/{key}')
            for key, value in claim['fields'].items():
                pointer = f'/{number}/fields/{json_token(key)}'
                if lerobot_episode_bookkeeping(key, features):
                    mark_json(represented, path, pointer)
                elif key == 'stats' and isinstance(value, dict):
                    for feature in value:
                        if feature in features:
                            mark_json(represented, path, pointer + '/' + json_token(feature))
    if unassigned:
        ctx["unassigned_metadata"] = unassigned
        for claim in unassigned:
            add_issue(ctx, "metadata_unreadable", f"{claim['source']} retains an unassigned metadata claim: {claim['why']}.",
                      source=str(claim['source']))
    previous = ctx.get("uploader_notes", ctx.get("uploader_annotation"))
    prompt_recorded = {}
    for path, value in recorded.items():
        selected = unrepresented_json(value, represented.get('json', {}).get(path, []))
        if selected is not None:
            selected = lerobot_note_claims(selected, info=path == info_path)
        if selected is not None:
            prompt_recorded[path] = selected
    notes = {**({"previous recorded notes": previous} if previous else {}),
             **({"recorded episode metadata": prompt_recorded} if prompt_recorded else {})}
    if unassigned:
        notes["unassigned dataset metadata claims"] = unassigned
    if notes:
        set_uploader_notes(ctx, notes)
    if len(json.dumps(notes, ensure_ascii=False)) > ANNOTATION_MAX_CHARS:
        add_issue(ctx, "metadata_limit", "Recorded episode metadata exceeds the prompt note limit; complete original "
                  "claims and source paths remain in the episode context and uploader notes.")


def lerobot_annotations(ctx, root, df, data_path, *, image_clock=False):
    """Attach recorded codes without changing state, signals or camera clocks.

    Image rows share the native timestamp origin used by their writer. Video rows map by their recorded
    frame_index only when each index identifies a frame of this episode. Raw times and source claims stay intact.
    """
    lerobot_metadata(ctx, root)
    from prepare.lerobot_labels import episode_index_table, own_indices, retain_metadata, scoped_index_tables
    retain_metadata(ctx, root, df, data_path)
    if df is None or not len(df):
        return
    from prepare.annotations import (BOOKKEEPING_COLUMNS, annotation_spans, language_spans, original, owner_fields,
                                      resolved_labels)
    tables = scoped_index_tables(Path(root["dir"]) / "meta", df.columns, read_jsonl)
    failures = {path: original(table) for (column, path), table in tables.items() if column is None}
    owned = {column for column, _ in tables if column is not None}
    columns = [c for c in df.columns if c not in BOOKKEEPING_COLUMNS and (c in owned or c.endswith("_index"))]
    strings = [c for c in df.columns if c not in BOOKKEEPING_COLUMNS and c not in columns
               and (c in ANNOT_TEXT_COLS or any(isinstance(v, str) for v in df[c]))]
    # a text column is task text only when its name says so, by the words an MCAP text or step topic is read by
    # (names_text: language_instruction, task, subtask; a step, as a whole word, so timestep is not one); any other
    # recorded text (HABIT's robot1.action_source, "teleop" or "policy") is uploader metadata, kept with its rows in
    # the notes and never a claim about the task
    text_columns = [c for c in strings if c in ANNOT_TEXT_COLS or names_text(c) or {"step", "steps"} & set(tokens(c))]
    other_text = [c for c in strings if c not in text_columns]
    columns += strings
    language = []
    complete_language = True
    for column in text_columns:
        if column not in ANNOT_TEXT_COLS:
            continue
        values = df[column].tolist()
        valid = [v.strip() for v in values if isinstance(v, str) and v.strip()]
        complete_language &= len(valid) == len(values) and len(set(valid)) == 1
        language.extend(valid)
    owner = ctx.get("episode_index")
    if owner in root.get("instruction_conflicts", set()):
        ctx.pop("instruction", None)
        ctx.pop("instruction_note", None)
    elif language and complete_language and len(set(language)) == 1 and not (
            root.get("annotated", {}).get(owner) or any(
                isinstance(task, str) and task.strip()
                for rows in owner_fields(root.get("episode_metadata", {}), owner, ("tasks",)).values() for fields in rows
                for task in (fields.get("tasks") if isinstance(fields.get("tasks"), list)
                             else [fields.get("tasks")]))):
        ctx["instruction"] = language[0]
        ctx["instruction_note"] = "This instruction is constant recorded frame language in the episode data."
    if language and (not complete_language or len(set(language)) > 1):
        add_issue(ctx, "metadata_unreadable", f"{data_path} has changing, incomplete or competing frame language; "
                  "original text rows are retained as attributed annotations, without an inferred instruction.",
                  source=str(data_path))
    if not columns and not failures:
        return
    for path, table in failures.items():
        key = rel_posix(path, root["dir"])
        for issue in table["issues"]:
            add_issue(ctx, "metadata_unreadable", f"{key} could not be fully read: {issue['why']}.", source=str(path))
    times = df["timestamp"].tolist() if "timestamp" in df else None
    frames = df["frame_index"].tolist() if "frame_index" in df else None
    fps = episode_fps(ctx, default=None)[0] or declared_fps(root)
    n = ctx.get("n_state_frames")
    mapped = None
    offset, image_scale = None, 1.0
    if image_clock and times is not None:
        scale, error = declared_clock_unit((root.get("features") or {}).get("timestamp") or {})
        image_scale = scale if scale is not None else 1.0
        try:
            if error is None:
                offset = -float(times[0]) * image_scale
                if not np.isfinite(offset):
                    offset = None
        except (TypeError, ValueError, OverflowError):
            pass                        # no offset: each step is named below as having incomplete timing
    elif frames is not None and fps and n:
        try:
            indices = [recorded_index(x) for x in frames]
            if len(set(indices)) == len(indices) and all(x < n for x in indices):
                mapped = [x / fps for x in indices]
        except (TypeError, ValueError):
            pass                        # no mapping: each step is named below as having incomplete timing
    spans, unresolved, table_notes, recorded_text = [], [], {}, []
    for column in columns:
        selected = {key: table for key, table in tables.items() if key[0] == column}
        sources = [path for _, path in selected]
        source = sources[0] if len(sources) == 1 else str(data_path)
        labels = resolved_labels(selected, column)
        if column in strings:
            steps, missing = language_spans(df[column].tolist(), times, str(data_path), column, frame_indices=frames)
        else:
            steps, missing = annotation_spans(df[column].tolist(), times, labels, source, column, frame_indices=frames)
        for step in steps:
            step["data_source"] = str(data_path)
            for key in ("t0", "t1"):
                if key not in step:
                    continue
                step["raw_" + key] = step[key]
                if offset is not None:
                    step[key] = step[key] * image_scale + offset
                    step["clock_offset_s"] = offset
                    step["clock_scale_to_seconds"] = image_scale
                    step["clock_mapping"] = "native row timestamps in declared units, relative to the image writer's first row"
                elif mapped is not None:
                    row = step["row_start"] if key == "t0" else step["row_end"] + 1
                    step[key] = mapped[row]
                    step["clock_mapping"] = "recorded frame_index / fps on this episode's video frames"
                else:
                    del step[key]
                    step["timing_reason"] = "the recorded row clock has no established mapping to the camera clock"
            if step.get("timing_reason") and step["timing_reason"] != "no measured end boundary on the recorded clock":
                add_issue(ctx, "metadata_unreadable", f"{column} in {data_path} retains an annotation with incomplete "
                          f"timing: {step['timing_reason']}.", source=str(data_path))
        for claim in missing:
            claim["data_source"] = str(data_path)
        if missing:
            unavailable, invalid = False, False
            for claim in missing:
                try:
                    no_mapping = column not in strings and recorded_index(claim["value"]) not in labels
                except (TypeError, ValueError):
                    no_mapping = False
                unavailable |= no_mapping
                invalid |= not no_mapping
            for kind, present in (("metadata_limit", unavailable), ("metadata_unreadable", invalid)):
                if present:
                    add_issue(ctx, kind, f"{column} in {data_path} has unresolved recorded annotation codes; "
                              "all original rows and table claims are retained as uploader notes.", source=str(data_path))
        (recorded_text if column in other_text else spans).extend(steps)
        unresolved.extend(missing)
        for (_, path), table in selected.items():
            root["metadata_read"].add(Path(path).resolve())
            if Path(path).suffix == ".jsonl":
                read_jsonl(Path(path), root)
            # the episode keeps the indices its frames point to (DROID 1.0.1's tasks.jsonl has 49,607 rows, kept
            # whole twice in each episode's context before), and the whole table stays at its source path
            table_notes.setdefault(path, {})[column] = episode_index_table(table, own_indices(df, column))
            if table["issues"]:
                add_issue(ctx, "metadata_unreadable", f"{path} has unresolved {column} table claims; the rows this "
                          "episode's frames point to are retained as uploader notes, and the whole table stays "
                          "at its source path.", source=str(path))
    # a column that holds one text over the whole episode (task_index read through tasks.jsonl, a constant language
    # column) is a claim about the whole episode, never a step of it (label/task_claims.py): the instruction when the
    # episode has none, else a second claim beside it; its recorded span, with its source and rows, stays under
    # annotation_task_claims
    from label.task_claims import claims as task_claims
    read = task_claims({"instruction": ctx.get("instruction"), "annotation_subtasks": spans, "n_state_frames": len(df)})
    whole = [step for step in spans
             if (step.get("column"), step.get("source") if step.get("column") else None) in read["held"]]
    if whole:
        spans = [step for step in spans if step not in whole]
        ctx["annotation_task_claims"] = ctx.get("annotation_task_claims", []) + whole
        if read["instruction_from"] == "claim":
            ctx["instruction"] = read["instruction"]
    ctx["annotation_subtasks"] = ctx.get("annotation_subtasks", []) + spans
    ctx["annotation_unresolved"] = unresolved
    ctx["annotation_tables"] = table_notes
    if failures:
        ctx["annotation_table_failures"] = failures
    previous = ctx.get("uploader_notes", ctx.get("uploader_annotation"))
    # Preserve the row clock while naming each source once. Repeated equal codes are fully represented by
    # their value and inclusive row range; the complete table claims are retained once under their source.
    shown, missing = {}, {}
    for step in spans:
        shown.setdefault(step["column"], []).append({k: v for k, v in step.items()
            if k not in ("values", "claims", "data_source", "source", "column")})
    for claim in unresolved:
        missing.setdefault(claim["column"], []).append({k: v for k, v in claim.items()
            if k not in ("claims", "data_source", "source", "column")})
    notes = {**({"previous recorded notes": previous} if previous else {}),
             "recorded annotation data source": str(data_path), "recorded annotation tables": table_notes,
             "recorded annotation spans": shown, "unresolved recorded annotation rows": missing}
    if recorded_text:
        other = {}
        for step in recorded_text:
            other.setdefault(step["column"], []).append({k: v for k, v in step.items()
                if k not in ("values", "claims", "data_source", "source", "column")})
        notes["recorded text columns that do not name the task"] = other
    if failures:
        notes["unreadable annotation table sources"] = failures
    set_uploader_notes(ctx, notes)
    if len(json.dumps(notes, ensure_ascii=False)) > ANNOTATION_MAX_CHARS:
        add_issue(ctx, "metadata_limit", f"{Path(data_path).name} and its recorded metadata exceed the prompt note limit; "
                  "complete original rows and source claims remain in the episode context and uploader notes.",
                  source=str(data_path))
    retain_metadata(ctx, root, df, data_path)


def _cells_rows(col) -> tuple[np.ndarray | None, int]:
    """(a column as (rows, values), how many of its cells could not be read). Each cell is flattened, a list of lists
    (a 16 x 16 pressure map, which parquet gives as an array of arrays) in its own order; the width is the size most
    cells have, and a cell that is empty, not numbers or of another size is a row of NaN, never a reason to drop the
    column (the 2026-10-03 audit found a glove dropped for one None cell in a hundred). None when no cell holds
    numbers (a text column)."""
    flat, sizes = [], {}
    for x in col.to_numpy():
        try:
            v = np.asarray(_nested(x), dtype=np.float64).reshape(-1)
        except (TypeError, ValueError, OverflowError):  # not numbers: a row of NaN, counted as unreadable below
            v = None
        if v is not None and v.size == 0:
            v = None
        flat.append(v)
        if v is not None:
            sizes[v.size] = sizes.get(v.size, 0) + 1
    if not sizes:
        return None, len(flat)
    w = max(sizes, key=lambda k: (sizes[k], k))
    a = np.full((len(flat), w), np.nan, dtype=np.float32 if w > SIGNAL_MAX_VALUES else np.float64)
    bad = 0
    for i, v in enumerate(flat):
        if v is not None and v.size == w:
            a[i] = v
        else:
            bad += 1
    return a, bad


def _cells(col) -> np.ndarray | None:
    """A column as (rows, values) (_cells_rows), a cell it cannot read a row of NaN; None for a text column."""
    return _cells_rows(col)[0]


def convert_lerobot_item(item: dict, rig: str, out: Path, dataset: str) -> dict:
    """A LeRobot episode read by the generic reading below, with the notes its dataset's metadata holds on it.
    Returns its context."""
    ctx = convert_lerobot(item, rig, out, dataset)
    notes = item["row"].get("metadata_notes")
    if notes:
        previous = ctx.get("uploader_notes", ctx.get("uploader_annotation"))
        retained = previous if isinstance(previous, dict) else ({"recorded notes": previous} if previous else {})
        set_uploader_notes(ctx, {**retained, **notes}, files=True)
        ctx.setdefault("source", {}).setdefault("note_files", []).extend(notes)
        write_atomic(out / ctx["episode_id"] / "context.json", ctx, indent=1, default=str)
    return ctx



OBSERVATION_MOTION = re.compile(r"(^|[./])(joint_pos(itions?)?|qpos|robot_state|state|pose|ee_pose|eef_pose|gripper"
                                r"(_position|_pos|_width|_opening)?)($|[./])", re.I)


def missing_lerobot_state(df) -> StateNote:
    """Why observation.state cannot supply the state. Other recorded observation motion stays a signal, so absence
    of that one field never claims that the recording contains no state at all. Commands do not count as state."""
    motion = [str(c) for c in df if str(c).startswith("observation.") and OBSERVATION_MOTION.search(str(c))
              and not names_action(str(c)) and _cells(df[c]) is not None]
    if motion:
        return StateNote("Labelled from the video: the dataset records " + ", ".join(motion)
                         + ", but no usable observation.state in the layout our checks read.", "layout")
    return StateNote("Labelled from the video: the dataset's observation.state holds no numbers."
                     if "observation.state" in df else
                     "Labelled from the video: the dataset records no observation.state.", "not_recorded")


def split_lerobot_columns(df, features, prefix):
    """Join complete explicitly sided arm and scalar gripper columns in the existing seven value layout."""
    columns = [str(c) for c in df if str(c).startswith(prefix + ".")
               and re.search(r"_(arm|gripper)$", str(c))]
    if not columns:
        return None, [], [], None
    expected = {f"{prefix}.{side}_{part}" for side in ("left", "right") for part in ("arm", "gripper")}
    if set(columns) - expected:
        return None, [], [], "Split state names an unknown actor; every original column stays a signal."
    arrays, used, groups = [], [], []
    for side in ("left", "right"):
        arm, gripper = f"{prefix}.{side}_arm", f"{prefix}.{side}_gripper"
        if arm not in columns and gripper not in columns:
            continue
        if arm not in columns or gripper not in columns:
            return None, [], [], "Split state has an incomplete arm and gripper group; every original column stays a signal."
        values, opening = _cells(df[arm]), _cells(df[gripper])
        if values is None or opening is None or values.shape[1] != 6 or opening.shape[1] != 1:
            return None, [], [], "Split state does not have six arm values and one scalar gripper per group; " \
                                  "every original column stays a signal without supported arm checks."
        arm_names, grip_names = (features.get(arm) or {}).get("names"), (features.get(gripper) or {}).get("names")
        named_arm, named_grip = value_names(arm_names, 6), value_names(grip_names, 1)
        if (arm_names is not None and named_arm is None) or (grip_names is not None and named_grip is None):
            return None, [], [], "Split state declares incomplete value names; every original column stays a signal."
        if named_grip and not named_arm:
            return None, [], [], "Split state names only part of its values; every original column stays a signal."
        names = named_arm + (named_grip or [gripper]) if named_arm else None
        groups.append((arm, names, 7))
        arrays.extend([values, opening])
        used.extend([arm, gripper])
    if any(names for _, names, _ in groups) and not all(names for _, names, _ in groups):
        return None, [], [], "Split state names only some arm groups; every original column stays a signal."
    return np.concatenate(arrays, axis=1), used, groups, None


def archive_lerobot_state(ep: Path, ctx: dict, df, data_path) -> None:
    """Keep unsupported native state arrays for published preparation without enabling motion checks."""
    if ctx.get("state_kind") != "none" or df is None or "observation.state" not in df:
        return
    arrays = {}
    for column, key in [("observation.state", "state"), ("action", "action")]:
        if column not in df:
            continue
        try:
            rows = [np.asarray(value) for value in df[column]]
            if rows and len({(row.shape, str(row.dtype)) for row in rows}) == 1 and rows[0].dtype.kind in "buif":
                arrays[key] = np.stack(rows)
        except (TypeError, ValueError) as error:
            # its rows are not one numeric array, so the column is not retained, and the episode says so
            add_issue(ctx, "part_unreadable", f"The {column} column could not be retained as one array "
                      f"({type(error).__name__}); the episode keeps its cameras without it.", source=str(data_path))
            write_atomic(ep / "context.json", ctx, indent=1, default=str)
            continue
    if "state" in arrays:
        np.savez(ep / "state.npz", **arrays)
        ctx["recorded_state_archive"] = {"file": "state.npz", "source_column": "observation.state",
                                          "source": str(data_path), "shape": list(arrays["state"].shape),
                                          "row_count": len(df), "dtype": str(arrays["state"].dtype),
                                          "meaning": "Unsupported native rows retained without an inferred layout or camera alignment."}
        write_atomic(ep / "context.json", ctx, indent=1, default=str)


def lerobot_image_depth(ep, ctx, root, df, signals, *, anchor_times=None, image_anchor=False,
                        anchor_rows=None, clock_zero_s=0.):
    """Stream declared scalar rasters losslessly; keep missing rows and uncertain RGB pairing explicit."""
    keys = root.get('image_depths') or []
    if df is None or not keys:
        return signals
    ep.mkdir(parents=True, exist_ok=True)
    fps = float(episode_fps(ctx, default=None)[0] or declared_fps(root) or 30.)
    n = int(ctx['n_state_frames'])
    ta = np.asarray(anchor_times, dtype=float) if anchor_times is not None else np.arange(n) / fps
    native, recorded, clock_metadata, unit_error, _ = lerobot_image_clock(df, root, fps)
    recorded = recorded - clock_zero_s
    shown, clock_note = presentation_clock(recorded, declared_fps(root))
    if unit_error:
        add_issue(ctx, 'clock_units_unresolved', f'timestamp: {unit_error}; depth rows have no measured event timing.',
                  signal='timestamp')
    # Original native clocks belong to the complete owned table, not to a sparse depth stream.
    clock_file = ep / (ctx.get('recorded_container_times') or {}).get('file', 'recorded_container_times.npz')
    clocks, mapping, metadata = {}, {}, {}
    if clock_file.exists():
        with np.load(clock_file) as stored:
            clocks = {key: stored[key] for key in stored.files}
        declaration = ctx.get('recorded_container_times') or {}
        mapping = dict(declaration.get('cameras') or {})
        metadata = dict(declaration.get('clocks') or {})
    if native is not None:
        clocks['timestamp'] = native
        metadata['timestamp'] = {'source': 'parquet timestamp column', **clock_metadata}
    if 'frame_index' in df:
        clocks['frame_index'] = df['frame_index'].to_numpy()
        metadata['frame_index'] = {'source': 'parquet frame_index column', 'role': 'bookkeeping'}
    if clocks:
        keep_container_clocks(ep, ctx, clocks, mapping, metadata)
    entries = json.loads((ep / 'depth.json').read_text()) if (ep / 'depth.json').exists() else {}
    times = {}
    if (ep / 'depth_times.npz').exists():
        with np.load(ep / 'depth_times.npz') as stored:
            times = {key: stored[key] for key in stored.files}
    presentation = {}
    if ctx.get('depth_presentation_times'):
        with np.load(ep / ctx['depth_presentation_times']) as stored:
            presentation = {key: stored[key] for key in stored.files}
    at = None if image_anchor else frame_rows(df, n)
    frame_rows_ = np.arange(len(df)) if at is None else at
    if anchor_rows is not None:
        # Recovery identifies original source positions explicitly. No remaining table row borrows an anchor.
        frame_rows_ = np.full(len(df), -1, dtype=np.int64)
        for anchor_row, source_row in enumerate(anchor_rows):
            if 0 <= source_row < len(df):
                frame_rows_[source_row] = anchor_row
    for key in keys:
        descriptor = root['features'].get(key) or {}
        representation = sensor_representation(descriptor)
        scale = depth_scale_metadata(descriptor) if representation == 'depth' else None
        if key not in df:
            add_issue(ctx, 'depth_not_read', f'The declared depth image column {key} is absent from this episode.', camera=key)
            continue
        streams, fallback, fallback_bytes, exceeded, missing = {}, [None] * len(df), 0, False, 0
        fallback_types = set()
        budget = max(0, SIGNAL_EPISODE_BYTES - signals.bytes - signals.native_table_bytes)
        for row, cell in enumerate(df[key].to_numpy()):
            value = _image_value(cell)
            if value is None:
                missing += 1
                continue
            if value.ndim == 3 and value.shape[-1] == 1:
                value = value[..., 0]
            scalar = value.ndim == 2 and (value.dtype == np.uint8 or
                     value.dtype.kind in 'iuf' and value.dtype.itemsize in (2, 4, 8))
            if not scalar:
                fallback_types.add((value.shape, value.dtype.str))
                size = value.nbytes + 8
                if not exceeded and fallback_bytes + size <= budget:
                    fallback[row] = value
                    fallback_bytes += size
                else:
                    exceeded = True
                    fallback = [None] * len(df)
                continue
            signature = (value.shape, value.dtype.str)
            if signature not in streams:
                view = available_depth_view('depth_stream1', entries | {item['view']: {} for item in streams.values()})
                streams[signature] = {'view': view, 'writer': DepthWriter(ep / f'{view}.mkv'), 'rows': []}
            stream = streams[signature]
            # Matroska packets use millisecond ticks. Transport row order separately from native measurement time.
            stream['writer'].add(row / 1000., value, scale)
            stream['rows'].append(row)
        if missing:
            bad_cells_issue(signals, key, missing, len(df), 'missing or undecodable depth images')
        if exceeded:
            for shape, dtype in fallback_types:
                signals.native_table_fields.append({'name': key, 'metadata': dict(descriptor),
                    'source_shape': list(shape), 'source_row_count': len(df), 'dtype': str(np.dtype(dtype)),
                    'bookkeeping': False, 'reason': 'typed source retention limit; source rasters exceed the available budget'})
            signals.issues.append({'kind': 'native_retention_limit', 'signal': key,
                'what': 'Multichannel source images exceeded the typed retention budget; original values are not claimed as retained.'})
        elif any(value is not None for value in fallback):
            _retain_table_native(signals, key, fallback, {**descriptor,
                'representation_note': 'This raster has no supported scalar distance encoding; native values remain uncalibrated evidence.'})
        if not streams:
            if not exceeded and not any(value is not None for value in fallback):
                add_issue(ctx, 'depth_not_read', f'No numeric raster of {key} could be decoded.', camera=key)
            continue
        for (shape, dtype), stream in streams.items():
            writer, rows, view = stream['writer'], np.asarray(stream['rows'], dtype=np.int64), stream['view']
            writer.close()
            packets = probe_depth(writer.out)['pts']
            if len(packets) != len(rows):
                raise ValueError(f'{key}: encoded depth packets do not match owned source rows')
            entry, clock = depth_entry(ep, view, writer.out, recorded[rows], ta, packets, scale, key)
            # Exact table presence overrides nearest-time filling: a missing source row has no neighbouring reading.
            km = np.full(n, -1, dtype=np.int64)
            placed = frame_rows_[rows]
            valid = (placed >= 0) & (placed < n)
            km[placed[valid]] = np.flatnonzero(valid)
            np.save(ep / entry['kmap'], km)
            row_file = ep / f'{view}_source_rows.npy'
            np.save(row_file, rows)
            entry.update(kind=representation, paired_camera=None, source_key=key,
                source_dtype=str(np.dtype(dtype)), source_shape=list(shape), source_descriptor=descriptor,
                source_units=descriptor.get('units', descriptor.get('unit')), source_row_count=len(df),
                source_row_map_file=str(row_file.resolve()), width=shape[1], height=shape[0], pix_fmt='gray16le',
                encoding_clock='millisecond transport row ordinals, not measured source timestamps')
            if representation == 'depth' and scale is None:
                entry['calibration_note'] = 'No consistent supported metric scale is established; values remain stored readings.'
            if writer.storage:
                entry['storage'] = writer.storage
            entries[view] = entry
            times.update(clock)
            mapping[view] = 'timestamp' if native is not None else 'frame_index'
            ctx.setdefault('depth_camera_clock', {})[view] = {'method': 'owned table row placement',
                'what': 'Depth presence follows owned table rows and frame indices. Native table clocks are retained; '
                        'measured RGB synchronization and pixel registration are unverified.'}
            if clock_note:
                presentation[f'depth_{view}'] = shown[rows]
                ctx['depth_camera_clock'][view]['source_clock_note'] = clock_note
            depth_gap_issues(ctx, key, km, ta)
    write_depth(ep, ctx, entries, times)
    if presentation:
        ctx['depth_presentation_times'] = 'depth_presentation_times.npz'
        np.savez(ep / ctx['depth_presentation_times'], **presentation)
    if clocks:
        keep_container_clocks(ep, ctx, clocks, mapping, metadata)
    return signals


def lerobot_recorded_signals(ep, ctx, root, df, used, n, *, anchor_times=None, row=None):
    signals = recorded_signals(df, set(used) | set(root.get('image_depths') or []), n, root['features'])
    fps = float(episode_fps(ctx, times=anchor_times, default=None)[0] or declared_fps(root) or 30.)
    write_audio(ep, lerobot_audio(signals, root, row or {}, n, fps, anchor_times=anchor_times))
    return lerobot_image_depth(ep, ctx, root, df, signals, anchor_times=anchor_times)


# where LeRobot keeps each audio feature's file when info.json gives no audio_path (huggingface/lerobot#2824)
LEROBOT_V2_AUDIO = "audio/chunk-{episode_chunk:03d}/{audio_key}/episode_{episode_index:06d}.m4a"
LEROBOT_V3_AUDIO = "audio/{audio_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.m4a"


def audio_loudness(path: Path, start_s: float, edges: np.ndarray) -> tuple[np.ndarray, float]:
    """((len(edges) - 1, 2) root mean square and peak, sample rate) of an audio file's samples in each window
    [edges[i], edges[i + 1]) of its own clock, from start_s on: the per-message loudness the MCAP reader keeps for a
    contact microphone (read_mcap's "samples"), here one window per video frame. Every channel counts; integer samples
    are scaled to fractions of full scale. A window with no sample is NaN. Decoding streams frame by frame from a seek
    before start_s, so a packed file of many episodes is not read whole."""
    import av
    m = len(edges) - 1
    sq, cnt, peak = np.zeros(m), np.zeros(m), np.full(m, np.nan)
    with av.open(str(path)) as c:
        if not c.streams.audio:
            raise ValueError("it holds no audio stream")
        s = c.streams.audio[0]
        rate = float(s.rate or s.codec_context.sample_rate or 0)
        if rate <= 0:
            raise ValueError("it states no sample rate")
        if start_s > 1.0 and s.time_base:
            c.seek(max(0, int((start_s - 1.0) / float(s.time_base))), stream=s, any_frame=False, backward=True)
        for fr in c.decode(s):
            if fr.pts is None or fr.time is None:
                continue
            if fr.time > edges[-1]:
                break
            x = fr.to_ndarray()
            if fr.format.is_planar:
                x = x.reshape(len(fr.layout.channels), -1)
            else:
                x = x.reshape(-1, len(fr.layout.channels)).T
            if x.dtype.kind in "iu":
                full = float(2 ** (8 * x.dtype.itemsize - 1))
                x = (x.astype(np.float64) - (full if x.dtype.kind == "u" else 0.0)) / full
            x = x.astype(np.float64)
            t = fr.time + np.arange(x.shape[1]) / rate
            i = np.searchsorted(edges, t, side="right") - 1
            ok = (i >= 0) & (i < m)
            if not ok.any():
                continue
            i, x = i[ok], x[:, ok]
            np.add.at(sq, i, (x ** 2).sum(axis=0))
            np.add.at(cnt, i, x.shape[0])
            frame_peak = np.abs(x).max(axis=0)
            np.fmax.at(peak, i, frame_peak)
    out = np.full((m, 2), np.nan)
    has = cnt > 0
    out[has, 0] = np.sqrt(sq[has] / cnt[has])
    out[has, 1] = peak[has]
    return out, rate


AUDIO_JSON = "audio.json"


def write_audio(ep: Path, entries: dict) -> None:
    """audio.json ({signal name: {"key", "path", "offset_s", "sample_rate"}}): each microphone's file and where the
    episode clock's 0 falls in it, file time = offset_s + episode time (before context.json clock_zero_s), which
    board/clips.py cuts the board's sound from. An episode with no sound keeps no audio.json from an earlier run."""
    p = Path(ep) / AUDIO_JSON
    if not entries:
        p.unlink(missing_ok=True)
        return
    Path(ep).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(entries, indent=1))


def lerobot_audio(out: Signals, root: dict, row: dict, n: int, fps: float, *, anchor_times=None) -> dict:
    """Each LeRobot audio feature (dtype audio, huggingface/lerobot#2824) as a signal of its loudness on the episode's
    frames, root mean square and peak per frame, marked {"kind": "samples", "sample_rate"} as the MCAP reader marks a
    contact microphone, so the board shows it as that sound's lane. The episode's audio is at from_timestamp (its
    place in a packed v3 file) plus the feature's start_time_s (the audio LeRobot records before the episode's first
    frame) plus the frame's time on the episode clock. Audio that is not uploaded or does not decode is named in
    left_out with why, never dropped without a word. Returns each kept microphone's write_audio entry."""
    keys = root.get("audio") or []
    if not keys or not n:
        return {}
    clips = {}
    t = np.asarray(anchor_times, dtype=np.float64) if anchor_times is not None and len(anchor_times) == n \
        else np.arange(n) / fps
    edges = np.append(t, t[-1] + (float(np.median(np.diff(t))) if n > 1 else 1.0 / fps))
    for key in keys:
        src = (row.get("audio") or {}).get(key)
        if src is None:
            out.left_out.append((key, "its audio file for this episode is not in the upload"))
            continue
        path, base, _ = src
        info = (root["features"].get(key) or {}).get("info") or {}
        try:
            lead = float(info.get("start_time_s") or 0.0)
            a, rate = audio_loudness(Path(path), base + lead, edges + base + lead)
        except Exception as error:  # noqa: BLE001 - PyAV on upload bytes raises many types; named in left_out
            out.left_out.append((key, f"its audio file could not be decoded ({plain_error(error)})"))
            continue
        if not np.isfinite(a).any():
            out.left_out.append((key, "its audio file holds no sound in this episode's time"))
            continue
        kept = out.add(key, a, names=["root mean square", "peak"], origin=Path(path).name,
                       source=f"LeRobot audio file {Path(path).resolve().relative_to(Path(root['dir']).resolve()).as_posix()}")
        out.meta[kept].update({"kind": "samples", "sample_rate": rate})
        clips[kept] = {"key": key, "path": str(Path(path).resolve()), "offset_s": base + lead, "sample_rate": rate}
    return clips


_PACKED_OWNERSHIP_LOCK = threading.RLock()
# {id(root): (root, its packed groups, its ownership maps)} for the last few dataset roots read, newest last. The maps
# live here and not on root, so reading an episode leaves the item it was given unchanged and a child reader passes no
# copy of the shared root back (read_episode). Each entry holds its root, so no id is reused while it is kept.
_PACKED_STATE: collections.OrderedDict = collections.OrderedDict()
_PACKED_STATE_KEPT = 4


def packed_cfr_clock(facts: dict, fps: float) -> bool:
    """Prove a complete CFR clock allowing only the container's integral tick quantization."""
    memo = facts.setdefault('_packed_windows', {})
    key = ('cfr', fps)
    if key not in memo:
        pts = np.asarray(facts['pts'])
        tick = float(facts['time_base'])
        expected = np.arange(len(pts), dtype=np.float64) / fps
        actual = pts.astype(np.float64) * tick
        memo[key] = bool(len(pts) and pts[0] == 0 and np.all(np.diff(pts) > 0) and
                         np.all(np.abs(actual - expected) <= tick + 4 * np.spacing(np.maximum(expected, 1))))
    return memo[key]


def canonical_packed_row(root: dict, row: dict, fps: float | None) -> tuple[dict, dict]:
    """Reconcile publisher count ownership once, then query each camera's exact encoded clock.

    A complete encoded cadence or a shared zero origin establishes contiguous episode queries from counts.
    Sibling cameras resolve those same queries independently, including gaps outside the owned episode.
    """
    if not fps or not np.isfinite(fps) or fps <= 0:
        return row, {}
    # Workers share root. Publish only complete group and ownership maps, including empty negative results.
    with _PACKED_OWNERSHIP_LOCK:
        return _canonical_packed_row(root, row, fps)


def _canonical_packed_row(root, row, fps):
    import av
    from collections import Counter
    state = _PACKED_STATE.get(id(root))
    if state is None or state[0] is not root:
        groups = {}
        for episode in root['episodes']:
            for camera, source in episode.get('videos', {}).items():
                if isinstance(source, tuple):
                    groups.setdefault((Path(source[0]), camera), []).append((episode, source))
        state = _PACKED_STATE[id(root)] = (root, groups, {})
        while len(_PACKED_STATE) > _PACKED_STATE_KEPT:
            _PACKED_STATE.popitem(last=False)
    _PACKED_STATE.move_to_end(id(root))
    _, packed_groups, cache = state
    proven = {}
    for camera, source in row['videos'].items():
        if not isinstance(source, tuple):
            continue
        path, base, stop = source
        path = Path(path)
        try:
            stat = path.stat()
            version = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
            key = (str(path.resolve()), version, camera, fps)
            if key not in cache:
                facts = _packed_video_probe(str(path.resolve()), version)
                owned = {}
                entries = sorted(packed_groups.get((path, camera), []), key=lambda entry: entry[1][1])
                dense = packed_cfr_clock(facts, fps)
                shared_zero = (bool(entries) and bool(len(facts['pts'])) and facts['pts'][0] == 0
                               and entries[0][1][1] == 0)
                if dense or shared_zero:
                    capacity = len(facts['pts']) if dense else int(np.ceil(
                        float(facts['pts'][-1] * facts['time_base']) * fps)) + 1
                    counts = Counter(episode['eidx'] for episode, _ in entries)
                    cursor, previous_stop = None, None
                    for episode, (_, start, end) in entries:
                        length = episode.get('length')
                        if (counts[episode['eidx']] != 1 or type(length) is not int or not 0 < length <= capacity
                                or not np.isfinite([start, end]).all() or end <= start):
                            cursor, previous_stop = None, None
                            continue
                        error = 1e-6 + 4 * max(abs(np.spacing(start)), abs(np.spacing(end)))
                        if abs((end - start) - length / fps) > error:
                            cursor, previous_stop = None, None
                            continue
                        contiguous = previous_stop is not None and abs(start - previous_stop) <= 4 * max(
                            abs(np.spacing(start)), abs(np.spacing(previous_stop)))
                        if not contiguous:
                            # Choose a unique nearest CFR picture, rather than flooring a rounded timestamp.
                            position = start * fps
                            candidates = (int(np.floor(position)), int(np.ceil(position)))
                            distances = [abs(position - candidate) for candidate in candidates]
                            if candidates[0] != candidates[1] and abs(distances[0] - distances[1]) <= 8 * abs(np.spacing(position)):
                                cursor, previous_stop = None, None
                                continue
                            cursor = candidates[int(distances[1] < distances[0])]
                        first, last = cursor, cursor + length
                        if first < 0 or last > capacity:
                            cursor, previous_stop = None, None
                            continue
                        owned[episode['eidx']] = (first, last)
                        cursor, previous_stop = last, end
                cache[key] = owned
            bounds = cache[key].get(row['eidx'])
        except (OSError, ValueError, av.error.FFmpegError):
            continue  # The conversion boundary reports a camera's own opening failure.
        if bounds is not None:
            proven[camera] = bounds
    videos, corrected, queries = dict(row['videos']), {}, {}
    for camera, source in row['videos'].items():
        if not isinstance(source, tuple):
            continue
        path, base, stop = source
        bounds = proven.get(camera)
        if bounds is None:
            matches = [value for other, value in proven.items()
                       if np.allclose([base, stop], row['videos'][other][1:], rtol=0, atol=1e-6)]
            if not matches or any(value != matches[0] for value in matches):
                continue
            bounds = matches[0]
        first, last = bounds
        videos[camera] = (path, first / fps, last / fps)
        queries[camera] = {'origin_s': first / fps, 'count': last - first}
        if (base, stop) != (first / fps, last / fps):
            corrected[camera] = {'from_timestamp': base, 'to_timestamp': stop,
                'first_frame': first, 'frame_count': last - first,
                'basis': 'publisher episode counts anchored to the encoded clock; nearest encoded PTS per camera'}
    return ({**row, 'videos': videos, '_packed_queries': queries} if queries else row), corrected


def convert_lerobot(item: dict, rig: str, out: Path, dataset: str, hold_back=(), *, native_adapter=None) -> dict:
    """hold_back: columns an adapter keeps out of the prompt (a publisher's own labels, kept to score against)."""
    r, row = item["root"], item["row"]
    eidx = row["eidx"]
    feats = r["features"]
    ep = out / (item.get("output_name") or episode_name(item["name"]))
    notes = []
    parts: list = []              # damage to the episode's optional parts (part), recorded on it
    df, table_damage, table_metadata_damage = None, [], []
    if row.get("data") is not None:
        try:
            # Both storage representations participate in the same camera policy.
            df = _read_episode_table(row["data"], eidx, None)
            table_damage = df.attrs.get('argus_row_group_damage', [])
            table_metadata_damage = df.attrs.get('argus_metadata_damage', [])
            if not len(df):
                df = None
        except Exception as error:  # noqa: BLE001 - the table is optional; named in notes
            # the table is an optional part: the episode is labelled from its video, whatever the table raised
            notes.append("Labelled from the video: the episode's data file could not be opened"
                         + ("" if isinstance(error, TableSourceError) else f" ({type(error).__name__}: {error})") + ".")
            df = None
    fps = declared_fps(r)
    from prepare.lerobot_labels import publisher_columns
    hold_back = set(hold_back) | publisher_columns(df.columns if df is not None else [])
    if fps is None and df is not None and "timestamp" in df.columns and len(df) > 2:
        fps = measured_fps(np.sort(df["timestamp"].to_numpy(dtype=np.float64)))
    row, packed_ownership = canonical_packed_row(r, row, fps)
    # every row as it is, NaN where a cell cannot be read; a frame with no reading is filled or the state is left a
    # signal (state_on_frames), never dropped for one NaN frame
    state = action = state_names = None
    state_columns, action_columns, state_groups, split_note = [], [], [], None
    value_roles, role_sources = [], []
    with part(parts, "the recorded state and action columns") as reading:
        skip_when_cameras_only()
        state = _cells(df["observation.state"]) if df is not None and "observation.state" in df.columns else None
        action = _cells(df["action"]) if df is not None and "action" in df.columns else None
        # a value the dataset's own validity column marks invalid is no reading, whatever number the cell holds
        state = recorded_validity(df, "observation.state", state)
        action = recorded_validity(df, "action", action)
        if df is not None and rig == "teleop_arms":
            if state is None:
                state, state_columns, state_groups, split_note = split_lerobot_columns(df, feats, "observation.state")
            if action is None:
                action, action_columns, _, _ = split_lerobot_columns(df, feats, "action")
        state_names = [name for _, names, _ in state_groups for name in names] \
            if state_groups and all(names for _, names, _ in state_groups) else state_value_names(feats, state)
        value_roles, role_sources = recorded_value_roles(feats, state_names, state_columns)
    if reading.failed is not None:
        state = action = state_names = None
        state_columns, action_columns, state_groups, split_note = [], [], [], None
        value_roles, role_sources = [], []
    tasks = list(row.get("tasks") or [])
    task_column = "coarse_task_index" if df is not None and "coarse_task_index" in df else "task_index"
    if not tasks and df is not None and task_column in df.columns and len(df):
        try:
            tasks = constant_index_task(df[task_column], r["tasks_by_index"])
        except Exception as error:  # noqa: BLE001 - named by metadata_failure
            metadata_failure(r, row["data"], f"{task_column}: {plain_error(error)}; no task was inferred")
    annotated = r["annotated"].get(eidx)
    extra = {"task_label": tasks or [item["name"]], "episode_index": eidx, "robot_type": r["robot_type"],
             "source": {"format": f"lerobot {r['version']}", "episode_index": eidx, "dataset_folder": r["rel"] or None}}
    extra["_parts"] = parts       # recorded on the episode by finish_lerobot
    if packed_ownership:
        extra['source']['packed_video_ownership'] = packed_ownership
    for damage in table_damage:
        if damage.get('columns') is not None:
            add_issue(extra, 'table_row_group_unreadable',
                      f"{Path(damage['source']).name} row group {damage['row_group']}: the columns "
                      f"{', '.join(damage['columns'])} could not be decoded ({damage['error_type']}: {damage['what']}) "
                      "and are missing there; the group's other columns were kept.")
            continue
        add_issue(extra, 'table_row_group_unreadable',
                  f"{Path(damage['source']).name} row group {damage['row_group']} could not be decoded "
                  f"({damage['error_type']}: {damage['what']}); other readable row groups remain available.")
    for damage in table_metadata_damage:
        add_issue(extra, 'table_metadata_unreadable',
                  f"{Path(damage['source']).name} has unreadable optional pandas formatting metadata "
                  f"({damage['error_type']}: {damage['what']}); typed Arrow rows and their recorded ownership were retained.")
    if any(value_roles):
        extra.update(state_value_roles=value_roles, state_value_role_sources=role_sources)
    if state_groups:
        record_state_groups(extra, state_groups)
        extra["source"]["state_columns"] = state_columns
        extra["source"]["action_columns"] = action_columns
        extra["state_layout_note"] = ("Named arm vectors and scalar grippers use the existing seven value arm "
                                      "layout in left then right order. Units and physical calibration were not inferred.")
    if annotated:
        # the coarse task stays the task label; the per-episode annotation is the goal (label/episode.py states both)
        extra["instruction"] = annotated
    elif tasks and eidx not in r.get("instruction_conflicts", set()):
        extra["instruction"] = "; ".join(t.strip() for t in tasks if t.strip())
        extra["instruction_note"] = "This instruction is the episode's task text in the dataset's LeRobot metadata."

    video_cams = [k for k in r["cams"] if k in row["videos"]]
    if r["image_cams"] and df is not None:
        return _convert_image_episode({**item, "row": row}, rig, ep, dataset, df, fps or 30.0, state, action, extra, notes,
                                      state_columns=state_columns, action_columns=action_columns,
                                      state_names=state_names, split_note=split_note, hold_back=hold_back, native_adapter=native_adapter)
    import av
    readable, rejected = {}, {}
    for key in video_cams:
        source = row['videos'][key]
        try:
            facts = (packed_video_window(Path(source[0]), source[1], source[2], fps=fps,
                        query=row.get('_packed_queries', {}).get(key)) if isinstance(source, tuple)
                     else probe(Path(source)))
            if not len(facts['pts']):
                raise ValueError('no video packet covers the owned episode window')
            source_path = Path(source[0]) if isinstance(source, tuple) else Path(source)
            if not has_readable_owned_picture(source_path, facts):
                raise ValueError('no undamaged picture could be decoded inside the owned episode window')
        except (ValueError, OSError, av.error.FFmpegError) as error:
            rejected[key] = error if isinstance(error, PackedOwnershipError) else plain_error(error)
        else:
            readable[key] = facts
    note_broken_cameras(extra, rejected, bool(readable))
    vmap, unused = pick_cameras(list(readable), rig, list(feats) or video_cams)
    unshown_keys = list(unused)
    descs = colour_depth_views(r, row, vmap)
    # a camera the metadata lists whose video is not in the upload for this episode (an adapter downloads only the
    # cameras it uses) is unused too, with that reason, and one whose packed video could not be placed on this episode
    # says why (_episodes_v3). Data Review's upload page names the same cameras on its card (read.js inspectLeRobot,
    # missingCams), finding each camera's video as _episodes_v2 does
    unplaced = row.get("unplaced") or {}
    unused = unused + [f"{k} ({unplaced.get(k) or 'no video of it for this episode is in the upload'})"
                       for k in r["cams"] if k not in video_cams]
    for k in unplaced:
        add_issue(extra, "camera_not_aligned", f"The camera {k} is not shown: {unplaced[k]}.", camera=k)
    if r["image_cams"]:
        unused = unused + [f"{k} (images in the data file)" for k in r["image_cams"]]
    extra["source"]["unused_cameras"] = unused
    kind, note, proof = "none", None, None
    with part(parts, "the recorded state's layout") as layout:
        skip_when_cameras_only()
        state_issues = []
        kind, note, state, action, proof = lerobot_physical_state(
            state, action, rig, state_names, value_roles, feats, state_columns, action_columns, native_adapter,
            state_issues, root=r)
        add_state_issues(extra, state_issues)
    if layout.failed is not None:
        state = action = None
    if proof is not None:
        extra["state_contract"] = proof
    if state is not None and kind != "none" and not state_groups:
        record_state_identity(extra, "observation.state", (proof or {}).get("names") if (proof or {}).get("absent_joints")
            else state_value_names(feats, state), state.shape[1], state_arm_width({"state_kind": kind,
                                                                                  "state_contract": proof}))
    note = StateNote(note, "layout") if note else None
    note = mark_unread_state(extra, note, kind, state, rig, state_columns, state_names, value_roles)
    if state is None and rig != "ego_head":
        # no observation.state, or one with no numbers, is a state not recorded; a data file that did not come is
        # one that could not be read
        note = missing_lerobot_state(df) if df is not None else StateNote(note, "not_recorded") if note else None
        if split_note:
            note = StateNote(split_note, "layout")
        if row.get("data") is None:
            note = StateNote("Labelled from the video: no data file came with this episode.", "unreadable")
        if notes:
            note = None                  # the read failure already says why, in notes
    from label import episode as me
    packed = all(isinstance(row["videos"][k], tuple) for k in vmap.values())
    if packed:
        if not fps:
            # no meta/info.json and no timestamps: the frame rate is the packed video's own
            k0 = next(iter(vmap.values()))
            pr0 = probe(row["videos"][k0][0])
            fps = measured_fps(seconds(pr0)) or declared_fps(pr0, required=True) or 30.0
            row, packed_ownership = canonical_packed_row(r, row, fps)
            readable = {}  # The inferred rate changes publisher query ownership; discard earlier window probes.
            if packed_ownership:
                extra['source']['packed_video_ownership'] = packed_ownership
        sources, cameras, broken, pts, grid, encoded_times, partial_rows = {}, {}, {}, {}, {}, {}, {}
        for v, key in vmap.items():
            mp4, base, to = row["videos"][key]
            try:
                pr = readable[key] if key in readable else packed_video_window(
                    Path(mp4), base, to, fps=fps, query=row.get("_packed_queries", {}).get(key))
            except Exception as error:  # noqa: BLE001 - PyAV on upload bytes raises many types; named in broken
                broken[key] = error if isinstance(error, PackedOwnershipError) else plain_error(error)
                continue
            n = len(pr["pts"])
            packed_quantization_note(extra, key, pr)
            sources[v] = {"packed": str(mp4), "base_s": base, "n_frames": n, "camera_key": key}
            # A grid decode also needs a representable episode origin. Otherwise
            # keep the selected encoded PTS explicitly, even on a CFR source.
            from label.frames import FrameError, base_frame
            try:
                first = base_frame(base, fps)
            except FrameError:
                grid[v] = False
            else:
                expected = ((first + np.arange(n)) / fps) / float(pr["time_base"])
                grid[v] = bool(np.allclose(pr["pts"], expected, rtol=0, atol=1e-4))
            pts[v] = pr["pts"]
            # a frame off the declared grid is placed at its own encoded time: the video measures when its pictures
            # were taken, and a declared rate only names that
            encoded_times[v] = pr.get('episode_times', np.arange(n) / fps if grid[v] else
                                      pr['pts'].astype(np.float64) * float(pr['time_base']) - base)
            length = row.get('length')
            if not pr.get('publisher_query') and type(length) is int and n != length:
                partial_rows[v] = packed_partial_rows(pr, base, to, length, fps)
                encoded_times[v] = pr['pts'].astype(np.float64) * float(pr['time_base']) - base
                grid[v] = False
                add_issue(extra, 'packed_partial_coverage',
                          f'{key}: {n} encoded pictures remain for {length} publisher rows. ' +
                          ('Exact PTS identify the retained table rows; original publisher times and full table are kept.'
                           if partial_rows[v] is not None else
                           'Their table-row ownership is unverified; physical state is withheld and the full original table is kept.'),
                          camera=key)
            if not grid[v] and not pr.get('publisher_query'):
                add_issue(extra, "recorded_rate_mismatch", f"{key} PTS do not follow the declared {fps:g} Hz grid. "
                          "Frames are placed at their own encoded times, and stay paired with table rows by index.",
                          camera=key)
            cameras[v] = camera_entry(v, key, pr, rig)
            if key in descs:
                cameras[v]["desc"] = descs[key]
                cameras[v]['role_provenance'] = 'adapter'
                cameras[v].pop('mounting', None)
        if any(view not in partial_rows or partial_rows[view] is not None for view in sources):
            for view in [view for view, rows in partial_rows.items() if rows is None]:
                key = vmap[view]
                unshown_keys.append(key)
                add_issue(extra, 'camera_not_aligned', f'{key}: readable partial footage has no proven publisher '
                          'row association; it remains an unshown source rather than an aligned physical view.', camera=key)
                sources.pop(view)
                cameras.pop(view)
                partial_rows.pop(view)
                grid.pop(view)
        note_broken_cameras(extra, broken, bool(sources))
        vmap = {v: k for v, k in vmap.items() if v in sources}
        # the episode is as long as its main camera's window, as in one file per camera below
        anchor = me.order_views(sources)[0]
        fps = measured_rate(extra, vmap[anchor], encoded_times[anchor], fps, on_grid=grid[anchor])
        n_frames = sources[anchor]["n_frames"]
        camera_span_issues(extra, {view: encoded_times[view] for view in sources}, anchor,
                           dict(vmap), {"profile": rig, "cameras": cameras})
        aligned_df = df
        if anchor in partial_rows:
            owned = partial_rows[anchor]
            positions = packed_table_positions(df, owned, fps, row['length'])
            if positions is None:
                state, action, kind = None, None, 'none'
                note = StateNote('The readable packed pictures have no proven association with the table rows. '
                                 'Physical state is withheld; the complete original table remains retained evidence.', 'layout')
                aligned_df = None
            else:
                aligned_df = df.iloc[positions].copy()
                aligned_df['frame_index'] = np.arange(len(positions))
                state = state[positions] if state is not None else None
                action = action[positions] if action is not None else None
                extra['source']['packed_partial_rows'] = {'camera': vmap[anchor], 'publisher_rows': owned.tolist(),
                    'basis': 'unique exact encoded PTS against publisher window origin and declared row cadence',
                    'original_table_rows': len(df)}
        state, action, kind, note, fixes = lerobot_rows_on_frames(parts, aligned_df, state, action, n_frames, fps,
                                                                  kind, note, names=state_names)
        ctx = {"dataset": dataset, "profile": rig, "state_kind": kind, "episode_id": ep.name, "fps": fps,
               "n_state_frames": int(len(state)) if state is not None and kind != "none" else int(n_frames),
               "cameras": cameras, "stream_checks": {"episode_length_meta": row.get("length"), "frames_on_grid": grid}, **extra}
        if maps := state_maps(aligned_df, state_names, state, kind):
            ctx["state_maps"] = maps
        set_unshown(ctx, lerobot_unshown(row, unshown_keys, rig, list(vmap.values()), fps, ep=ep))
        if note or notes:
            no_state(ctx, lerobot_state_note(note, notes))
        for i in fixes:
            add_issue(ctx, **i)
        with part(parts, "the dataset's annotations"):
            skip_when_cameras_only()
            lerobot_annotations(ctx, r, df, row.get("data"))
        with part(parts, "the depth streams"):
            skip_when_cameras_only()
            write_depth(ep, ctx, *lerobot_depth(ep, r, row, vmap, fps, ctx["n_state_frames"], unused, ctx,
                                              anchor_times=encoded_times[anchor]))
        times = None
        if not all(grid.values()):
            times = {key: value for v in sources for key, value in
                     ((v, encoded_times[v]), (f"{v}_pts", pts[v]))}
        if partial_rows:
            for view in sources:
                if view != anchor:
                    km = nearest(encoded_times[view], encoded_times[anchor])
                    if not np.array_equal(km, np.arange(len(km))):
                        sources[view]['kmap'] = f'kmap_{view}.npy'
                        np.save(ep / sources[view]['kmap'], km)
        signals = None
        with part(parts, "the recorded signals"):
            skip_when_cameras_only()
            signals = lerobot_recorded_signals(ep, ctx, r, aligned_df, _used_columns(kind, state, action, state_columns,
                                               action_columns, df=aligned_df) | set(hold_back), ctx["n_state_frames"],
                                               anchor_times=encoded_times[anchor], row=row)
            if partial_rows and df is not None:
                retain_partial_publisher_table(signals, df, r['features'], hold_back)
        return finish_lerobot(ep, ctx, sources, state if kind != "none" else None, action, times, signals, df, row)
    # one file per camera per episode (v2). LeRobot's timestamps are frame_index / fps and state rows follow
    # frames, so frames on the exact k/fps grid need no times; frames off it are decoded by their own pts and
    # timed by frame index, as the dataset defines them
    opened = {v: (key, row["videos"][key]) for v, key in vmap.items()}
    prs = open_cameras(opened, extra)
    vmap = {v: k for v, k in vmap.items() if v in opened}
    anchor = me.order_views(prs)[0]
    anchor_times = prs[anchor]["pts"].astype(np.float64) * float(prs[anchor]["time_base"])
    if not fps:
        fps = measured_fps(anchor_times) or 30.0
    else:
        fps = measured_rate(extra, vmap[anchor], anchor_times - anchor_times[0], fps)
    sources, cameras, grid = {}, {}, {}
    for v, key in vmap.items():
        pr = prs[v]
        n = int(len(pr["pts"]))
        step = Fraction(1) / Fraction(fps).limit_denominator(1_000_000) / pr["time_base"]
        grid[v] = bool(n and step.denominator == 1 and pr["pts"][0] == 0 and
                       np.array_equal(pr["pts"], np.arange(n) * int(step)))
        if not grid[v]:
            add_issue(extra, "recorded_rate_mismatch", f"{key} PTS do not follow the declared {fps:g} Hz grid. "
                      "Frames are placed at their own encoded times, and stay paired with table rows by index.",
                      camera=key)
        sources[v] = {"packed": str(Path(row["videos"][key]).resolve()), "base_s": 0.0, "n_frames": n, "camera_key": key}
        cameras[v] = camera_entry(v, key, pr, rig)
        if key in descs:
            cameras[v]["desc"] = descs[key]
            cameras[v]['role_provenance'] = 'adapter'
            cameras[v].pop('mounting', None)
    times = None
    if not all(grid.values()):
        times = {}
        for v, pr in prs.items():
            # each frame at its own encoded time, from the camera's first frame (a declared rate only names it)
            own = pr["pts"].astype(np.float64) * float(pr["time_base"])
            times[v] = np.arange(len(pr["pts"])) / fps if grid[v] else own - own[0]
            times[f"{v}_pts"] = pr["pts"]
    # the episode is as long as its main camera, as its frames are what the table's rows and the labels are on; a
    # shorter camera is flagged with what it does not cover (camera_span_issues) and never shortens the episode
    n_video = sources[anchor]["n_frames"]
    camera_span_issues(extra, {v: np.arange(s["n_frames"]) / fps for v, s in sources.items()}, anchor,
                       {v: k for v, k in vmap.items()}, {"profile": rig, "cameras": cameras})
    state, action, kind, note, fixes = lerobot_rows_on_frames(parts, df, state, action, sources[anchor]["n_frames"],
                                                              fps, kind, note, names=state_names)
    ctx = {"dataset": dataset, "profile": rig, "state_kind": kind, "episode_id": ep.name, "fps": fps,
           "n_state_frames": int(len(state)) if state is not None and kind != "none" else int(n_video),
           "cameras": cameras, "stream_checks": {"frames_on_grid": grid, "episode_length_meta": row.get("length")},
           **extra}
    if maps := state_maps(df, state_names, state, kind):
        ctx["state_maps"] = maps
    set_unshown(ctx, lerobot_unshown(row, unshown_keys, rig, list(vmap.values()), fps, ep=ep))
    if note or notes:
        no_state(ctx, lerobot_state_note(note, notes))
    for i in fixes:
        add_issue(ctx, **i)
    with part(parts, "the dataset's annotations"):
        skip_when_cameras_only()
        lerobot_annotations(ctx, r, df, row.get("data"))
    with part(parts, "the depth streams"):
        skip_when_cameras_only()
        write_depth(ep, ctx, *lerobot_depth(ep, r, row, vmap, fps, ctx["n_state_frames"], unused, ctx))
    signals = None
    with part(parts, "the recorded signals"):
        skip_when_cameras_only()
        signals = lerobot_recorded_signals(ep, ctx, r, df, _used_columns(kind, state, action, state_columns,
                                           action_columns, df=df) | set(hold_back), ctx["n_state_frames"],
                                           anchor_times=(times or {}).get(anchor), row=row)
    return finish_lerobot(ep, ctx, sources, state if kind != "none" else None, action, times, signals, df, row)



def lerobot_rows_on_frames(parts, df, state, action, n, fps, kind, note, names=None):
    """state_on_frames, with the recorded state an optional part: if placing it fails the episode has no state."""
    with part(parts, "the recorded state's rows"):
        skip_when_cameras_only()
        return state_on_frames(df, state, action, n, fps, kind, note, names=names)
    return None, None, "none", StateNote("The recorded state could not be placed on the frames; the episode is "
                                         "labelled from its video.", "unreadable"), []


def finish_lerobot(ep, ctx, sources, state, action, times, signals, df, row):
    """finish_episode, and when writing the state or signals fails, the episode again with its cameras alone; then
    the original table archived. Every optional part that failed is recorded on the episode (part)."""
    parts = ctx.pop("_parts", [])
    add_part_issues(ctx, parts)
    try:
        ctx = finish_episode(ep, ctx, sources, state, action, times=times, signals=signals)
    except Exception as error:  # noqa: BLE001 - recorded as part_unreadable, or raised when nothing optional is left to drop
        if state is None and action is None and not signals:
            raise
        detail = str(error).strip().splitlines()[0][:200] if str(error).strip() else ""
        add_issue(ctx, "part_unreadable", "The episode's recorded state and signals could not be written "
                  f"({type(error).__name__}{': ' + detail if detail else ''}); the episode keeps its cameras "
                  "without them.")
        ctx["state_kind"] = "none"
        ctx = finish_episode(ep, ctx, sources, None, None, times=times, signals=None)
    archived = []
    with part(archived, "the original table's archive"):
        skip_when_cameras_only()
        archive_lerobot_state(ep, ctx, df, row.get("data"))
    if archived:
        add_part_issues(ctx, archived)
        write_atomic(ep / "context.json", ctx, indent=1, default=str)
    return ctx


def measured_rate(extra: dict, camera: str, times: np.ndarray, declared: float, on_grid: bool = False) -> float:
    """The episode's frame rate: the declared one when the camera's own frame times agree with it, else the rate those
    times measure, with a data issue. A declared 15 on a 30 fps video had shown every frame at twice its time."""
    if on_grid or declared is None or len(times) < 3:
        return declared
    # Frames whose times sit on the declared grid agree with it even when some are missing: a gap is a lost frame,
    # not another rate, and the declared rate is what pairs frames with the table's rows. Only times off the grid
    # show that the declared rate is wrong.
    slots = (np.asarray(times, dtype=np.float64) - float(times[0])) * float(declared)
    if np.mean(np.abs(slots - np.round(slots)) <= .1) >= .9:
        return declared
    measured = measured_fps(np.asarray(times, dtype=np.float64))
    if not measured or abs(measured - declared) <= .02 * declared:
        return declared
    add_issue(extra, "declared_rate_wrong", f"The dataset declares {declared:g} frames per second, but {camera} "
              f"records {measured:g}; its frames are placed at their own times, at the recorded rate.", camera=camera)
    return measured

def colour_depth_views(r: dict, row: dict, vmap: dict) -> dict:
    """{depth feature: its camera line} for each of an episode's depth videos stored as an ordinary picture (an 8-bit
    colour stream holds the recorder's shading of near and far, not distances), each added to vmap as a camera of its
    own (extra1, extra2, ...), as convert_video shows such a video beside its colour camera. They had been skipped
    without a word."""
    out = {}
    cams = dict(vmap)
    if not cams:
        return out
    from label import episode as me
    anchor = me.order_views(cams)[0]
    for key in r.get("depth_cams") or []:
        src = row["videos"].get(key)
        if src is None:
            continue
        try:
            pf = str(probe_depth(Path(src[0] if isinstance(src, tuple) else src))["pix_fmt"] or "")
        except Exception:  # noqa: BLE001, S112 - PyAV on upload bytes; lerobot_depth lists it with the reason
            continue                          # lerobot_depth lists it with the reason
        if pf.startswith("gray"):
            continue
        v, _ = depth_camera(key, cams, anchor)
        vmap[f"extra{1 + sum(1 for x in vmap if x.startswith('extra'))}"] = key
        out[key] = (f"the depth of {cams[v]}, stored by the dataset as an ordinary picture, with its own shading of "
                    "near and far")
    return out


def lerobot_unshown(row: dict, keys: list[str], rig: str, shown: list[str],
                    fps: float | None, *, ep: Path | None = None) -> list[tuple[str, dict | None]]:
    """[(camera, its unshown_entry)] of the episode's cameras the model is not shown (pick_cameras' unused), for the
    board (set_unshown): a packed camera by its window of the shared file, a per episode file whole."""
    out = []
    for k in keys:
        src = row["videos"].get(k)
        if src is None:
            continue
        why = unshown_why(k, rig, shown)
        if isinstance(src, tuple):
            mp4, base, to = src
            try:
                facts = packed_video_window(Path(mp4), base, to, fps=fps, query=row.get("_packed_queries", {}).get(k))
            except Exception:  # noqa: BLE001 - PyAV on upload bytes; a None entry is named by set_unshown
                e = None
            else:
                rate = fps or measured_fps(seconds(facts)) or declared_fps(facts, required=True) or 30.0
                e = unshown_entry(k, mp4, why, base_s=base, n_frames=len(facts["pts"]), fps=rate)
                if e and ep is not None:
                    name = f"unshown{len(out) + 1}_times.npz"
                    clock = facts.get("episode_times", np.arange(len(facts["pts"])) / rate)
                    if not facts.get('publisher_query') and row.get('length') != len(facts['pts']):
                        clock = facts['pts'].astype(np.float64) * float(facts['time_base']) - base
                        e['camera_clock_note'] = 'Partial publisher row ownership is unverified; exact encoded clock retained.'
                    ep.mkdir(parents=True, exist_ok=True)
                    np.savez(ep / name, capture=clock, presentation=clock, pts=facts["pts"])
                    e["camera_times"] = name
                    if facts.get("clock_quantization"):
                        e["clock_quantization"] = facts["clock_quantization"]
        else:
            e = unshown_entry(k, src, why)
        out.append((k, e))
    return out


def lerobot_depth(ep: Path, r: dict, row: dict, vmap: dict, fps: float, n: int, unused: list,
                  ctx: dict | None = None, *, anchor_times=None, clock_zero_s=0.) -> tuple[dict, dict]:
    """(depth.json entries, depth times) of a LeRobot episode's depth videos (features marked video.is_depth_map or
    named depth), each with its camera as the HDF5 reader pairs them (depth_camera). Additional streams keep their
    own view keys without an asserted RGB pairing. A depth video that is not read
    (one that will not open, has no frame in the episode's window, or is stored in
    colour and is not already a camera, colour_depth_views) is added to unused (the episode's unused cameras) with the
    reason and is a data issue on ctx (depth_not_read), never skipped without a word. Frames are timed as LeRobot
    defines them, frame index over fps, from the episode's own window of a packed file."""
    dep, tz = {}, {}
    if not r.get("depth_cams") or not vmap:
        return dep, tz
    from label import episode as me
    cams = {v: k for v, k in vmap.items() if k not in r["depth_cams"]}
    anchor = me.order_views(cams or vmap)[0]
    ta = np.asarray(anchor_times) if anchor_times is not None else np.arange(n) / float(fps or 30.0)

    def leave(key, why):
        unused.append(f"{key} ({why})")
        if ctx is not None:
            add_issue(ctx, "depth_not_read", f"The depth video {key} is not used: {why}.", camera=key)
    for key in r["depth_cams"]:
        src = row["videos"].get(key)
        if src is None or key in vmap.values():
            continue
        path, base, to = (src if isinstance(src, tuple) else (src, None, None))
        camera, source = depth_camera(key, cams or vmap, anchor)
        v = available_depth_view(camera, dep)
        try:
            pr = probe_depth(Path(path))
        except Exception:  # noqa: BLE001 - PyAV on upload bytes raises many types; named by leave
            leave(key, "the depth video could not be opened")
            continue
        if not str(pr["pix_fmt"] or "").startswith("gray"):
            leave(key, "stored in colour, so it holds no distances")
            continue
        if base is not None:
            try:
                pr = packed_source_window(pr, base, to, fps=fps, query=row.get('_packed_queries', {}).get(key))
            except ValueError as error:
                leave(key, str(error))
                continue
        if not len(pr['pts']):
            leave(key, "no depth frame falls inside this episode's window of its packed file")
            continue
        packed_quantization_note(ctx, key, pr)
        td = pr.get('episode_times', pr['pts'].astype(np.float64) * float(pr['time_base']) -
                    (base if base is not None else float(pr['pts'][0] * pr['time_base'])))
        td = td - clock_zero_s
        scale = depth_scale_metadata(r["features"].get(key) or {})
        e, t = depth_entry(ep, v, Path(path), td, ta, pr["pts"], scale, source, ctx, (cams or vmap)[camera])
        e.update(width=pr["width"], height=pr["height"], pix_fmt=pr["pix_fmt"], source_key=key,
                 paired_camera=camera if v == camera and source == key else None)
        dep[v] = e
        tz.update(t)
    return dep, tz


# A LeRobot table's own per-value validity column for a column (observation.state_valid beside observation.state),
# true where the value is a real reading. DiverseUMI marks each gripper's untracked stretches this way.
VALIDITY_COLUMNS = {"observation.state": "observation.state_valid", "action": "action_valid"}


def validity_mask(df, column: str, values) -> np.ndarray | None:
    """The dataset's validity column for column (VALIDITY_COLUMNS) as booleans shaped like values, or None when the table
    has none or its cells do not hold one flag per value on every row."""
    name = VALIDITY_COLUMNS.get(column)
    if df is None or values is None or name not in getattr(df, "columns", ()):
        return None
    flags = _cells(df[name])
    if flags is None or flags.shape != np.shape(values) or not np.isfinite(flags).all():
        return None
    return flags != 0


def recorded_validity(df, column: str, values):
    """values with NaN wherever the dataset's validity column (validity_mask) says the value is not a reading."""
    mask = validity_mask(df, column, values)
    if mask is None or mask.all():
        return values
    out = np.array(values, dtype=np.float64, copy=True)
    out[~mask] = np.nan
    return out


def _used_columns(kind: str, state=None, action=None, state_columns=(), action_columns=(), df=None) -> set:
    """The columns already read as the state and action. A state that does not fit the arm layout (kind "none") is not
    read as one, so it stays a signal the model is shown, and so does an action finish_episode does not keep (not read,
    or of another shape than the state), which had been dropped without a word. A validity column read as the
    state's or action's missing readings (validity_mask) is used with it."""
    if kind == "none":
        return set()
    kept = action is not None and (state is None or np.shape(action) == np.shape(state))
    used = set(state_columns or ["observation.state"]) | (set(action_columns or ["action"]) if kept else set())
    if df is not None and not state_columns and "observation.state" in df.columns:
        if validity_mask(df, "observation.state", _cells(df["observation.state"])) is not None:
            used.add(VALIDITY_COLUMNS["observation.state"])
    if df is not None and kept and not action_columns and "action" in df.columns:
        if validity_mask(df, "action", _cells(df["action"])) is not None:
            used.add(VALIDITY_COLUMNS["action"])
    return used


def state_filled_issue(what: str, k: int, n: int, t0: float, t1: float) -> dict:
    """The data issue of a state whose frames with no reading were filled (fill_rows)."""
    return {"kind": "state_filled", "signal": what, "t0_s": t0, "t1_s": t1,
            "what": f"{what} has no reading at {k} of its {n} frames; they were filled from the readings around them, "
                    f"across no gap longer than {STATE_GAP_S:g} s"}


def state_untracked_issue(what: str, group: int, spans: list) -> dict:
    """The data issue of one arm or gripper of a state (group, 0 first) with no reading over spans [(start, end)] longer
    than the reader fills (fill_tracked): its rows there are NaN, and the episode's other readings are kept. One issue
    per actor, from its first stretch to its last, since a long recording can lose tracking hundreds of times."""
    total = sum(t1 - t0 for t0, t1 in spans)
    longest = max(spans, key=lambda x: x[1] - x[0])
    many = f"in {len(spans)} stretches, {total:.1f} s in all, the longest from {longest[0]:.1f} s to {longest[1]:.1f} s" \
        if len(spans) > 1 else f"from {spans[0][0]:.1f} s to {spans[0][1]:.1f} s"
    return {"kind": "state_untracked", "signal": what, "t0_s": spans[0][0], "t1_s": spans[-1][1],
            "what": f"{what} has no reading for its recorded group {group + 1} {many}; those stretches are left "
                    "without a reading, and the rest of the state is kept"}


def lerobot_state_note(note: StateNote | None, notes: list[str]) -> StateNote:
    """A LeRobot episode's state note: why its state was not read (note) followed by its data file's read failures
    (notes), which alone leave it "unreadable"."""
    return StateNote(" ".join(x for x in [note, *notes] if x), note.why if note else "unreadable")


# A column naming the map an actor's position is recorded in, beside a state whose values that actor's name starts:
# DiverseUMI-10k's <side>_chunk names the SLAM chunk whose map a wrist's pose is in, and its conventions say positions
# in two maps cannot be compared. MAP_SUFFIXES are the column names read so.
MAP_SUFFIXES = ("chunk", "map", "map_id")


def state_map_columns(df, names, groups: int) -> list:
    """Per arm or gripper of the state (JOINT_DIMS values each), the table's column naming the map its position is in
    (MAP_SUFFIXES after the prefix its value names share, such as left_ for left_x ... left_gripper), or None. Only a
    column of whole numbers counts."""
    out = []
    for g in range(groups):
        own = [str(x) for x in (names or [])[JOINT_DIMS * g:JOINT_DIMS * (g + 1)]]
        prefix = os.path.commonprefix(own) if len(own) == JOINT_DIMS else ""
        col = next((prefix + sfx for sfx in MAP_SUFFIXES if prefix.endswith(("_", ".")) and df is not None
                    and prefix + sfx in df.columns), None)
        if col is not None:
            v = _cells(df[col])
            if v is None or v.shape[1] != 1 or not np.all(np.isnan(v) | (v == np.round(v))):
                col = None
        out.append(col)
    return out


def at_map_changes(df, rows: np.ndarray, raw: np.ndarray, at, n: int, columns: list) -> np.ndarray:
    """rows with each actor's position and turn (its first 6 values) set to no reading (NaN) where the column naming its
    map (state_map_columns) changes between two of its readings (raw, before filling): every frame after the last
    reading in the old map up to and including the first in the new one. Its position there is in another map than the
    reading before, so no motion, speed or step is ever read across it, and a short gap filled across the change (a
    mix of two maps) is not kept. The gripper value does not depend on the map and is kept. A longer gap with no
    reading (fill_tracked: untracked) is already NaN and is left as it is."""
    out = np.array(rows, dtype=np.float64, copy=True)
    for g, col in enumerate(columns):
        if col is None:
            continue
        cols = slice(JOINT_DIMS * g, JOINT_DIMS * (g + 1))
        m = on_frames(np.asarray(_cells(df[col]), dtype=np.float64), at, n)[:, 0]
        read = np.flatnonzero(np.isfinite(np.asarray(raw)[:, cols]).all(axis=1) & np.isfinite(m))
        for i, j in zip(read, read[1:]):
            if m[i] != m[j] and np.isfinite(out[i + 1:j, cols]).all():
                out[i + 1:j + 1, JOINT_DIMS * g:JOINT_DIMS * g + 6] = np.nan
    return out


def state_maps(df, names, state, kind: str) -> list | None:
    """context.json state_maps: per arm or gripper, the signal naming the map its position is in (state_map_columns),
    for an end-effector pose with at least one; None otherwise. label/episode.py map_change_runs reads it."""
    if kind != "ee_pose" or state is None or np.ndim(state) != 2 or np.shape(state)[1] % JOINT_DIMS:
        return None
    cols = state_map_columns(df, names, np.shape(state)[1] // JOINT_DIMS)
    return cols if any(cols) else None


def state_on_frames(df, state, action, n: int, fps: float | None, kind: str, note: str | None,
                    names=None) -> tuple:
    """(state, action, kind, note, data issues) of a LeRobot episode's state and action rows (_cells, NaN where a cell
    could not be read) on its n video frames: each row at its frame (frame_rows, on_frames), and a frame with no
    reading filled from the readings around it across no gap longer than STATE_GAP_S (fill_rows), as the MCAP
    and HDF5 state readers fill an arm's frames, with a state_filled issue. A state with a longer gap (a table shorter
    than its video) is not read as the state, with the gap in the note; its column stays a signal (_used_columns). A
    state with one NaN frame had been dropped and the episode told the dataset records no observation.state.
    Two or more arms or grippers are read each on its own when some actor has a reading at every frame (tracked): one
    that lost its reading for longer (DiverseUMI's untracked stretches, which observation.state_valid marks) is NaN
    there with a state_untracked issue, and the state is kept, so the checks run on everything that was tracked."""
    issues = []
    if state is None or kind == "none" or not n:
        return state, action, kind, note, issues
    at = frame_rows(df, n)
    t = np.arange(n) / float(fps or 30.0)
    # the columns whose missing readings the dataset declares itself (VALIDITY_COLUMNS), under fit's names for them
    declared = {column for column in VALIDITY_COLUMNS if df is not None and column in df.columns
                and validity_mask(df, column, _cells(df[column])) is not None}

    def fit(a, what):
        a = on_frames(np.asarray(a, dtype=np.float64), at, n)
        ok = np.isfinite(a).all(axis=1)
        if ok.all():
            return a, None
        if kind in ("ee_pose", "joints") and a.shape[1] % JOINT_DIMS == 0 and a.shape[1] > JOINT_DIMS:
            # a gap where no actor has a reading (a table shorter than its video, a recorder that stopped) is the whole
            # state's and is read as before; one where only some actors lose their reading is each actor's (tracked)
            # A frame the table has a row for but whose values its own validity column marks invalid
            # (recorded_validity) was declared untracked, which is each actor's even when all of them lost it at once
            some = np.zeros(len(a), dtype=bool)
            for g in range(a.shape[1] // JOINT_DIMS):
                some |= np.isfinite(a[:, JOINT_DIMS * g:JOINT_DIMS * (g + 1)]).all(axis=1)
            if what in declared:
                some |= np.isfinite(on_frames(np.zeros((len(df), 1)), at, n)[:, 0])
            if some.any() and fill_rows(t, t[some], np.zeros((int(some.sum()), 1)))[1] is None:
                return tracked(a, what)
        if not ok.any():
            return None, "has no reading on any frame"
        rows, gap = fill_rows(t, t[ok], a[ok])
        if gap:
            return None, gap_words(gap, 0.0)
        if kind == "ee_pose" and ok.sum() > 1:
            # roll, pitch and yaw are filled along the turn between the readings around them (Slerp), as the HDF5
            # reader fills them, never value by value, which turns the long way round where an angle wraps at pi
            from scipy.spatial.transform import Rotation, Slerp
            missing = np.clip(t[~ok], t[ok][0], t[ok][-1])
            for start in range(0, a.shape[1] - 6 + 1, JOINT_DIMS):
                angles = slice(start + 3, start + 6)
                rows[~ok, angles] = Slerp(t[ok], Rotation.from_euler("xyz", a[ok, angles]))(missing).as_euler("xyz")
        miss = np.flatnonzero(~ok)
        issues.append(state_filled_issue(what, len(miss), n, float(t[miss[0]]), float(t[miss[-1]])))
        return rows, None

    def tracked(a, what):
        # each arm or gripper (JOINT_DIMS values) on its own: a short gap is filled as fill_rows fills one, and a
        # stretch where that actor has no reading for longer (a gripper whose pose was not tracked) stays NaN, with a
        # state_untracked issue, while its readings elsewhere and the other actors' are kept. The checks and the
        # motion rows read a NaN row as no reading (checks/capture_qc.py canonical_states, label/state.py)
        rows = np.full(a.shape, np.nan)
        filled_any = np.zeros(len(a), dtype=bool)

        def untracked_at(g, spans):
            # the state's stretches are the issue; the action's, which follow them, would only repeat it
            if what == "observation.state":
                if spans:
                    issues.append(state_untracked_issue(what, g, spans))
        for g in range(a.shape[1] // JOINT_DIMS):
            cols = slice(JOINT_DIMS * g, JOINT_DIMS * (g + 1))
            ok = np.isfinite(a[:, cols]).all(axis=1)
            if ok.all():
                rows[:, cols] = a[:, cols]
                continue
            if not ok.any():
                untracked_at(g, [(float(t[0]), float(t[-1]))])
                continue
            rows[:, cols], filled, untracked = fill_tracked(t, ok, a[:, cols])
            if kind == "ee_pose" and filled.any() and ok.sum() > 1:
                from scipy.spatial.transform import Rotation, Slerp
                angles = slice(JOINT_DIMS * g + 3, JOINT_DIMS * g + 6)
                rows[filled, angles] = Slerp(t[ok], Rotation.from_euler("xyz", a[ok, angles]))(
                    np.clip(t[filled], t[ok][0], t[ok][-1])).as_euler("xyz")
            filled_any |= filled
            untracked_at(g, untracked)
        if filled_any.any():
            miss = np.flatnonzero(filled_any)
            issues.append(state_filled_issue(what, len(miss), n, float(t[miss[0]]), float(t[miss[-1]])))
        if not np.isfinite(rows).any():
            issues[:] = [x for x in issues if x.get("signal") != what]
            return None, "has no reading on any frame"
        return rows, None
    st, why = fit(state, "observation.state")
    if st is None:
        return state, None, "none", StateNote(f"Labelled from the video, because the recorded observation.state {why}; "
                                              "it is kept among the signals.", "short"), issues
    act = fit(action, "action")[0] if action is not None else None
    if kind == "ee_pose" and st.shape[1] % JOINT_DIMS == 0:
        # on the filled rows, against the readings before filling, so a gap filled across a change of map is undone
        st = at_map_changes(df, st, on_frames(np.asarray(state, dtype=np.float64), at, n), at, n,
                            state_map_columns(df, names, st.shape[1] // JOINT_DIMS))
    return st, act, kind, note, issues


def _packed_version(path) -> tuple:
    stat = os.stat(path)
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@cached_while_unchanged(16, lambda path, version: _packed_version(path) == tuple(version))
def _packed_video_probe(path: str, version: tuple) -> dict:
    """Scan a shared packed file once per source version, not once for every episode it owns; a scan is kept only
    when the file still has the version the caller named once it is over."""
    return probe(Path(path))


class PackedOwnershipError(ValueError):
    """Readable encoded pictures cannot be assigned to the publisher's episode rows."""


def packed_source_window(facts: dict, base: float, stop: float, *, fps=None, query=None) -> dict:
    """Select one set of exact source PTS for colour, depth and retained camera consumers."""
    if not np.isfinite([base, stop]).all() or stop <= base:
        raise ValueError("invalid packed video episode window")
    episode_times, quantization = None, None
    if query is not None:
        from label.frames import base_frame
        first = base_frame(query['origin_s'], fps)
        clock = facts['pts'].astype(np.float64) * float(facts['time_base'])
        targets = query['origin_s'] + np.arange(query['count'], dtype=np.float64) / fps
        if not len(clock):
            raise PackedOwnershipError('Encoded camera has no frames for the publisher queries')
        indices = nearest(clock, targets)
        errors = np.abs(clock[indices] - targets)
        if np.any(errors > 1e-4):
            # A coarse muxer clock is a different contract from LeRobot's native strict lookup.
            # Count ownership plus the complete nearest-tick sequence must prove every source ordinal.
            tick = float(facts['time_base'])
            ideal = np.arange(len(clock), dtype=np.float64) / fps
            quantized = (facts['pts'][0] == 0 and np.all(np.diff(facts['pts']) > 0)
                         and np.all(np.abs(clock - ideal) <= tick / 2 + 4 * np.spacing(np.maximum(ideal, 1))))
            if not quantized or first < 0 or first + query['count'] > len(clock):
                raise PackedOwnershipError('Publisher row alignment is unverified: readable encoded frames do not '
                    'match the LeRobot 0.0001 s tolerance or a complete count-owned nearest-tick clock')
            indices = first + np.arange(query['count'])
            quantization = {'time_base_s': tick, 'native_tolerance_s': 1e-4,
                'max_offset_s': float(np.max(np.abs(clock[indices] - targets))),
                'basis': 'publisher counts and the complete encoded nearest-tick sequence, not relaxed VFR tolerance'}
        if np.any(np.diff(indices) <= 0):
            raise PackedOwnershipError('Publisher queries do not identify distinct encoded pictures')
        pts = facts['pts'][indices]
        origin = Fraction(first) / Fraction(fps).limit_denominator(1_000_000)
        episode_times = np.asarray([float(int(p) * facts['time_base'] - origin) for p in pts])
    else:
        lo, hi = packed_window_indices(facts, base, stop, fps=fps)
        pts = facts['pts'][lo:hi]
    if not len(pts):
        raise ValueError("no video packet covers the owned episode window")
    return {**{key: value for key, value in facts.items() if key != '_packed_windows'}, 'pts': pts,
            **({'episode_times': episode_times, 'publisher_query': True} if episode_times is not None else {}),
            **({'clock_quantization': quantization} if quantization else {})}


def retain_partial_publisher_table(signals, df, features, hold_back):
    """Keep complete original numeric rows as untimed typed evidence beside a partial camera projection."""
    signals.native_table_fields, signals.native_table_bytes = [], 0
    signals.native_table_frames = df['frame_index'].to_numpy() if 'frame_index' in df else np.arange(len(df))
    for column in df.columns:
        if column in hold_back or (features.get(column) or {}).get('dtype') in ('image', 'video'):
            continue
        cells = [_native_table_cell(value) for value in df[column]]
        if any(value is not None for value in cells):
            _retain_table_native(signals, str(column), cells, features.get(column) or {},
                                 bookkeeping=bool(SIGNAL_SKIP.search(str(column))))


def packed_table_positions(df, owned, fps, length):
    """Select exact original table positions only when the row IDs and optional native clock agree."""
    if owned is None or df is None:
        return None
    try:
        if 'frame_index' in df:
            declared = np.asarray([recorded_index(value) for value in df['frame_index']])
        elif 'timestamp' in df:
            clock = np.asarray(df['timestamp'], dtype=np.float64)
            declared = np.asarray([recorded_index(value) for value in np.rint(clock * fps)])
        else:
            declared = np.arange(len(df)) if len(df) == length else np.array([])
        clock_ok = True
        if 'timestamp' in df:
            native_clock = np.asarray(df['timestamp'])
            expected = declared / fps
            clock_ok = np.allclose(native_clock.astype(np.float64), expected, rtol=0, atol=1e-6)
            if not clock_ok and native_clock.dtype.kind == 'f':
                # Compare in the recorded precision. A float32 clock cannot retain sub-microsecond bits at 40 s, and
                # one computed as float32(k) * float32(1 / fps) rounds twice, landing a unit or two in the last
                # place from float32(k / fps).
                recorded = expected.astype(native_clock.dtype)
                clock_ok = bool(np.all(np.abs(native_clock - recorded) <= 4 * np.spacing(np.abs(recorded))))
        lookup = {int(value): index for index, value in enumerate(declared)}
        if clock_ok and len(lookup) == len(df) and all(int(value) in lookup for value in owned):
            return np.asarray([lookup[int(value)] for value in owned], dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        pass  # Malformed or conflicting row clocks cannot supply a physical association.
    return None


def packed_partial_rows(facts, base, stop, length, fps):
    """A partial stream may still identify unique publisher rows from its exact encoded timestamps."""
    if not fps or length <= 0 or abs((stop - base) - length / fps) > 1e-6:
        return None
    targets = base + np.arange(length, dtype=np.float64) / fps
    clock = facts['pts'].astype(np.float64) * float(facts['time_base'])
    # A missing prefix removes count ownership. Exactly one publisher row must be a candidate for each
    # surviving timestamp, accounting for both native query tolerance and the encoded clock's resolution.
    radius = max(1e-4, float(facts['time_base']) / 2) + 4 * np.spacing(np.maximum(np.abs(clock), 1))
    first = np.searchsorted(targets, clock - radius, side='left')
    stop = np.searchsorted(targets, clock + radius, side='right')
    if np.any(stop - first != 1) or np.any(np.diff(first) <= 0):
        return None
    if np.any(np.abs(targets[first] - clock) > 1e-4):
        return None
    return first


def packed_video_window(path: Path, base: float, stop: float, *, fps: float | None = None, query=None) -> dict:
    """Exact encoded PTS selected by the publisher query contract or a generic half-open window."""
    stat = path.stat()
    facts = _packed_video_probe(str(path.resolve()), (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    return packed_source_window(facts, base, stop, fps=fps, query=query)


def packed_quantization_note(ctx, camera, facts):
    note = facts.get('clock_quantization')
    if note and ctx is not None:
        ctx.setdefault('source', {}).setdefault('packed_clock_quantization', {})[camera] = note
        add_issue(ctx, 'packed_clock_quantized', f'{camera}: exact source PTS use a coarse container clock. '
                  'Publisher count ownership and the complete nearest-tick sequence establish frame rows; '
                  'native LeRobot timestamp tolerance alone does not. Original encoded times are retained.', camera=camera)


def packed_grid_step(facts: dict, rate: float | None):
    """An integer PTS step proved by the encoded source, never by nominal FPS alone."""
    from label.frames import FrameError, frame_pts_step
    memo = facts.setdefault('_packed_windows', {})
    key = ('step', rate)
    if key not in memo:
        found_step = None
        if rate and np.isfinite(rate) and rate > 0:
            try:
                candidate = frame_pts_step(facts['time_base'], rate)
            except FrameError:
                pass
            else:
                if np.all(np.asarray(facts['pts']) % candidate == 0):
                    found_step = candidate
        memo[key] = found_step
    return memo[key]


def packed_window_indices(facts: dict, base: float, stop: float, *, fps: float | None = None) -> tuple[int, int]:
    """Half-open ownership at the precision of LeRobot v3's microsecond metadata.

    Proven CFR files retain label.frames' established grid contract. Otherwise compare microsecond-stored
    boundaries to encoded times rounded to that same precision. A shared boundary
    therefore excludes its frame from the preceding episode and includes it in the following episode. Decimal
    precision does not identify a frame clock: rational and accumulated offsets use the same proven CFR grid.
    Off-grid boundaries retain their recorded precision, and VFR timestamps need not follow the nominal grid.
    """
    if not np.isfinite([base, stop]).all() or stop <= base:
        raise ValueError("invalid packed video episode window")
    from label.frames import FrameError, base_frame
    rate = fps or declared_fps(facts)
    # The source-version probe is shared by every episode in a packed file. Cache its derived clocks and grid
    # proof too, so selecting each episode does not scan the entire shared recording again.
    memo = facts.setdefault('_packed_windows', {})
    step = packed_grid_step(facts, rate)
    indices = []
    for boundary in (base, stop):
        rounded = round(boundary, 6)
        # Float arithmetic on metadata can add a few binary ULPs, which convey no additional source precision.
        microseconds = abs(boundary - rounded) <= 2 * abs(np.spacing(boundary))
        if rate and packed_cfr_clock(facts, rate):
            try:
                frame = base_frame(boundary, rate)
            except FrameError:
                pass
            else:
                indices.append(min(max(frame, 0), len(facts['pts'])))
                continue
        if step is not None:
            # Keep the existing packed CFR ownership contract (including older rounded publisher offsets), but
            # only after the encoded timestamps prove this grid. Never infer a CFR clock from nominal FPS alone.
            try:
                frame = base_frame(boundary, rate)
            except FrameError:
                pass
            else:
                indices.append(int(np.searchsorted(facts['pts'], frame * step, side='left')))
                continue
        if 'seconds' not in memo:
            memo['seconds'] = np.asarray(facts['pts'], dtype=np.float64) * float(facts['time_base'])
        if microseconds and 'microseconds' not in memo:
            memo['microseconds'] = np.round(memo['seconds'], 6)
        clock = memo['microseconds'] if microseconds else memo['seconds']
        indices.append(int(np.searchsorted(clock, rounded if microseconds else boundary, side='left')))
    return tuple(indices)


def lerobot_image_clock(df, root, fps):
    """Original table clock plus normalized row-relative seconds, without changing source values."""
    fi = df["frame_index"].to_numpy() if "frame_index" in df.columns else np.arange(len(df))
    native = df["timestamp"].to_numpy() if "timestamp" in df.columns else None
    metadata = (root["features"].get("timestamp") or {})
    scale, unit_error = declared_clock_unit(metadata)
    origin = 0.0
    if native is None:
        t = np.asarray(fi, dtype=np.float64) / fps
        t -= t[0]
    elif unit_error:
        t = np.full(len(df), np.nan)

    else:
        scale = scale if scale is not None else 1.0  # LeRobot's timestamp column defaults to seconds.
        finite = np.flatnonzero(np.isfinite(native))
        first = native[finite[0]] if len(finite) else 0
        origin = float(first) * scale
        # Subtract before float conversion so epoch integer clocks retain their low bits.
        if native.dtype.kind == 'u':
            below = native < first
            relative = np.where(below, first - native, native - first).astype(np.float64)
            relative[below] *= -1
        else:
            relative = np.asarray(native - first, dtype=np.float64)
        t = relative * scale
    return native, t, metadata, unit_error, origin


def _convert_image_episode(item, rig, ep, dataset, df, fps, state, action, extra, notes,
                           *, state_columns=(), action_columns=(), state_names=None, split_note=None, hold_back=(),
                           native_adapter=None) -> dict:
    """Select embedded images and video windows together without copying source movies."""
    r, row = item["root"], item["row"]
    ep.mkdir(parents=True, exist_ok=True)
    extra = {**extra, "source": dict(extra.get("source") or {})}
    absent = [k for k in r["image_cams"] if k not in df.columns]
    image_keys = [k for k in r["image_cams"] if k in df.columns]
    video_keys = [k for k in r["cams"] if k in row["videos"]]
    candidates = image_keys + video_keys
    initial, _ = pick_cameras(candidates, rig, list(r["features"])) if candidates else ({}, [])
    view_of = {key: view for view, key in initial.items()}
    native, t, metadata, unit_error, origin = lerobot_image_clock(df, r, fps)
    if unit_error:
        add_issue(extra, "clock_units_unresolved", f"timestamp: {unit_error}; embedded image placement uses "
                  "declared cadence, not measured capture timing.", signal="timestamp")
    display_t, clock_note = presentation_clock(t, fps)
    encoded_t = display_t if clock_note and clock_note.get("clock_problem") else t
    written, paths, prs, clocks, bases, broken = {}, {}, {}, {}, {}, {}
    partial_unshown = []
    for index, key in enumerate(image_keys):
        path = ep / (view_of.get(key) or f"image_camera_{index + 1}")
        path = path.with_suffix('.mp4')
        w = written[key] = FrameWriter(path, "", blank=True, fine_clock=clock_note is not None)
        for ts, cell in zip(encoded_t, df[key].to_numpy()):
            payload = cell.get("bytes") if isinstance(cell, dict) else cell
            if isinstance(payload, (bytes, bytearray)) and payload:
                w.add(float(ts), bytes(payload))
            else:
                w.missing(float(ts))
        if not w.close():
            broken[key] = "none of its images in the data file could be decoded"
            continue
        paths[key], prs[key], clocks[key], bases[key] = path, probe(path), t, 0.0
        bad_frames_issues(extra, key, w)

    def video_facts(key):
        if key in prs:
            return
        source = row["videos"][key]
        path, base, stop = source if isinstance(source, tuple) else (source, 0.0, None)
        facts = packed_video_window(Path(path), base, stop, fps=fps, query=row.get("_packed_queries", {}).get(key)) if stop is not None else probe(Path(path))
        if not len(facts["pts"]):
            raise ValueError("no video packet covers the owned episode window")
        if not has_readable_owned_picture(Path(path), facts):
            raise ValueError('no undamaged picture could be decoded inside the owned episode window')
        if stop is not None and not facts.get('publisher_query') and len(facts['pts']) != len(df):
            if any(camera in paths for camera in written):
                partial_unshown.append(key)
                raise PackedOwnershipError('Partial packed footage has no complete publisher-row query proof beside '
                                           'the embedded table camera; source footage remains retained.')
            extra.setdefault('source', {}).setdefault('packed_rows_unverified', []).append(key)
        paths[key], prs[key], bases[key] = Path(path), facts, float(base)
        packed_quantization_note(extra, key, facts)
        # LeRobot associates video and table rows by episode frame index. Encoded PTS are retained separately.
        clocks[key] = facts.get("episode_times", np.arange(len(facts["pts"]), dtype=np.float64) / fps)
        if key in extra.get('source', {}).get('packed_rows_unverified', []):
            clocks[key] = facts['pts'].astype(np.float64) * float(facts['time_base']) - base
            add_issue(extra, 'packed_partial_coverage', f'{key}: partial encoded footage has unverified table-row '
                      'ownership. Its exact source clock and complete untimed publisher table are retained.', camera=key)
    for key in video_keys:
        try:
            video_facts(key)
        except Exception as error:  # noqa: BLE001 - PyAV on upload bytes raises many types; named in broken
            broken[key] = error if isinstance(error, PackedOwnershipError) else plain_error(error)
    note_broken_cameras(extra, broken, bool(paths))
    vmap, unused = pick_cameras(list(paths), rig, list(r["features"]))
    descs = colour_depth_views(r, row, vmap)
    for key in descs:
        video_facts(key)
    extra["source"].setdefault("unused_cameras", []).extend(unused +
        [f"{k} (listed in meta/info.json, not in the data file)" for k in absent] +
        [f"{k} (no video of it for this episode is in the upload)" for k in r["cams"] if k not in video_keys])
    files = {view: (key, paths[key]) for view, key in vmap.items()}
    un = lerobot_unshown(row, partial_unshown, rig, list(vmap.values()), fps, ep=ep)
    for index, key in enumerate(unused, start=len(un)):
        facts = prs[key]
        shown, note_ = presentation_clock(clocks[key], fps)
        entry = unshown_entry(key, paths[key], unshown_why(key, rig, list(vmap.values())),
                              base_s=bases[key], n_frames=len(facts["pts"]), start_s=float(shown[0]),
                              fps=measured_fps(shown) or fps)
        name = f"unshown{index + 1}_times.npz"
        np.savez(ep / name, capture=clocks[key], presentation=shown, pts=facts["pts"])
        entry['camera_times'] = name
        entry['source_descriptor'] = r['features'].get(key) or {}
        if note_:
            entry['camera_clock'] = note_
        if key in written:
            entry['placeholder_rows'] = written[key].placeholders()
        un.append((key, entry))
    set_unshown(extra, un)
    extra["source"]["images_in_parquet"] = True
    extra["source"]["camera_timing"] = {key: (
        "Embedded images follow table row timestamps using declared units or the LeRobot timestamp seconds contract; "
        "original clocks are retained."
        if key in written and native is not None and unit_error is None else
        "Embedded images use declared cadence because their recorded timestamp units are unresolved."
        if key in written and unit_error else
        "Embedded images follow source frame indices at the declared cadence."
        if key in written else
        "Video rows use LeRobot episode frame index at declared cadence. Encoded PTS identify source packets; "
        "measured capture timing and cross-camera synchronization are not asserted.") for key in paths}
    if native is not None:
        keep_container_clocks(ep, extra, {"timestamp": native},
                              {v: "timestamp" for v, key in vmap.items() if key in written},
                              {"timestamp": {"source": "parquet timestamp column", **metadata,
                                             "units": metadata.get("units", metadata.get("unit"))}})
    state_issues = []
    kind, note, state, action, proof = lerobot_physical_state(
        state, action, rig, state_names if state_names is not None else state_value_names(r["features"], state),
        extra.get("state_value_roles"), r["features"], state_columns, action_columns, native_adapter, state_issues,
        root=r)
    add_state_issues(extra, state_issues)
    if proof is not None:
        extra["state_contract"] = proof
    if state is not None and kind != "none" and not state_columns:
        record_state_identity(extra, "observation.state", (proof or {}).get("names") if (proof or {}).get("absent_joints")
            else state_value_names(r["features"], state), state.shape[1],
            state_arm_width({"state_kind": kind, "state_contract": proof}))
    note = StateNote(note, "layout") if note else None
    note = mark_unread_state(extra, note, kind, state, rig, state_columns,
                             state_names if state_names is not None else state_value_names(r["features"], state),
                             extra.get("state_value_roles"))
    if state is None and rig != "ego_head":
        note = missing_lerobot_state(df)
        if split_note:
            note = StateNote(split_note, "layout")
    from label import episode as me
    anchor = me.order_views(files)[0]
    image_anchor = vmap[anchor] in written
    state_rows = df.drop(columns=["frame_index"], errors="ignore") if image_anchor else df
    count = len(prs[vmap[anchor]]["pts"])
    aligned_df = df
    anchor_rows = None
    partial_anchor = not image_anchor and vmap[anchor] in extra.get('source', {}).get('packed_rows_unverified', [])
    if partial_anchor:
        key = vmap[anchor]
        owned = packed_partial_rows(prs[key], bases[key], row['videos'][key][2], len(df), fps)
        positions = packed_table_positions(df, owned, fps, len(df))
        anchor_rows = positions if positions is not None else np.full(count, -1, dtype=np.int64)
        if positions is None:
            state, action, kind = None, None, 'none'
            note = StateNote('Packed footage row ownership is unverified; original table rows remain retained without '
                             'a physical association.', 'layout')
            state_rows, aligned_df = None, None
        else:
            aligned_df = df.iloc[positions].copy()
            aligned_df['frame_index'] = np.arange(len(positions))
            state_rows = aligned_df
            state = state[positions] if state is not None else None
            action = action[positions] if action is not None else None
            extra['source']['packed_partial_rows'] = {'camera': key, 'publisher_rows': owned.tolist(),
                'basis': 'unique exact encoded PTS against publisher window origin and declared row cadence',
                'original_table_rows': len(df)}
    state, action, kind, note, fixes = state_on_frames(state_rows, state, action, count, fps, kind, note,
                                                       names=state_names)
    if maps := state_maps(state_rows, state_names, state, kind):
        extra["state_maps"] = maps
    for issue in fixes:
        add_issue(extra, **issue)
    signals = recorded_signals(aligned_df, _used_columns(kind, state, action, state_columns, action_columns,
                                                       df=aligned_df)
                               | set(r["image_cams"]) | set(r.get("image_depths") or []) | set(hold_back),
                               0 if image_anchor else count, r["features"])
    if partial_anchor:
        retain_partial_publisher_table(signals, df, r['features'], hold_back)
    ctx = video_views_episode(ep, files, rig, dataset, extra, signals=signals,
                              prs={v: prs[key] for v, key in vmap.items()},
                              real={v: clocks[key] for v, key in vmap.items()}, nominal_fps=fps,
                              real_origin_s=origin if image_anchor else None, descs=descs,
                              placeholders={v: written[key].placeholders() for v, key in vmap.items() if key in written})
    sources = json.loads((ep / "sources.json").read_text())
    for view, key in vmap.items():
        sources[view]['base_s'] = bases[key]
        ctx['cameras'][view]['source_descriptor'] = r['features'].get(key) or {}
    with np.load(ep / ctx['real_times']) as stored:
        times = {k: stored[k] for k in stored.files}
    # The image writer owns table rows; video state retains the existing frame-index contract.
    if state is not None and kind != "none" and len(state) == ctx["n_state_frames"]:
        ctx["state_kind"] = kind
    elif rig != "ego_head":
        no_state(ctx, note if note else StateNote(
            "Labelled from the video: the recorded state and the camera frames cannot be lined up.", "layout"))
    lerobot_annotations(ctx, r, df, row.get("data"), image_clock=image_anchor)
    clock_zero_s = float(clocks[vmap[anchor]][0])
    write_depth(ep, ctx, *lerobot_depth(ep, r, row, vmap, fps, count, unused, ctx,
                                      anchor_times=times[anchor], clock_zero_s=clock_zero_s))
    signals = lerobot_image_depth(ep, ctx, r, df, signals, anchor_times=times[anchor], image_anchor=image_anchor,
                                 anchor_rows=anchor_rows, clock_zero_s=clock_zero_s)
    ctx = finish_episode(ep, ctx, sources, state if kind != 'none' else None, action,
                         times=times, signals=signals, nominal_fps=fps)
    archive_lerobot_state(ep, ctx, df, row.get("data"))
    return ctx


def convert_recording(item: dict, rig: str, out: Path, dataset: str) -> dict:
    """A packed LeRobot video whose episodes could not be placed with certainty: the whole file is one
    recording, labelled from video. A camera packed differently is listed with the reason and is a data issue, and
    the data file packed under the same name gives the recording its signals when it holds exactly one row per frame
    of the scene camera's file (a row is a frame, in order); otherwise it is listed with its row count."""
    import pandas as pd
    keys = list(item["files"])
    vmap, unused = pick_cameras(keys, rig, keys)
    files = {v: (k, item["files"][k]) for v, k in vmap.items()}
    unaligned = item.get("unaligned") or {}
    extra = {"task_label": [item["name"]],
             "source": {"format": f"lerobot {item['root']['version']} (packed video kept whole)", "file": item["name"],
                        "unused_cameras": unused + [f"{k} ({why})" for k, why in unaligned.items()]},
             "unsplit": True}
    for k, why in unaligned.items():
        add_issue(extra, "camera_not_aligned", f"The camera {k} is not shown: {why}.", camera=k)
    set_unshown(extra, [(k, unshown_entry(k, item["files"][k], unshown_why(k, rig, list(vmap.values()))))
                        for k in unused])
    if rig != "ego_head":
        # the state is recorded, but its rows are not matched to this packed video's episodes, a layout we do not read
        no_state(extra, StateNote("Labelled from the video, as one recording: its episodes could not be matched to "
                                  "the packed video exactly.", "layout"))
    signals, df = None, None
    if item.get("data") is not None:
        from label import episode as me
        lead = files[me.order_views(files)[0]][1]
        signals = Signals()
        try:
            with allow_quiet(quiet_allowance(Path(item["data"]).stat().st_size)):
                df = pd.read_parquet(item["data"])
            order = [c for c in ("episode_index", "frame_index") if c in df.columns]
            df = df.sort_values(order, kind="stable") if order else df
            n = _frame_count(lead)
        except Exception as e:  # noqa: BLE001 - pyarrow on upload bytes raises many types; named in left_out
            signals.left_out.append((Path(item["data"]).name, f"could not be read ({type(e).__name__})"))
        else:
            if len(df) == n:
                parts: list = []
                with part(parts, "the data file's signals"):
                    skip_when_cameras_only()
                    signals = recorded_signals(df.drop(columns=["frame_index"], errors="ignore"), set(), n,
                                               item["root"]["features"])
                add_part_issues(extra, parts)
            else:
                signals.left_out.append((Path(item["data"]).name, f"{len(df)} rows while the video has {n} frames, so "
                                                                  "its rows cannot be placed on the frames"))
    ep = unique_dir(out, item.get("output_name") or episode_name(item["name"]))
    ctx = finish_views(ep, files, rig, dataset, extra, signals=signals)
    # An unresolved packed recording has no episode frame-index contract, even if its row count matches.
    if df is not None:
        annotations: list = []
        with part(annotations, "the dataset's annotations"):
            skip_when_cameras_only()
            lerobot_annotations(ctx, item["root"], df.drop(columns=["frame_index"], errors="ignore"), item["data"])
        add_part_issues(ctx, annotations)
        write_atomic(ep / "context.json", ctx, indent=1, default=str)
    return ctx


# ---------------------------------------------------------------- MCAP: planning an upload

def plan_mcap(det: dict, root: Path) -> list[dict]:
    from mcap.reader import make_reader
    items = []
    for f in det["files"]:
        try:
            with open(f, "rb") as fh:
                s = make_reader(fh, validate_crcs=True).get_summary()
        except Exception:  # noqa: BLE001 - mcap on upload bytes; a file without a summary is read message by message
            s = None
        st = s.statistics if s else None
        secs = (st.message_end_time - st.message_start_time) / 1e9 if st and st.message_count else None
        topics = sorted({c.topic for c in s.channels.values()}) if s else []
        item = {"kind": "mcap", "name": Path(f).relative_to(root).with_suffix("").as_posix(), "file": Path(f),
                "seconds": secs, "topics": topics}
        if s is None:
            # no summary (a recorder killed before its footer): every complete message before the cut is read, so
            # the file is priced and labelled for what it holds, and cut_at says where it ends
            item.update(mcap_cut_span(Path(f)))
        items.append(item)
    return items


def mcap_cut_span(path: Path) -> dict:
    """{"seconds", "topics", "cut_at"} of an MCAP file with no summary, from its complete messages read in file order
    (_mcap_stream): the span of their log times, their channels' topics, and how far into the recording the last
    complete message lies. seconds is None when no complete message is left before the cut."""
    first = last = None
    topics = set()
    for _, ch, msg in _mcap_stream(path):
        t = msg.log_time
        first, last = (t, t) if first is None else (min(first, t), max(last, t))
        topics.add(ch.topic)
    if first is None:
        return {"seconds": None, "topics": [], "cut_at": None}
    span = (last - first) / 1e9
    return {"seconds": span, "topics": sorted(topics), "cut_at": span if sensor_cut(path) else None}


# ---------------------------------------------------------------- HDF5

# HDF5 has no schema for robot data, so it is read by what each array is, never by a list of dataset names:
#   - a camera: uint8 frames (N, H, W, 3) or (N, H, W) at least CAMERA_MIN_PX on a side, or N encoded images (JPEG, PNG
#     bytes); its name decides its slot as any camera's does (assign_views)
#   - depth: (N, H, W) of 16-bit integers or floats, too large to be a signal (more than SIGNAL_MAX_VALUES pixels), or
#     any such array named depth; it goes with the camera whose name it shares, else the scene camera
#   - a clock: a rising 1-D (or N x 1) array named for time (time_s, timestamps, stamp, ts), read in seconds, ms, us or
#     ns by its step; it times every array of its length in its group, then in the groups above it
#   - a signal: every other numeric array with one row per sample (a 16 x 16 pressure map, 21 x 3 hand landmarks, a
#     force vector), resampled onto the anchor camera's frames as an MCAP channel is (mcap_signals' rules)
#   - text: strings, one-row records and attributes become the uploader's notes, and one named for the task
#     (instruction, task, prompt, language) the instruction
# Episodes: sibling groups that share one layout (OpenTouch's data/demo_287, robomimic's data/demo_0) are one episode
# each; otherwise the file is one episode (ALOHA's episode_0.hdf5). A file with no camera beside videos holds the
# videos' sensor data (a glove's pressure recorded beside a head camera), as an MCAP with no camera does.
H5_EXT = {".h5", ".hdf5", ".hdf"}
CAMERA_MIN_PX = 64
H5_CONSTANT_MAX = 64              # a numeric array this small with no clock of its length is a setting, kept as a note
TASK_KEY = re.compile(r"(^|_)(instruction|task|task_description|language_instruction|language|prompt|goal)$", re.I)


def _is_image_bytes(b) -> bool:
    b = bytes(b[:8]) if b is not None else b""
    return b.startswith(b"\xff\xd8") or b.startswith(b"\x89PNG")


def _h5_bytes(x) -> bytes | None:
    if isinstance(x, (bytes, bytearray, memoryview)):
        return bytes(x)
    if isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.ndim == 1:
        return x.tobytes()
    if isinstance(x, np.void):
        return bytes(x)
    return None


EPOCH_S = (1.0e9, 4.1e9)       # 2001 to 2099: a recorder clock counting from the epoch lands here in its own unit
# A stream read as an epoch clock steps at 1 Hz to 100 kHz in that unit. Epoch clocks slower than 1 Hz are rare, and a
# top of 10 s would read a 200 Hz clock in nanoseconds from 23 days of uptime as microseconds from the epoch.
EPOCH_STEP_S = (1e-5, 1.0)


def _clock_facts(a: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(finite values, median step, size) of a clock. Its size is the median of its finite values, so a 0 a recorder
    writes before its first stamp does not decide it. Its step is the median between distinct times: a file whose
    channels are written at the same instants (an arm's joints and its health, each stamped alike) repeats every
    time, so half its steps are 0 and their median had been 0, as if it had no clock at all. This says the unit,
    never a row stream's timing precision; tied rows are judged separately (coarse_rows)."""
    ok = np.asarray(a, dtype=np.float64).ravel()
    ok = ok[np.isfinite(ok)]
    steps = np.diff(ok)
    steps = steps[steps != 0]
    step = float(np.median(steps)) if len(steps) else 0.0
    size = abs(float(np.median(ok))) if len(ok) else 0.0
    return ok, step, size





def coarse_issue(name: str, resolution: float) -> dict:
    """A row clock's recorded uncertainty, visible beside the assumed timing of its retained readings."""
    return {"kind": "signal_clock_coarse", "signal": name,
            "what": f"{name} has rows sharing coarse clock stamps about {resolution:g} s apart; tied rows were "
                    "spread in order within each stamp interval, an assumed alignment, never precise arm state"}

def _epoch_scale(a: np.ndarray) -> float | None:
    """The unit a clock's size settles: a clock that counts from the epoch says its unit by its size (only nanoseconds
    put 1.79e18 in this century), provided its step in that unit falls between 10 us and 1 s (EPOCH_STEP_S). A clock
    from boot can also be that size in another unit. OpenTouch's 2.6e12 ns after 43 minutes up is 2.6e9 read as
    milliseconds, which would step 9 hours at 30 fps, and 2e15 ns after 23 days up is 2e9 read as microseconds, which
    would step 5 s at 200 Hz. None when the size settles nothing."""
    ok, step, size = _clock_facts(a)
    for scale in (1e-9, 1e-6, 1e-3, 1.0):
        on_epoch = EPOCH_S[0] <= size * scale <= EPOCH_S[1]
        steps_like_a_stream = len(ok) == 1 or EPOCH_STEP_S[0] <= step * scale <= EPOCH_STEP_S[1]
        if on_epoch and steps_like_a_stream:
            return scale
    return None


def _seconds_scale(a: np.ndarray) -> float:
    """Seconds per unit of a clock: the unit its size settles (_epoch_scale), else the unit its step says (one sample
    every 1.5 ms to 1.5 s, judged on its steps between distinct values, so repeated stamps never shrink it), and for a
    clock that never steps the unit its size says alone. frame_times reads a recorder's per-frame stamps by this same
    rule. A step that also reads as a sample every 0.1 to 1.5 ms in the next smaller unit (a 1 kHz pad in nanoseconds
    steps by 1e6, as a 1 Hz clock in microseconds does) leaves the unit in doubt (clock_unit_doubt); this reading
    is then a guess, which _clocks_in_seconds settles against another clock where it can and reports where not."""
    scale = _epoch_scale(a)
    if scale is not None:
        return scale
    _, step, size = _clock_facts(a)
    if step > 0:
        return 1e-9 if step > 1.5e6 else 1e-6 if step > 1.5e3 else 1e-3 if step > 1.5 else 1.0
    return 1e-9 if size > 1e17 else 1e-6 if size > 1e14 else 1e-3 if size > 1e11 else 1.0


def _seconds(a: np.ndarray) -> np.ndarray:
    """A clock in seconds, in the unit _seconds_scale reads from it."""
    a = np.asarray(a, dtype=np.float64).ravel()
    return a * _seconds_scale(a)


CLOCK_SCALES = (1e-9, 1e-6, 1e-3, 1.0)
CLOCK_UNIT_NAMES = {1e-9: "nanoseconds", 1e-6: "microseconds", 1e-3: "milliseconds", 1.0: "seconds"}
STREAM_STEP_S = (1e-4, 1.5)    # a sampled stream steps once every 0.1 ms (10 kHz) to 1.5 s


def clock_unit_doubt(a: np.ndarray) -> list[float]:
    """The units a clock could be in when nothing on the clock itself settles which: [] when its size settles its unit
    (_epoch_scale), when it never steps, or when only one of CLOCK_SCALES puts its step within STREAM_STEP_S, and
    otherwise every unit that does. The units are 1000 apart, so at most two do."""
    if _epoch_scale(a) is not None:
        return []
    _, step, _ = _clock_facts(a)
    units = [s for s in CLOCK_SCALES if step > 0 and STREAM_STEP_S[0] <= step * s <= STREAM_STEP_S[1]]
    return units if len(units) > 1 else []


def clock_doubt_issue(name: str, doubt: dict) -> dict:
    """A clock whose unit its step leaves in doubt and nothing beside it settled: the reading kept and the other."""
    readings = " or ".join(f"one sample every {doubt['step'] * s:g} s in {CLOCK_UNIT_NAMES[s]}" for s in doubt["units"])
    return {"kind": "clock_unit_assumed", "signal": name,
            "what": f"{name} steps by {doubt['step']:g} per sample, which reads as {readings}. No camera clock or "
                    f"clock of known unit beside it settles which, so it is read in {CLOCK_UNIT_NAMES[doubt['kept']]}, "
                    "an assumption; its seconds may be 1000 times off."}
FAR_FROM_ZERO_STEPS = 1000     # a clock counts from far from zero when its median is more than this many of its steps
RANGE_PERCENTILES = (1, 99)    # a clock's time range, so a stray stamp (a 0 before the first) does not stretch it
SPAN_MATCH = 2.0               # a clock from near zero takes the unit that puts its span within this factor


def _clocks_in_seconds(raw: dict[str, np.ndarray], reference: str | None = None,
                       declared_scales: dict[str, float] | None = None,
                       doubts: dict | None = None) -> dict[str, np.ndarray]:
    """{path: seconds} for the clocks of one episode. Each driver stamps in its own unit: a 1 kHz pad beside a 30 fps
    camera steps by 1e6 in nanoseconds or 1e3 in microseconds, which its step alone reads as microseconds or
    milliseconds. So each clock is read against a reference clock, which is read with its own _seconds_scale.
    - A clock that counts from far from zero (its median more than FAR_FROM_ZERO_STEPS of its own steps, a clock from
      boot or the epoch), beside a reference that does too, takes the unit among CLOCK_SCALES under which its time
      range (its RANGE_PERCENTILES) overlaps the reference's. The units are 1000 apart, so at most one does, whether
      the clock's log runs longer than the camera's clip or covers only part of it. The median and the percentiles
      keep a 0 a recorder writes before its first stamp from putting the clock near zero or stretching its range.
    - A clock or a reference that starts near zero says nothing about its unit by its start, so a sampled stream (at
      least COUNTER_MIN_MESSAGES finite values) takes the unit that puts its span within SPAN_MATCH of the
      reference's. A few event stamps are not a stream and need not span the episode, so they keep their own reading.
    - A clock stuck at one value can share the reference's unit by its size, but gives no row timing. Otherwise,
      and when it has fewer than two finite values, a clock keeps its own _seconds_scale.
    The reference is the camera's clock (reference). Without one, the clock with the largest step is a guess, so it is
    used only when its size settles its unit (_epoch_scale). Otherwise only clocks whose unit their step leaves in doubt
    (clock_unit_doubt) are read, by the same rules, against the clock with the largest step in seconds among those
    whose unit is not in doubt; every other clock keeps its own reading. A clock still in doubt after that keeps its
    own reading too, and is listed in doubts ({path: {"step", "units", "kept"}}, for clock_doubt_issue). A reference
    that does not step forward (one value, or stuck at one) says nothing about units, so then too every clock keeps
    its own reading. Declared scales always take precedence over these inferences."""
    declared_scales = declared_scales or {}
    scale_of = lambda p: declared_scales[p] if p in declared_scales else _seconds_scale(raw[p])
    facts = {p: _clock_facts(a) for p, a in raw.items()}
    doubtful = None
    if reference not in raw:
        guess = max(raw, key=lambda p: facts[p][1], default=None)
        reference = guess if guess is not None and _epoch_scale(raw[guess]) is not None else None
        if reference is None:
            doubtful = {p: units for p in raw if p not in declared_scales and (units := clock_unit_doubt(raw[p]))}
            settled = [p for p in raw if p not in doubtful and facts[p][1] > 0]
            reference = max(settled, key=lambda p: facts[p][1] * scale_of(p), default=None) if doubtful else None
    if reference is None or facts[reference][1] <= 0:
        if doubts is not None:
            doubts.update({p: {"step": facts[p][1], "units": units, "kept": scale_of(p)}
                           for p, units in (doubtful or {}).items()})
        return {p: a * scale_of(p) for p, a in raw.items()}

    def far_from_zero(p):
        _, step, size = facts[p]
        return size > FAR_FROM_ZERO_STEPS * abs(step)

    def bounds(p):
        lo, hi = np.percentile(facts[p][0], RANGE_PERCENTILES)
        return float(lo), float(hi)
    ref_scale = scale_of(reference)
    ref_lo, ref_hi = (x * ref_scale for x in bounds(reference))
    out = {}
    for p, a in raw.items():
        scale, matched = scale_of(p), False
        if (p not in declared_scales and p != reference and len(facts[p][0]) > 1
                and (doubtful is None or p in doubtful)):
            lo, hi = bounds(p)
            if far_from_zero(p) and far_from_zero(reference):
                overlapping = [s for s in CLOCK_SCALES if lo * s <= ref_hi and hi * s >= ref_lo]
                if overlapping:
                    scale, matched = overlapping[0], True
            elif len(facts[p][0]) >= COUNTER_MIN_MESSAGES and hi > lo and ref_hi > ref_lo:
                off = {s: abs(np.log((hi - lo) * s / (ref_hi - ref_lo))) for s in CLOCK_SCALES}
                closest = min(off, key=off.get)
                if off[closest] <= np.log(SPAN_MATCH):
                    scale, matched = closest, True
        if doubts is not None and doubtful and p in doubtful and not matched:
            doubts[p] = {"step": facts[p][1], "units": doubtful[p], "kept": scale}
        out[p] = a * scale
    return out


def declared_clock_unit(metadata) -> tuple[float | None, str | None]:
    """Literal time units constrain normalization; unusable declarations cannot establish seconds."""
    scales = {'s': 1., 'sec': 1., 'secs': 1., 'second': 1., 'seconds': 1.,
              'ms': 1e-3, 'millisecond': 1e-3, 'milliseconds': 1e-3,
              'us': 1e-6, 'microsecond': 1e-6, 'microseconds': 1e-6,
              'ns': 1e-9, 'nanosecond': 1e-9, 'nanoseconds': 1e-9}
    declarations = [metadata[key] for key in ('unit', 'units') if key in metadata]
    if not declarations:
        return None, None
    found = []
    for value in declarations:
        a = np.asarray(value)
        if a.size != 1:
            return None, 'the recorded time unit declaration is not scalar'
        text = a.ravel()[0]
        text = text.decode('utf-8', 'replace') if isinstance(text, bytes) else str(text)
        scale = scales.get(text.strip().lower())
        if scale is None:
            return None, f'the recorded time unit {text!r} is unsupported'
        found.append(scale)
    if len(set(found)) != 1:
        return None, 'the recorded unit and units declarations conflict'
    return found[0], None


def h5_clock_unit(ds) -> tuple[float | None, str | None]:
    return declared_clock_unit(ds.attrs)


def sensor_representation(metadata) -> str | None:
    """Only unambiguous scalar measurement declarations establish a depth representation."""
    sensor_type = metadata.get('sensor_type')
    if sensor_type is None or np.asarray(sensor_type).ndim != 0:
        return None
    sensor_type = np.asarray(sensor_type).item()
    sensor_type = sensor_type.decode('utf-8', 'replace') if isinstance(sensor_type, bytes) else sensor_type
    if not isinstance(sensor_type, str):
        return None
    words = set(tokens(sensor_type))
    families = words & {'depth', 'disparity'}
    if words & {'pressure', 'taxel', 'taxels', 'force', 'forces'}:
        families.add('signal')
    return next(iter(families)) if len(families) == 1 else 'signal' if families else None


def h5_sensor_representation(ds) -> str | None:
    return sensor_representation(ds.attrs)


def h5_kind(name: str, ds) -> str | None:
    """camera, depth, time, signal, text or None (empty, or nothing we read) for one HDF5 dataset."""
    shape, dt = ds.shape, ds.dtype
    if not shape or shape[0] < 1:
        return "text" if dt.kind in "SUO" or dt.names else None
    n = shape[0]
    leaf = name.rsplit("/", 1)[-1]
    if dt.kind == "O" or dt.kind == "V" and not dt.names or (dt.kind == "u" and dt.itemsize == 1 and len(shape) == 1
                                                              and not is_time_name(leaf)):
        try:
            first = _h5_bytes(ds[0])
        except Exception:  # noqa: BLE001 - h5py on upload bytes; a first value that does not read is no encoded camera
            first = None
        if first is not None and _is_image_bytes(first):
            return "camera"
        if dt.kind == "O":
            try:
                return "text" if isinstance(ds[0], (str, bytes)) else None
            except Exception:  # noqa: BLE001 - h5py on upload bytes; an array whose first value does not read is not text
                return None
    if dt.kind in "SU" or dt.names:
        return "text"
    if dt.kind not in "biuf":
        return None
    per = shape[1:]
    if len(per) <= 1 and (not per or per[0] == 1) and n > 1 and is_time_name(leaf):
        # A recorded clock claim remains a clock even when its values cannot order the frames.
        return "time"
    representation = h5_sensor_representation(ds)
    if representation is not None:
        return 'depth' if representation in ('depth', 'disparity') and len(per) == 2 else 'signal'
    measurements = {'pressure', 'taxel', 'taxels', 'force', 'forces'}
    if set(tokens(name)) & measurements:
        return "signal"
    if _picture_axes(per) is not None and (dt == np.uint8 or (dt.kind == "f" and _picture_values(ds))):
        return "camera"
    if len(per) == 2 and min(per) >= CAMERA_MIN_PX:
        if names_depth(leaf) or names_depth(name):
            return "depth"
        if dt == np.uint8:
            return "camera"
    # an array wider than SIGNAL_MAX_VALUES (a point cloud, a flattened picture) is a signal kept as a map, when it fits
    # an array wider than SIGNAL_MAX_VALUES (a point cloud, a flattened picture) is a signal kept as a map or, past the
    # episode's budget, as a summary (h5_signals)
    return "signal"


H5_PICTURE_MIN_PX = 16     # a colour picture (three or four channels) at least this many pixels on a side is a camera


def _picture_axes(per) -> tuple[int, int, bool] | None:
    """(height, width, channel first) of one sample's shape when it is a colour picture: three or four channels last
    (H, W, 3) or first (3, H, W), and at least H5_PICTURE_MIN_PX pixels on a side. A camera had needed 64 pixels and
    uint8 channels last, so a 48 x 48 picture or one stored channel first was no camera at all."""
    per = tuple(int(x) for x in per)
    if len(per) != 3:
        return None
    if per[2] in (3, 4) and min(per[:2]) >= H5_PICTURE_MIN_PX:
        return per[0], per[1], False
    if per[0] in (3, 4) and min(per[1:]) >= H5_PICTURE_MIN_PX:
        return per[1], per[2], True
    return None


PICTURE_SAMPLE_FRAMES = 5


def _picture_frames(ds) -> np.ndarray | None:
    """PICTURE_SAMPLE_FRAMES samples spread over an array (the first, the last and between), as float64."""
    try:
        n = len(ds)
        idx = sorted({int(x) for x in np.linspace(0, n - 1, PICTURE_SAMPLE_FRAMES)}) if n else []
        return np.stack([np.asarray(ds[i], dtype=np.float64) for i in idx]) if idx else None
    except Exception:  # noqa: BLE001 - h5py on upload bytes; the scale is not judged, frames are named when written
        return None


def _picture_values(ds) -> bool:
    """Whether a float array reads as a picture: finite values from 0 to 1, or 0 to 255, in frames spread over it, not
    its first alone (a flow field can start still and then reach hundreds)."""
    a = _picture_frames(ds)
    return bool(a is not None and a.size and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 255)


def picture_scale(ds) -> float:
    """255 for a float picture stored 0 to 1 (judged on frames spread over it), else 1."""
    if ds.dtype.kind != "f":
        return 1.0
    a = _picture_frames(ds)
    return 255.0 if a is not None and a.size and float(np.nanmax(a)) <= 1.0 else 1.0


def picture(a: np.ndarray, scale: float = 1.0):
    """One sample of an HDF5 camera as an RGB or grey PIL image: channels moved last when stored first, floats times
    scale (255 for a picture stored 0 to 1) and clipped to 0 to 255, a fourth channel dropped."""
    from PIL import Image
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[2] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    if a.dtype != np.uint8:
        a = np.clip(np.nan_to_num(a.astype(np.float64) * scale), 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 4:
        a = a[:, :, :3]
    return Image.fromarray(np.ascontiguousarray(a)).convert("RGB")


def _h5_datasets(g, base: str = "") -> list[tuple[str, object]]:
    import h5py
    from prepare.hdf_metadata import objects
    return [(p, obj) for p, obj in objects(g, base) if isinstance(obj, h5py.Dataset)]


def h5_episodes(f) -> list[str]:
    """Named recording groups share a sibling layout; a lone numbered take owns every recorded stream.
    Publisher recording words may have prefixes or suffixes. Camera/actor component names and similar layouts
    alone do not establish separate recordings, so ambiguous groups remain together with their original streams.
    """
    import h5py

    def layout(g):
        return frozenset(p for p, _ in _h5_datasets(g))

    def is_numbered(name):
        parts = tokens(name)
        m = TAKE_WORD.fullmatch(parts[0]) if parts else None
        return bool(m and ((len(parts) == 1 and m[2]) or
                           (len(parts) == 2 and not m[2] and parts[1].isdigit())))

    def is_recording(name):
        parts = tokens(name)
        # A publisher can name a take rather than number it. A recording word does not override a
        # component identity, such as left_recording or camera_recording, within one recording.
        components = {"left", "right", "actor", "robot", "sensor", "component", "arm", "device"}
        if camera_named(name) or set(parts) & components:
            return False
        return any(TAKE_WORD.fullmatch(word) for word in parts)

    def owns_recording(groups):
        if not any(h5_streams(f, group)['camera'] for group in groups):
            return False
        whole = h5_streams(f, '')
        local = lambda p: any(p.startswith(group + '/') for group in groups)
        settings = {'calibration', 'configuration', 'config', 'settings'}
        streams = [s['path'] for kind in ('camera', 'depth', 'signal') for s in whole[kind]
                   if kind != 'signal' or s['clock'] or not set(tokens(s['path'])) & settings]
        streams += list(whole['native_clock'])
        return (all(local(p) for p in streams + whole['unused']) and
                all(local(s['path']) or f[s['path']].size <= H5_CONSTANT_MAX for s in whole['text']))
    from prepare.hdf_metadata import children, object_id
    queue, visited = [("", f)], {object_id(f)}
    while queue:
        path, g = queue.pop(0)
        kids = []
        for k, obj in children(g):
            if isinstance(obj, h5py.Group) and object_id(obj) not in visited:
                visited.add(object_id(obj))
                kids.append((k, obj))
        lays = {k: layout(kg) for k, kg in kids}
        lays = {k: lay for k, lay in lays.items() if lay and is_recording(k)}
        # siblings that share most of one layout are episodes: a demo that also records one more array (or one fewer)
        # is still a demo, never dropped for it
        similar = lambda a, b: len(a & b) * 2 >= max(len(a), len(b))
        best = max(([k2 for k2, l2 in lays.items() if similar(l1, l2)] for l1 in lays.values()), key=len, default=[])
        if len(best) >= 2:
            groups = [f"{path}/{k}" if path else k for k in sorted(best, key=_natural)]
            if owns_recording(groups):
                return groups
        numbered = []
        for k in lays:
            if is_numbered(k):
                numbered.append(f"{path}/{k}" if path else k)
        if len(numbered) == 1:
            if owns_recording(numbered):
                return numbered
        queue += [(f"{path}/{k}" if path else k, kg) for k, kg in kids]
    return [""]


def _natural(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


FRAME_RATE_NAME = re.compile(r"^(fps|frame_?rate|control_?freq|control_?frequency)$", re.I)
GENERIC_RATE_NAME = re.compile(r"^(frequency|freq|hz|rate)$", re.I)
FPS_RANGE = (1, 1000)


def h5_fps(f, group: str, represented: dict | None = None) -> float | None:
    """A frame rate the file states in the attributes of the episode's group or a group above it. In order, the first
    found wins: an attribute with a frame rate's name (fps, frame_rate, control_freq), nearest group first up to the
    root; then a frame rate's name inside an attribute that holds JSON (robomimic's env_args keeps
    env_kwargs.control_freq), nearest group first; then an attribute with a generic name (rate, hz, freq), nearest
    group first. An attribute named for the frame rate is the file's own statement about its frames, JSON holds a
    configuration, and a generic name only counts where the file says it plainly: a configuration's {"sensors": {"imu":
    {"rate": 200}}} is a sensor's rate, never the frames'. A rate counts only within FPS_RANGE, a bool is not one, and
    per-camera rates ({"fps": {"cam_high": 30, "cam_wrist": 30}}) count when they all agree."""
    def number(v):
        try:
            x = np.asarray(v).ravel()[0]
            if isinstance(x, (bool, np.bool_)):
                return None
            x = float(x)
        except (TypeError, ValueError, IndexError, OverflowError):  # a value that is not one number is not a number
            return None
        return x if FPS_RANGE[0] <= x <= FPS_RANGE[1] else None

    def rate_value(v):
        if isinstance(v, dict):
            rates = {number(x) for x in v.values()}
            return rates.pop() if len(rates) == 1 and None not in rates else None
        return number(v)

    def rate_in(key, value, names):
        # the first value under one of names, in document order; a list's items go under the list's own name
        todo = [(key, value, '')]
        while todo:
            k, v, pointer = todo.pop()
            x = rate_value(v) if names.match(str(k)) else None
            if x is not None:
                return x, pointer
            if isinstance(v, dict):
                todo += [(child, item, pointer + '/' + str(child).replace('~', '~0').replace('/', '~1'))
                         for child, item in reversed(list(v.items()))]
            elif isinstance(v, list):
                todo += [(k, item, pointer + '/' + str(i)) for i, item in reversed(list(enumerate(v)))]
        return None, None

    def attrs(g):
        # {"direct": each attribute as it is, "in JSON": each attribute that holds JSON (a string, bytes, or a
        # one-element string array), parsed}
        direct, in_json = [], []
        from prepare.hdf_metadata import attribute_values
        for k, v in attribute_values(g):
            text = v.ravel()[0] if isinstance(v, np.ndarray) and v.size == 1 and v.dtype.kind in "OSU" else v
            if isinstance(text, bytes):
                text = text.decode("utf-8", "replace")
            if isinstance(text, str) and text.lstrip()[:1] in ("{", "["):
                try:
                    in_json.append((k, json.loads(text)))
                except (ValueError, RecursionError):
                    pass                          # malformed, or nested deeper than the parser goes
            else:
                direct.append((k, v))
        return {"direct": direct, "in JSON": in_json}

    parts = [p for p in group.split("/") if p]
    nearest_first = [("/".join(parts[:i]), attrs(f["/".join(parts[:i])] if i else f))
                     for i in range(len(parts), -1, -1)]
    precedence = (("direct", FRAME_RATE_NAME), ("in JSON", FRAME_RATE_NAME), ("direct", GENERIC_RATE_NAME))
    for kind, names in precedence:
        for obj, group_attrs in nearest_first:
            for key, value in group_attrs[kind]:
                x, pointer = rate_in(key, value, names)
                if x is not None:
                    if represented is not None:
                        from label.source_eligibility import mark_hdf
                        mark_hdf(represented, str(Path(f.filename).resolve()), obj, key,
                                 pointer if kind == 'in JSON' else None)
                    return x
    return None


def h5_streams(f, group: str) -> dict:
    """What one episode's group holds: {"camera": [...], "depth": [...], "signal": [...], "text": [...], "clock": {path:
    seconds}}, each stream {"path", "name" (its path inside the episode), "n", "clock" (the path of the clock that times
    it, or None)}."""
    g = f[group] if group else f
    import h5py
    from prepare.hdf_metadata import objects
    source_issues = []
    items = [(p, obj) for p, obj in objects(g, issues=source_issues) if isinstance(obj, h5py.Dataset)]
    kinds = {p: h5_kind(p, ds) for p, ds in items}
    # raw until the streams are paired with their clocks by length, then in seconds read against a camera's clock
    native, clocks = {}, {}
    declared_scales, clock_issues = {}, source_issues
    for p, ds in items:
        if kinds[p] != 'time':
            continue
        try:
            with allow_quiet(quiet_allowance(getattr(ds, 'nbytes', 0))):     # one native read of the whole array
                native[p] = np.asarray(ds[()])
            clocks[p] = np.asarray(native[p], dtype=np.float64).ravel()
        except OSError:
            clocks[p] = np.full(ds.size, np.nan)
            clock_issues.append({'kind': 'signal_timestamp_invalid', 'signal': p,
                'what': f'{p} contains unreadable HDF5 timestamp chunks. Its clock is unverified; '
                        'camera rows use an assumed presentation cadence. Original timestamps remain in the source.'})
    for p, ds in items:
        if p not in clocks:
            continue
        scale, error = h5_clock_unit(ds)
        if error:
            clocks[p] = np.full(clocks[p].shape, np.nan)
            clock_issues.append({'kind': 'clock_units_unresolved', 'signal': p,
                                 'what': f'{p}: {error}; no measured seconds or clock alignment are assigned. '
                                         'Original values and declarations remain in the source; camera rows use '
                                         'an explicitly assumed presentation cadence.'})
        elif scale is not None:
            declared_scales[p] = scale
    out = {"camera": [], "depth": [], "signal": [], "text": [], "clock": clocks, "unused": [],
           "native_clock": native, "clock_issues": clock_issues}
    for p, ds in items:
        k = kinds[p]
        if k == "time":
            continue
        if k is None:
            if ds.shape and ds.shape[0] > 1 and ds.dtype.kind in "biuf":
                out["unused"].append(f"{p} ({' x '.join(map(str, ds.shape[1:]))} values per sample, which no "
                                     "reader reads)")
            continue
        n = int(ds.shape[0]) if ds.shape else 0
        if k == "signal" and not any(len(t) == n for t in clocks.values()) and ds.size <= H5_CONSTANT_MAX:
            k = "text"                    # a calibration or a setting (a 4 x 4 transform), not a sample per frame
        # the clock beside it with its length, in its own group first, then in each group above it
        clock = None
        parts = p.split("/")[:-1]
        parent = lambda c: c.rsplit("/", 1)[0] if "/" in c else ""
        for i in range(len(parts), -1, -1):
            pre = "/".join(parts[:i])
            cands = [c for c, t in clocks.items() if len(t) == n and parent(c) == pre]
            if cands:
                clock = sorted(cands)[0]
                break
        out[k].append({"path": f"{group}/{p}" if group else p, "name": p, "n": n, "clock": clock})
    camera_clock = next((c["clock"] for c in out["camera"] if c["clock"]), None)
    doubts = {}
    out["clock"] = _clocks_in_seconds(clocks, reference=camera_clock, declared_scales=declared_scales, doubts=doubts)
    clock_issues.extend(clock_doubt_issue(p, doubt) for p, doubt in doubts.items())
    # names inside the episode: a group every camera and signal sits under (OpenTouch's data/demo_023/ in a file of one
    # demo) says nothing about any one of them, so it is left off their names
    timed = out["camera"] + out["depth"] + out["signal"]
    if timed:
        common = os.path.commonprefix([x["name"].split("/")[:-1] for x in timed])
        if common:
            cut = len("/".join(common)) + 1
            for x in timed:
                x["name"] = x["name"][cut:]
    return out


def h5_text(f, group: str, texts: list[dict], issues: list | None = None) -> tuple[str | None, dict]:
    """(instruction, notes) from an episode's strings and records and the attributes of its group and the file."""
    notes, instr = {}, None
    from prepare.hdf_metadata import value as val

    def task_text(v):
        while isinstance(v, list) and len(v) == 1:
            v = v[0]
        return v.strip() if isinstance(v, str) and 0 < len(v) < 400 else None
    def unread(name, error):
        # a text array that does not read is left out of the notes and named, the others are kept
        if issues is not None:
            issues.append({"kind": "metadata_unreadable", "signal": name,
                           "what": f"The HDF5 text {name} could not be read ({type(error).__name__}), so it is not "
                                   "among the episode's notes."})
    for s in texts:
        try:
            v = val(f[s["path"]][()])
        except Exception as error:  # noqa: BLE001 - h5py on upload bytes raises many types; named by unread
            unread(s["name"], error)
            continue
        notes[s["name"]] = v
        if instr is None and TASK_KEY.search(s["name"].rsplit("/", 1)[-1]):
            instr = task_text(v)
    if group:
        # what the file keeps beside its episodes (a camera's calibration, a setting): small arrays and strings outside
        # every episode group, as notes of each episode
        eps = set(h5_episodes(f))
        for p, ds in _h5_datasets(f):
            if any(p == e or p.startswith(e + "/") for e in eps) or ds.size is None or ds.size > H5_CONSTANT_MAX:
                continue
            try:
                notes[f"file {p}"] = val(ds[()])
            except Exception as error:  # noqa: BLE001 - h5py on upload bytes raises many types; named by unread
                unread(f"file {p}", error)
                continue
    from prepare.hdf_metadata import attribute_values
    for where, g in (("episode", f[group] if group else None), ("file", f)):
        if g is None:
            continue
        for k, v in attribute_values(g, issues=issues):
            v = val(v)
            notes[f"{where} attribute {k}"] = v
            if instr is None and TASK_KEY.search(str(k)):
                instr = task_text(v)
    return instr, notes


def plan_hdf5(det: dict, root: Path) -> list[dict]:
    """One item per episode of every HDF5 file (h5_episodes), with its length from its clocks or its stated rate.
    The files are read in a child process (prepare.isolation), as read_episode reads an episode: when it stops
    responding or dies, each file is read in a child of its own, and a file whose reader stops again is read with
    its attributes unread, so one damaged file never stops the planning of the others."""
    from prepare.isolation import ReaderStopped, run_isolated
    from prepare.hdf_metadata import current_sources
    files, sources = list(det["files"]), current_sources()
    try:
        return run_isolated(with_hdf5_sources, sources, plan_hdf5_files, files, root)
    except ReaderStopped:
        pass                            # one file stopped the reader: each is planned alone below
    items = []
    for fpath in files:
        try:
            items.extend(run_isolated(with_hdf5_sources, sources, plan_hdf5_files, [fpath], root))
            continue
        except ReaderStopped:
            pass
        try:
            items.extend(run_isolated(with_hdf5_sources, sources, plan_hdf5_files, [fpath], root, mode='cameras'))
        except ReaderStopped as stopped:
            items.append(hdf5_unplanned(fpath, root, f"the HDF5 file could not be read; its reader {stopped}"))
    return items


def hdf5_unplanned(fpath, root: Path, why: str) -> dict:
    return {"kind": "hdf5", "name": Path(fpath).relative_to(root).with_suffix("").as_posix(), "file": Path(fpath),
            "group": "", "seconds": None, "has_camera": False, "error": why}


def plan_hdf5_files(files: list, root: Path) -> list[dict]:
    """plan_hdf5's items for these files, read in this process."""
    from prepare.isolation import progress
    items = []
    for fpath in files:
        try:
            with open_hdf5(fpath) as f:
                groups = h5_episodes(f)
                for g in groups:
                    st = h5_streams(f, g)
                    cams = st["camera"]
                    secs = None
                    if cams:
                        c0 = cams[0]
                        if c0["clock"]:
                            t = st["clock"][c0["clock"]]
                            shown, note = presentation_clock(t, h5_fps(f, g))
                            if note and note.get("clock_problem"):
                                t = shown
                            secs = float(t[-1] - t[0]) + (float(np.median(np.diff(t))) if len(t) > 1 else 0.0)
                        else:
                            secs = c0["n"] / (h5_fps(f, g) or 30.0)
                    rel = Path(fpath).relative_to(root).with_suffix("").as_posix()
                    items.append({"kind": "hdf5", "name": f"{rel}/{g.rsplit('/', 1)[-1]}" if g else rel,
                                  "file": Path(fpath), "group": g, "seconds": secs, "has_camera": bool(cams)})
        except Exception as e:  # noqa: BLE001 - h5py on upload bytes raises many types; named by hdf5_unplanned
            items.append(hdf5_unplanned(fpath, root, f"the HDF5 file could not be opened ({type(e).__name__})"))
        progress()
    return items




def overlaps(t: np.ndarray, q: np.ndarray) -> bool:
    """Whether readings at times t fall anywhere in the footage's frame times q."""
    return len(t) > 0 and len(q) > 0 and float(t[-1]) >= float(q[0]) and float(t[0]) <= float(q[-1])


OUTSIDE_FOOTAGE = "outside the footage"      # the end of why a stream recorded none of the footage (outside_words)


def outside_words(t: np.ndarray, q: np.ndarray) -> str:
    return f"recorded from {t[0] - q[0]:.1f} s to {t[-1] - q[0]:.1f} s, {OUTSIDE_FOOTAGE}"


def not_finite(name: str, a: np.ndarray, t: np.ndarray, zero: float, out: Signals) -> np.ndarray:
    """a (rows of readings at times t) with every value that is not a finite number NaN, and, when any is an inf or a
    NaN beside finite values in its row, a data issue on out (signal_not_finite) giving how many and from the first to
    the last such reading in seconds after zero (the footage's first frame). One bad value had dropped a whole
    signal; now only that value is missing. A row with no finite value is a gap, which write_signals records. A wide
    signal stays float32 (float_rows), and a fresh array of floats is changed in place, never copied."""
    a = float_rows(a)
    fin = np.isfinite(a)
    if fin.all():
        return a
    bad = ~fin & (np.isinf(a) | fin.any(axis=1, keepdims=True))
    if bad.any():
        rows = np.flatnonzero(bad.any(axis=1))
        t = np.asarray(t, dtype=np.float64)
        out.issues.append({"kind": "signal_not_finite", "signal": name,
                           "what": f"{name} has {int(bad.sum())} value{'s' if bad.sum() != 1 else ''} that "
                                   f"{'are' if bad.sum() != 1 else 'is'} not a finite number in {len(rows)} reading"
                                   f"{'s' if len(rows) != 1 else ''}; {'they were' if bad.sum() != 1 else 'it was'} "
                                   "read as missing",
                           "t0_s": float(t[rows[0]] - zero), "t1_s": float(t[rows[-1]] - zero)})
    a[~fin] = np.nan
    return a


def h5_signal_metadata(ds, summarised=False) -> dict:
    """Declared sensor semantics, preserving attribute arrays and decoding HDF5 byte strings."""
    def value(x):
        if isinstance(x, bytes):
            return x.decode('utf-8', 'replace')
        if isinstance(x, (np.ndarray, np.generic)):
            return value(x.tolist())
        if isinstance(x, (list, tuple)):
            return [value(y) for y in x]
        return x
    from prepare.hdf_metadata import attribute_values
    metadata = signal_metadata({k: value(v) for k, v in attribute_values(ds, SIGNAL_METADATA_KEYS)})
    if summarised:
        metadata = summary_metadata(metadata)
    return metadata


def h5_signals(f, streams: dict, q_abs: np.ndarray, fps: float | None, n_anchor: int,
               presentation_q: np.ndarray | None = None) -> Signals:
    """Every signal of an episode on the anchor camera's frames: by its own clock, as mcap_signals places a channel
    (nearest sample, NaN where none is near, so a signal that starts or ends inside the footage is NaN outside its
    readings, and left out only when it records nothing inside the footage), or, with no clock, one row per anchor
    frame when it has as many rows as the anchor has frames. A value that is not finite is NaN (not_finite). Every
    array kept carries the file's name as its origin, the name its file's own claims carry (h5_claims), so a
    declaration in one file of an upload never names another file's arrays."""
    out = Signals()
    origin = Path(str(getattr(f, "filename", "") or "")).name or None
    out.issues.extend(streams.get('clock_issues') or [])
    from prepare.value_names import h5_claims
    out.claims += h5_claims(f, [s["path"] for s in streams["signal"]])
    from prepare.publisher_schemas import hdf5_candidates, with_candidate
    publisher_candidates = hdf5_candidates(f, streams)
    recorded_q = np.asarray(q_abs, dtype=np.float64)
    q, camera_note = presentation_clock(recorded_q, fps)
    if presentation_q is not None:
        q = np.asarray(presentation_q, dtype=np.float64)
    span = float(q[-1] - q[0]) if len(q) > 1 else 0.0
    for s in streams["signal"]:
        ds = f[s["path"]]
        if ds.dtype.kind not in "biuf":
            continue
        shape = list(ds.shape[1:])
        width = int(np.prod(shape)) if shape else 1
        from prepare.hdf_metadata import NumericRows
        readable = NumericRows(ds, out.issues)
        summarised = None
        if not out.fits(len(ds), width) and width > len(SUMMARY_NAMES):
            # past the running total an episode's signals hold: read a block of rows at a time into its summary
            a, summarised, shape = summarise_rows(readable), width, [len(SUMMARY_NAMES)]
        else:
            with allow_quiet(quiet_allowance(getattr(ds, 'nbytes', 0))):
                a = float_rows(readable[()])
        metadata = h5_signal_metadata(ds, bool(summarised))
        if not summarised:
            metadata = with_candidate(metadata, publisher_candidates.get(s['path']), shape)
        a = a.reshape(len(a), -1) if a.ndim > 1 else a[:, None]
        if not a.shape[1]:
            continue
        from prepare.value_names import dataset_names
        names = list(SUMMARY_NAMES) if summarised else dataset_names(ds, a.shape[1])
        same_assumed_rows = (s["clock"] and camera_note is not None and len(a) == len(q)
                          and np.array_equal(streams["clock"][s["clock"]], recorded_q, equal_nan=True))
        if same_assumed_rows:
            # Every retained row keeps its recorded value. Shared unusable stamps only establish assumed row order.
            v, rate, far, var = not_finite(s["name"], a, q, q[0], out), fps, None, None
            coarse = 0.0
        elif s["clock"]:
            raw_t = streams["clock"][s["clock"]]
            _, signal_note = presentation_clock(raw_t, fps)
            if signal_note and signal_note.get("clock_problem"):
                problem = signal_note["clock_problem"]
                unit_problem = any(i.get('signal') == s['clock'] for i in streams.get('clock_issues') or [])
                if unit_problem:
                    problem = 'unresolved units'
                what = ('unresolved unit declarations' if unit_problem else
                        'nonfinite values' if problem == 'nonfinite' else 'backwards steps')
                source_rows, camera_frames = len(ds), n_anchor
                matched = source_rows == camera_frames and len(a) == len(q)
                placement = (f"Its {source_rows} original rows are placed one row per frame against "
                             f"{camera_frames} original camera frames as an assumption." if matched else
                             f"Its {source_rows} original rows are not placed against {camera_frames} original "
                             "camera frames; the readings remain in the source file.")
                out.issues.append({"kind": "signal_timestamp_invalid", "signal": s["name"],
                    "clock_problem": problem, "source_rows": source_rows, "camera_frames": camera_frames,
                    "what": f"The recorded clock {s['clock']} for {s['name']} contains {what}; it cannot "
                            f"establish measured placement for every row on the footage. {placement}"})
                if not matched:
                    out.left_out.append((s["name"], f"{len(a)} rows with an unusable clock, while the camera "
                                                      f"has {len(q)} frames"))
                    continue
                out.add(s["name"], not_finite(s["name"], a, q, q[0], out),
                        shape=shape if len(shape) > 1 else None, names=names, source=f"HDF5 dataset {s['path']}",
                        metadata=metadata, origin=origin)
                out.meta[s["name"]].update(aligned_by=ALIGNED_ROWS, clock_problem=problem,
                                           source_rows=source_rows, camera_frames=camera_frames)
                if summarised:
                    out.meta[s["name"]]["summary_of"] = summarised
                    out.issues.append(summary_issue(s["name"], summarised))
                continue
            t, coarse = coarse_rows(raw_t)
            if coarse is not None:
                out.issues.append(coarse_issue(s["name"], coarse))
            if span <= 0 or len(t) < 2:
                continue
            if not overlaps(t, q):
                out.left_out.append((s["name"], outside_words(t, q)))
                continue
            # a signal that starts or ends inside the footage is NaN outside its readings (write_signals records the
            # span), and a value that is not finite is NaN where it is (not_finite)
            a = not_finite(s["name"], a, t, q[0], out)
            v, var, n_gaps = place_on_frames(t, a, q)
            far = np.zeros(len(q), dtype=bool)
            far[:n_gaps] = True               # only its count is kept (meta "gaps")
            rate = len(t) / max(float(t[-1] - t[0]), 1e-9)
            if var is not None and a.shape[1] <= VARIATION_MAX_VALUES and _variation_matters(s["name"], v, var):
                vn = f"{s['name']} variation within each frame"
                variation_metadata = {k: v for k, v in metadata.items()
                                      if k in ('unit', 'units', 'coordinate_frame', 'sensor_type')}
                out.add(vn, var, shape=shape if len(shape) > 1 else None, names=names,
                        source=f"HDF5 dataset {s['path']}", metadata=variation_metadata, origin=origin)
                out.meta[vn]["variation_of"] = s["name"]
                if coarse is not None:
                    out.meta[vn]["aligned_by"] = COARSE_CLOCK
        elif len(a) == n_anchor:
            v, rate, far, var = not_finite(s["name"], a, q, q[0], out), fps, None, None
        else:
            out.left_out.append((s["name"], f"{len(a)} rows and no clock, while the camera has {n_anchor} frames"))
            continue
        out.add(s["name"], v, shape=shape if len(shape) > 1 else None, names=names,
                source=f"HDF5 dataset {s['path']}", metadata=metadata, origin=origin)
        if s["clock"] and coarse is not None:
            out.meta[s["name"]]["aligned_by"] = (ALIGNED_CAMERA if camera_note and camera_note.get("clock_problem")
                                                       else COARSE_CLOCK)
        if same_assumed_rows and camera_note.get("clock_problem"):
            out.meta[s["name"]].update(clock_problem=camera_note["clock_problem"],
                                       source_rows=len(ds), camera_frames=n_anchor)
        if summarised:
            out.meta[s["name"]]["summary_of"] = summarised
            out.issues.append(summary_issue(s["name"], summarised))
        if rate:
            out.meta[s["name"]]["rate_hz"] = round(float(rate), 2)
        if far is not None and far.any():
            out.meta[s["name"]]["gaps"] = int(far.sum())
    return out


# An HDF5 array is the episode's recorded state when its own name says so: ALOHA's observations/qpos, a recorder's
# state or robot_state, or joint_positions. It is then read by the same rule as a LeRobot observation.state
# (state_layout). An array named for joint positions names every value a joint, so DROID's seven Franka joints are not
# taken for six joints and a gripper; robomimic's obs/robot0_joint_pos is not named as the state and stays a signal.
# An array under a group named for the action (DROID's action/joint_position) is a command, never the state. Beside
# videos, the arrays of several HDF5 files carry their file's name first ("robot qpos", h5_file_signals); h5_state
# reads the name after that file name, so a space inside an array's own name ("gripper state") is never a separator.
H5_STATE_NAME = re.compile(r"(^|/)(qpos|state|states|robot_state|joint_positions?|joint_pos)$", re.I)
H5_JOINT_ACTION = re.compile(r"(^|/)joint_action(?:/vector)?$", re.I)
H5_JOINT_ARRAY = re.compile(r"(^|/)joint_pos(itions?)?$", re.I)
H5_ACTION_NAME = re.compile(r"(^|/)actions?$", re.I)
H5_ACTION_GROUP = re.compile(r"(^|/)actions?/", re.I)


def h5_state(signals: Signals, rig: str, q: np.ndarray, files: list[str] | None = None,
             identity_ctx: dict | None = None, own_file: str | None = None) -> tuple:
    """(state, action, value names, the state array's name, note) of an HDF5 episode, from its signals (h5_signals,
    already on the anchor camera's frames, at times q). The arrays named as the state (H5_STATE_NAME, outside an action
    group) are tried shortest name first, and the first that state_layout lays out with the names the file gives its
    values is the state; the array named as the action goes with it when it has the state's shape. A frame with no
    reading (a clocked array that starts or ends within the edge slack of the footage, edge_slack, which h5_signals
    keeps) is filled as joint_state fills an MCAP arm's frames (fill_rows), so an HDF5 state is accepted wherever an
    MCAP one is, and a longer gap leaves it unread with the gap's time in the note.
    Both leave the signals when the state is read; otherwise they stay, and note gives the first array's reason, named.
    All None on a head camera, which has no state and no note about one, or when no array is named as the state.
    files are the names of the HDF5 files whose arrays carry them first (h5_file_signals), passed over to read each
    array's own name. identity_ctx retains each selected group's source claims before their metadata is removed.
    own_file is the name of the HDF5 file the episode's cameras are read from: its arrays are tried by the name they
    were read under, so another file's array of the same name, which puts each one's file name first
    (Signals.distinct_name), never moves the episode's own array behind it."""
    if rig == "ego_head":
        return None, None, None, None, None
    meta = getattr(signals, "meta", {}) or {}
    left_out = dict(getattr(signals, "left_out", []) or [])

    def own(k):
        # an array's own name, after the HDF5 file's name that h5_file_signals puts first
        stem = next((f for f in files or () if k.startswith(f"{f} ")), None)
        return k[len(stem) + 1:] if stem else k
    def physical(k):
        source = (meta.get(k) or {}).get("source")
        return source.removeprefix("HDF5 dataset ") if isinstance(source, str) and source.startswith("HDF5 dataset ") else own(k)
    def named(k):
        paths = (own(k), physical(k))
        if any((match := H5_JOINT_ACTION.search(path)) and _names_word(path[:match.start()], COMMAND_WORDS)
               for path in paths):
            return False
        return (any(H5_STATE_NAME.search(path) or H5_JOINT_ACTION.search(path) for path in paths)
                and not any(H5_ACTION_GROUP.search(path) for path in paths))
    origins, fields = getattr(signals, "origins", {}) or {}, getattr(signals, "fields", {}) or {}

    def rank(k):
        n = fields.get(k, k) if own_file and origins.get(k) == own_file else k
        return len(n), n
    cands = sorted({k for k in [*signals, *left_out] if named(k)}, key=rank)

    q = np.asarray(q, dtype=np.float64)

    def filled(a, kind):
        # frames with no reading take the readings around them across no gap longer than the slack (fill_rows), else
        # (None, why): no frame has a reading, or a gap is longer
        ok = np.isfinite(a).all(axis=1)
        if not ok.any():
            return None, "has no reading on any frame"
        if ok.all():
            return a, None
        rows, gap = fill_rows(q, q[ok], a[ok])
        if rows is not None:
            if kind == "ee_pose" and ok.sum() > 1:
                from scipy.spatial.transform import Rotation, Slerp
                missing_times = np.clip(q[~ok], q[ok][0], q[ok][-1])
                for start in range(0, a.shape[1], JOINT_DIMS):
                    angles = slice(start + 3, start + 6)
                    rotations = Rotation.from_euler("xyz", a[ok, angles])
                    rows[~ok, angles] = Slerp(q[ok], rotations)(missing_times).as_euler("xyz")
            rows[ok] = a[ok]  # Recorded rows keep their original angular representation.
        return rows, (gap_words(gap, q[0]) if gap else None)
    notes, read, failed, filled_at, qualified = [], [], {}, {}, {}

    def qualify(k, issues=None):
        # each state or command array by the one rule every reader qualifies them by (qualified_state), once
        if k not in qualified:
            values = np.asarray(signals[k], dtype=np.float64)
            value_names = (meta.get(k) or {}).get("names")
            qualified[k] = qualified_state(values, value_names, None,
                                           state_units(meta.get(k) or {}, value_names, values.shape[1]), rig, k,
                                           issues)
        return qualified[k]
    source_claims = {name: physical(name) if H5_JOINT_ACTION.search(physical(name)) else name for name in cands}

    def unsided(name):
        # an array's own name without its side words, so left/qpos and right/qpos in one file, like left.h5's and
        # right.h5's qpos, are the same array of each side
        return " ".join(w for w in tokens(own(name)) if side_of(w) is None)

    def fail(name, text, why):
        # why an array named as the state is not read (a StateNote, STATE_WHY), kept by the side its name says and its
        # name without that side, so only the other side's same array of the arm read (qpos against qpos) cancels a
        # two arm state
        note = StateNote(text, why) if text else None
        notes.append(note)
        failed.setdefault((side_of(name), unsided(name)), note)
    for name in cands:
        if name not in signals:
            # a state recorded outside the footage covers none of it ("short"); rows with no clock to line them up
            # by are not a layout the checks read ("layout")
            fail(name, f"Labelled from the video, because the recorded state {name} could not be placed on the "
                         f"camera's frames ({left_out[name]}).",
                 "short" if left_out[name].endswith(OUTSIDE_FOOTAGE) else "layout")
            continue
        if ((meta.get(name) or {}).get("aligned_by") == ALIGNED_CAMERA
                or (meta.get(name) or {}).get("clock_problem")):
            fail(name, f"Labelled from the video, because {name} has an unusable recorded clock; its row "
                       "placement on camera frames is assumed, so it is given as a signal.", "assumed_clock")
            continue
        if (meta.get(name) or {}).get("aligned_by") == COARSE_CLOCK:
            fail(name, f"Labelled from the video, because {name} has coarse clock stamps shared by several rows; "
                       "their timing within each stamp interval is assumed, so it is given as a signal.",
                 "assumed_clock")
            continue
        a = np.asarray(signals[name], dtype=np.float64)
        names = (meta.get(name) or {}).get("names")
        dims = a.shape[1]
        if H5_JOINT_ACTION.search(physical(name)) and not (
                names and len(names) == dims and dims in (7, 14)
                and all(names_gripper(names[i + 6]) for i in range(0, dims, 7))
                and all(names_joint(names[i + j]) and not names_gripper(names[i + j])
                        for i in range(0, dims, 7) for j in range(6))) \
                and joint_arms(dims, rig, names) is None:
            fail(name, f"The recorded array {physical(name)} has an ambiguous action or state meaning without "
                       "named joints and then a gripper per arm; its original values remain a signal.", "layout")
            continue
        if names is None and H5_JOINT_ARRAY.search(own(name)) and dims in (7, 14):
            # the file names no value, but the array's name says every value is a joint, so there is no gripper
            fail(name, f"Labelled from the video: the array's name says every value is a joint, so its {dims} values "
                         f"are {dims} joints and no gripper, and our checks read "
                         + ("named joints and then a gripper per arm." if rig == "teleop_arms" else
                            "a 6D pose and an opening per gripper.") + f" The recorded state is the HDF5 array {name}.",
                 "layout")
            continue
        kind, note, a, _, _ = qualify(name, getattr(signals, "issues", None))
        if kind == "none":
            fail(name, f"{note} The recorded state is the HDF5 array {name}." if note else None, "layout")
            continue
        miss = np.flatnonzero(~np.isfinite(a).all(axis=1))
        a, why = filled(a, kind)
        if a is None:
            fail(name, f"Labelled from the video: the recorded state {name} has no reading on any frame."
                         if why == "has no reading on any frame" else
                         f"Labelled from the video, because the recorded state {name} {why}.", "short")
            continue
        if len(miss):
            filled_at[name] = state_filled_issue(name, len(miss), len(a), float(q[miss[0]] - q[0]),
                                                 float(q[miss[-1]] - q[0]))
        read.append((name, a, names))
    if not read:
        return None, None, None, None, (notes[0] if notes else None)
    # one arm's array whose name says its side (left.h5's qpos, observations/left/qpos), beside the other side's, is
    # half of a two arm state, left first, as joint_state reads two sided arm channels
    first = read[0]
    other = next((r for r in read[1:] if side_of(first[0]) and side_of(r[0]) not in (None, side_of(first[0]))), None)
    # (each one arm: seven values, or the joints and gripper of an arm of another width, arm_groups)
    arms = sorted([first, other], key=lambda r: side_of(r[0]) != "left") \
        if rig == "teleop_arms" and other and first[1].shape[1] == other[1].shape[1] == arm_groups(
            first[1].shape[1], rig, first[2])[2] else [first]
    # one side's arm whose other side's array failed is half a state, so neither is read, as joint_state reads no arm
    # when one side's channel is not the layout; the note gives the side that failed and why
    lost = ({"left": "right", "right": "left"}.get(side_of(first[0])), unsided(first[0]))
    if rig == "teleop_arms" and len(arms) == 1 and lost[0] and failed.get(lost):
        return None, None, None, None, failed[lost]

    def command(name, shape):
        # matching commands need recorded timing, as the lag checks compare them with precise follower state
        side = side_of(name) if len(arms) > 1 else None
        return next((k for k in signals if H5_ACTION_NAME.search(own(k)) and np.shape(signals[k]) == shape
                     and (side is None or side_of(k) == side)
                     and qualify(k)[0] == arm_groups(shape[1], rig, meta.get(name, {}).get("names"))[0]
                     and (meta.get(k) or {}).get("aligned_by") not in (COARSE_CLOCK, ALIGNED_CAMERA)
                     and not (meta.get(k) or {}).get("clock_problem")
                     and filled(np.asarray(signals[k], dtype=np.float64),
                                arm_groups(shape[1], rig, meta[k].get("names"))[0])[0] is not None), None)
    combined_names = [value for _, _, names in arms for value in names]
    combined_kind, _, combined_width = arm_groups(len(combined_names), rig, combined_names)
    if combined_kind == "none":
        return None, None, None, None, StateNote(
            "Recorded state groups do not share one supported physical layout; original values remain signals.", "layout")
    acts = [command(name, a.shape) for name, a, _ in arms]
    arm_dims = [a.shape[1] for _, a, _ in arms]
    if identity_ctx is not None:
        record_state_groups(identity_ctx, [(source_claims[name], nm, a.shape[1], combined_width)
                                           for name, a, nm in arms])
        from prepare.state_contract import declared_contract, source_action_semantics
        kind = combined_kind
        command = None
        if all(acts):
            action_names = [value for key in acts for value in meta[key]["names"]]
            action_units = [unit for key in acts for unit in qualify(key)[3]]
            command = declared_contract("prepare.formats:hdf5", kind, action_names, action_units,
                                        unit_conversion=joined_conversion([qualify(key)[4] for key in acts], arm_dims))
            semantics = [source_action_semantics(meta[key], 'prepare.formats:hdf5') for key in acts]
            if semantics[0] is not None and all(item == semantics[0] for item in semantics):
                command['action_semantics'] = semantics[0]
        units = [unit for name, _, _ in arms for unit in qualify(name)[3]]
        identity_ctx["state_contract"] = declared_contract(
            "prepare.formats:hdf5", kind, combined_names, units, action=command,
            unit_conversion=joined_conversion([qualify(name)[4] for name, _, _ in arms], arm_dims))
    action = None
    if all(acts):
        action = np.concatenate([
            filled(qualify(k)[2], arm_groups(len(meta[k]["names"]), rig, meta[k]["names"])[0])[0] for k in acts],
            axis=1)
        for k in acts:
            signals.pop(k)
    for name, _, _ in arms:
        signals.pop(name)
        if name in filled_at and hasattr(signals, "issues"):
            signals.issues.append(filled_at[name])
    for k in [name for name, _, _ in arms] + [k for k in acts if k and action is not None]:
        meta.pop(k, None)
    state = np.concatenate([a for _, a, _ in arms], axis=1)
    names = [x for _, _, nm in arms for x in nm] if all(nm for _, _, nm in arms) else None
    return state, action, names, " and ".join(source_claims[name] for name, _, _ in arms), None


def convert_hdf5(item: dict, rig: str, out: Path, dataset: str, *, source_scope: dict | None = None) -> dict:
    """One HDF5 episode: its cameras written to H.264 at their frame times (encoded images as they are decoded, raw
    frames as they are), its depth stored losslessly in FFV1, every signal on the anchor camera's frames, and its text as the
    instruction and the uploader's notes (h5_streams says what each array is). An array named as the state is read as
    the state by the same rule as LeRobot's (h5_state)."""
    if item.get("error"):
        raise ValueError(item["error"])
    ep = unique_dir(out, item.get("output_name") or episode_name(item["name"]))
    ep.mkdir(parents=True, exist_ok=True)
    parts: list = []              # damage to the episode's optional parts (part), recorded on it
    with open_hdf5(item["file"]) as f:
        g = item["group"]
        from prepare.annotations import hdf_source_context, merge_source_contexts
        represented, own_scope = {}, {}
        with part(parts, "the file's own source metadata"):
            skip_when_cameras_only()
            own_scope = hdf_source_context(f, g, rig, represented)
        scope = merge_source_contexts(rig, source_scope or {}, own_scope)
        st = h5_streams(f, g)
        if not st["camera"]:
            raise ValueError("the HDF5 episode has no camera (no image frames or encoded images)")
        fps = None
        with part(parts, "the file's stated frame rate"):
            skip_when_cameras_only()
            fps = h5_fps(f, g, represented)
        names = [c["name"] for c in st["camera"]]
        vmap, unused = pick_cameras(names, rig, names + [d["name"] for d in st["depth"]])
        by_name = {c["name"]: c for c in st["camera"]}

        def times_of(s):
            if s["clock"]:
                return st["clock"][s["clock"]]
            return np.arange(s["n"]) / (fps or 30.0)
        chosen = {v: by_name[nm] for v, nm in vmap.items()}
        def first_time(s):
            t = times_of(s)
            finite = np.flatnonzero(np.isfinite(t))
            if not len(finite):
                return None
            first = int(finite[0])
            if first:
                # The missing prefix has only assumed row cadence. Reuse that cadence to estimate its origin.
                shown, _ = presentation_clock(t, fps)
                return float(t[first] - shown[first])
            return float(t[0])
        timed = [s for s in chosen.values() if first_time(s) is not None]
        t0 = min(first_time(s) for s in timed) if timed else 0.0
        coarse = any(presentation_clock(times_of(s), fps)[1] for s in st["camera"] + st["depth"])
        origin_stream = min(timed, key=first_time) if timed else next(iter(chosen.values()))
        origin_assumed = bool(timed) and not np.isfinite(times_of(origin_stream)[0])

        def scale_of(s):
            raw = st["native_clock"][s["clock"]].ravel()
            nonzero = np.flatnonzero(np.isfinite(raw) & (raw != 0))
            if not len(nonzero):
                return _seconds_scale(raw)
            k = int(nonzero[0])
            # Use the shared multi clock normalization's unit, which may differ from a stream's step heuristic.
            return min(CLOCK_SCALES, key=lambda scale: abs(float(raw[k]) * scale - float(times_of(s)[k])))

        def relative_times(s):
            t = times_of(s)
            if not np.isfinite(t).any():
                return t.copy()
            if coarse and s["clock"]:
                raw = st["native_clock"][s["clock"]].ravel()
                # Subtract in the original integer unit first. Epoch sized float conversion loses native ticks.
                scale = scale_of(s)
                offset = float(t[0] - t0) if np.isfinite(t[0]) else 0.0
                if origin_stream["clock"]:
                    origin_raw = st["native_clock"][origin_stream["clock"]].ravel()
                    if raw.dtype.kind in "iu" and origin_raw.dtype.kind in "iu" and scale == scale_of(origin_stream):
                        offset = (int(raw[0]) - int(origin_raw[0])) * scale
                base = raw[0] if np.isfinite(raw[0]) else (t0 / scale)
                if raw.dtype.kind in "iu" and np.isfinite(raw[0]):
                    delta = np.asarray([int(x) - int(base) for x in raw], dtype=np.float64)
                else:
                    delta = np.asarray(raw - base, dtype=np.float64)
                return delta * scale + offset
            return t - t0
        files, real = {}, {}
        undecoded, written = [], {}

        def write_rows(s, path):
            """Every row of camera s written to path at its frame time: (the writer, closed; the times; frames)."""
            ds, t = f[s["path"]], relative_times(s)
            display_t, note = presentation_clock(t, fps)
            encoded_t = display_t if note and note.get("clock_problem") else t
            # a frame for every row, black where an encoded image does not decode, so the state's rows stay on
            # their frames (FrameWriter blank)
            w = written[s["name"]] = FrameWriter(path, "", blank=True, fine_clock=coarse)
            # a float picture stored 0 to 1 is scaled to 0 to 255, judged on its first frame
            scale = picture_scale(ds)
            for i in range(s["n"]):
                try:
                    x = ds[i]
                except OSError:
                    w.missing(float(encoded_t[i]))
                    continue
                b = _h5_bytes(x) if (ds.dtype.kind in "OV" or ds.ndim == 1) else None
                if b is not None:
                    w.add(float(encoded_t[i]), b)
                else:
                    w.add_image(float(encoded_t[i]), picture(x, scale))
            return w, t, w.close()

        def write_camera(s, path):
            """camera s written to path, or None when none of it can be shown. A camera is its own unit: whatever
            goes wrong reading it costs that camera alone."""
            try:
                w, t, n = write_rows(s, path)
            except Exception as error:  # noqa: BLE001 - h5py on upload bytes raises many types; named in unused
                written.pop(s["name"], None)
                unused.append(f"{s['name']} (it could not be read: {type(error).__name__})")
                undecoded.append(s["name"])
                return None
            if not n:
                unused.append(f"{s['name']} (no frame could be decoded)")
                undecoded.append(s["name"])
                return None
            return w, t, n

        # the cameras the profile did not choose stand in, in order, for a chosen one none of whose frames can be
        # shown, so a file with a readable camera always gives an episode
        spare = [nm for nm in unused if nm in by_name]
        for v in list(chosen):
            got = write_camera(chosen[v], ep / f"{v}.mp4")
            while got is None and spare:
                nm = spare.pop(0)
                unused.remove(nm)
                chosen[v] = by_name[nm]
                got = write_camera(chosen[v], ep / f"{v}.mp4")
            if got is None:
                del chosen[v]
                continue
            files[v] = (chosen[v]["name"], ep / f"{v}.mp4")
            real[v] = got[1]
        if not files:
            raise ValueError("no frame of the HDF5 episode's cameras could be decoded")
        # the cameras the model is not shown are written too, for the board (unshown_cameras)
        unshown = []
        for i, nm in enumerate([x for x in unused if x in by_name]):
            s = by_name[nm]
            try:
                w, t, n_u = write_rows(s, ep / f"unshown{i + 1}.mp4")
            except Exception as error:  # noqa: BLE001 - h5py on upload bytes raises many types; named as camera_not_decodable
                written.pop(nm, None)
                parts.append({"kind": "camera_not_decodable", "camera": nm,
                              "what": f"The camera {nm} could not be read ({type(error).__name__}), so it is not shown."})
                continue
            entry = unshown_entry(nm, ep / f"unshown{i + 1}.mp4", unshown_why(nm, rig, names_shown(files)),
                                              n_frames=n_u, start_s=w.pts[0] / TIME_BASE_DEN,
                                              fps=measured_fps(np.asarray(w.pts, dtype=np.float64) / TIME_BASE_DEN)) if n_u else None
            unshown.append((nm, keep_unshown_clock(ep, entry, t, w.pts, fps)))
        # Slots from what each camera records, now that its frames are written (prepare/camera_slots.py).
        from prepare import camera_slots
        shown = {v: nm for v, (nm, _) in files.items()}
        slotted, slot_record = camera_slots.class_views(
            shown, {v: path for v, (_, path) in files.items()}, rig,
            [x["name"] for x in st["signal"]], unused, frames={nm: by_name[nm]["n"] for nm in shown.values()},
            times={nm: times_of(by_name[nm]) for nm in shown.values() if by_name[nm]["clock"]})
        if slotted != shown:
            moved = {view: next(v for v, nm in slotted.items() if nm == name) for view, name in shown.items()}
            for view in shown:      # through temporary names, so swapping two slots never overwrites a camera's file
                files[view][1].replace(ep / f".slot_{view}.mp4")
            for view in shown:
                (ep / f".slot_{view}.mp4").replace(ep / f"{moved[view]}.mp4")
            files = {moved[v]: (nm, ep / f"{moved[v]}.mp4") for v, (nm, _) in files.items()}
            real = {moved[v]: t for v, t in real.items()}
            chosen = {moved[v]: s for v, s in chosen.items()}
        from label import episode as me
        anchor = me.order_views(files)[0]
        q_abs = times_of(chosen[anchor])
        # depth: with the camera whose name has its words, else the anchor camera
        depth = {}
        for d in st["depth"]:
            with part(parts, f"the depth stream {d['name']}"):
                skip_when_cameras_only()
                camera, source = depth_camera(d["name"], {v: nm for v, (nm, _) in files.items()}, anchor)
                v = available_depth_view(camera, depth)
                ds = f[d["path"]]
                t = relative_times(d)
                display_t = presentation_clock(t, fps)[0] if coarse else t
                representation = h5_sensor_representation(ds)
                scale = None if representation == 'disparity' else depth_scale_attr(ds)
                dw = DepthWriter(ep / f"depth_{v}.mkv")
                retained = []
                for i in range(d["n"]):
                    try:
                        sample = ds[i]
                    except OSError:
                        continue        # counted and named below as depth_not_read
                    before = len(dw.pts)
                    dw.add(float(display_t[i]), sample, scale)
                    if len(dw.pts) > before:
                        retained.append(i)
                if dw.close():
                    depth[v] = {"path": ep / f"depth_{v}.mkv", "real": t[retained] if coarse else None,
                                "capture_clock": coarse, "scale_m": dw.scale_m, "source": source,
                                "source_key": d['name'],
                                "storage": dw.storage,
                                "kind": representation,
                                "paired_camera": camera if v == camera and source == d['name'] else None}
                    if len(retained) != d['n']:
                        depth[v].update(owned_times=display_t, retained_rows=retained)
                if len(retained) != d['n']:
                    st['clock_issues'].append({'kind': 'depth_not_read',
                        'what': f"{d['name']}: {d['n'] - len(retained)} depth rows could not be read or encoded; "
                                'those source rows remain missing and do not borrow neighboring depth samples.'})
        q_selected, anchor_note = presentation_clock(q_abs, fps)
        presentation_q = None
        if anchor_note and anchor_note.get("clock_problem") and not np.isfinite(q_abs[0]):
            # All consumers use the same assumed source origin as the actual camera presentation.
            q_selected = presentation_clock(real[anchor], fps)[0] + t0
            presentation_q = q_selected
        signals = Signals()
        with part(parts, "the recorded signals"):
            skip_when_cameras_only()
            signals = h5_signals(f, st, q_abs, fps, chosen[anchor]["n"], presentation_q=presentation_q)
        from label.source_eligibility import mark_hdf
        with part(parts, "the record of which source members were read"):
            skip_when_cameras_only()
            for stream in [*st['camera'], *st['depth'], *st['signal']]:
                path = stream['path']
                if stream in st['signal'] and not any(
                        meta.get('source') == f'HDF5 dataset {path}' for meta in signals.meta.values()):
                    continue
                mark_hdf(represented, str(Path(f.filename).resolve()), path)
                if stream.get('clock'):
                    clock_path = f"{g}/{stream['clock']}" if g else stream['clock']
                    mark_hdf(represented, str(Path(f.filename).resolve()), clock_path)
                    if h5_clock_unit(f[clock_path])[1] is None:
                        for key in ('unit', 'units'):
                            if key in f[clock_path].attrs:
                                mark_hdf(represented, str(Path(f.filename).resolve()), clock_path, key)
                if stream in st['signal']:
                    ds = f[path]
                    for key in (*SIGNAL_METADATA_KEYS, 'names', 'columns', 'labels', 'fields'):
                        if key in ds.attrs:
                            mark_hdf(represented, str(Path(f.filename).resolve()), path, key)
        # sensor files of the episode's folder (assign_sensors): on the camera's clock when both are on a recorder's
        # clock, which may give the state; else from both starts, after the state is read, so an assumed alignment
        # is never the recorded state (split_sensors)
        by_clock, assumed, unplaced = [], [], []
        with part(parts, "the episode's sensor files"):
            skip_when_cameras_only()
            by_clock, assumed, unplaced = split_sensors(item, q_selected, chosen[anchor]["clock"] is not None)
            sensor_h5s = [p for p in by_clock if p.suffix.lower() in H5_EXT]
            sensor_mcaps = [p for p in by_clock if p.suffix.lower() == ".mcap"]
            if sensor_h5s:
                merge_signals(signals, h5_file_signals(sensor_h5s, q_abs, len(q_abs), fps=fps,
                                                     presentation_q=presentation_q))
            if sensor_mcaps:
                merge_signals(signals, mcap_signals(sensor_mcaps, q_selected))
        identity_extra: dict = {}
        state, action, state_names, state_src, state_note = None, None, None, None, None
        with part(parts, "the recorded state"):
            skip_when_cameras_only()
            state, action, state_names, state_src, state_note = h5_state(signals, rig, q_selected,
                                                                         identity_ctx=identity_extra,
                                                                         own_file=Path(f.filename).name)
        sensor_extra: dict = {}
        if assumed:
            with part(parts, "the sensor files placed from both starts"):
                skip_when_cameras_only()
                merge_signals(signals, sensors_from_start(assumed, q_selected - q_selected[0], sensor_extra))
        instr, notes = None, {}
        with part(parts, "the file's text and notes"):
            skip_when_cameras_only()
            instr, notes = h5_text(f, g, st["text"], issues=parts)
        from label.source_eligibility import unrepresented_json
        with part(parts, "the file's notes already read as other fields"):
            skip_when_cameras_only()
            for note_name, note_value in list(notes.items()):
                if note_name.startswith('episode attribute '):
                    obj, key = g, note_name.removeprefix('episode attribute ')
                elif note_name.startswith('file attribute '):
                    obj, key = '', note_name.removeprefix('file attribute ')
                else:
                    continue
                member = json.dumps([obj, key], separators=(',', ':'))
                source_members = represented.get('hdf5', {}).get(str(Path(f.filename).resolve()), {})
                if member not in source_members:
                    continue
                paths = source_members[member]
                if paths is None:
                    del notes[note_name]
                    continue
                try:
                    value = note_value
                    while isinstance(value, list) and len(value) == 1:
                        value = value[0]
                    value = json.loads(value) if isinstance(value, str) else value
                except ValueError:
                    continue            # not JSON: the note is kept whole
                selected = unrepresented_json(value, paths)
                if selected is None:
                    del notes[note_name]
                else:
                    notes[note_name] = selected
        original_metadata, native_meta = {}, {}
        with part(parts, "the file's original metadata"):
            skip_when_cameras_only()
            original_metadata = h5_original_metadata(f, g, h5_episodes(f))
        for name in st["native_clock"] or {}:
            with part(parts, f"the units of the clock {name}"):
                skip_when_cameras_only()
                ds = f[f"{g}/{name}" if g else name]
                from prepare.hdf_metadata import attribute_values
                units = dict(attribute_values(ds, ("unit", "units")))
                units = units.get("units", units.get("unit"))
                units = units.decode() if isinstance(units, bytes) else str(units) if units is not None else None
                native_meta[name] = {"source": ds.name, "units": units}
    extra = {"task_label": [item["name"]],
             "source": {"format": "hdf5", "file": item["file"].name, "group": g or None, "unused_cameras": unused}}
    camera_slots.note(extra, slot_record)
    add_part_issues(extra, parts)
    for issue in st.get('clock_issues') or []:
        add_issue(extra, **issue)
    extra.update(identity_extra)
    extra.update(scope)
    extra['recorded_hdf5_metadata'] = original_metadata
    extra['represented_source_members'] = represented
    if st["native_clock"]:
        keep_container_clocks(ep, extra, st["native_clock"],
                              {v: chosen[v]["clock"] for v in files}, native_meta)
    for nm in undecoded:
        add_issue(extra, "camera_not_decodable", f"No frame of the camera {nm} could be decoded, so it is not shown.",
                  camera=nm)
    zero = written[files[anchor][0]].pts[0] / TIME_BASE_DEN
    for nm, w in written.items():
        if w.pts:
            bad_frames_issues(extra, nm, w, zero)
        elif nm not in undecoded:
            unshown_not_decodable(extra, nm)
    set_unshown(extra, unshown)
    if st["unused"]:
        extra["source"]["unused_arrays"] = st["unused"]
    for i in sensor_extra.get("reader_issues") or []:
        add_issue(extra, **i)
    note_sensors(extra, signals, by_clock, assumed, unplaced, q=q_selected)
    if state_src:
        extra["source"]["state"] = state_src
    if state_note:
        no_state(extra, state_note)
    if not chosen[anchor]["clock"]:
        extra["source"]["clock_note"] = (f"the file gives no frame times, so frames are {fps:g} per second as it states"
                                         if fps else "the file gives no frame times or rate, so 30 frames per second "
                                                     "was assumed")
    if instr:
        extra.update(instruction=instr, instruction_note="This instruction is the task text stored in the HDF5 file.")
    if notes:
        set_uploader_notes(extra, notes)
    if chosen[anchor]["clock"]:
        extra["clock_origin_s"] = t0
    if origin_assumed:
        extra.update(clock_start_assumed=True,
                     clock_origin_note="The source clock origin is estimated from the first finite camera stamp "
                                       "and its assumed row cadence; sensor placement on these camera frames "
                                       "remains assumed, not measured.")
    return finish_views(ep, files, rig, dataset, extra, shared_clock=True, signals=signals, depth=depth,
                        real=real if coarse else None, real_origin_s=t0 if coarse else None,
                        nominal_fps=fps,
                        state=state, action=action, state_names=state_names,
                        placeholders={v: written[nm].placeholders() for v, (nm, _) in files.items()})


# ---------------------------------------------------------------- converting one item, here or in a child process

def with_hdf5_sources(sources, fn, *args, **kwargs):
    """fn(*args, **kwargs) with the upload's files as the only HDF5 sources (authorized_sources): a child process
    starts without the context its parent set."""
    from prepare.hdf_metadata import authorized_sources
    if sources is None:
        return fn(*args, **kwargs)
    with authorized_sources(sources):
        return fn(*args, **kwargs)


def convert_item(it: dict, rig: str, out: Path, dataset: str, scope: dict) -> tuple[dict, dict]:
    """One upload item converted in this process, by the reader of its kind: (its context, the item as the reader
    left it, since a reader may add what it learned, such as an MCAP file's topics or a note that it ends early).
    The description files beside the recording (it["rig_descriptions"], plan) are offered to write_signals while it
    is read, so a rig description names its arrays' values whatever reader reads it (prepare/value_names.py)."""
    from prepare.value_names import describing
    with describing(it.get("rig_descriptions"), it.get("rig_root")):
        if it["kind"] == "lerobot":
            ctx = convert_lerobot_item(it, rig, out, dataset)
        elif it["kind"] == "recording":
            ctx = convert_recording(it, rig, out, dataset)
        elif it["kind"] == "mcap":
            ctx = convert_mcap(it, rig, out, dataset)
        elif it["kind"] == "hdf5":
            ctx = convert_hdf5(it, rig, out, dataset, source_scope=scope)
        else:
            ctx = convert_video(it, rig, out, dataset)
    return ctx, it


def convert_item_left_unread(it: dict, rig: str, out: Path, dataset: str, scope: dict) -> tuple[dict, dict, list]:
    """convert_item, and the parts it left unread (LEFT_UNREAD) when the episode is read with its cameras alone."""
    LEFT_UNREAD.clear()
    ctx, after = convert_item(it, rig, out, dataset, scope)
    return ctx, after, list(LEFT_UNREAD)


def _pickled(value) -> bytes | None:
    try:
        return pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:  # noqa: BLE001 - a value that does not pickle is never taken as unchanged
        return None


def item_changes(read, it: dict, *args):
    """read(it, *args) (convert_item or convert_item_left_unread), with the item it returns replaced by what the read
    changed of it: ({key: value} for each key it added or replaced, [keys it removed]). A value the read left as it
    was is not passed back, so the caller keeps its own object: the items of one upload share their dataset's root
    (every episode's metadata row), and a copy of it passed back from the child reader of every episode stayed on that
    episode's item, which grew a convert of lerobot/berkeley_autolab_ur5 by about 24MB per episode."""
    before = {key: _pickled(value) for key, value in it.items()}
    result = read(it, *args)
    after = result[1]
    changed = {}
    for key, value in after.items():
        was = before.get(key)
        if was is None or _pickled(value) != was:
            changed[key] = value
    return (result[0], (changed, [key for key in before if key not in after]), *result[2:])


def read_episode(it: dict, rig: str, out: Path, dataset: str, scope: dict) -> dict:
    """convert_item in a child process (prepare.isolation). A native reader (HDF5's C library, a video or
    decompression codec) can loop forever or crash on damaged bytes, and no Python boundary stops either. A read that
    stops responding or dies is tried once more with the episode's cameras alone (every optional part, skipped by
    skip_when_cameras_only, and every HDF5 attribute left unread), so a damaged part never costs the cameras; only
    when that fails too is the episode lost, with the reason. The retry's part_unreadable issue names every part it
    left unread, and context["read_cameras_only"] keeps why and that list, which the board shows beside the episode's
    name (board/build.py reader_notes), since a recorded clock, a decoding check or a sensor left unread changes what
    the episode's timing and checks rest on."""
    from prepare.isolation import ReaderStopped, run_isolated
    from prepare.hdf_metadata import current_sources
    import shutil
    sources = current_sources()
    before = {p.name for p in out.iterdir()}
    try:
        ctx, after = run_isolated(with_hdf5_sources, sources, item_changes, convert_item, it, rig, out, dataset, scope,
                                  watch=out)
        stopped = None
    except ReaderStopped as error:
        stopped = error
    if stopped is not None:
        for name in {p.name for p in out.iterdir()} - before:
            shutil.rmtree(out / name, ignore_errors=True)
        try:
            ctx, after, left = run_isolated(with_hdf5_sources, sources, item_changes, convert_item_left_unread, it,
                                            rig, out, dataset, scope, watch=out, mode='cameras')
        except ReaderStopped as again:
            raise ReaderStopped(f"its reader {stopped}, and read again with its cameras alone it {again}") from again
        ctx['read_cameras_only'] = {'why': f"its reader {stopped}", 'left_unread': left}
        add_issue(ctx, 'part_unreadable', f"The reader of this episode {stopped}, so the episode was read again "
                  "with its cameras alone, " + (f"which left unread {_and_words(left)}." if left else
                                                "which left nothing else of it unread."))
        write_atomic(out / ctx['episode_id'] / 'context.json', ctx, indent=1, default=str)
    changed, removed = after
    for key in removed:
        it.pop(key, None)
    it.update(changed)
    return ctx


# ---------------------------------------------------------------- HDF5: camera names, depth scale, files with no camera

def names_shown(files: dict) -> list[str]:
    return [nm for nm, _ in files.values()]


def depth_scale_metadata(metadata) -> float | None:
    """Only mutually compatible scalar depth declarations establish metres per stored unit."""
    scales = []
    declarations = list(metadata.items())
    for key, value in declarations:
        if value is None:
            continue
        if key == 'info' and isinstance(value, dict):
            declarations.extend(value.items())
            continue
        if key == 'scale_m' or DEPTH_SCALE_KEY.search(str(key).split('.')[-1]):
            try:
                array = np.asarray(value)
                scale = float(array.item()) if array.size == 1 and array.dtype.kind != 'b' else None
                if scale is None or not np.isfinite(scale) or not 0 < scale < 10:
                    return None
                precision = array if array.dtype.kind == 'f' else np.asarray(scale)
                rounding = abs(float(np.spacing(precision).item())) / 2
                scales.append((scale, rounding, True))
            except (TypeError, ValueError, OverflowError):
                return None
        elif str(key).lower() in ('unit', 'units'):
            array = np.asarray(value)
            if array.size != 1:
                return None
            value = array.item()
            if not isinstance(value, (str, bytes)):
                return None
            unit = (value.decode() if isinstance(value, bytes) else value).strip().lower()
            if unit in ('mm', 'millimeter', 'millimeters', 'millimetre', 'millimetres'):
                scales.append((.001, abs(float(np.spacing(.001))) / 2, False))
            elif unit in ('m', 'meter', 'meters', 'metre', 'metres'):
                scales.append((1., abs(float(np.spacing(1.))) / 2, False))
    if not scales:
        return None
    scale, rounding, _ = next((item for item in scales if item[2]), scales[0])
    if any(abs(scale - other) > rounding + error for other, error, _ in scales):
        return None
    return scale


def depth_scale_attr(ds) -> float | None:
    """Metres per unit from a depth dataset's literal attributes, else None."""
    return depth_scale_metadata(ds.attrs)


def h5_has_camera(path: Path) -> bool:
    try:
        with open_hdf5(path) as f:
            return any(h5_kind(p, ds) == "camera" for p, ds in _h5_datasets(f))
    except Exception:  # noqa: BLE001 - h5py on upload bytes; a file that does not open is a sensor file, named by no_time_why
        return False


def h5_file_signals(paths: list[Path], q_abs: np.ndarray, n_anchor: int, fps: float | None = None,
                    presentation_q: np.ndarray | None = None) -> Signals:
    """Every signal of HDF5 files that hold no camera, placed on videos' frame times (q_abs, the recorder's clock):
    a glove's pressure and hand pose recorded beside a head camera. Only arrays with their own clock can be placed."""
    out = Signals()
    for p in paths:
        try:
            with open_hdf5(p) as f:
                st = h5_streams(f, "")
                got = h5_signals(f, {**st, "signal": [s for s in st["signal"] if s["clock"]]}, q_abs, fps,
                                 n_anchor, presentation_q=presentation_q)
                # with several files each array, kept or left out, carries its file's name first
                named = (lambda k: f"{p.stem} {k}") if len(paths) > 1 else (lambda k: k)
                kept = {k: out.keep(named(k), v, got.meta[k], p.name) for k, v in got.items()}
                out.left_out += [(named(k), why) for k, why in got.left_out]
                out.claims += got.claims
                for i in got.issues:
                    k = i.get("signal")
                    out.issues.append({**i, "signal": kept.get(k, named(k)),
                                       "what": kept.get(k, named(k)) + i["what"][len(k):]}
                                      if k and i["what"].startswith(k) else i)
                out.left_out += [(named(s["name"]), "no clock to place it against the videos") for s in st["signal"]
                                 if not s["clock"]]
        except Exception as e:  # noqa: BLE001 - h5py on upload bytes raises many types; named in left_out
            out.left_out.append((p.name, f"could not be read ({type(e).__name__})"))
    return out


# ---------------------------------------------------------------- MCAP: reading a file

def mcap_layout(topics: list[str]) -> str:
    """Always "generic", since every MCAP is read by the generic reader. Kept because Data Review's upload server
    (teleop-labeler/scripts/upload/server.py in the Data repo) still calls it to decide whether an MCAP is an
    episode; it can go once that server stops calling it."""
    return "generic"


MCAP_MAGIC = b"\x89MCAP0\r\n"


def convert_mcap(item: dict, rig: str, out: Path, dataset: str) -> dict:
    with open(item["file"], "rb") as fh:
        if fh.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
            raise ValueError("it is not a readable MCAP file; it may be damaged, or another kind of file renamed")
    if not item["topics"]:
        # no summary section (a recording cut off before its footer): read it as a stream of messages
        item["topics"] = _mcap_topics_by_scan(item["file"])
    return convert_mcap_generic(item, rig, out / (item.get("output_name") or episode_name(item["name"])), dataset)


def _mcap_stream(path: Path, topics: set | None = None, damaged: list | None = None, summary=None):
    """Messages in file order, validating chunk and data CRCs. A bad chunk is parsed only as far as its bounded
    records remain readable, then later chunks are still read. CRC failure stays visible even if all records parse.
    Summary declarations recover channels whose definitions were in a broken first chunk. Indexed recovery stays in
    log time order, buffering only messages of overlapping chunks; equal times keep every message."""
    import heapq
    from mcap.records import Channel, Chunk, Message, Schema
    from mcap.stream_reader import CRCValidationError, StreamReader, get_chunk_data_stream
    schemas = dict(summary.schemas) if summary is not None else {}
    chans = dict(summary.channels) if summary is not None else {}
    first = last = None
    damage, missing, suspect, counts = False, [], [], {}
    ordered = summary is not None and bool(summary.chunk_indexes)
    pending, serial = [], 0

    def records(chunk):
        nonlocal damage
        try:
            stream, length = get_chunk_data_stream(chunk, validate_crc=True)
        except CRCValidationError:
            damage = True
            suspect.append((chunk.message_start_time / 1e9, chunk.message_end_time / 1e9))
            stream, length = get_chunk_data_stream(chunk, validate_crc=False)
        while stream.count < length:
            if length - stream.count < 9:
                raise ValueError("incomplete chunk record")
            opcode, size = stream.read1(), stream.read8()
            if size > length - stream.count:
                raise ValueError("chunk record extends past its data")
            end = stream.count + size
            if opcode == 3:
                r = Schema.read(stream)
            elif opcode == 4:
                r = Channel.read(stream)
            elif opcode == 5:
                r = Message.read(stream, size)
            else:
                stream.read(size)
                continue
            if stream.count != end:
                raise ValueError("chunk record length disagrees with its fields")
            yield r

    def messages(records):
        nonlocal first, last
        for r in records:
            if isinstance(r, Schema):
                schemas[r.id] = r
            elif isinstance(r, Channel):
                chans[r.id] = r
            elif isinstance(r, Message):
                ch = chans.get(r.channel_id)
                if ch is not None and (topics is None or ch.topic in topics):
                    counts[ch.id] = counts.get(ch.id, 0) + 1
                    t = r.log_time / 1e9
                    first, last = min(first, t) if first is not None else t, max(last, t) if last is not None else t
                    yield schemas.get(ch.schema_id), ch, r

    def file_records(fh):
        nonlocal damage
        if summary is None or not summary.chunk_indexes:
            for r in StreamReader(fh, emit_chunks=True, validate_crcs=True).records:
                yield r, None
            return
        from io import BytesIO
        chunks = sorted(summary.chunk_indexes, key=lambda c: (c.message_start_time, c.chunk_start_offset))
        for i, ci in enumerate(chunks):
            next_time = chunks[i + 1].message_start_time if i + 1 < len(chunks) else None
            fh.seek(ci.chunk_start_offset)
            try:
                # Read only the indexed extent, so damaged inner lengths cannot reach another chunk's bytes.
                block = BytesIO(fh.read(ci.chunk_length))
                stream = StreamReader(block, skip_magic=True, emit_chunks=True, validate_crcs=True)
                yield next(iter(stream.records)), next_time
            except Exception:  # noqa: BLE001 - mcap on upload bytes; the lost span is recorded in missing
                damage = True
                missing.append((ci.message_start_time / 1e9, ci.message_end_time / 1e9))

    with open(path, "rb") as fh:
        try:
            for r, next_time in beating(file_records(fh)):
                try:
                    for msg in messages(records(r) if isinstance(r, Chunk) else [r]):
                        if ordered:
                            heapq.heappush(pending, (msg[2].log_time, serial, msg))
                            serial += 1
                        else:
                            yield msg
                except Exception:  # noqa: BLE001 - mcap on upload bytes; the lost span is recorded in missing
                    damage = True
                    if isinstance(r, Chunk):
                        missing.append((r.message_start_time / 1e9, r.message_end_time / 1e9))
                if ordered:
                    # Only overlapping chunks remain buffered. Equal stamps wait for every chunk at that instant.
                    while pending and (next_time is None or pending[0][0] < next_time):
                        yield heapq.heappop(pending)[2]
        except Exception as exc:  # noqa: BLE001 - mcap on upload bytes raises many types; recorded as damage
            if isinstance(exc, CRCValidationError) or not sensor_cut(path):
                damage = True
    while pending:
        yield heapq.heappop(pending)[2]
    if suspect:
        expected = summary.statistics.channel_message_counts if summary is not None and summary.statistics else None
        declared = {cid: n for cid, n in (expected or {}).items()
                    if cid in chans and (topics is None or chans[cid].topic in topics)}
        if expected is None or counts != declared:
            missing.extend(span for span in suspect if span not in missing)
    if damage and damaged is not None:
        damaged.append((Path(path), first, last, missing))


def mcap_messages(fh, path: Path, topics, damaged: list | None = None):
    """Messages in indexed log order with CRC validation, or record recovery when the index or a chunk
    fails. Recovery retains readable records before and after damage and yields no indexed message twice."""
    from collections import Counter
    import zlib
    from mcap.reader import make_reader
    try:
        summary = make_reader(fh, validate_crcs=True).get_summary()
    except Exception:  # noqa: BLE001 - mcap on upload bytes; without a summary the messages are read by the recovery below
        summary = None
    fh.seek(0)
    if summary is None:
        yield from _mcap_stream(path, set(topics), damaged)
        return
    seen = Counter()
    key = lambda ch, m: (ch.id, m.log_time, m.publish_time, m.sequence, zlib.crc32(m.data))
    try:
        for schema, ch, msg in beating(make_reader(fh, validate_crcs=True).iter_messages(
                topics=sorted(topics), log_time_order=True)):
            seen[key(ch, msg)] += 1
            yield schema, ch, msg
    except Exception:  # noqa: BLE001 - mcap on upload bytes raises many types; recovered below and recorded in damaged
        recovered = []
        for schema, ch, msg in _mcap_stream(path, set(topics), recovered, summary):
            k = key(ch, msg)
            if seen[k]:
                seen[k] -= 1
            else:
                yield schema, ch, msg
        if damaged is not None:
            damaged.extend(recovered or [(Path(path), None, None, [])])


def damaged_issue(p: Path, t0: float | None, t1: float | None, q: np.ndarray, missing=()) -> dict:
    """File damage stays visible even when readable messages cover the footage. Coverage uses the same edge rule
    as a cut file and also checks unreadable chunk spans, so a recovered later chunk never hides an internal loss."""
    what = f"{Path(p).name} is damaged inside"
    if t0 is None:
        return {"kind": "mcap_file_damaged", "what": what + ", and none of its messages could be read",
                "footage_complete": False}
    q = np.asarray(q, dtype=np.float64)
    complete = message_coverage(t0, t1, q, missing)
    a, b = span_on_footage(t0, t1, float(q[0]) if len(q) else t0, float(q[-1] - q[0]) if len(q) else 0.0)
    issue = {"kind": "mcap_file_damaged", "t0_s": a, "t1_s": b, "footage_complete": complete,
             "what": what + (", but its readable messages cover the whole footage" if complete else
                              f"; its readable messages cover {a:.1f} s to {b:.1f} s of the footage, with damage "
                              "where some messages could not be read")}
    if missing:
        issue["unreadable_spans_s"] = [list(span_on_footage(x, y, float(q[0]), float(q[-1] - q[0])))
                                       for x, y in missing if len(q) and x <= q[-1] and y >= q[0]]
    return issue


def message_coverage(t0, t1, q: np.ndarray, missing=()) -> bool:
    """Readable message coverage of footage, including any unreadable chunk spans, with one edge slack rule."""
    return bool(t0 is not None and t1 is not None and len(q) and covers_footage(t0, t1, q)
                and not any(x <= q[-1] and y >= q[0] for x, y in missing))


def mcap_message_counts(path: Path) -> dict[str, int]:
    """{topic: how many messages} of an MCAP file by its summary's statistics; {} when it has none to read."""
    from mcap.reader import make_reader
    try:
        with open(path, "rb") as fh:
            s = make_reader(fh, validate_crcs=True).get_summary()
    except Exception:  # noqa: BLE001 - mcap on upload bytes; an unknown count is read as a channel with messages
        return {}
    if s is None or s.statistics is None:
        return {}
    out: dict[str, int] = {}
    for cid, n in s.statistics.channel_message_counts.items():
        if cid in s.channels:
            out[s.channels[cid].topic] = out.get(s.channels[cid].topic, 0) + int(n)
    return out


def damaged_unread(p: Path, chans: list[tuple[str, str]], seen: set, damaged: list, q) -> list[str]:
    """The channels of an indexed MCAP file damaged inside (damaged, as mcap_messages appends it) that its summary
    declares with messages (mcap_message_counts; every declared one when it gives no count), that are not a recorder's
    bookkeeping (bookkeeping_why), and none of whose messages was read (seen). None when no damage was met, or when
    the messages read cover the footage (q, its frame times on the file's clock; covers_footage): the damage is then
    past what the footage needs. Such a channel could be an arm, so a state read beside it could lack one."""
    if not damaged:
        return []
    _, first, last, missing = damaged[0]
    if q is not None and message_coverage(first, last, np.asarray(q, dtype=np.float64), missing):
        return []
    counts = mcap_message_counts(p)
    return sorted(t for t, s in chans if t not in seen and counts.get(t, 1) and not bookkeeping_why(t, s)
                  and not names_action(t))


def _mcap_channels_by_scan(path: Path) -> list[tuple[str, str]]:
    from mcap.records import Channel, Schema
    from mcap.stream_reader import StreamReader
    schemas, seen = {}, {}
    with open(path, "rb") as fh:
        try:
            for r in StreamReader(fh, skip_magic=False, validate_crcs=True).records:
                if isinstance(r, Schema):
                    schemas[r.id] = r.name
                elif isinstance(r, Channel):
                    seen.setdefault(r.topic, schemas.get(r.schema_id, ""))
        except Exception:  # noqa: BLE001 - mcap on upload bytes; the channels are found by the recovery read
            for schema, ch, _ in _mcap_stream(path):
                seen.setdefault(ch.topic, schema.name if schema is not None else "")
    return sorted(seen.items())


def _mcap_topics_by_scan(path: Path) -> list[str]:
    return [t for t, _ in _mcap_channels_by_scan(path)]


def mcap_channels(path: Path) -> list[tuple[str, str]]:
    """[(topic, schema name)] of an MCAP file, from its summary, or scanned when it has none (a cut-off file)."""
    from mcap.reader import make_reader
    try:
        with open(path, "rb") as fh:
            s = make_reader(fh, validate_crcs=True).get_summary()
    except Exception:  # noqa: BLE001 - mcap on upload bytes; the channels are found by a scan
        s = None
    if s is None:
        return _mcap_channels_by_scan(path)
    return sorted({(c.topic, s.schemas[c.schema_id].name if c.schema_id in s.schemas else "") for c in s.channels.values()})


def mcap_has_camera(path: Path) -> bool:
    return any(CAMERA_SCHEMA.search(s) for _, s in mcap_channels(path))


def mcap_card_topics(path: Path) -> dict:
    """{"cams", "joints", "grippers"}: the topics of an MCAP file an upload card names before payment, from its
    channels (mcap_channels, scanned when it has no summary). Joints are sensor_msgs/JointState channels and any
    channel named joint_states; one named for a gripper (GRIPPER_WORDS) is a gripper."""
    cams, joints, grippers, schema_of = [], [], [], {}
    for topic, schema in mcap_channels(path):
        schema_of[topic] = schema
        if CAMERA_SCHEMA.search(schema):
            cams.append(topic)
        elif ROS_JOINT_STATE.search(schema) or re.search(r"joint_?states?", topic, re.I):
            (grippers if _names_word(topic, GRIPPER_WORDS) else joints).append(topic)
    # topics and schemaOf as read.js mcapSummary gives them, so the page reads a cut file as it reads a whole one
    return {"cams": cams, "joints": joints, "grippers": grippers, "topics": sorted(schema_of), "schemaOf": schema_of}


# ---------------------------------------------------------------- recorded joint state, from any MCAP

# A channel is an arm's joints when its messages carry a joint vector under one of these names (sensor_msgs/JointState's
# position included), with the gripper's reading beside it or as the vector's last value. Its topic names the arm's
# side, and a leader arm or a command channel is the action rather than the state.
JOINT_KEYS = ("joint_pos", "joint_positions", "joint_position", "positions", "position", "qpos")
GRIPPER_KEYS = ("gripper_pos", "gripper_position", "gripper", "gripper_width", "gripper_opening")
# a topic or field of commands names one of these words, whole (_names_word): /leader/joint_states, action.arm,
# /cmd_vel; never /interaction_arm/joint_states
ACTION_WORDS = ("leader", "action", "command", "commanded", "cmd", "target", "teleop", "teleoperated",
                "teleoperation", "teleoperator")


def names_action(name: str) -> bool:
    return _names_word(name, ACTION_WORDS)


def _vector(x) -> list[float] | None:
    if x is None or isinstance(x, (str, bytes, dict)):
        return None
    try:
        v = [float(a) for a in (x if hasattr(x, "__len__") else [x])]
    except (TypeError, ValueError):
        return None
    return v or None


def _joint_row(msg) -> list[float] | None:
    joints = next((v for v in (_vector(_field(msg, k)) for k in JOINT_KEYS) if v), None)
    if joints is None:
        return None
    grip = next((v for v in (_vector(_field(msg, k)) for k in GRIPPER_KEYS) if v), None)
    return joints + grip[:1] if grip else joints


def _joint_row_fields(msg) -> list[tuple[str, int]]:
    """[(field, how many of its values the row takes)] of the fields _joint_row reads from msg, in row order: the joint
    vector, then the gripper reading's first value."""
    out = []
    for keys, whole in ((JOINT_KEYS, True), (GRIPPER_KEYS, False)):
        k, v = next(((k, v) for k, v in ((k, _vector(_field(msg, k))) for k in keys) if v), (None, None))
        if k is not None:
            out.append((k, len(v) if whole else 1))
    return out


def _name_lists(items) -> list[list[str]]:
    """The lists of names among a message's fields (_msg_items): any sequence of nonempty strings, as _vector reads
    values, so a Protobuf repeated field or a ROS string[] is read like a JSON list. A field _numbers leaves out (the
    message's own stamps and bookkeeping, _skipped_field) is never a list of names."""
    out = []
    for k, v, _set in items:
        if (_skipped_field(str(k)) or str(k).lower() in ("unit", "units")
                or v is None or isinstance(v, (str, bytes, bytearray, memoryview, dict))
                or not hasattr(v, "__len__")):
            continue
        v = list(v)
        if v and all(isinstance(x, str) and x for x in v):
            out.append(v)
    return out


def _sibling_names(lists: list[list[str]], n: int) -> list[str] | None:
    """The names of the n values of a numeric array, from the name lists beside it in the same (sub)message
    (_name_lists): the one list there with exactly n distinct entries. sensor_msgs/JointState's name names its
    position, velocity and effort this way, and a vendor's names, joint_names or labels beside its own list does the
    same. None when no list has n distinct entries (a units list of "rad" three times names nothing), or two different
    ones do, since either could be the names; a list in another message or under another parent never names the
    array."""
    found = {tuple(v) for v in lists if len(v) == n and len(set(v)) == n}
    return list(found.pop()) if len(found) == 1 else None


def _joint_names(msg, n: int) -> list[str] | None:
    """The names a joint message gives the values of its row (_sibling_names, so sensor_msgs/JointState's name), with
    "gripper" for a gripper reading _joint_row appended from its own field; None when the message names none, or not
    one per value."""
    lists = _name_lists(_msg_items(msg))
    names = _sibling_names(lists, n)
    if names is None and next((g for g in (_vector(_field(msg, k)) for k in GRIPPER_KEYS) if g), None):
        names = _sibling_names(lists, n - 1)
        return names + ["gripper"] if names else None
    return names


def _joint_fields(msg) -> set:
    """{(field, its value names as a frozenset, or None)} of the joint vector and the gripper reading _joint_row reads
    from a message, as mcap_signals names those fields (_numbers), so a channel's other name sets stay signals."""
    lists, out = _name_lists(_msg_items(msg)), set()
    for keys in (JOINT_KEYS, GRIPPER_KEYS):
        k, v = next(((k, v) for k, v in ((k, _vector(_field(msg, k))) for k in keys) if v), (None, None))
        if k is not None:
            names = _sibling_names(lists, len(v))
            out.add((k, frozenset(names) if names else None))
    return out


# A channel's messages need not all name the same values: ROS's /joint_states carries every driver's joints, each in
# messages of its own, and a merged JointState can list the same joints in another order message by message. Rows are
# read by their names (name_group), never by position under the first message's names; a field whose messages name
# their values in more than NAME_SETS_MAX ways (a detector's labels) holds no value that is one reading over time.
NAME_SETS_MAX = 8


class NameSets(list):
    """One channel's (or one field's) name sets [(names, width)] in the order first seen (name_group), with each set's
    place by its frozenset of names (an unnamed set's by its width), how many sets are named, and overflow once its
    messages named more than NAME_SETS_MAX sets. Unnamed widths never count toward that limit."""

    def __init__(self):
        super().__init__()
        self.index: dict = {}
        self.named = 0
        self.overflow = False


def name_group(groups: NameSets, names, vals: list) -> tuple[int | None, list]:
    """(the index in groups of one message's row, its values in that group's order), extending groups. A row whose
    names give one distinct name per value is grouped with the rows that name the same set (looked up by set, so a
    detector's labels cost one lookup a message) and reordered by name to the group's first order; a row without such
    names is grouped with the unnamed rows of its width. None for a row naming a new set once groups has
    NAME_SETS_MAX sets, when groups.overflow is set and grouping stops."""
    n = len(vals)
    if names is not None and len(names) == n and len(set(names)) == n:
        key = frozenset(names)
        i = groups.index.get(key)
        if i is None:
            if groups.named >= NAME_SETS_MAX:
                groups.overflow = True
                return None, vals
            groups.named += 1
            groups.index[key] = i = len(groups)
            groups.append((list(names), n))
            return i, vals
        gn = groups[i][0]
        if list(names) != gn:
            at = {x: j for j, x in enumerate(names)}
            vals = [vals[at[x]] for x in gn]
        return i, vals
    i = groups.index.get(n)
    if i is None:
        groups.index[n] = i = len(groups)
        groups.append((None, n))
    return i, vals


def merge_unnamed(groups: NameSets, rows: dict, lists: tuple, keep_all: bool = False) -> tuple[dict, int]:
    """({group index: row} of the name sets read, how many sets the channel or field has once its unnamed rows are
    placed). rows {group index: {"t": times, and each of lists: values}} come from name_group. A message without names
    is read as the reader read it before name sets: its rows join the only named set of their width when there is
    exactly one (a JointState with an empty name list for its first second), and are left with that set when the set
    is read elsewhere (the state). Otherwise the unnamed rows of the first unnamed message's width are one set, and
    rows of any other width are each a set of their own when keep_all (mcap_signals, so a message of another width is
    a signal labelled by its width, never dropped), else dropped and counted in that set's "dropped" (the joint
    reader, which reads one arm's width)."""
    named: dict = {}
    for i, (gn, w) in enumerate(groups):
        if gn is not None:
            named.setdefault(w, []).append(i)
    home = lambda i: named[groups[i][1]][0] if len(named.get(groups[i][1], [])) == 1 else None
    rest = [i for i in rows if groups[i][0] is None and home(i) is None]
    keep = min(rest, key=lambda i: rows[i]["t"][0]) if rest else None
    kept = set(rest) if keep_all else {keep}
    out = {i: r for i, r in rows.items() if groups[i][0] is not None or i in kept}
    for i in sorted(rows):
        if groups[i][0] is not None or i in kept:
            continue
        h, r = home(i), rows[i]
        if h is None:
            out[keep]["dropped"] = out[keep].get("dropped", 0) + len(r["t"])
            out[keep].setdefault("dropped_widths", set()).add(groups[i][1])
        elif h in out:
            m = out[h]
            order = np.argsort(np.concatenate([m["t"], r["t"]]), kind="stable")
            for k in ("t",) + lists:
                both = list(m[k]) + list(r[k])
                m[k] = [both[j] for j in order]
            if "set" in m:
                m["set"] = m["set"] or r["set"]
            if "fields" in m:
                m["fields"] = m["fields"] | r["fields"]
            if "units" in m and m.get("units") != r.get("units"):
                m["units"] = ["conflicting units"] * len(m["units"])
    return out, sum(1 for gn, _ in groups if gn is not None) + (len(rest) if keep_all else keep is not None)


def group_label(group: tuple) -> str:
    """How a name set (name_group) is told apart from the others on its channel: its names, the first two and a count
    past three, or its width when it names none."""
    names, n = group
    if names is None:
        return f" ({n} values)"
    return " (" + (", ".join(names) if len(names) <= 3 else f"{names[0]}, {names[1]} and {len(names) - 2} more") + ")"


def _join_gripper(groups: list[dict], q: np.ndarray | None = None) -> list[dict]:
    """A channel's two name sets as one arm when one names only a gripper and the other names joints and no gripper
    (an arm's driver and its gripper's driver both publishing /joint_states): the gripper's first value (one finger
    of two, as _joint_row takes a gripper field's first value), placed at the arm's message times, follows the joints.
    Kept apart when the gripper leaves a gap fill_rows does not fill in the footage's frame times q,
    or in the arm's message times without q, or the channel has any other name set."""
    grip = [g for g in groups if g["names"] and all(names_gripper(x) for x in g["names"])]
    if len(groups) != 2 or len(grip) != 1:
        return groups
    grip = grip[0]
    arm = groups[1] if groups[0] is grip else groups[0]
    if not arm["names"] or any(names_gripper(x) for x in arm["names"]) or len(arm["t"]) < 2:
        return groups
    one = grip["pos"][:, :1]
    if fill_rows(arm["t"] if q is None else q, grip["t"], one)[1]:
        return groups
    pos = np.concatenate([arm["pos"], lerp_rows(arm["t"], grip["t"], one)], axis=1)
    return [{"t": arm["t"], "pos": pos, "names": arm["names"] + grip["names"][:1],
             "fields": arm["fields"] | grip["fields"],
             "units": (arm.get("units") or [None] * arm["pos"].shape[1])
                      + (grip.get("units") or [None])[:1]}]


def join_joint_pieces(held: dict, more: dict) -> dict | None:
    """Two time pieces of one arm's joint stream as one, in time order; None when their layouts differ."""
    if held.get("names") != more.get("names") or np.shape(held["pos"])[1:] != np.shape(more["pos"])[1:]:
        return None
    t = np.concatenate([held["t"], more["t"]])
    order = np.argsort(t, kind="stable")
    joined = {**held, "t": t[order], "pos": np.concatenate([held["pos"], more["pos"]])[order],
              "clocks": set(held.get("clocks") or ()) | set(more.get("clocks") or ()),
              "clock_errors": list(held.get("clock_errors") or []) + list(more.get("clock_errors") or [])}
    if held.get("units") != more.get("units"):
        joined["units"] = ["conflicting units"] * np.shape(held["pos"])[1]
    if "fields" in held or "fields" in more:
        joined["fields"] = set(held.get("fields") or ()) | set(more.get("fields") or ())
    if held.get("dropped") or more.get("dropped"):
        joined["dropped"] = (held.get("dropped") or 0) + (more.get("dropped") or 0)
        joined["dropped_widths"] = sorted(set(held.get("dropped_widths") or ()) | set(more.get("dropped_widths") or ()))
    return joined


ROS_JOINT_STATE = re.compile(r"(^|/)sensor_msgs/(msg/)?JointState$")
GRIPPER_WORDS = ("gripper", "finger", "fingers", "jaw", "claw", "hand", "ee")
# a JointState position of a prismatic joint is in metres (REP 103): a joint named for a rail, a lift, a slider or a
# linear axis
PRISMATIC_WORDS = ("rail", "slider", "slide", "lift", "linear", "prismatic", "elevator", "telescopic")


def ros_joint_units(schema, fields, names, units: list) -> list:
    """The units of a sensor_msgs/JointState row by ROS convention (REP 103): its positions are radians for revolute
    joints. The message has no units field, so without this every ROS recording reads as undeclared. A value named
    for a gripper (its opening is in radians, metres or a raw count, by robot) stays unknown, as does one named for a
    prismatic joint (PRISMATIC_WORDS), whose position REP 103 gives in metres, and any unit the channel or message
    declares wins over the convention."""
    name = getattr(schema, "name", "") or ""
    if not ROS_JOINT_STATE.search(name) or not fields or fields[0][0] != "position":
        return units
    width = fields[0][1]
    named = lambda i, words: bool(names) and i < len(names) and _names_word(names[i], words)
    return [u if u is not None or i >= width or named(i, GRIPPER_WORDS) or named(i, PRISMATIC_WORDS) else "rad"
            for i, u in enumerate(units)]


def mcap_joint_streams(paths: list[Path], q: np.ndarray | None = None, unread: list | None = None,
                       *, capture_clock: bool = False, notes: list | None = None) -> dict:
    """{key: {"t": seconds on the recording's clock, "pos": rows, "names": the value names its messages give, or None,
    "topic": its channel}} for every channel of these MCAP files that carries an arm's joints (JOINT_KEYS); cameras and
    text are not read. A message that names none of its row's values takes the names its channel's metadata declares
    for the fields that form the row ({field}_names, prepare/value_names.py declared_row), and the units it declares
    for them ({field}_unit or {field}_units) are one more claim on each value's unit, which qualify_arm_stream still
    holds against the readings. A channel's rows are grouped by the names their messages give (name_group), each in
    its group's order; a channel of one group (or of an arm and its gripper, _join_gripper, judged on the footage's frame times q
    when given) is keyed by its topic, and one of several by its topic and each group's label (group_label), with
    the fields its messages fill ("fields", _joint_fields) so that only the group joint_state reads leaves the
    signals. A file cut short is read up to its cut (mcap_messages), its rows put in time order, so an arm in it is
    read as far as it was recorded and joint_state judges whether that covers the footage. An indexed file damaged
    inside is read up to the damage, and when unread is given, each such file that declares channels none of whose
    messages could be read, where the footage q needs them (damaged_unread), is appended to it as (its path, those
    channels, whether any of its messages was read): what they hold is unknown, so no arm state is read beside them
    (state_blockers). Each file is read on its own and the files are gathered by merge_streams, the rule the signals
    follow (relate): pieces of one recording are joined, and two files recording one arm's channel at overlapping
    times are kept apart under names that say their file, with a note in notes when given."""
    if len(paths) > 1:
        per_file = [(Path(p).name, mcap_joint_streams([p], q, unread, capture_clock=capture_clock)) for p in paths]
        streams, said = merge_streams(per_file, values="pos", combine=join_joint_pieces)
        if notes is not None:
            notes.extend(said)
        return streams
    from prepare.value_names import declared_row
    found, facs = {}, _decoders()
    for p in paths:
        declared: dict[tuple, tuple] = {}             # (channel id, the row's fields): what the channel declares
        chans = [(t, s) for t, s in mcap_channels(p) if not CAMERA_SCHEMA.search(s) and not names_text(t)]
        decs, skip, seen, damaged = {}, set(), set(), []
        with open(p, "rb") as fh:
            for schema, ch, msg in mcap_messages(fh, p, [t for t, _ in chans], damaged):
                seen.add(ch.topic)
                if ch.topic in skip:
                    continue
                if ch.id not in decs:
                    decs[ch.id] = _decoder_for(ch.message_encoding, schema, facs)
                try:
                    m = decs[ch.id](msg.data) if decs[ch.id] else None
                except Exception:  # noqa: BLE001, S112 - a decoder on upload bytes raises many types
                    continue  # A malformed message does not classify the whole topic as non-joint.
                row = _joint_row(m) if m is not None else None
                if row is None:
                    if ch.topic not in found:
                        skip.add(ch.topic)        # not a joint channel (health, status, poses)
                    continue
                c = found.setdefault(ch.topic, {"groups": NameSets(), "rows": [], "clocks": set(), "clock_errors": []})
                stamp, error = mcap_capture_stamp(m, schema=schema, message_encoding=ch.message_encoding) if capture_clock else (None, None)
                c["clocks"].add("capture" if stamp is not None else "arrival")
                if error:
                    c["clock_errors"].append(error)
                names = _joint_names(m, len(row))
                # what the channel declares for the fields that form the row (prepare/value_names.py, the reader of
                # every value-name declaration): names where the message gives none, and units per value
                fields = tuple(_joint_row_fields(m))
                if (ch.id, fields) not in declared:
                    declared[(ch.id, fields)] = declared_row(dict(ch.metadata or {}), fields)
                declared_names, declared_units = declared[(ch.id, fields)]
                if names is None and declared_names and len(declared_names) == len(row):
                    names = declared_names
                i, row = name_group(c["groups"], names, row)
                if i is None:
                    continue                      # a channel of more name sets than an arm has: not read here
                if i == len(c["rows"]):
                    c["rows"].append({"t": [], "pos": [], "fields": set()})
                r = c["rows"][i]
                message_units = {}
                for unit_key in ("unit", "units"):
                    value = _field(m, unit_key)
                    if value is not None:
                        message_units[unit_key] = list(value) if not isinstance(value, str) and hasattr(
                            value, "__len__") else value
                claims = [state_units(metadata, names, len(row))
                          for metadata in (dict(ch.metadata or {}), message_units,
                                           {"units": declared_units} if declared_units and len(declared_units) == len(row)
                                           else {})]
                units = []
                for index in range(len(row)):
                    values = {claim[index] for claim in claims if claim[index] is not None}
                    units.append(next(iter(values)) if len(values) == 1 else
                                 "conflicting units" if values else None)
                units = ros_joint_units(schema, fields, names, units)
                if names is not None:
                    units = [units[names.index(name)] for name in c["groups"][i][0]]
                r["units"] = units if "units" not in r or r["units"] == units else ["conflicting units"] * len(row)
                r["t"].append((stamp if stamp is not None else msg.log_time) / 1e9)
                r["pos"].append(row)
                r["fields"] |= _joint_fields(m)
        lost = damaged_unread(p, chans, seen, damaged, q) if unread is not None else []
        if lost:
            unread.append((Path(p), lost, bool(seen)))
    out = {}
    for topic, c in found.items():
        if c["groups"].overflow:
            continue                                  # mcap_signals names it as left out, with the reason
        rows, n_sets = merge_unnamed(c["groups"], dict(enumerate(c["rows"])), ("pos",))
        read = []
        for i, r in sorted(rows.items()):
            order = np.argsort(np.asarray(r["t"]), kind="stable")    # file order, for a file read record by record
            read.append({"t": np.asarray(r["t"])[order], "pos": np.asarray(r["pos"], dtype=np.float64)[order],
                         "names": c["groups"][i][0], "fields": r["fields"], "label": group_label(c["groups"][i]),
                         "units": r.get("units"),
                         "dropped": r.get("dropped", 0), "dropped_widths": r.get("dropped_widths") or set()})
        groups = _join_gripper(read, q)
        apart = len(groups) == len(read) and n_sets > 1
        for g in groups:
            if len(g["t"]) > 1:
                s = {"t": g["t"], "pos": g["pos"], "names": g["names"], "topic": topic,
                     "field": next((k for k, _ in sorted(g["fields"], key=str) if k in JOINT_KEYS), "joints"),
                     "clocks": c["clocks"], "clock_errors": c["clock_errors"], "units": g.get("units")}
                if g.get("dropped"):
                    s["dropped"], s["dropped_widths"] = g["dropped"], sorted(g["dropped_widths"])
                if apart:
                    s["fields"] = g["fields"]
                out[topic + (g["label"] if apart else "")] = s
    return out


# Every other number an MCAP records (a gripper's IMU, an arm's joint velocities and torques, a base's odometry), read
# as recorded_signals reads a LeRobot table's other columns: per channel, each numeric field under the dataset's own
# name, placed on the anchor camera's frames. Every channel, however slow (a battery report), is kept with its rate
# (rate_hz); one with a single message is a setting, listed with its values, not a reading over time. One that starts
# or ends inside the footage is NaN outside its messages, never held flat where nothing was recorded, and the span it
# misses is a data issue.
SIGNAL_SKIP_PARTS = {"header", "timestamp", "stamp"}      # a message's own time and sequence bookkeeping
# A gap between two readings inside the footage longer than STATE_GAP_S is a stop the state is never filled across,
# when it is also longer than STATE_STOP_STEPS of the stream's own median steps: a 30 Hz recorder that stops for 2 s
# is caught, and an arm logged at 1 Hz is read as it was before (fill_rows). The footage's ends are edge_slack's.
STATE_GAP_S = 0.5
STATE_STOP_STEPS = 3


def lerp_rows(q: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """y's rows, read at times t, at times q: each column linearly interpolated, and a time before the first reading or
    after the last one holding that reading (np.interp). abc130k's arms are placed on the frames this way, and the
    state readers do it through fill_rows, which fills no gap longer than STATE_GAP_S."""
    return np.stack([np.interp(q, t, y[:, j]) for j in range(y.shape[1])], axis=1)


def fill_rows(q: np.ndarray, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray | None, tuple | None]:
    """(y's rows at times q by lerp_rows, None), or (None, (start, end, the longest gap allowed there) of the longest
    gap) when two readings in a row leave more of q's span without a reading than both STATE_GAP_S and STATE_STOP_STEPS
    of the stream's median step, or the first or last reading is further than the edge slack (edge_slack of q's span)
    from q's ends. A gap is measured inside the footage, so a message latched seconds before the first frame does not
    make the stretch before the footage a gap.
    A straight line across a recorder that stopped for 2 s would be shown as recorded motion, and a reading held past
    the ends as stillness, where no still span can tell, so a state is filled across no longer gap than the slack its
    edges are allowed, unless the stream always reads that far apart (an arm logged at 1 Hz). Both state readers place
    an arm this way: an MCAP arm's channel (joint_state) and an HDF5 state's frames with a reading (h5_state)."""
    t = np.asarray(t, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if len(t) and len(q):
        lo, hi = np.maximum(t[:-1], q[0]), np.minimum(t[1:], q[-1])
        step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        longest, edge = max(STATE_GAP_S, STATE_STOP_STEPS * step), edge_slack(float(q[-1] - q[0]))
        gaps = [(float(lo[i]), float(hi[i]), longest) for i in np.flatnonzero(hi - lo > longest)]
        gaps += [(float(q[0]), float(t[0]), edge)] if t[0] > q[0] + edge else []
        gaps += [(float(t[-1]), float(q[-1]), edge)] if t[-1] < q[-1] - edge else []
        if gaps:
            return None, max(gaps, key=lambda g: g[1] - g[0])
    return lerp_rows(q, t, y), None


def fill_tracked(q: np.ndarray, ok: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    """(rows, filled, untracked) of one tracked actor's rows y at times q, read where ok: a run of frames with no
    reading is filled from the readings around it (lerp_rows) when fill_rows would fill it (a gap no longer than
    STATE_GAP_S and STATE_STOP_STEPS of the median step, an end within the edge slack), and is left NaN otherwise.
    filled marks the frames filled; untracked lists each run left NaN as (first time, last time) of q. A gripper whose
    pose was not tracked for 20 s keeps its readings on either side, which fill_rows would have thrown away with it."""
    q = np.asarray(q, dtype=np.float64)
    ok = np.asarray(ok, dtype=bool)
    rows = np.full((len(q), y.shape[1]), np.nan)
    rows[ok] = y[ok]
    filled = np.zeros(len(q), dtype=bool)
    t = q[ok]
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    longest, edge = max(STATE_GAP_S, STATE_STOP_STEPS * step), edge_slack(float(q[-1] - q[0])) if len(q) else 0.0
    bounds = np.flatnonzero(np.diff(np.r_[1, ok.astype(np.int8), 1]))
    untracked = []
    for i, j in zip(bounds[::2], bounds[1::2]):
        if i == 0 and j == len(q):
            untracked.append((float(q[0]), float(q[-1])))
            continue
        span, allowed = ((float(q[j] - q[0]), edge) if i == 0 else (float(q[-1] - q[i - 1]), edge) if j == len(q)
                         else (float(q[j] - q[i - 1]), longest))
        if span <= allowed:
            rows[i:j] = lerp_rows(q[i:j], t, y[ok])
            filled[i:j] = True
        else:
            untracked.append((float(q[i]), float(q[j - 1])))
    return rows, filled, untracked


def gap_words(gap: tuple, zero: float) -> str:
    """A gap fill_rows will not fill, (start, end, the longest gap allowed there), in seconds of the footage (zero its
    first frame), for a state note."""
    return (f"has no reading from {gap[0] - zero:.1f} s to {gap[1] - zero:.1f} s, a gap longer than the "
            f"{round(gap[2], 2):g} s the reader fills")


def _msg_items(m) -> list:
    """(name, value, set) for each field of a decoded message. A Protobuf scalar left at its default is not set: proto3
    cannot tell a 0 the recorder wrote from a field it never filled in."""
    if isinstance(m, dict):
        return [(k, v, True) for k, v in m.items()]
    desc = getattr(m, "DESCRIPTOR", None)
    if desc is not None and hasattr(desc, "fields"):          # protobuf: every declared field, zeros included
        present = {fd.name for fd, _ in m.ListFields()}
        return [(fd.name, getattr(m, fd.name), fd.name in present) for fd in desc.fields
                if fd.message_type is None or fd.name in present]
    slots = getattr(type(m), "__slots__", None)
    if slots:
        return [(s, getattr(m, s, None), True) for s in slots]
    return [(k, v, True) for k, v in vars(m).items()] if hasattr(m, "__dict__") else []


def _is_num(x) -> bool:
    return isinstance(x, (bool, int, float, np.number))


def _skipped_field(k: str) -> bool:
    """Whether _numbers leaves a message's field out: its own time and sequence bookkeeping (SIGNAL_SKIP_PARTS,
    SIGNAL_SKIP) or a private field."""
    return k in SIGNAL_SKIP_PARTS or k.startswith("_") or bool(SIGNAL_SKIP.search(k))


def _numbers(m, path: str = "") -> dict:
    """{name: (values, set, value names, shape)} for the numbers of one decoded message (JSON, Protobuf, ROS): a
    repeated numeric field is one vector under its path, the scalars of one (sub)message one vector under that message's
    path (each value named by its field, so a position reads x, y, z), set when any of them was written (_msg_items). A
    repeated field of messages (the 21 joints of a tracked hand as a list of poses, the taxels of a glove as a list of
    readings) is one array under its path, shaped (count, numbers per element), when every element carries the same
    numbers. A list of names beside a numeric array with one name per value names its values (_sibling_names, a
    JointState's name for its position, velocity and effort). Strings, bytes and the message's own stamps are left
    out."""
    out, items, lists = {}, _msg_items(m), None
    for k, v, was_set in items:
        k = str(k)
        if _skipped_field(k):
            continue
        p = f"{path}.{k}" if path else k
        if _is_num(v):
            vals, seen, names, _ = out.get(path, ([], False, [], None))
            out[path] = (vals + [float(v)], seen or was_set, names + [k], None)
        elif v is None or isinstance(v, (str, bytes, bytearray, memoryview)):
            continue
        elif hasattr(v, "__len__") and not isinstance(v, dict) and not hasattr(v, "DESCRIPTOR"):
            vals = list(v)
            if vals and all(_is_num(x) for x in vals):
                lists = _name_lists(items) if lists is None else lists
                out[p] = ([float(x) for x in vals], True, _sibling_names(lists, len(vals)), None)
            elif vals and all(_is_num(y) for x in vals if isinstance(x, (list, tuple)) for y in x) \
                    and all(isinstance(x, (list, tuple)) and len(x) == len(vals[0]) and len(x) for x in vals):
                out[p] = ([float(y) for x in vals for y in x], True, None, (len(vals), len(vals[0])))
            elif vals:
                rows = [_flat_numbers(x) for x in vals]
                if rows[0] and all(r is not None and [n for n, _ in r] == [n for n, _ in rows[0]] for r in rows):
                    per = [n for n, _ in rows[0]]
                    out[p] = ([x for r in rows for _, x in r], True,
                              [f"{i}.{n}" for i in range(len(rows)) for n in per], (len(rows), len(per)))
        else:
            out.update(_numbers(v, p))
    return out


def _flat_numbers(m) -> list[tuple[str, float]] | None:
    """[(name, value)] of every number in one element of a repeated field of messages, in field order (position.x,
    position.y, ...), or None when it holds none."""
    if _is_num(m):
        return [("value", float(m))]
    flat = []
    for path, (vals, _seen, names, _shape) in _numbers(m).items():
        flat += [(f"{path}.{n}" if path else str(n), x) for n, x in zip(names or range(len(vals)), vals)]
    return flat or None


from prepare.mcap_fields import SAMPLE_RATE_KEY
SAMPLES_MIN = 32           # a vector this long beside a sample rate is samples in time (audio), not channels
MUX_MAX_VALUES = 8         # a field with at most this many integer values that keeps switching names the sensor
VARIATION_MAX_VALUES = 64  # a fast signal this wide or narrower also gets its variation within each frame
VARIATION_MIN_SHARE = 0.05  # kept only when it reaches this share of the signal's own range somewhere in the episode
COUNTER_MIN_MESSAGES = 20  # a value must rise at this many messages in a row to be taken for a counter or a clock


def place_on_frames(t: np.ndarray, v: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, int]:
    """(values, variation within each frame or None, frames with no reading) of samples (t seconds, v rows) on frame
    times q. A sensor no faster than twice the frame rate gives each frame its nearest sample, and a frame with no
    sample near it is NaN rather than the last value held. A faster sensor gives each frame the mean of the samples in
    its interval and their standard deviation, so a vibration or a slip between two frames is not lost by picking one
    sample; a frame whose interval holds no sample is NaN."""
    t, q = np.asarray(t, dtype=np.float64), np.asarray(q, dtype=np.float64)
    q = presentation_clock(q)[0]
    v = float_rows(v)
    acc = v.dtype
    dq = float(np.median(np.diff(q))) if len(q) > 1 else 1 / 30
    rate = len(t) / max(float(t[-1] - t[0]), 1e-9) if len(t) > 1 else 0.0
    if rate <= 2.0 / dq:
        idx = nearest(t, q)
        far = np.abs(t[idx] - q) > max(2.5 * float(np.median(np.diff(t))) if len(t) > 1 else 0.0, 2.5 * dq)
        if len(idx) == len(v) and not far.any() and np.array_equal(idx, np.arange(len(v))):
            return v, None, 0             # a sample at every frame, in order: the samples are the frames, no copy
        a = v[idx].copy()
        a[far] = np.nan
        return a, None, int(far.sum())
    edges = np.concatenate([[q[0] - dq / 2], (q[1:] + q[:-1]) / 2, [q[-1] + dq / 2]])
    bin_ = np.searchsorted(edges, t, side="right") - 1
    ok = (bin_ >= 0) & (bin_ < len(q))
    n = np.bincount(bin_[ok], minlength=len(q)).astype(np.float64)
    # a value with no finite reading in a sample (a NaN the recorder wrote) counts toward no mean, so one missing
    # value never empties a frame's other readings
    fin = np.isfinite(v)
    vz = np.where(fin, v, 0.0)
    cnt = np.zeros((len(q), v.shape[1]), dtype=acc)
    tot = np.zeros((len(q), v.shape[1]), dtype=acc)
    sq = np.zeros((len(q), v.shape[1]), dtype=acc)
    np.add.at(cnt, bin_[ok], fin[ok].astype(np.float64))
    np.add.at(tot, bin_[ok], vz[ok])
    np.add.at(sq, bin_[ok], vz[ok] ** 2)
    with np.errstate(all="ignore"):
        mean = tot / cnt
        std = np.sqrt(np.maximum(sq / cnt - mean ** 2, 0.0))
    mean[cnt == 0] = np.nan
    std[cnt == 0] = np.nan
    return mean, std, int((n == 0).sum())


def _variation_matters(name: str, a: np.ndarray, var: np.ndarray, samples: bool = False) -> bool:
    """Whether a fast signal's variation within frames is worth a signal of its own: it is where a vibration or a slip
    shows, so it is kept for a touch signal (label/signals.py is_touch, by its name and its numbers) or the loudness of
    samples in time (a contact microphone), and there only when it reaches VARIATION_MIN_SHARE of the signal's own
    range somewhere in the episode. An IMU's or a pose's jitter between frames is left out."""
    from label import signals as sg
    if not samples and not sg.is_touch(name, a):
        return False
    with np.errstate(all="ignore"):
        rng = np.nanmax(a, axis=0) - np.nanmin(a, axis=0)
        top = np.nanmax(var, axis=0)
    ok = np.isfinite(rng) & np.isfinite(top) & (rng > 0)
    return bool(ok.any() and (top[ok] >= VARIATION_MIN_SHARE * rng[ok]).any())


def _counters(r: dict) -> list[int]:
    """The values of a row that count up message by message (a device's clock or sequence number): bookkeeping."""
    v = np.asarray(r["v"], dtype=np.float64)
    if len(v) < COUNTER_MIN_MESSAGES:
        return []
    d = np.diff(v, axis=0)
    # whole numbers that never fall and rise at nearly every message (a device clock can stamp two messages alike)
    return [int(i) for i in range(v.shape[1]) if np.all(v[:, i] == np.round(v[:, i])) and (d[:, i] >= 0).all()
            and (d[:, i] > 0).mean() >= 0.9]


def _multiplexed(r: dict) -> int | None:
    """The value of a row that says which sensor each message is from (an IMU topic whose `type` is 1 for the
    accelerometer, 2 for the gyroscope): integers, at most MUX_MAX_VALUES of them, switching between at least a tenth of
    consecutive messages. None when no value does."""
    v = np.asarray(r["v"], dtype=np.float64)
    if len(v) < 10 or v.shape[1] < 2:
        return None
    for i in range(v.shape[1]):
        c = v[:, i]
        vals = np.unique(c)
        if 2 <= len(vals) <= MUX_MAX_VALUES and np.all(vals == np.round(vals)) and (np.diff(c) != 0).mean() >= 0.1:
            return i
    return None


# A recorder's own log and health reports (ROS's /rosout and /diagnostics, by message type or by name) are its
# bookkeeping, not a reading of the task: each is named among the signals left out with BOOKKEEPING_NOTE, never shown
# as a signal and never dropped without a word.
BOOKKEEPING_SCHEMA = re.compile(r"(^|[/.])(msg/)?Log$|rosgraph_msgs|rcl_interfaces|diagnostic_msgs", re.I)
BOOKKEEPING_TOPIC = re.compile(r"^/?(rosout(_agg)?|diagnostics(_agg|_toplevel_state)?)$", re.I)
BOOKKEEPING_NOTE = "the recorder's own log or diagnostics, bookkeeping rather than a reading"
# A camera's calibration (sensor_msgs CameraInfo) repeats one set of values: it stays a signal, listed with its
# values, and a stretch with no message of it is no data issue, since nothing it says changes over the episode.
CALIBRATION_SCHEMA = re.compile(r"CameraInfo$", re.I)
CALIBRATION_TOPIC = re.compile(r"camera_info$", re.I)


def bookkeeping_why(topic: str, schema: str) -> str | None:
    """BOOKKEEPING_NOTE for a log or diagnostics topic, by its message type or its name; None for any other."""
    return BOOKKEEPING_NOTE if BOOKKEEPING_SCHEMA.search(schema or "") or BOOKKEEPING_TOPIC.search(topic) else None


def mcap_signals(paths: list[Path], q: np.ndarray, used: dict | None = None, *, capture_clock: bool = False) -> Signals:
    """{name: (len(q), values) array} of every numeric field these MCAP files record on channels that are not cameras
    or text, sampled at the recorded message nearest each anchor frame time q (seconds, the files' log-time clock).
    used {topic: fields already read, or None for the whole channel} keeps out what the reader already shows as the
    state. The name is the topic, then the field path ("/robot0/sensor/imu angular_velocity"); each signal keeps its
    values' names and its shape (Signals.meta), and a field that is read but not kept is named with the reason
    (Signals.left_out): too few messages to be a per-frame record, nothing inside the footage, or wider than
    SIGNAL_MAX_VALUES. A value that is not finite is NaN where it is (not_finite), and a channel that starts or ends
    inside the footage is NaN outside its messages. A field's messages are grouped by the names they give its values
    (name_group), each put in its group's order, and a field of several groups is one signal per group, its name
    followed by the group's label (group_label). used names a field, or a (field, its value names) pair for a field
    of that name set only (state_fields). Each file is read on its own and the files are joined by merge_signals, so
    whether two files' channel of one name are pieces of one recording or two recordings is decided there, from the
    span of each one's readings (Signals.keep, meta "span_s")."""
    if len(paths) > 1:
        out = Signals()
        for p in paths:
            merge_signals(out, mcap_signals([p], q, used, capture_clock=capture_clock))
        return out
    used, facs = used or {}, _decoders()
    q = np.asarray(q, dtype=np.float64)
    rows: dict[tuple, dict] = {}
    sets: dict[tuple, NameSets] = {}      # (topic, field): its name sets (name_group)
    books: dict[str, str] = {}            # a recorder's own log and diagnostics topics, named and not read
    kinds: dict[str, str] = {}            # each topic's message type
    decode_errors: dict[tuple[Path, str], int] = {}
    schema_errors: dict[tuple[Path, str], str] = {}
    clock_sources: dict[str, set] = {}
    clock_errors: dict[str, set] = {}
    damaged: list = []                    # files whose index is whole but whose messages stop at damage (mcap_messages)
    from prepare.value_names import mcap_claims
    claims = []
    for p in paths:
        claims += mcap_claims(p)
        everything = mcap_channels(p)
        books.update({t: bookkeeping_why(t, s) for t, s in everything if bookkeeping_why(t, s)})
        kinds.update(everything)
        chans = [t for t, s in everything if not CAMERA_SCHEMA.search(s) and not names_text(t)
                 and not (t in used and used[t] is None) and t not in books]
        decs = {}
        with open(p, "rb") as fh:
            for schema, ch, msg in mcap_messages(fh, p, chans, damaged):
                if ch.id not in decs:
                    decs[ch.id] = _decoder_for(ch.message_encoding, schema, facs)
                if decs[ch.id] is None:
                    # a channel no installed decoder reads (no schema, or an encoding none knows) is named, never
                    # dropped without a word
                    schema_errors[(Path(p), ch.topic)] = (f"no decoder reads {ch.message_encoding or 'its'} messages "
                                                          f"with {f'the schema {schema.name}' if schema else 'no schema'}")
                    continue
                try:
                    decoded = decs[ch.id](msg.data)
                except McapSchemaError as error:
                    schema_errors[(Path(p), ch.topic)] = str(error)
                    continue
                except Exception:  # noqa: BLE001 - a decoder on upload bytes; counted, named as mcap_message_unreadable
                    key = (Path(p), ch.topic)
                    decode_errors[key] = decode_errors.get(key, 0) + 1
                    continue
                nums = _numbers(decoded) if decoded is not None else {}
                stamp, clock_error = mcap_capture_stamp(
                    decoded, schema=schema, message_encoding=ch.message_encoding) if capture_clock else (None, None)
                clock_sources.setdefault(ch.topic, set()).add("capture" if stamp is not None else "arrival")
                if clock_error:
                    clock_errors.setdefault(ch.topic, set()).add(clock_error)
                for field, (vals, was_set, names, shape) in list(nums.items()):
                    # a field the reader already shows (the state) is still grouped, so the name sets beside it
                    # keep the label that tells them from it
                    u = used.get(ch.topic) or ()
                    if field in u or (field, frozenset(names) if names else None) in u:
                        name_group(sets.setdefault((ch.topic, field), NameSets()), names, vals)
                        continue
                    # samples in time beside a sample rate (a contact microphone's 512 samples at 48 kHz): kept as
                    # their loudness, root mean square and peak, not as 512 channels
                    parent = field.rsplit(".", 1)[0] if "." in field else ""
                    sib = nums.get(parent) if parent != field else None
                    rate = next((x for n_, x in zip((sib or [None, None, []])[2] or [], (sib or [[]])[0])
                                 if SAMPLE_RATE_KEY.match(str(n_))), None) if sib else None
                    kind = None
                    if rate and len(vals) >= SAMPLES_MIN and shape is None:
                        x = np.asarray(vals, dtype=np.float64)
                        vals, names, kind = [float(np.sqrt(np.mean(x ** 2))), float(np.max(np.abs(x)))], \
                            ["root mean square", "peak"], {"kind": "samples", "sample_rate": float(rate)}
                    i, vals = name_group(sets.setdefault((ch.topic, field), NameSets()), names, vals)
                    if i is None:
                        continue
                    r = rows.setdefault((ch.topic, field, i),
                                        {"t": [], "v": [], "d": len(vals), "set": False, "names": names,
                                         "shape": shape, "topic": ch.topic, "kind": kind})
                    r["t"].append((stamp if stamp is not None else msg.log_time) / 1e9)
                    r["v"].append(vals)
                    r["set"] |= was_set
    out = Signals()
    out.claims += claims
    out.issues += [{"kind": "mcap_schema_unreadable", "signal": topic,
                    "what": f"{path.name}: {topic} schema could not be read: {reason}. Other channels were retained."}
                   for (path, topic), reason in sorted(schema_errors.items())]
    out.issues += [{"kind": "mcap_message_unreadable", "signal": topic,
                    "what": f"{path.name}: {count} messages on {topic} could not be decoded; later messages were retained."}
                   for (path, topic), count in sorted(decode_errors.items())]
    out.issues += [{"kind": "capture_timestamp_invalid", "signal": topic, "what": error}
                   for topic, errors in sorted(clock_errors.items()) for error in sorted(errors)]
    out.left_out += sorted(books.items())
    out.issues += [damaged_issue(p, t0, t1, q, missing) for p, t0, t1, missing in damaged]
    named, by_field = {}, {}
    for (topic, field, i), r in rows.items():
        by_field.setdefault((topic, field), {})[i] = r
    for (topic, field), field_rows in by_field.items():
        name, groups = f"{topic} {field}".strip(), sets[(topic, field)]
        if groups.overflow:
            out.left_out.append((name, f"its messages name its values in more than {NAME_SETS_MAX} different "
                                       "ways, so no value is one reading over time"))
            continue
        field_rows, n_sets = merge_unnamed(groups, field_rows, ("v",), keep_all=True)
        for i, r in sorted(field_rows.items()):
            named[name + (group_label(groups[i]) if n_sets > 1 else "")] = r
    rows = named
    for r in rows.values():
        # Files can overlap, and capture stamps can differ from MCAP log order. Sort pairs before any clock logic.
        order = np.argsort(r["t"], kind="stable")
        r["t"] = np.asarray(r["t"])[order].tolist()
        r["v"] = np.asarray(r["v"])[order].tolist()
    # bookkeeping values (a counter, a device clock) leave the row; a row that names its sensor per message is split

    def no_counters(name, r):
        nm = r["names"] or [f"[{i}]" for i in range(r["d"])]
        v_ = np.asarray(r["v"], dtype=np.float64) if r["v"] else np.zeros((0, r["d"]))
        # a counter, or a value whose name says time and that rises like a clock (is_named_clock)
        cnt = sorted(set(_counters(r)) | {i for i in range(r["d"]) if len(v_) and is_named_clock(nm[i], v_[:, i])})
        if not cnt:
            return r
        keep = [i for i in range(r["d"]) if i not in cnt]
        out.left_out.append((f"{name} " + ", ".join(str(nm[i]) for i in cnt),
                             "rises at every message, so a counter or a clock rather than a reading"))
        if not keep:
            return None
        return {**r, "v": [[row[i] for i in keep] for row in r["v"]], "d": len(keep),
                "names": [nm[i] for i in keep] if r["names"] else None, "shape": None}
    split = {}
    for name, r in rows.items():
        if not r["v"]:
            split[name] = r
            continue
        r = no_counters(name, r)
        if r is None:
            continue
        mux = _multiplexed(r)
        if mux is None:
            split[name] = r
            continue
        nm = r["names"] or [f"[{i}]" for i in range(r["d"])]
        v = np.asarray(r["v"])
        t = np.asarray(r["t"])
        for val in np.unique(v[:, mux]):
            sel = v[:, mux] == val
            keep = [i for i in range(r["d"]) if i != mux]
            sub = f"{name} ({nm[mux]} {int(val)})"
            part = no_counters(sub, {**r, "t": list(t[sel]), "v": v[sel][:, keep].tolist(), "d": len(keep),
                                     "names": [nm[i] for i in keep] if r["names"] else None, "shape": None})
            if part is not None:
                split[sub] = part
    rows = split
    span = float(q[-1] - q[0]) if len(q) > 1 else 0.0
    sparse = []
    for name, r in rows.items():
        t, coarse = coarse_rows(np.asarray(r["t"]))
        if not r["set"] or not r["d"] or span <= 0:
            continue
        some = ""
        if len(t) < 2:
            # one message is a setting or a calibration, not a reading over time: listed with its values
            vals = ", ".join(f"{x:g}" for x in r["v"][0][:8]) + (" and more" if r["d"] > 8 else "")
            sparse.append(f"{name} ({vals})")
            continue
        if not overlaps(t, q):
            out.left_out.append((name, some + outside_words(t, q)))
            continue
        # a channel that starts or ends inside the footage is NaN outside its messages (write_signals records the
        # span), and a value that is not finite is NaN where it is (not_finite)
        v = not_finite(name, r["v"], t, float(q[0]), out)
        rate = len(t) / max(float(t[-1] - t[0]), 1e-9)
        # a frame with no message near it (a hand the tracker lost, a sensor that paused) is NaN, not the last value
        # held; a sensor faster than the camera gives each frame the mean of its interval (place_on_frames)
        a, var, gaps = place_on_frames(t, v, q)
        origin = Path(paths[0]).name if paths else None
        readings_s = [float(t[0] - q[0]), float(t[-1] - q[0])]
        out.add(name, a, shape=r["shape"], names=r["names"], source=f"MCAP channel {r['topic']}", origin=origin)
        out.meta[name]["rate_hz"] = round(rate, 2)
        out.meta[name]["span_s"] = readings_s
        if capture_clock:
            clocks = clock_sources[r["topic"]]
            errors = clock_errors.get(r["topic"], set())
            out.meta[name]["clock_source"] = next(iter(clocks)) if len(clocks) == 1 else "mixed capture and arrival stamps"
            if errors or len(clocks) > 1:
                out.meta[name]["clock_problem"] = "; ".join(sorted(errors)) if errors else "mixed capture and arrival stamps"
        if coarse is not None:
            out.meta[name]["aligned_by"] = COARSE_CLOCK
            out.issues.append(coarse_issue(name, coarse))
        if CALIBRATION_SCHEMA.search(kinds.get(r["topic"], "")) or CALIBRATION_TOPIC.search(r["topic"]):
            out.no_gaps.add(name)
        if r.get("kind"):
            out.meta[name].update(r["kind"])
        if gaps:
            out.meta[name]["gaps"] = gaps
        if (var is not None and a.shape[1] <= VARIATION_MAX_VALUES
                and _variation_matters(name, a, var, bool(r.get("kind")))):
            vn = f"{name} variation within each frame"
            out.add(vn, var, shape=r["shape"], names=r["names"], source=f"MCAP channel {r['topic']}", origin=origin)
            out.meta[vn].update(rate_hz=round(rate, 2), variation_of=name, span_s=readings_s)
            for key in ("aligned_by", "clock_source", "clock_problem"):
                if key in out.meta[name]:
                    out.meta[vn][key] = out.meta[name][key]
    if sparse:
        out.left_out.append((", ".join(sparse[:6]) + (f" and {len(sparse) - 6} more" if len(sparse) > 6 else ""),
                             "one message each, so settings or reports rather than a reading over time"))
    return out


def compose_mcap_arms(streams: dict, q: np.ndarray, clock: str) -> dict:
    """Join one six value arm and its separately recorded scalar end effector on the camera clock."""
    out = dict(streams)
    for role in (False, True):
        for side in ("left", "right"):
            candidates = [k for k in streams if side_of(_topic(streams, k)) == side
                          and names_action(_topic(streams, k)) == role]
            arms = [k for k in candidates if streams[k]["pos"].shape[1] == 6
                    and _names_word(_topic(streams, k), ("arm",))]
            grips = [k for k in candidates if streams[k]["pos"].shape[1] == 1
                     and _names_word(_topic(streams, k), ("ee", "gripper"))]
            if len(arms) != 1 or len(grips) != 1:
                continue
            arm, grip = arms[0], grips[0]
            parts = [streams[arm], streams[grip]]
            if any(p.get("clock_errors") or p.get("clocks") != {clock}
                   or (np.diff(p["t"]) <= 0).any() for p in parts):
                continue
            placed = [fill_rows(q, p["t"], p["pos"]) for p in parts]
            if any(gap for _, gap in placed):
                continue
            names = (parts[0]["names"] + (parts[1]["names"] or [_topic(streams, grip)])) \
                if parts[0]["names"] else None
            if seven_value_layout(7, "teleop_arms", names)[0] != "joints":
                continue
            components = {_topic(streams, key): streams[key].get("fields") or
                          {streams[key]["field"]} for key in [arm, grip]}
            out[arm] = {**streams[arm], "t": np.asarray(q), "pos": np.concatenate([a for a, _ in placed], axis=1),
                        "names": names, "components": components,
                        "units": (parts[0].get("units") or [None] * 6) + (parts[1].get("units") or [None])}
            del out[grip]
    return out


def qualify_arm_stream(streams: dict, key: str, issues: list | None = None) -> tuple[str, str | None]:
    """(kind, note) of one arm channel by the rule every reader qualifies a state by (qualified_state). A channel
    whose joints are in degrees is replaced in streams by its readings in radians, with its converted units and the
    record of the conversion (unit_conversion), so the state, the action and the contract (record_joint_state_identity)
    all read it converted; a reader issue it raises goes into issues."""
    stream = streams[key]
    names = stream.get("names")
    if stream.get("unit_conversion") is not None:          # converted when it was qualified before
        return physical_state_layout(stream["pos"].shape[1], "teleop_arms", names, metadata=stream,
                                     conversion=stream["unit_conversion"])
    kind, note, pos, units, conversion = qualified_state(
        stream["pos"], names, None, state_units(stream, names, stream["pos"].shape[1]), "teleop_arms",
        _topic(streams, key), issues)
    if conversion is not None:
        streams[key] = {**stream, "pos": pos, "units": units, "unit_conversion": conversion}
    return kind, note


def joint_state(streams: dict, q: np.ndarray, *, clock: str | None = None,
                issues: list | None = None) -> tuple[np.ndarray | None, np.ndarray | None, StateNote | None]:
    """(state, action, note): the arms' joints and grippers interpolated onto the anchor camera's frame times q (the
    same clock as the streams), 7 values per arm (or the joints and gripper of an arm of another width), left arm
    first; the leader or command channels, when they match, as
    the action. None with a note when the streams are not a layout the checks read ("layout") or an arm does not
    cover the footage ("short", StateNote). Each arm channel is qualified as every reader's state is
    (qualify_arm_stream), and the reader issues that finds go into issues."""
    st, act = arm_streams(streams, False), arm_streams(streams, True)
    if not st:
        return None, None, None
    order = joint_state_order(st)
    invalid = [st[s] for s in order if streams[st[s]].get("clock_errors") or
               (clock and streams[st[s]].get("clocks", {clock}) != {clock})]
    if invalid:
        return None, None, StateNote("Labelled from the cameras because recorded capture stamps are invalid or "
                                     "do not establish the camera clock for " + ", ".join(invalid) + ".", "assumed_clock")
    if "only" in order and len(order) > 1:
        return None, None, StateNote("Labelled from the cameras, because the recorded arm channels do not say "
                                     "which arm is which.", "layout")
    dims = [streams[st[s]]["pos"].shape[1] for s in order]
    # each arm channel is one arm: six joints and a gripper, or as many joints as its value names give and then its
    # gripper (joint_arms: a Franka's seven), every arm the same width
    one_arm = lambda s: joint_arms(dims[order.index(s)], "teleop_arms", streams[st[s]].get("names")) == 1
    if any(d != JOINT_DIMS for d in dims) and not (len(set(dims)) == 1 and all(one_arm(s) for s in order)):
        return None, None, StateNote(f"Labelled from the cameras, because the recorded arms have "
                                     f"{' and '.join(map(str, dims))} values per frame and our checks read named "
                                     "joints and then a gripper per arm.", "layout")
    for s in order:
        # the channel's own value names settle joints and a gripper against joints alone (a Franka arm's seven)
        kind, why = qualify_arm_stream(streams, st[s], issues)
        if kind != "joints":
            return None, None, StateNote(why or ("Labelled from the cameras, because the recorded arm channels name "
                                                 "their values as a pose, not six joints and a gripper."), "layout")
    coarse = [st[s] for s in order if coarse_rows(streams[st[s]]["t"])[1] is not None]
    if coarse:
        return None, None, StateNote("Labelled from the cameras, because " + ", ".join(coarse)
                                     + " has coarse clock stamps shared by several readings; placing them within "
                                     "each stamp interval needs an assumed alignment, never precise arm state.",
                                     "assumed_clock")
    span = float(q[-1] - q[0]) if len(q) > 1 else 0.0

    def covers(topic):
        # the arm's samples must span the footage: a frame np.interp places past the first or last sample holds that
        # sample's value, so the state would seem to record an arm standing still where nothing was recorded
        return covers_footage(streams[topic]["t"][0], streams[topic]["t"][-1], q)
    short = [st[s] for s in order if not covers(st[s])]
    if short:
        # each arm that falls short is named with the span of the footage it covers, so an arm whose file was cut
        # short says so
        def covered(k):
            t0, t1 = (max(float(x) - float(q[0]), 0.0) for x in (streams[k]["t"][0], streams[k]["t"][-1]))
            return f"{k} has readings from {t0:.1f} s to {t1:.1f} s of the footage's {span:.1f} s"
        return None, None, StateNote("Labelled from the cameras, because the recorded arm state does not cover the "
                                     "footage's time: " + "; ".join(covered(k) for k in short) + ".", "short")

    def fill(topic):
        # the arm's readings on the frames, across no gap longer than the slack (fill_rows)
        return fill_rows(q, streams[topic]["t"], streams[topic]["pos"])
    rows = [fill(st[s]) for s in order]
    gap = next(((st[s], g) for s, (_, g) in zip(order, rows) if g), None)
    if gap:
        return None, None, StateNote(f"Labelled from the cameras, because the recorded arm state {gap[0]} "
                                     f"{gap_words(gap[1], float(q[0]))}.", "short")
    state = np.concatenate([r for r, _ in rows], axis=1)
    action = None
    if all(s in act and streams[act[s]]["pos"].shape[1] == dims[0] and covers(act[s])
           and qualify_arm_stream(streams, act[s])[0] == "joints"
           and coarse_rows(streams[act[s]]["t"])[1] is None and not streams[act[s]].get("clock_errors")
           and (not clock or streams[act[s]].get("clocks", {clock}) == {clock}) for s in order):
        cmd = [fill(act[s])[0] for s in order]
        action = None if any(c is None for c in cmd) else np.concatenate(cmd, axis=1)
    return state, action, None


def _topic(streams: dict, key: str) -> str:
    # the channel a stream was read from: its key, or the key without the label of its name set (mcap_joint_streams)
    return streams[key].get("topic", key)


def _sides(streams: dict, role: bool) -> dict:
    """{key: left, right or None} of the arm streams (the commands when role): the side each channel's topic names
    (side_of). An arm of six joints and a gripper whose topic names none takes the side every one of its value names
    says (left_joint1 .. left_gripper) only when that completes one left and one right arm the topics did not, so two
    arms in messages of their own on one /joint_states are two arms, as two topics are. Otherwise the topics' sides
    stand: one arm named right_* beside a base's left and right wheels is still the only arm."""
    keys = [t for t in streams if names_action(_topic(streams, t)) == role]
    sides = {t: side_of(_topic(streams, t)) for t in keys}
    named = dict(sides)
    for t in keys:
        names = streams[t].get("names")
        # only a set whose names state_layout reads as six joints and a gripper is an arm (never a hand of 7 joints)
        if named[t] is None and streams[t]["pos"].shape[1] == JOINT_DIMS and names \
                and seven_value_layout(JOINT_DIMS, "teleop_arms", names)[0] == "joints":
            said = {side_of(str(n)) for n in names}
            named[t] = said.pop() if len(said) == 1 else None
    pair = lambda by: {"left", "right"} <= {by[t] for t in keys if streams[t]["pos"].shape[1] == JOINT_DIMS}
    return named if pair(named) and not pair(sides) else sides


def _arm_rank(streams: dict, key: str) -> tuple:
    # six joints and a gripper first, then the widest; within a channel, the name set that fits the layout, a named one
    # over an unnamed one, and the one with the most readings, never the first label
    s = streams[key]
    dims, names = s["pos"].shape[1], s.get("names")
    fits = names is not None and seven_value_layout(dims, "teleop_arms", names)[0] == "joints"
    return dims != JOINT_DIMS, -dims, _topic(streams, key), not fits, names is None, -len(s["t"]), key


def arm_streams(streams: dict, role: bool) -> dict:
    """{side: key} of the arm streams joint_state reads, the commands when role: per side its channel names (left,
    right, or "only"), a stream of six joints and a gripper when there is one (an arm can also record other vectors),
    else the widest, so a channel's arm is chosen over the gripper published apart from it."""
    by_side, sides = {}, _sides(streams, role)
    for t in sorted(sides, key=lambda t: _arm_rank(streams, t)):
        by_side.setdefault(sides[t] or "only", t)
    return by_side


def joint_state_order(arms: dict) -> list[str]:
    """Numeric stream order shared by joint_state and its identity evidence, excluding a third unsided arm."""
    return [s for s in ("left", "right") if s in arms] if {"left", "right"} <= arms.keys() else [
        s for s in ("left", "right", "only") if s in arms]


def record_joint_state_identity(ctx: dict, streams: dict) -> None:
    arms = arm_streams(streams, False)
    keys = [arms[s] for s in joint_state_order(arms)]
    record_state_groups(ctx, [(_topic(streams, k), streams[k].get("names"), streams[k]["pos"].shape[1],
                               arm_groups(streams[k]["pos"].shape[1], "teleop_arms", streams[k].get("names"))[2])
                              for k in keys])
    from prepare.state_contract import declared_contract
    def contract(selected):
        # a channel joint_state converted from degrees carries its converted units and the record (qualify_arm_stream)
        names = [name for key in selected for name in streams[key]["names"]]
        units = [unit for key in selected for unit in state_units(
            streams[key], unit_names(streams[key]["names"], streams[key].get("unit_conversion")),
            streams[key]["pos"].shape[1])]
        conversion = joined_conversion([streams[key].get("unit_conversion") for key in selected],
                                       [streams[key]["pos"].shape[1] for key in selected])
        return declared_contract("prepare.formats:mcap-joints", "joints", names, units, unit_conversion=conversion)
    commands = arm_streams(streams, True)
    action_keys = [commands.get(side) for side in joint_state_order(arms)]
    command = contract(action_keys) if all(key and physical_state_layout(
        streams[key]["pos"].shape[1], "teleop_arms", streams[key].get("names"), metadata=streams[key],
        conversion=streams[key].get("unit_conversion"))[0] == "joints"
        for key in action_keys) else None
    ctx["state_contract"] = contract(keys)
    if command is not None:
        ctx["state_contract"]["action"] = command


def third_arms(streams: dict) -> list[str]:
    """The recorded arm channels that are neither working arm: those whose topic names no side, beside a left and a
    right arm (a third arm that carries the scene camera, as on a rig whose camera an operator moves). joint_state
    reads the two sided arms and leaves these out."""
    sides = _sides(streams, False)
    if not {"left", "right"} <= set(sides.values()):
        return []
    return sorted(t for t, side in sides.items() if side is None)


def state_fields(streams: dict, state, action) -> dict:
    """{topic: fields} of the joint channels joint_state read as the state (and the action, when it matched), for
    mcap_signals to leave out; a third arm's joints, and every joint channel when no state was read, stay signals. Of
    a channel whose messages name several sets of values (mcap_joint_streams), only the sets joint_state read leave,
    each as (field, its value names) pairs, so a gripper or wheels named apart from the arm stay signals."""
    if state is None:
        return {}
    third = set(third_arms(streams))
    read = set(arm_streams(streams, False).values()) | (set(arm_streams(streams, True).values()) if action is not None
                                                        else set())
    out = {}
    for t, s in streams.items():
        topic = _topic(streams, t)
        if t in third or (action is None and names_action(topic)):
            continue
        if s.get("components"):
            if t in read:
                for component, fields in s["components"].items():
                    out.setdefault(component, set()).update(fields)
            continue
        if "fields" not in s:
            out[topic] = set(JOINT_KEYS) | set(GRIPPER_KEYS)
        elif t in read:
            out.setdefault(topic, set()).update(s["fields"])
    return out


def joint_left_out(streams: dict, state, action) -> list[tuple[str, str]]:
    """[(name, why)] for the messages of another number of values on the arm channels read as the state (and the
    action): the field read as the state is not a signal, so without this they would be dropped without a word."""
    if state is None:
        return []
    read = set(arm_streams(streams, False).values()) | (set(arm_streams(streams, True).values()) if action is not None
                                                        else set())
    out = []
    for k in sorted(read):
        s = streams[k]
        if s.get("dropped"):
            widths = " or ".join(str(w) for w in s.get("dropped_widths") or [])
            out.append((f"{_topic(streams, k)} {s.get('field', 'joints')}",
                        f"{s['dropped']} of its messages carry {widths} values, not the {s['pos'].shape[1]} of the arm "
                        "read as the state, so they were not read"))
    return out


def third_arm_camera_desc(topics: list[str]) -> str:
    return (f"a camera on a third arm, which is not either working arm (its joints are recorded as {', '.join(topics)}). "
            "That arm can move, so this view can pan and tilt, and a change of view while it moves is the camera moving, "
            "not the scene changing. Use it for the scene layout, object locations and where things end up, working "
            "out from each frame where it looks")


# ---------------------------------------------------------------- MCAP: decoding messages, and the generic MCAP reader

class McapSchemaError(ValueError):
    """A channel's recorded schema cannot be parsed by its supported decoder."""


def _decoder_for(encoding: str, schema, facs: list):
    """A function decoding one message payload, or None: JSON channels by json, the rest by whichever
    installed factory (protobuf, ROS 2) knows the encoding."""
    if encoding == "json":
        return lambda b: json.loads(b)
    from mcap.exceptions import McapError
    from google.protobuf.message import DecodeError
    for f in facs:
        try:
            d = f.decoder_for(encoding, schema)
        except Exception as error:
            # Decoder factories parse untrusted source schemas here, before the first payload is read. Normalize
            # their documented parser/descriptor failures into the same per-channel boundary as payload failures.
            # RuntimeError, AssertionError and unrelated implementation failures still propagate.
            supported_factory = type(f).__module__ in ('mcap_ros2.decoder', 'mcap_ros1.decoder', 'mcap_protobuf.decoder')
            source_error = supported_factory and (
                isinstance(error, (McapError, DecodeError, ValueError, TypeError, KeyError,
                                   NameError, SyntaxError, NotImplementedError)) or type(error).__module__.startswith(
                                       ('mcap_ros2._vendor.rosidl_adapter', 'mcap_ros1._vendor.genmsg')))
            if not source_error:
                raise
            reason = f"{schema.name if schema is not None else encoding}: {plain_error(error)}"
            def unreadable_schema(data, reason=reason):
                raise McapSchemaError(reason)
            return unreadable_schema
        if d is not None:
            if type(f).__module__ not in ('mcap_ros2.decoder', 'mcap_ros1.decoder', 'mcap_protobuf.decoder'):
                return d
            def source_decode(data, decoder=d):
                import struct
                try:
                    return decoder(data)
                except (ValueError, EOFError, struct.error) as error:
                    raise McapSchemaError(f'Source message decoding failed: {plain_error(error)}') from error
            return source_decode
    return None


def _field(msg, key, binary: bool = False):
    if isinstance(msg, dict):
        v = msg.get(key)
        if binary and isinstance(v, str):
            import base64
            return base64.b64decode(v)          # JSON messages carry bytes as base64
        return v
    return getattr(msg, key, None)


class McapPayloadError(ValueError):
    """A decoded camera record has invalid source pixels or their declared layout."""


def mcap_image_uint(decoded, field: str) -> int:
    """Read a source image's uint32 geometry without silently rounding fractional values."""
    value = _field(decoded, field)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, str)):
        raise McapPayloadError(f'Image {field} must be a nonnegative integer')
    try:
        integer = int(value)
    except ValueError as error:
        raise McapPayloadError(f'Image {field} must be a nonnegative integer') from error
    if not 0 <= integer <= 0xffffffff:
        raise McapPayloadError(f'Image {field} is outside the uint32 range')
    return integer


def mcap_camera_bytes(decoded) -> bytes:
    import base64
    import binascii
    value = _field(decoded, 'data')
    if isinstance(value, str):
        try:
            return base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as error:
            raise McapPayloadError('Camera data is not valid base64') from error
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype == np.uint8:
        return value.tobytes()
    if isinstance(value, (list, tuple)) and all(type(item) is int and 0 <= item <= 255 for item in value):
        return bytes(value)
    raise McapPayloadError('Camera message has no supported byte data field')


def mcap_capture_fields(decoded) -> dict | None:
    """Keep the declared scalar stamp fields even when they cannot establish a capture clock."""
    fields = {str(name): value for name, value, _ in _msg_items(decoded)}
    stamp = fields.get("timestamp")
    if stamp is None and "header" in fields:
        stamp = _field(fields["header"], "stamp")
    if stamp is None and "stamp" in fields:
        stamp = fields["stamp"]
    if stamp is None:
        return None
    return {str(name): value for name, value, _ in _msg_items(stamp) if isinstance(value, (int, float, str, bool))}


def mcap_capture_stamp(decoded, *, schema=None, message_encoding=None) -> tuple[int | None, str | None]:
    """Read structured capture stamps. Placement can supply ROS schema context to reject uninitialized headers.
    Without that context the native archive retains even a zero stamp exactly as declared."""
    values = mcap_capture_fields(decoded)
    if values is None:
        return None, None
    seconds = next((values[k] for k in ("seconds", "sec", "secs") if k in values), None)
    nanos = next((values[k] for k in ("nanos", "nanosec", "nsec", "nsecs") if k in values), None)
    if seconds is None or nanos is None or isinstance(seconds, (bool, np.bool_)) or isinstance(nanos, (bool, np.bool_)) \
            or not isinstance(seconds, (int, np.integer)) or not isinstance(nanos, (int, np.integer)) \
            or not 0 <= nanos < 1_000_000_000:
        return None, "The declared capture timestamp is not integral seconds and nanoseconds in range."
    total = int(seconds) * 1_000_000_000 + int(nanos)
    ros = (message_encoding in ("ros1", "cdr") or schema is not None and (
        schema.encoding in ("ros1msg", "ros2msg") or
        re.fullmatch(r"[A-Za-z0-9_]+_msgs/(?:msg/)?[A-Za-z0-9_]+", schema.name)))
    if total == 0 and ros and _field(decoded, "timestamp") is None and _field(decoded, "header") is not None:
        return None, ("The ROS header capture timestamp is zero (uninitialized); MCAP log time is used for "
                      "display, with synchronization unverified.")
    if not np.iinfo(np.int64).min < total <= np.iinfo(np.int64).max:
        return None, "The declared capture timestamp is outside the retained integer clock range."
    return total, None


def note_mcap_metadata(ctx: dict) -> None:
    """The metadata records of the episode's MCAP files (retain_mcap_fields), named among the uploader's notes as the
    file's text channels, an HDF5 file's attributes and a sidecar's fields are, so the prompt, the board and the export
    name them. They had been kept only in recorded_metadata, which the model could reach by inspection alone and the
    board and the export never named."""
    records = {}
    owners = [(None, ctx)] + [(entry.get("source"), entry) for entry in ctx.get("recorded_sensor_fields") or []
                              if isinstance(entry, dict)]
    for owner, entry in owners:
        for record in (entry.get("recorded_metadata") or {}).get("mcap_metadata") or []:
            key = f"MCAP metadata {record.get('name')}" + (f" in {Path(owner).name}" if owner else "")
            records[key] = record.get("metadata")
    if not records:
        return
    previous = ctx.get("uploader_notes", ctx.get("uploader_annotation"))
    set_uploader_notes(ctx, {**previous, **records} if isinstance(previous, dict) else
                       {"notes": previous, **records} if previous else records)


def retain_mcap_fields(path: Path, ep: Path, ctx: dict, *, archive_name="recorded_mcap_fields.npz", supplied=None) -> None:
    """Retain native fields and distinct integer capture, arrival and publish clocks before placement."""
    from mcap.reader import make_reader
    from prepare.mcap_fields import native_fields
    metadata = []
    with open(path, "rb") as fh:
        try:
            for m in make_reader(fh).iter_metadata():
                metadata.append({"name": m.name, "metadata": dict(m.metadata)})
        except Exception as error:  # noqa: BLE001 - the mcap reader on upload bytes raises many types; named here
            # the records read before the damage are kept, and the episode says the rest were not read. The camera
            # and pose readers (mcap_claims, mcap_pose) read the same records, so this one entry names it for them. A
            # file cut short is already named as cut (mcap_messages), which covers every record past the cut
            if not sensor_cut(path):
                add_issue(ctx, "metadata_unreadable", f"{path.name} MCAP metadata records could not be fully read: "
                          f"{plain_error(error)}; {len(metadata)} read before it were kept.", source=str(path))
    ctx.setdefault("recorded_metadata", {})["mcap_metadata"] = metadata
    ctx.setdefault("source", {})["recorded_file"] = str(path.resolve())
    rows, decs, factories = {}, {}, _decoders()
    with open(path, "rb") as fh:
        for schema, channel, msg in mcap_messages(fh, path, [t for t, _ in mcap_channels(path)]):
            if channel.id not in decs:
                decs[channel.id] = _decoder_for(channel.message_encoding, schema, factories)
            try:
                decoded = decs[channel.id](msg.data) if decs[channel.id] else None
            except McapSchemaError as schema_error:
                decoded = None
                if not any(i.get('kind') == 'mcap_schema_unreadable' and i.get('signal') == channel.topic
                           for i in ctx.get('reader_issues', [])):
                    add_issue(ctx, 'mcap_schema_unreadable',
                              f'{path.name}: {channel.topic} schema could not be read: {schema_error}. '
                              'Other channels were retained.', signal=channel.topic)
                undecoded = None
            except Exception as decode_error:  # noqa: BLE001 - a decoder on upload bytes raises many types; named below
                decoded = None
                undecoded = (f"The message could not be decoded ({type(decode_error).__name__}), so its fields and "
                             "capture time were not retained.")
            else:
                undecoded = None
            capture, error = mcap_capture_stamp(decoded)
            error = error or undecoded
            row = rows.setdefault(channel.topic, {"schema": schema.name if schema else None,
                                  "log_ns": [], "publish_ns": [], "capture_ns": [], "capture_valid": [],
                                  "fields": {}, "exact": {}, "errors": [], "text": [], "capture_fields": []})
            index = len(row["log_ns"])
            row["log_ns"].append(msg.log_time)
            row["publish_ns"].append(msg.publish_time)
            row["capture_ns"].append(capture if capture is not None else np.iinfo(np.int64).min)
            row["capture_valid"].append(capture is not None)
            row["capture_fields"].append(mcap_capture_fields(decoded))
            if error:
                row["errors"].append({"message_index": index, "what": error})
            text = _field(decoded, "data")
            if isinstance(text, str) and names_text(channel.topic):
                row["text"].append({"message_index": index, "text": text})
            for field, (values, _, names, shape) in _numbers(decoded).items():
                group = row["fields"].setdefault((field, len(values)), {"indices": [], "values": [], "names": [], "shape": shape})
                group["indices"].append(index)
                group["values"].append(values)
                group["names"].append(names)
            for field, item in native_fields(decoded).items():
                key = (field, item["dtype"], tuple(item["shape"]), item.get("dtype_source", "decoded Python type"))
                group = row["exact"].setdefault(key, {"indices": [], "values": [], "present": [], "original": []})
                group["indices"].append(index)
                group["values"].append(item["values"])
                group["present"].append(item["present"])
                if item["values"] is None:
                    group["original"].append(item["original"])
    arrays, inventory = {}, []
    for i, (topic, row) in enumerate(sorted(rows.items())):
        entry = {"topic": topic, "schema": row["schema"], "fields": {}, "field_details": [],
                 "capture_errors": row["errors"], "text": row["text"], "capture_fields": row["capture_fields"]}
        for name in ("log_ns", "publish_ns", "capture_ns", "capture_valid"):
            key = f"channel{i}_{name}"
            arrays[key] = np.asarray(row[name], dtype=bool if name == "capture_valid" else np.int64)
            entry[name] = key
        stamps = arrays[entry["capture_ns"]] if all(row["capture_valid"]) else arrays[entry["log_ns"]]
        if len(stamps) > 1:
            delta = np.diff(stamps) / 1e6
            median = float(np.median(delta))
            ctx.setdefault("stream_checks", {}).setdefault("streams", {})[topic] = {
                "n": len(stamps), "median_dt_ms": round(median, 2), "max_dt_ms": round(float(delta.max()), 1),
                "n_gaps": int((delta > 1.5 * median).sum()), "n_near_duplicate_stamps": int((delta < 1).sum()),
                "clock": "capture" if all(row["capture_valid"]) else "arrival"}
        for j, ((field, width), group) in enumerate(sorted(row["fields"].items())):
            key, indices = f"channel{i}_field{j}", f"channel{i}_field{j}_indices"
            arrays[key], arrays[indices] = np.asarray(group["values"], dtype=np.float64), np.asarray(group["indices"], dtype=np.int64)
            entry["fields"][field] = key if field not in entry["fields"] else [entry["fields"][field], key]
            existing = (supplied or {}).get(topic, ())
            already = topic in (supplied or {}) and (existing is None or field in existing or all(
                (field, frozenset(names) if names else None) in existing for names in group['names']))
            entry["field_details"].append({"field": field, "width": width, "array": key, "message_indices": indices,
                                           "names": group["names"], "shape": group["shape"], "already_supplied": already})
        entry["exact_numeric_fields"] = []
        for j, ((field, dtype, shape, dtype_source), group) in enumerate(sorted(row["exact"].items())):
            key, indices, presence = f"channel{i}_native{j}", f"channel{i}_native{j}_indices", f"channel{i}_native{j}_presence"
            arrays[indices], arrays[presence] = np.asarray(group["indices"], dtype=np.int64), np.asarray(group["present"], dtype=bool)
            descriptor = {"field": field, "dtype": dtype, "shape": list(shape), "dtype_source": dtype_source,
                          "message_indices": indices, "presence": presence}
            if group["original"]:
                descriptor["original"] = group["original"]
            else:
                arrays[key] = np.stack(group["values"])
                descriptor["array"] = key
            entry["exact_numeric_fields"].append(descriptor)
        inventory.append(entry)
    ctx.update(recorded_mcap_fields=archive_name, mcap_field_inventory=inventory)
    np.savez(ep / ctx["recorded_mcap_fields"], **arrays)
    goals = {m["metadata"].get("task_name") for m in metadata if m["metadata"].get("task_name")}
    if not ctx.get("instruction") and len(goals) == 1:
        ctx.update(instruction=goals.pop(), instruction_note="The MCAP metadata records this task name.")


def _decoders():
    # each decoder package is optional here, and all three are pinned dependencies in pyproject.toml
    facs = []
    try:
        from mcap_protobuf.decoder import DecoderFactory as P
        facs.append(P())
    except ImportError:
        pass
    try:
        from mcap_ros2.decoder import DecoderFactory as R
        facs.append(R())
    except ImportError:
        pass
    try:
        from mcap_ros1.decoder import DecoderFactory as R1
        facs.append(R1())
    except ImportError:
        pass
    return facs


def _title_of(x):
    """A record in protobuf text form that is only a title (MicroAGI's task messages): the title, else the text."""
    m = re.fullmatch(r'\s*title:\s*"([^"]+)"\s*', x) if isinstance(x, str) else None
    return m.group(1) if m else (x.strip() if isinstance(x, str) else x)


def mcap_task_texts(texts: dict, counts: dict, t0: int | None,
                    end_s: float | None = None) -> tuple[str | None, dict, list]:
    """(instruction, uploader notes, timed task prompts) from an MCAP's text topics, each a list of its messages in
    time order as (log time ns, text), as add_text keeps them. The instruction is the one message of a topic named for
    the task (/task, /instruction) before any sub-topic (/task/subtask, /task/health); MicroAGI's /task titles the
    fragment and its /task/subtask names each step, so the first step is never the task. A task topic whose text
    changes names the task of each stretch, not one task for the recording: its texts are timed task prompts
    (mcap_timed_prompts), each from when it was sent until the next, and the recording has no instruction. Any other
    topic with several messages goes to the notes as a timeline on the episode's clock (the vendor's steps, claims to
    check). A topic other than a step topic with more than TEXT_MSGS_MAX distinct messages (a heartbeat) keeps only
    its first, with the count."""
    def named(t):
        return bool(TASK_TOPIC_NAME.fullmatch(t.rstrip("/").rsplit("/", 1)[-1]))
    # a timeline of steps (several messages on a sub-topic) is never read as the task: with no task topic the
    # episode goes to the model with no instruction rather than its first step
    cands = [t for t in texts if _names_word(t, ("instruction", "task")) and texts[t] and isinstance(texts[t][0][1], str)
             and 0 < len(texts[t][0][1].strip()) < 400 and (named(t) or len(texts[t]) == 1)]
    cands.sort(key=lambda t: (not named(t), len(texts[t]) != 1))
    it = cands[0] if cands else None
    notes = {}
    base = t0 if t0 is not None else min((s[0][0] for s in texts.values() if s), default=0)
    for t, seq in texts.items():
        if t == it:
            continue                  # the instruction itself, all of it (below)
        if len(seq) == 1:
            notes[t] = seq[0][1]
        elif len(seq) > TEXT_MSGS_MAX and not _is_step(t):
            notes[t] = f"{_title_of(seq[0][1])} (the first of {counts.get(t, len(seq))} messages)"
        else:
            notes[t] = [f"{max(0.0, (ts - base) / 1e9):.1f} s: {_title_of(x)}" for ts, x in seq]
    if it is None:
        return None, notes, []
    if len(texts[it]) > 1:
        # a task topic whose text changes names the task of each stretch, so each text is a timed task prompt, none
        # chosen over the others: MicroAGI sends a placeholder ("The agent is idle") at the start of some fragments,
        # the title after it, and a new title when the work changes. By the one law for task texts
        # (label/task_claims.py) a text replaced the moment it was sent claims nothing, repeats of one text are one
        # claim, and a topic left with one text over the whole recording gives its instruction; every text stays with
        # the recorded text channels and the notes
        from label.task_claims import claims as task_claims
        prompts = [{**step, "column": it} for step in mcap_timed_prompts(texts[it], base, end_s)]
        read = task_claims({"annotation_subtasks": prompts, "duration_s": end_s})
        if read["held"]:
            notes[it] = [f"{max(0.0, (ts - base) / 1e9):.1f} s: {_title_of(x)}" for ts, x in texts[it]]
            return read["instruction"], notes, []
        return None, notes, [{k: v for k, v in step.items() if k not in ("step", "joined_rows")}
                             for step in read["steps"]]
    instr = texts[it][0][1]
    # a task message in protobuf text form (MicroAGI's /task: title, success, tools, confidence) gives its title as
    # the instruction; the rest of the record stays with the uploader's notes as claims to check
    title = re.search(r'\btitle:\s*"([^"]+)"', instr)
    if title:
        notes["task record"] = instr
        instr = title.group(1)
    return instr.strip(), notes, []


def mcap_timed_prompts(sequence: list, base: int, end_s: float | None) -> list:
    """[{t0, t1, label}] of one text topic's messages (log time ns, text) on the episode's clock: each lasts until the
    next one begins and the last until the episode ends; one sent before the footage starts holds from its start."""
    starts = [(ts - base) / 1e9 for ts, _ in sequence]
    ends = starts[1:] + [max(starts[-1], end_s if end_s is not None else starts[-1])]
    intervals = [(max(0., a), min(end_s, b) if end_s is not None else b, x)
                 for a, b, (_, x) in zip(starts, ends, sequence) if b > 0 and (end_s is None or a < end_s)]
    return [{"t0": round(a, 3), "t1": round(b, 3), "label": _title_of(x)} for a, b, x in intervals if b >= a]


def mcap_step_subtasks(texts: dict, t0: int | None, end_s: float | None) -> tuple[str | None, list]:
    """(topic, [{t0, t1, label}]) of a topic named for steps (MicroAGI's /task/subtask), in the shape the dataset
    adapters give a head camera's timed subtasks (Gen-HumanEgo's, read by the harness as the dataset's annotation):
    each step lasts until the next one begins, the last until the episode ends."""
    t = next((t for t in texts if _is_step(t) and texts[t] and all(isinstance(x, str) for _, x in texts[t])), None)
    if t is None:
        return None, []
    return t, mcap_timed_prompts(texts[t], t0 if t0 is not None else texts[t][0][0], end_s)


def mcap_clock_record(decoded, channel, message, capture):
    """Retain the exact evidence for a topic's capture clock, without treating arrival latency as a clock ID."""
    declarations = {}
    for source, value in [('channel.metadata.capture_clock_id', channel.metadata.get('capture_clock_id')),
                          ('message.capture_clock_id', _field(decoded, 'capture_clock_id')),
                          ('message.header.clock_id', _field(_field(decoded, 'header'), 'clock_id'))]:
        if isinstance(value, str) and value.strip():
            declarations[source] = value.strip()
    ids = set(declarations.values())
    return {'capture_ns': capture, 'publish_ns': int(message.publish_time), 'log_ns': int(message.log_time),
            'capture_clock_id': next(iter(ids)) if len(ids) == 1 else None, 'clock_declarations': declarations,
            'log_clock_id': channel.metadata.get('log_clock_id')}


def mcap_text_clock_proof(camera_kind, text_kind, camera, text, same_recorder=True):
    """Require recorded domain evidence and per-channel chronology before timed text placement."""
    if not camera or not text or text_kind != {camera_kind}:
        return None
    def ordered(rows, key):
        values = [row[key] for row in rows]
        return all(value is not None for value in values) and all(b >= a for a, b in zip(values, values[1:]))
    if not all(ordered(rows, 'log_ns') for rows in (camera, text)):
        return None
    if camera_kind == 'arrival':
        domains = {row.get('log_clock_id') for row in camera + text}
        if len(domains) != 1:
            return None
        return {'basis': 'common MCAP log_time domain with per-channel chronology'}
    if camera_kind != 'capture' or not all(ordered(rows, 'capture_ns') for rows in (camera, text)):
        return None
    rows = camera + text
    if any(row['capture_ns'] > row['log_ns'] for row in rows):
        return None
    # The delivery delay (arrival minus stamp) is the one measurement of a shared clock, and it cannot tell a later
    # delivery from an offset clock: either reading is wrong by the difference when the other holds. So it weighs
    # against evidence of the same strength only. Matching clock IDs the publisher declared are stronger than a delay
    # that a late delivery explains as well, so they place the text and the difference is flagged with its size
    # (offset_ms, past CLOCK_OFFSET_FLAG_MS). A shared clock only inferred from the stamps' agreement with publication
    # times is set aside when the delays differ past CLOCK_OFFSET_IMPLAUSIBLE_MS, and the text is placed by arrival.
    # Delays measured by two recorders (a sidecar file beside the camera's) are not comparable, so only streams the
    # camera's own recorder logged are held to it.
    delay = lambda records: float(np.median([r['log_ns'] - r['capture_ns'] for r in records])) / 1e6
    offset_ms = round(abs(delay(text) - delay(camera)), 1) if same_recorder else 0.0
    ids = {row['capture_clock_id'] for row in rows}
    if len(ids) == 1 and None not in ids:
        return {'basis': 'matching publisher-declared capture clock IDs', 'capture_clock_id': next(iter(ids)),
                'declaration_sources': sorted({source for row in rows for source in row['clock_declarations']}),
                'delivery_delay_difference_ms': offset_ms}
    if any(row['clock_declarations'] for row in rows):
        return None  # Conflicting or incomplete explicit domains cannot be repaired by numeric coincidence.
    if offset_ms > CLOCK_OFFSET_IMPLAUSIBLE_MS:
        return None
    if (all(ordered(records, 'publish_ns') for records in (camera, text)) and
            all(row['capture_ns'] == row['publish_ns'] > 0 and row['publish_ns'] <= row['log_ns'] for row in rows)):
        return {'basis': 'capture stamps equal recorded MCAP publish_time, with causal publication/log chronology',
                'delivery_delay_difference_ms': offset_ms}
    return None


# Delivery delays through one recorder that differ by more than this are read as a clock offset (arrival placement);
# a smaller difference above CLOCK_OFFSET_FLAG_MS is how far the stamps can be off, and is flagged on the stream.
CLOCK_OFFSET_IMPLAUSIBLE_MS = 250.0
CLOCK_OFFSET_FLAG_MS = 10.0


def convert_mcap_generic(item: dict, rig: str, ep: Path, dataset: str) -> dict:
    """Every compressed-image / compressed-video channel that carries a colour camera is a candidate camera;
    they are assigned as assign_views does (a head camera gets one). A text or annotation channel becomes the task text or the
    uploader's notes. Channels of arm joints become the recorded state on a teleoperated rig (joint_state)."""
    from mcap.reader import make_reader
    from mcap.exceptions import McapError
    from google.protobuf.message import DecodeError
    from prepare.mcap_registration import CAMERA_INFO, Registration
    with open(item["file"], "rb") as fh:
        try:
            summ = make_reader(fh, validate_crcs=True).get_summary()
        except Exception:  # noqa: BLE001 - mcap on upload bytes; the channels are found by a scan
            summ = None
    if summ is not None:
        chans = list(summ.channels.values())
        schema_of = {c.id: (summ.schemas.get(c.schema_id).name if summ.schemas.get(c.schema_id) else "") for c in chans}
        chan_topics = [(c.topic, schema_of[c.id]) for c in chans]
    else:
        chan_topics = _mcap_channels_by_scan(item["file"])
    cam_topics = sorted({t for t, s in chan_topics if CAMERA_SCHEMA.search(s)})
    # every camera channel but depth (distances, read as depth below) is chosen among (pick_cameras): one whose name
    # says it is not colour (thermal, a mask) goes to the unused cameras and the board, never nowhere, and a recording
    # whose only cameras are not colour is labelled from them, as a data issue
    video_topics = [t for t in cam_topics if not names_depth(t)]
    raw_topics = {t for t, s in chan_topics if RAW_IMAGE_SCHEMA.search(s)}
    # a recording whose only cameras are depth is labelled from its depth drawn as a picture (depth_picture), as a
    # data issue (camera_not_colour), as one whose only camera is a mask is
    video_topics = video_topics or [t for t in cam_topics if names_depth(t)]
    if not video_topics:
        raise ValueError("the file has no camera channel"
                         + (f" (its channels: {', '.join(item['topics'][:12])})" if item["topics"] else ""))
    all_topics = [t for t, _ in chan_topics]
    claim_records, camera_selection = [], None
    if rig == "ego_head":
        from prepare.mcap_claims import inspect, select_primary
        claim_records, claim_metadata = inspect(item["file"], cam_topics)
        primary, camera_selection = select_primary(claim_records, claim_metadata,
                                                   [t for t in video_topics if not not_rgb(t)] or video_topics)
    aliases, camera_role_proof = {}, {}
    if rig == "handheld_gripper":
        from prepare.mcap_pose import camera_roles
        aliases, camera_role_proof = camera_roles(item["file"], video_topics)
    native_topics = {aliases.get(topic, topic): topic for topic in video_topics}
    vmap, unused = pick_cameras(list(native_topics), rig, all_topics)
    vmap = {view: native_topics[topic] for view, topic in vmap.items()}
    unused = [native_topics.get(topic, topic) for topic in unused]
    if rig == "ego_head" and primary is not None:
        vmap, unused = {"exo": primary}, [t for t in video_topics if t != primary]
    not_colour = [t for t in vmap.values() if not_rgb(t)]
    text_topics = sorted({t for t in all_topics if names_text(t) and t not in video_topics})
    # depth image channels, each with the camera whose topic it shares the most of (depth_partner), one per camera
    depth_of, lone = {}, []
    for t, sname in sorted(chan_topics):
        if CAMERA_SCHEMA.search(sname) and names_depth(t) and t in vmap.values():
            depth_of[t] = next(v for v, topic in vmap.items() if topic == t)
            continue
        if CAMERA_SCHEMA.search(sname) and names_depth(t) and t not in vmap.values() and t not in unused:
            v = depth_partner(t, vmap)
            if v is not None and v not in depth_of.values():
                depth_of[t] = v
            else:
                unused.append(f"{t} (depth with no camera of its own)")
                lone.append(t)
                depth_of[t] = f'depth_stream{len(lone)}'
    # A display slot can later be reused by a readable fallback. Keep the original source identity for family pairing.
    depth_owners = {topic: vmap.get(view) for topic, view in depth_of.items()}
    # the cameras the model is not shown are written too, for the board (unshown_cameras), a depth channel with no
    # camera of its own drawn as a picture of near and far
    unshown_of = {t: f"unshown{i + 1}.mp4" for i, t in enumerate([x for x in unused if x in cam_topics] + lone)}
    pictured = {t for t in set(vmap.values()) | set(unshown_of) if names_depth(t)}
    depth_rng: dict = {}
    info_topics = {topic for topic, schema in chan_topics if CAMERA_INFO.search(schema)}
    want = set(all_topics)  # Clock selection includes numeric streams that will later be aligned to footage.
    view_of_topic = {t: v for v, t in vmap.items()}
    dwriters: dict[str, DepthWriter] = {}
    writers: dict[str, FrameWriter] = {}
    texts: dict[str, list] = {}               # topic: its messages in time order, (log time ns, text) (add_text)
    n_text: dict[str, int] = {}
    text_clock_kinds, text_records, numeric_clock_records = {}, {}, {}
    facs, decs, undecodable, t0 = _decoders(), {}, set(), None
    schema_failures, message_failures, recovered_schemas = {}, {}, {}
    camera_records, transport_counts, transport_records = {}, {}, {}
    message_identities, message_duplicates = set(), 0
    camera_damage: list = []
    capture_ns: dict[str, list[int]] = {}
    registration, depth_shapes = Registration(), {}
    clock_kinds, clock_errors = {}, []
    ep.mkdir(parents=True, exist_ok=True)
    def lose(topic, msg):
        # A camera message that could not be read: its writer is told, so the pictures that may reference it wait for
        # the decoder to recover instead of being shown damaged (FrameWriter.lost), and later frames keep their slots.
        # Its recorder log time is all that is known of it, and is what its flagged span is placed by.
        if topic in view_of_topic or topic in unshown_of:
            w = writers.get(topic)
            if w is not None:
                at = transport_counts.get(topic, 0) / 30
                transport_records.setdefault(topic, {})[w._at(at)] = {'log_ns': int(msg.log_time), 'capture_ns': None}
                w.lost(at)
            transport_counts[topic] = transport_counts.get(topic, 0) + 1

    with open(item["file"], "rb") as fh:
        try:
            msgs = mcap_messages(fh, item["file"], want, camera_damage)
            for schema, ch, msg in msgs:
                import hashlib
                # Two identical messages are one message written twice only when the recorder gave them an identity
                # (a sequence number or a publish time) and it matches. With both unset, a static camera on a coarse
                # clock sends identical pictures at one stamp, and every one of them is real.
                if msg.sequence or msg.publish_time:
                    identity = (ch.id, msg.log_time, msg.publish_time, msg.sequence, hashlib.sha256(msg.data).digest())
                    if identity in message_identities:
                        message_duplicates += 1
                        continue
                    message_identities.add(identity)
                if ch.topic in texts and len(texts[ch.topic]) > TEXT_MSGS_MAX and not _is_step(ch.topic):
                    n_text[ch.topic] += 1
                    continue
                if ch.topic in info_topics:
                    # Optional calibration must never truncate otherwise decodable image streams.
                    try:
                        if ch.id not in decs:
                            decs[ch.id] = _decoder_for(ch.message_encoding, schema, facs)
                        if decs[ch.id] is None:
                            raise ValueError('CameraInfo encoding could not be decoded')
                        info = decs[ch.id](msg.data)
                        capture, _ = mcap_capture_stamp(info, schema=schema, message_encoding=ch.message_encoding)
                        stamp = capture if capture is not None else int(msg.log_time)
                        registration.observe(ch.topic, info, stamp, camera_info=True)
                        capture_ns.setdefault(ch.topic, []).append(stamp)
                    except Exception:  # noqa: BLE001 - a decoder on upload bytes raises many types; recorded by invalid_info
                        registration.invalid_info(ch.topic)
                    continue
                if ch.id not in decs:
                    decs[ch.id] = _decoder_for(ch.message_encoding, schema, facs)
                if decs[ch.id] is None:
                    undecodable.add(f"{ch.topic} ({ch.message_encoding})")
                    continue
                try:
                    dec = decs[ch.id](msg.data)
                except McapSchemaError as error:
                    schema_failures[ch.topic] = str(error)
                    from prepare.ros2_recovery import compressed_image, CanonicalCDRError
                    try:
                        dec = compressed_image(schema, ch.message_encoding, msg.data)
                    except CanonicalCDRError:
                        message_failures[ch.topic] = message_failures.get(ch.topic, 0) + 1
                        lose(ch.topic, msg)
                        continue
                    recovered_schemas[ch.topic] = schema
                except (json.JSONDecodeError, UnicodeDecodeError, DecodeError):
                    message_failures[ch.topic] = message_failures.get(ch.topic, 0) + 1
                    lose(ch.topic, msg)
                    continue
                if ch.topic in view_of_topic or ch.topic in unshown_of or ch.topic in depth_of:
                    def pictures(dec):
                        return (mcap_camera_bytes(dec),
                                depth_image(dec) if ch.topic in depth_of or ch.topic in pictured else None,
                                raw_image(dec) if ch.topic in raw_topics and ch.topic not in depth_of else None)
                    try:
                        camera_payload, decoded_depth, decoded_image = pictures(dec)
                        if (ch.topic not in raw_topics and ch.topic not in depth_of and ch.topic not in pictured
                                and not encoded_picture(camera_payload)):
                            # a schema that decodes into the wrong fields yields bytes that are no picture: the
                            # standard compressed image's typed lengths are tried, and kept only when they hold one
                            from prepare.ros2_recovery import compressed_image, CanonicalCDRError
                            try:
                                standard = compressed_image(schema, ch.message_encoding, msg.data)
                                payload = pictures(standard)
                            except (CanonicalCDRError, McapPayloadError):
                                payload = None
                            if payload is not None and encoded_picture(payload[0]):
                                dec, (camera_payload, decoded_depth, decoded_image) = standard, payload
                                recovered_schemas[ch.topic] = schema
                    except McapPayloadError:
                        # A damaged schema can still decode, into fields that hold no picture. The standard compressed
                        # image is then read by its typed lengths, as when the schema fails to decode at all.
                        from prepare.ros2_recovery import compressed_image, CanonicalCDRError
                        try:
                            dec = compressed_image(schema, ch.message_encoding, msg.data)
                            camera_payload, decoded_depth, decoded_image = pictures(dec)
                            recovered_schemas[ch.topic] = schema
                        except (CanonicalCDRError, McapPayloadError):
                            message_failures[ch.topic] = message_failures.get(ch.topic, 0) + 1
                            lose(ch.topic, msg)
                            continue
                capture_stamp, stamp_error = mcap_capture_stamp(dec, schema=schema, message_encoding=ch.message_encoding)
                stamp = capture_stamp if capture_stamp is not None else int(msg.log_time)
                clock_record = mcap_clock_record(dec, ch, msg, capture_stamp)
                if ch.topic in view_of_topic or ch.topic in depth_of:
                    registration.observe(ch.topic, dec, stamp)
                if ch.topic in view_of_topic or ch.topic in unshown_of or ch.topic in depth_of:
                    clock_kinds.setdefault(ch.topic, set()).add("capture" if capture_stamp is not None else "arrival")
                    # Encoded PTS address source messages; native clocks never own storage positions.
                    transport_s = transport_counts.get(ch.topic, 0) / 30
                    transport_counts[ch.topic] = transport_counts.get(ch.topic, 0) + 1
                    if stamp_error:
                        clock_errors.append((ch.topic, stamp_error))
                if ch.topic in depth_of:
                    t0 = stamp if t0 is None else t0
                    got = decoded_depth
                    if got is not None:
                        dw = dwriters.get(ch.topic)
                        if dw is None:
                            dw = dwriters[ch.topic] = DepthWriter(ep / f"depth_{depth_of[ch.topic]}.mkv")
                        sizes = depth_shapes.setdefault(ch.topic, set())
                        if len(sizes) < 2:
                            sizes.add((got[0].shape[1], got[0].shape[0]))
                        before = len(dw.pts)
                        dw.add(transport_s, got[0], got[1])
                        if len(dw.pts) > before:
                            capture_ns.setdefault(ch.topic, []).append(stamp)
                            camera_records.setdefault(ch.topic, []).append(clock_record)
                    if ch.topic not in unshown_of and ch.topic not in view_of_topic:
                        continue
                if ch.topic in view_of_topic or ch.topic in unshown_of:
                    t0 = stamp if t0 is None else t0
                    w = writers.get(ch.topic)
                    if w is None:
                        out_mp4 = ep / (f"{view_of_topic[ch.topic]}.mp4" if ch.topic in view_of_topic
                                        else unshown_of[ch.topic])
                        w = writers[ch.topic] = FrameWriter(out_mp4, "raw" if ch.topic in raw_topics | pictured
                                                            else str(_field(dec, "format") or "").lower(),
                                                            fine_clock=True)
                    before = len(w.pts)
                    transport_records.setdefault(ch.topic, {})[w._at(transport_s)] = clock_record
                    if ch.topic in pictured:
                        w.add_image(transport_s, depth_picture(decoded_depth, ch.topic,
                                                                                    depth_rng))
                    elif ch.topic in raw_topics:
                        # a frame raw_image cannot read is a frame not decoded (FrameWriter bad), never skipped silently
                        w.add_image(transport_s, decoded_image)
                    else:
                        w.add(transport_s, camera_payload)
                    if len(w.pts) > before and ch.topic not in depth_of:
                        capture_ns.setdefault(ch.topic, []).append(stamp)
                        camera_records.setdefault(ch.topic, []).append(clock_record)
                else:
                    if ch.topic not in text_topics:
                        numeric_clock_records.setdefault(ch.topic, []).append(clock_record)
                        continue
                    d = _field(dec, "data")
                    value = d if isinstance(d, str) else (dec if isinstance(dec, dict) else str(dec))
                    add_text(texts, n_text, ch.topic, stamp, value)
                    text_clock_kinds.setdefault(ch.topic, set()).add("capture" if capture_stamp is not None else "arrival")
                    text_records.setdefault(ch.topic, []).append({**clock_record, "text": value})
        except (McapError, OSError, EOFError):
            if not writers:
                raise
            # a damaged tail (recording cut off): keep every frame read before it
            item.setdefault("notes", []).append("The file ends early; every frame before the cut was used.")
    from prepare.remux import RemuxSourceError
    import av
    counts, camera_failures = {}, {}
    for topic, writer in writers.items():
        try:
            counts[topic] = writer.close()
        except (RemuxSourceError, av.error.FFmpegError) as error:
            # One raw camera's unsupported packet order or corrupt bitstream does not invalidate its neighbors.
            camera_failures[topic] = plain_error(error)
            writer.out.unlink(missing_ok=True)
    depth = {}
    for t, dw in dwriters.items():
        if dw.close():
            depth[depth_of[t]] = {"path": ep / f"depth_{depth_of[t]}.mkv", "real": None, "scale_m": dw.scale_m,
                                  "source": t, "storage": dw.storage}
    missing = [t for t in vmap.values() if not counts.get(t)]
    for t in missing:              # a camera with no readable frames is left out; the others are labelled
        v = view_of_topic[t]
        unused.append(f"{t} (no readable frames)")
        del vmap[v]
    if not vmap:
        # A rig can select only one camera. If it fails, another readable camera already retained for the board
        # can supply the episode rather than losing every good stream with the selected camera.
        readable = [topic for topic in video_topics if counts.get(topic)]
        fallback, _ = pick_cameras(readable, rig, all_topics) if readable else ({}, [])
        for view, topic in fallback.items():
            writer = writers[topic]
            target = ep / f'{view}.mp4'
            if writer.out != target:
                writer.out.replace(target)
                writer.out = target
            unshown_of.pop(topic, None)
            view_of_topic[topic] = view
            unused = [name for name in unused if name != topic]
        vmap.update(fallback)
        not_colour = [topic for topic in vmap.values() if not_rgb(topic)]
        if fallback and camera_selection is not None:
            camera_selection += (f" The selected camera had no readable frames; "
                                 f"{next(iter(fallback.values()))} supplies the readable fallback view.")
    if not vmap:
        causes = {topic: f'schema could not be read: {reason}' for topic, reason in schema_failures.items()
                  if topic in cam_topics}
        causes.update(camera_failures)
        if causes:
            raise ValueError('; '.join(f'{topic}: {reason}' for topic, reason in sorted(causes.items())))
        encodings = sorted({u.rsplit(" (", 1)[-1].rstrip(")") for u in undecodable})
        if encodings:
            raise ValueError(f"its camera channels ({', '.join(missing)}) are in the {' and '.join(encodings)} message "
                             "encoding, which we do not decode; MCAP messages in JSON, Protobuf, ROS 1 or ROS 2 work")
        raise ValueError(f"no frame could be decoded from {', '.join(missing)}")
    # Slots from what each camera records, now that its frames are written (prepare/camera_slots.py): a tactile
    # sensor's own image never takes a scene or gripper slot, so never the anchor whose clock times everything else.
    from prepare import camera_slots
    slotted, slot_record = camera_slots.class_views(
        vmap, {v: writers[t].out for v, t in vmap.items() if t in writers}, rig, all_topics, unused,
        frames={t: counts.get(t) for t in vmap.values()},
        times={t: np.asarray(capture_ns[t], dtype=np.float64) / 1e9 for t in vmap.values() if capture_ns.get(t)})
    if slotted != vmap:
        moved = {view: next(v for v, topic in slotted.items() if topic == t) for view, t in vmap.items()}
        # through temporary names, so swapping two slots never overwrites a camera's file
        for view, topic in vmap.items():
            writers[topic].out.replace(ep / f'.slot_{view}.mp4')
            writers[topic].out = ep / f'.slot_{view}.mp4'
        for view, topic in vmap.items():
            target = ep / f'{moved[view]}.mp4'
            writers[topic].out.replace(target)
            writers[topic].out = target
            view_of_topic[topic] = moved[view]
        depth = {moved.get(v, v): d for v, d in depth.items()}
        depth_of = {t: moved.get(v, v) for t, v in depth_of.items()}
        vmap = slotted
    files = {v: (t, ep / f"{v}.mp4") for v, t in vmap.items()}
    shapes = {topic: next(iter(writer.source_sizes)) if len(writer.source_sizes) == 1 else None
              for topic, writer in writers.items()}
    shapes.update({topic: next(iter(sizes)) if len(sizes) == 1 else None for topic, sizes in depth_shapes.items()})
    resolved = [(view, descriptor, *registration.resolve(descriptor['source'], vmap, shapes, capture_ns))
                for view, descriptor in depth.items()]
    associated = {}
    # Proven associations own their camera slots before unproved topic-family placements.
    for view, descriptor, paired, proof in sorted(resolved, key=lambda row: (row[2] is None,
                                                                           row[1]['source'].endswith('/compressed'))):
        topic = descriptor['source']
        if paired is not None:
            view = available_depth_view(paired, associated)
            unused = [name for name in unused if name != f'{topic} (depth with no camera of its own)']
        elif not registration.has_geometry(topic):
            # A topic family belongs to its source camera, not to a reusable presentation slot.
            owner = depth_owners.get(topic)
            paired = next((slot for slot, camera in vmap.items() if camera == owner and camera != topic), None)
        view = available_depth_view(view, associated)
        descriptor.update(paired_camera=paired, calibration={'pixel_registration': proof})
        associated[view] = descriptor
    depth = associated
    extra = {"task_label": [item["name"]], "source": {"format": "mcap (cameras and text channels)", "file": item["name"],
                                                      "unused_cameras": unused}}
    camera_slots.note(extra, slot_record)
    if recovered_schemas:
        extra['recovered_mcap_schemas'] = 'recovered_mcap_schemas.npz'
        np.savez(ep / extra['recovered_mcap_schemas'],
                 **{f'schema_{index}': np.frombuffer(schema.data, dtype=np.uint8)
                    for index, schema in enumerate(recovered_schemas.values())})
        extra['source']['canonical_schema_recovery'] = [
            {'topic': topic, 'advertised_type': schema.name, 'original_schema_array': f'schema_{index}',
             'clock': 'recorder log_time only; recovered header stamps are untrusted'}
            for index, (topic, schema) in enumerate(recovered_schemas.items())]
        for topic in recovered_schemas:
            add_issue(extra, 'mcap_standard_schema_recovered',
                      f'{topic}: the supplied schema could not decode its payloads. The exact standard ROS2 '
                      'CompressedImage CDR layout recovered strictly length-validated image bytes. Original '
                      'schema bytes remain retained; recovered headers never establish capture synchronization.', camera=topic)
    for topic, count in sorted(message_failures.items()):
        add_issue(extra, 'mcap_message_unreadable', f'{count} message payloads on {topic} could not be decoded; '
                  'later messages and neighboring channels were retained.', signal=topic)
    for topic in sorted(registration.unreadable):
        add_issue(extra, 'camera_calibration_unreadable',
                  'Recorded CameraInfo could not be decoded; image frames were retained and its pixel registration '
                  'is unverified.', camera=topic)
    if rig == "handheld_gripper":
        extra["source"]["camera_selection"] = camera_role_proof or {
            "limitation": "No recorded actor map establishes camera sides; selected slots are presentation roles."}
    elif rig == "ego_head":
        extra["source"]["camera_selection"] = camera_selection
    from label import episode as me
    camera_clocks = {kind for topic in vmap.values() for kind in clock_kinds.get(topic, [])}
    camera_clock = next(iter(camera_clocks)) if len(camera_clocks) == 1 else None
    anchor_topic = files[me.order_views(files)[0]][0]
    anchor_records = camera_records.get(anchor_topic, [])
    relevant = {topic: rows for topic, rows in camera_records.items()
                if topic in set(vmap.values()) | {entry['source'] for entry in depth.values()}}
    relevant.update(numeric_clock_records)
    relevant.update({topic: rows for topic, rows in text_records.items()
                     if len(rows) > 1 or _is_step(topic)})
    proofs = {topic: mcap_text_clock_proof('capture', {'capture'} if all(row['capture_ns'] is not None for row in rows)
                                           else {'arrival'}, anchor_records, rows)
              for topic, rows in relevant.items() if topic != anchor_topic} if camera_clock == 'capture' else {}
    shared_capture = camera_clock == 'capture' and all(proof is not None for proof in proofs.values())
    if shared_capture:
        for topic, proof in sorted(proofs.items()):
            if proof.get('delivery_delay_difference_ms', 0) > CLOCK_OFFSET_FLAG_MS:
                add_issue(extra, 'capture_clock_offset_possible',
                          f"{topic}: its delay from capture stamp to recording differs from the camera's by "
                          f"{proof['delivery_delay_difference_ms']:g} ms. It is placed by its own stamps on the "
                          "declared shared clock, which may be off by up to that much if the difference is a clock "
                          "offset rather than a later delivery.", signal=topic)
    log_rows = [row for rows in relevant.values() for row in rows]
    log_ids = {row.get('log_clock_id') for row in log_rows}
    common_log = bool(anchor_records and log_rows) and all(
        rows and all(type(row['log_ns']) is int and row['log_ns'] > 0 for row in rows)
        and all(b['log_ns'] >= a['log_ns'] for a, b in zip(rows, rows[1:]))
        for rows in relevant.values()) and (log_ids == {None} or len(log_ids) == 1)
    # A camera's event clock and the recorder's arrival clock remain distinct source facts.
    native_camera_ns = {topic: list(stamps) for topic, stamps in capture_ns.items()}
    use_log_clock = not shared_capture and common_log
    if use_log_clock:
        capture_ns = {topic: [record['log_ns'] for record in rows] for topic, rows in camera_records.items()}
        texts = {topic: [(record['log_ns'], record['text']) for record in rows]
                 for topic, rows in text_records.items()}
        text_clock_kinds = {topic: {'arrival'} for topic in texts}
        camera_clock = 'arrival'
        extra['collection_note'] = ('Presentation uses the common MCAP recorder arrival clock for cameras, depth, '
            'state, signals and timed text. Header capture stamps remain native evidence. Transport delays and '
            'physical event synchronization are unverified; no capture-to-arrival offset was inferred.')
        add_issue(extra, 'recorder_arrival_timing', extra['collection_note'])
    elif not shared_capture and not common_log:
        camera_clock = None  # No cross-stream axis is established, including naturally arrival-stamped cameras.
        extra['collection_note'] = ('Recording streams do not establish a shared capture or recorder-log domain. '
            'The anchor keeps its own clock; other cameras, depth and numeric fields remain native evidence '
            'without cross-stream frame pairing. Text clock placement is unverified.')
        add_issue(extra, 'presentation_clock_unresolved', extra['collection_note'])
    extra['source']['presentation_clock'] = {
        'basis': 'mcap_log_time' if camera_clock == 'arrival' else 'capture' if shared_capture else 'unresolved',
        'physical_synchronization_verified': False,
        'source': 'recorded MCAP log_time' if camera_clock == 'arrival' else 'native publisher capture stamps',
        'limitation': 'Recorder arrival order is not a measurement of physical event synchronization.'
                     if camera_clock == 'arrival' else 'Publisher clock declarations do not independently measure clock accuracy.'}
    extra["source"]["camera_clock"] = camera_clock or "mixed capture and arrival stamps"
    for descriptor in depth.values():
        kinds = clock_kinds.get(descriptor['source'], set())
        if not use_log_clock and (camera_clock is None or kinds != {camera_clock}):
            descriptor['alignment_unverified'] = True
            descriptor['alignment_note'] = ('Depth and the shown cameras use distinct or mixed timestamp sources. '
                                            'Their synchronization is unverified; browse by source frame, not event time.')
    for topic, error in clock_errors:
        add_issue(extra, "capture_timestamp_invalid", error, camera=topic)
    for t in sorted(set(missing) | set(camera_failures)):
        reason = f" {camera_failures[t]}" if t in camera_failures else ''
        add_issue(extra, "camera_not_decodable", f"No frame of the camera {t} could be decoded, so it is not shown.{reason}",
                  camera=t)
    from label import episode as me
    un = []
    for t, name in unshown_of.items():
        w = writers.get(t)
        if counts.get(t) and w is not None:
            fps_u = measured_fps(np.asarray(w.pts, dtype=np.float64) / TIME_BASE_DEN)
            registered = next((d for d in depth.values() if d['source'] == t and
                               d['calibration']['pixel_registration']['status'] == 'matching_recorded_geometry'), None)
            why = ("registered depth, also drawn as a picture of near and far" if registered else
                   "depth with no colour camera of its own, drawn as a picture of near and far" if t in pictured else
                   unshown_why(t, rig, list(vmap.values())))
            entry = unshown_entry(t, ep / name, why, n_frames=counts[t], start_s=w.pts[0] / TIME_BASE_DEN,
                                  fps=fps_u)
            stamps = np.asarray(capture_ns.get(t, []), dtype=np.int64)
            if entry and len(stamps) == len(w.pts):
                anchor_topic = files[me.order_views(files)[0]][0]
                records = camera_records.get(t, [])
                kinds = clock_kinds.get(t, set())
                proof = mcap_text_clock_proof(camera_clock, {camera_clock} if camera_clock == 'arrival' else kinds,
                                              camera_records.get(anchor_topic, []), records)
                if camera_clock == 'arrival' and not all(row['log_ns'] > 0 for row in records):
                    proof = None
                if proof is None:
                    # An unused stream cannot change the chosen axis, and that axis cannot invent its pairing.
                    stamps = np.asarray(native_camera_ns[t], dtype=np.int64)
                    origin_ns = stamps[0]
                    reason = ('Its timestamp declarations do not establish the selected episode clock. '
                              'This camera keeps its own source timeline; event synchronization is unverified.')
                    entry.update(clock_alignment='unverified',
                                 presentation_clock={'basis': 'native_unpaired',
                                    'native_basis': next(iter(kinds)) if len(kinds) == 1 else 'mixed capture and arrival',
                                    'physical_synchronization_verified': False, 'reason': reason},
                                 why=entry['why'] + '. ' + reason)
                else:
                    origin_ns = capture_ns[anchor_topic][0]
                    entry.update(clock_alignment='source-domain', presentation_clock={
                        'basis': 'mcap_log_time' if camera_clock == 'arrival' else 'capture',
                        'physical_synchronization_verified': False, 'proof': proof})
                recorded = (stamps - int(origin_ns)) / 1e9
                shown, note = presentation_clock(recorded)
                clock_file = Path(name).stem + "_times.npz"
                original_ns = np.asarray(native_camera_ns.get(t, stamps), dtype=np.int64)
                np.savez(ep / clock_file, capture_ns=original_ns, log_ns=np.asarray(
                    [row['log_ns'] for row in camera_records.get(t, [])], dtype=np.int64), capture=recorded,
                    publisher_capture_ns=np.asarray([row['capture_ns'] or 0 for row in records], dtype=np.int64),
                    capture_present=np.asarray([row['capture_ns'] is not None for row in records]),
                    pts=np.asarray(w.pts, dtype=np.int64), presentation=shown)
                entry.update(camera_times=clock_file, start_s=float(shown[0]),
                             fps=measured_fps(shown) or declared_fps(entry, required=True))
                if note:
                    entry.update(camera_clock=note,
                                 fps=round(float(1 / np.median(np.diff(shown))), 3), start_s=float(shown[0]),
                                 why=entry["why"] + ". " + note["what"])
                    add_camera_clock_issue(extra, note, f"{t} frames. {note['what']}", camera=t)
            un.append((t, entry))
        else:
            un.append((t, None))
    set_unshown(extra, un)
    for t in (t for t in vmap.values() if t in not_colour):
        add_issue(extra, "camera_not_colour", f"{t} is the recording's only camera and its name says it is not a "
                                              "colour camera (depth, infrared, thermal or a mask); the episode is "
                                              "labelled from it" + (", its depth drawn as a picture of near and far."
                                                                    if t in pictured else "."), camera=t)
    # the frames of each camera that could not be decoded, on the clock of the episode's first frame
    from label import episode as me
    selected_origin_ns = capture_ns[files[me.order_views(files)[0]][0]][0]
    for t, w in writers.items():
        if w.pts:
            source_times = {p: ((record['log_ns'] if use_log_clock else record['capture_ns']
                                if record['capture_ns'] is not None else record['log_ns']) - selected_origin_ns) / 1e9
                            for p, record in transport_records.get(t, {}).items()}
            bad_frames_issues(extra, t, w, source_times=source_times)
    anchor_origin_ns = capture_ns[files[me.order_views(files)[0]][0]][0]
    anchor_stamps = capture_ns[files[me.order_views(files)[0]][0]]
    interval_ns = int(np.median(np.diff(anchor_stamps))) if len(anchor_stamps) > 1 else 0
    end_ns = int(anchor_stamps[-1]) + max(0, interval_ns)
    placed_texts, unplaced_texts = {}, {}
    anchor_topic = files[me.order_views(files)[0]][0]
    if message_duplicates:
        add_issue(extra, 'mcap_duplicate_messages',
                  f'{message_duplicates} exact repeated source messages were ignored before frame placement; '
                  'topic, log time, publish time, sequence and payload all match.')
    extra.setdefault('recorded_metadata', {})['text_channels'] = text_records
    extra['source']['text_clock_alignment'] = {
        'physical_synchronization_verified': False,
        'limitation': 'Publisher clock declarations and recorded publication chronology establish source-domain '
                      'placement only. They do not independently verify physical synchronization or clock accuracy.',
        'topics': {}}
    parts: list = []              # damage to the episode's optional parts (part), recorded on it
    instr, notes = None, {}
    with part(parts, "the recording's text channels"):
        skip_when_cameras_only()
        for topic, sequence in texts.items():
            proof = mcap_text_clock_proof(camera_clock, text_clock_kinds.get(topic),
                                          camera_records.get(anchor_topic, []), text_records.get(topic, []))
            compatible = proof is not None
            extra['source']['text_clock_alignment']['topics'][topic] = proof or {'basis': 'unverified publisher clock'}
            if compatible:
                placed_texts[topic] = sorted(sequence, key=lambda row: row[0])
            else:
                unplaced_texts[topic] = text_records.get(topic, [])
                add_issue(extra, "text_clock_unverified", f"{topic}: text and camera timestamp sources or origins do not "
                          "establish a shared episode clock; original text and clocks remain recording metadata.", signal=topic)
                # A constant task has no timed claim. Keep its instruction without assigning its source clock to footage.
                if len(sequence) == 1:
                    placed_texts[topic] = sequence
        instr, notes, task_prompts = mcap_task_texts(placed_texts, n_text, anchor_origin_ns,
                                                     (end_ns - anchor_origin_ns) / 1e9)
        if unplaced_texts:
            extra.setdefault('recorded_metadata', {})['unaligned_text_channels'] = unplaced_texts
            for topic, records in unplaced_texts.items():
                origin = records[0]['capture_ns'] if records and records[0]['capture_ns'] is not None else (
                    records[0]['log_ns'] if records else 0)
                notes[topic] = {'clock_alignment': 'unverified; publisher chronology is not placed on footage',
                    'publisher_relative_timeline': [{'t_s': ((record['capture_ns'] if record['capture_ns'] is not None else
                        record['log_ns']) - origin) / 1e9, 'text': record['text']} for record in records],
                    'messages': records}
        if camera_clock == 'capture':
            timing = {topic: {**extra['source']['text_clock_alignment']['topics'][topic],
                        'physical_synchronization_verified': False,
                        'limitation': 'Publisher clock IDs or publication stamps are domain declarations, not an '
                                      'independent synchronization measurement. Jointly biased capture/publication '
                                      'stamps or a false shared clock ID cannot be detected here.'}
                      for topic in placed_texts if topic not in unplaced_texts}
            if timing:
                notes['publisher_text_timing'] = timing
                for topic in timing:
                    add_issue(extra, 'publisher_text_timing_unverified',
                              f'{topic}: text uses publisher-declared capture timing. Physical synchronization is '
                              'unverified; a shared clock ID or publication stamp does not measure clock accuracy.',
                              signal=topic)
        outside = {topic: [{'offset_s': (stamp - anchor_origin_ns) / 1e9, 'text': value}
                           for stamp, value in sequence if stamp < anchor_origin_ns or stamp >= end_ns]
                   for topic, sequence in placed_texts.items() if topic not in unplaced_texts}
        outside = {topic: records for topic, records in outside.items() if records}
        if outside:
            notes['publisher_text_outside_footage'] = outside
            for topic in outside:
                add_issue(extra, 'publisher_text_outside_footage', f'{topic}: recorded text timestamps extend outside '
                          'the footage. Intersecting intervals are clipped; all original text remains publisher context.', signal=topic)
        if instr:
            extra.update(instruction=instr, instruction_note="This instruction is the task text stored in the MCAP.")
        # the recording's timed steps, on any rig, are the dataset's own per-task prompts (claims to check, as
        # Gen-HumanEgo's are), shown to the model once, as its timed steps, not again among the notes; a task topic
        # whose text changes gives the task of each stretch beside them, each prompt named with its topic
        end_s = (end_ns - anchor_origin_ns) / 1e9
        st, subs = mcap_step_subtasks({topic: sequence for topic, sequence in placed_texts.items()
                                        if topic not in unplaced_texts}, anchor_origin_ns, end_s)
        if subs:
            notes.pop(st, None)
            if task_prompts:
                subs = [{**step, "column": st} for step in subs]
        prompts = sorted(task_prompts + subs, key=lambda step: (step["t0"], step.get("column") != st))
        if prompts:
            extra["annotation_subtasks"] = prompts
        if notes:
            set_uploader_notes(extra, {t: x for t, x in notes.items()})
    if t0 is not None:
        extra["clock_origin_s"] = t0 / 1e9
    # the arms' joints, on the cameras' clock, when the file records them (joint_state)
    state = action = note = None
    prs = {v: probe(p) for v, (_, p) in files.items()}
    from label import episode as me
    pr = prs[me.order_views(files)[0]]
    q = t0 / 1e9 + pr["pts"].astype(np.float64) * float(pr["time_base"])          # its frames were written from t0
    repeated = [v for v, (topic, _) in files.items() if len(capture_ns.get(topic, [])) > 1
                and (np.diff(capture_ns[topic]) == 0).any()]
    real = None
    paired = all(len(capture_ns.get(topic, [])) == len(prs[v]["pts"]) for v, (topic, _) in files.items())
    if paired:
        real = {v: (np.asarray(capture_ns[topic], dtype=np.int64) - anchor_origin_ns) / 1e9
                for v, (topic, _) in files.items()}
        extra["recorded_camera_ns"] = "recorded_camera_ns.npz"
        np.savez(ep / extra["recorded_camera_ns"],
                 **{v: np.asarray(native_camera_ns[topic], dtype=np.int64) for v, (topic, _) in files.items()})
        extra['recorded_camera_clocks'] = 'recorded_camera_clocks.npz'
        clock_arrays = {}
        clock_streams = {view: topic for view, (topic, _) in files.items()}
        clock_streams.update({'depth_' + view: descriptor['source'] for view, descriptor in depth.items()})
        for view, topic in clock_streams.items():
            records = camera_records.get(topic, [])
            clock_arrays[view + '_capture_ns'] = np.asarray([row['capture_ns'] or 0 for row in records], dtype=np.int64)
            clock_arrays[view + '_capture_present'] = np.asarray([row['capture_ns'] is not None for row in records])
            clock_arrays[view + '_log_ns'] = np.asarray([row['log_ns'] for row in records], dtype=np.int64)
        np.savez(ep / extra['recorded_camera_clocks'], **clock_arrays)
        q = np.asarray(capture_ns[files[me.order_views(files)[0]][0]], dtype=np.float64) / 1e9
        with part(parts, "the depth streams' clocks") as depth_clocks:
            skip_when_cameras_only()
            for d in depth.values():
                dp = probe_depth(Path(d["path"]))
                if camera_clock is None and len(native_camera_ns.get(d['source'], [])) == len(dp['pts']):
                    own = np.asarray(native_camera_ns[d['source']], dtype=np.int64)
                    d['real'] = (own - own[0]) / 1e9
                elif len(capture_ns.get(d['source'], [])) == len(dp['pts']):
                    d['real'] = (np.asarray(capture_ns[d['source']], dtype=np.int64) - anchor_origin_ns) / 1e9
                else:
                    d["real"] = (dp["pts"].astype(np.float64) * float(dp["time_base"])
                                 - (anchor_origin_ns - t0) / 1e9)
    if paired and depth_clocks.failed is not None:
        depth.clear()             # a depth stream with no clock is not placed on the footage
    if repeated:
        for v in repeated:
            add_issue(extra, "camera_timestamp_repeated", f"{files[v][0]} has distinct frames sharing a recorded "
                      "timestamp; the encoded PTS are separated so every frame decodes, "
                      + ("while the original capture times are kept. At one instant the first tied frame is selected."
                         if paired else "but its message stamps could not be paired with every decoded frame."),
                      camera=files[v][0])
    for p, a, b, missing in camera_damage:
        add_issue(extra, **damaged_issue(p, a, b, q, missing))
    used = {}
    # sensor files of the episode's folder (assign_sensors): on the recording's log clock when they share it, else
    # from both starts and never the state (split_sensors)
    selected_namespaces = ({row.get('log_clock_id') for row in log_rows} if camera_clock == 'arrival' else
                           {row.get('capture_clock_id') for rows in relevant.values() for row in rows})
    clock_domain = {'resolved': camera_clock is not None, 'basis': camera_clock,
                    'namespace': next(iter(selected_namespaces)) if len(selected_namespaces) == 1 else None,
                    'reference_records': anchor_records}
    extra['source']['presentation_clock']['namespace'] = clock_domain['namespace']
    by_clock, assumed, unplaced, sensor_mcaps, sensor_h5s = [], [], [], [], []
    with part(parts, "the episode's sensor files"):
        skip_when_cameras_only()
        by_clock, assumed, unplaced = split_sensors(item, q, True, clock_domain=clock_domain)
        sensor_mcaps = [p for p in by_clock if p.suffix.lower() == ".mcap"]
        sensor_h5s = [p for p in by_clock if p.suffix.lower() in H5_EXT]
    streams = {}
    with part(parts, 'the recorded state') as reading_state:
        skip_when_cameras_only()
        if rig == "teleop_arms":
            # an arm state only when every arm the recording and its sensor files may hold was read on its clock
            # (state_blockers), as beside videos
            lost, collided = [], []
            streams = mcap_joint_streams([item["file"]] + sensor_mcaps, q, lost, capture_clock=camera_clock == 'capture',
                                         notes=collided)
            streams = compose_mcap_arms(streams, q, camera_clock) if camera_clock else streams
            bad = unreadable_sensors(unplaced) + damaged_files(lost)
            others = "the recording's other files" if 1 + len(by_clock) + len(assumed) + len(unplaced) > len(bad) else None
            blocked = (state_blockers(bad, assumed_arms(assumed, streams), others, unplaced_arms(unplaced, streams))
                       or collided_arms(extra, collided))
            if not blocked and (clock_errors and camera_clock != 'arrival' or camera_clock is None):
                blocked = StateNote("Labelled from the cameras because their declared capture clocks are invalid or mixed "
                                    "with arrival stamps. Precise arm alignment was not inferred.", "assumed_clock")
            state_issues = []
            state, action, note = joint_state(streams, q, clock=camera_clock, issues=state_issues) if not blocked \
                else (None, None, blocked)
            add_state_issues(extra, state_issues)
            used = state_fields(streams, state, action)
        elif rig == "handheld_gripper":
            from prepare.mcap_pose import pose_state
            if clock_errors and camera_clock != 'arrival' or camera_clock is None:
                note = StateNote("Declared camera capture clocks are invalid or mixed with arrival stamps; precise pose "
                                 "alignment was not inferred.", "assumed_clock")
            else:
                state, used, pose_extra, limitation = pose_state([item["file"]] + sensor_mcaps, q, camera_clock)
                extra["source"].update(pose_extra.pop("source", {}))
                extra.update(pose_extra)
                if limitation:
                    note = StateNote("Labelled from the cameras because " + limitation, "layout")
    if reading_state.failed is not None:
        state = action = None
        used = {}
    # every other number the file records, under its own name (mcap_signals)
    signals = Signals()
    with part(parts, 'the recorded signals'):
        skip_when_cameras_only()
        if camera_clock is None:
            signals = Signals()
            signals.left_out.extend((topic, 'no shared capture or recorder-log domain establishes placement on footage')
                                    for topic in numeric_clock_records)
        else:
            signals = mcap_signals([item["file"]] + sensor_mcaps, q, used, capture_clock=camera_clock == 'capture')
        if rig == "teleop_arms":
            signals.left_out += joint_left_out(streams, state, action)
        if sensor_h5s:
            merge_signals(signals, h5_file_signals(sensor_h5s, q, len(q)))
        if assumed:
            merge_signals(signals, sensors_from_start(assumed, q - q[0], extra))
        note_sensors(extra, signals, by_clock, assumed, unplaced, q=q)
    # motion the file records but this reader does not use (hand, body or camera poses in a human recording, joints
    # in a layout the checks do not read): named on the job page, so a missing check is never a silent gap
    motion = [t for t in item["topics"] if (_names_word(t, ("hand", "pose", "slam", "body", "bodies", "joint", "odom",
                                                            "odometry")) or t.endswith("/tf"))
              and not _names_word(t, ("health", "info", "information", "meta", "metadata", "static", "image", "mask"))]
    shown_topics = {n.split(" ", 1)[0] for n in signals}
    motion = [t for t in motion if t not in shown_topics]            # kept as signals, so shown to the model
    if state is not None:
        if rig == "teleop_arms":
            extra["source"]["state"] = "joint channels"
            extra["state_layout_note"] = ("Recorded sided arm positions and scalar end effector positions use the "
                                          "existing seven value arm layout. Units and physical calibration were not inferred.")
            record_joint_state_identity(extra, streams)
    elif note:
        no_state(extra, note)
    elif motion and rig == "ego_head":
        shown = ", ".join(motion[:4]) + (f" and {len(motion) - 4} more" if len(motion) > 4 else "")
        no_state(extra, StateNote(f"Labelled from the camera. The hand, body and camera tracks the file records "
                                  f"({shown}) are not read yet.", "layout"))
    elif motion:
        shown = ", ".join(motion[:4]) + (f" and {len(motion) - 4} more" if len(motion) > 4 else "")
        no_state(extra, StateNote(f"Labelled from the cameras. The checks on recorded motion read six joints and a "
                                  f"gripper per arm, so they did not run on this file's motion channels ({shown}).",
                                  "layout"))
    elif rig != "ego_head":
        no_state(extra, StateNote("Labelled from the cameras, because the file records no robot state.",
                                  "not_recorded"))
    if item.get("notes"):
        extra["source"]["notes"] = item["notes"]
    if item.get("fixed_window_s"):
        extra["collection_note"] = packaging_note(item["fixed_window_s"])
        extra["packaging"] = {"fixed_window_s": item["fixed_window_s"]}
    with part(parts, "the recording's other fields"):
        skip_when_cameras_only()
        retain_mcap_fields(item["file"], ep, extra, supplied={**used, **{t: None for t in view_of_topic}})
    with part(parts, "the recording's annotation claims"):
        skip_when_cameras_only()
        if rig == "ego_head":
            from prepare.mcap_claims import apply_claims
            apply_claims(extra, claim_records)
    with part(parts, 'the camera pairing measurement'):
        skip_when_cameras_only()
        if camera_clock and not clock_errors:
            anchor_stamps = np.asarray(capture_ns[files[me.order_views(files)[0]][0]], dtype=np.int64)
            for view, (topic, _) in files.items():
                if view == me.order_views(files)[0] or not capture_ns.get(topic):
                    continue
                stamps = np.asarray(capture_ns[topic], dtype=np.int64)
                offsets = np.abs(stamps[nearest(stamps, anchor_stamps)] - anchor_stamps) / 1e6
                facts = extra.setdefault("stream_checks", {}).setdefault("streams", {}).setdefault(topic, {"n": len(stamps)})
                facts.update(pair_offset_ms_max=round(float(offsets.max()), 1), pair_offset_ms_median=round(float(np.median(offsets)), 2))
    with part(parts, "the sensor files' other fields"):
        skip_when_cameras_only()
        native_sensor_mcaps = list(dict.fromkeys([*sensor_mcaps,
            *(Path(path) for path in assumed if Path(path).suffix.lower() == '.mcap'),
            *(Path(path) for path, _ in unplaced if Path(path).suffix.lower() == '.mcap')]))
        for i, path in enumerate(native_sensor_mcaps):
            retained = {}
            retain_mcap_fields(path, ep, retained, archive_name=f"recorded_sensor_mcap{i}.npz",
                               supplied=used if path in sensor_mcaps else {})
            # what could not be retained from a sensor file is named on the episode, not only inside its entry
            for issue in retained.pop("reader_issues", []):
                add_issue(extra, **issue)
            extra.setdefault("recorded_sensor_fields", []).append({"source": str(path), **retained})
    with part(parts, "the recording's metadata records"):
        skip_when_cameras_only()
        note_mcap_metadata(extra)
    if use_log_clock:
        from prepare.signal_alignment import RECORDER_ARRIVAL
        for metadata in signals.meta.values():
            if metadata.get('aligned_by') not in (None, RECORDER_ARRIVAL):
                continue  # A common episode axis does not replace a sidecar's actual placement assumption.
            metadata.update(aligned_by=RECORDER_ARRIVAL, timing_basis='mcap_log_time',
                            physical_synchronization_verified=False)
    add_part_issues(extra, parts)
    return finish_views(ep, files, rig, dataset, extra, shared_clock=True, prs=prs, real=real,
                        real_origin_s=anchor_origin_ns / 1e9 if real else None,
                        state=state, action=action,
                        descs={v: "Recorded camera channel " + topic + ". " + camera_selection
                               for v, (topic, _) in files.items()} if rig == "ego_head" else None,
                        signals=signals, depth=depth)


# ---------------------------------------------------------------- encoded video frames, and trimming an episode

def nal_units(b: bytes):
    """Header bytes of each NAL unit in an Annex-B buffer."""
    i = 0
    while True:
        j = b.find(b"\x00\x00\x01", i)
        if j < 0 or j + 3 >= len(b):
            return
        yield b[j + 3]
        i = j + 3


def encoded_picture(data) -> bool:
    """Whether bytes begin as an encoded picture: a JPEG or PNG image, or H.264/H.265 in Annex B."""
    head = bytes(data[:8]) if data is not None else b""
    return (head[:3] == b"\xff\xd8\xff" or head == b"\x89PNG\r\n\x1a\n" or head[:4] == b"\x00\x00\x00\x01"
            or head[:3] == b"\x00\x00\x01")


def codec_of(frame: bytes, fmt: str) -> str:
    """hevc or h264: the format field when it says, else the NAL header (HEVC parameter sets are types
    32-34, whose header byte is 0x40-0x44; an H.264 SPS is 0x67)."""
    if fmt in ("h265", "hevc"):
        return "hevc"
    if fmt == "h264":
        return "h264"
    first = next(nal_units(frame), None)
    return "hevc" if first is not None and (first >> 1) & 0x3F in (32, 33, 34, 19, 20) and first & 0x81 == 0 else "h264"


def is_keyframe(frame: bytes, codec: str) -> bool:
    types = {(h >> 1) & 0x3F for h in nal_units(frame)} if codec == "hevc" else {h & 0x1F for h in nal_units(frame)}
    return bool(types & ({19, 20, 21} if codec == "hevc" else {5}))


def bad_frames_issues(extra: dict, name: str, w, zero_s: float = 0.0, *, source_times=None) -> None:
    """The frames of a camera that could not be decoded (a FrameWriter's bad), as frames_not_decodable issues on extra,
    one per run of them, with its span in seconds from zero_s (the episode's first frame)."""
    if getattr(w, 'nonpictures', None):
        add_issue(extra, 'camera_non_picture_messages',
                  f'{name}: {len(w.nonpictures)} encoded messages carry no complete picture. Parameter data is '
                  'retained until the following random-access picture; these messages never create a frame or change its timestamp.',
                  camera=name)
    if not w.bad:
        return
    def seconds(values):
        return np.asarray([source_times[p] for p in values], dtype=np.float64) if source_times is not None else (
            np.asarray(values, dtype=np.float64) / TIME_BASE_DEN - zero_s)
    t = seconds(w.bad)
    every = np.unique(np.concatenate([t, seconds(w.pts)]))
    step = float(np.median(np.diff(every))) if len(every) > 1 else 1 / 30
    cuts = np.flatnonzero(np.diff(t) > 1.5 * step) + 1
    for run in np.split(t, cuts):
        k, t0, t1 = len(run), float(run[0]), float(run[-1])
        when = f"at {t0:.2f} s" if k == 1 else f"from {t0:.2f} s to {t1:.2f} s"
        add_issue(extra, "frames_not_decodable",
                  f"{k} frame{'s' if k != 1 else ''} of the camera {name} could not be decoded, {when}; "
                  + (f"a black frame stands in for {'each' if k != 1 else 'it'}, so every other frame keeps its "
                     "place." if w.blank else
                     "the episode goes on without them there."), camera=name, t0_s=t0, t1_s=t1)


def decoded_damage(path: Path) -> set[int]:
    """The pts of the pictures of a video file used as it was uploaded that do not decode as recorded: a packet the
    decoder refuses, a picture it marks corrupt, and every later picture until the next clean key frame, since those
    are predicted from a damaged reference. The decoder conceals such damage by showing another picture, so without
    this the file plays with no sign of it. Each file is decoded once, on all of the decoder's threads.

    Damage is named by which picture it is, never by when the decoder reports it: on several threads an error surfaces
    packets after the one that caused it, so the packet in hand is the wrong picture. A picture is refused when the
    file presents it (label/presented.py: a discarded preroll packet is decoded as a reference but never shown) and
    the decoder never delivers it, and the pictures predicted from damage follow in the file's own decode order, up to
    the next key packet that decodes clean. It decodes every picture, minutes for a long recording, and beats once per
    packet (beating), so a reader's child doing it is never taken for a hang."""
    import av
    from label.presented import presents
    order: list[tuple[int, bool]] = []          # (pts, key packet) of every picture the file presents, in decode order
    delivered: dict[int, bool] = {}             # pts -> whether the decoder marked the picture corrupt
    from label import remote_video
    with remote_video.open_av(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for packet in beating(container.demux(stream)):
            # the last packet demux yields carries no data and drains the decoder, whose threads still hold the last
            # pictures; it is decoded like any other, so those pictures are checked too
            if presents(packet):
                order.append((int(packet.pts), bool(packet.is_keyframe)))
            try:
                pictures = packet.decode()
            except av.error.FFmpegError:
                continue                        # which picture failed is read from what is delivered, below
            for picture in pictures:
                if picture.pts is not None:
                    delivered[int(picture.pts)] = delivered.get(int(picture.pts), False) or bool(picture.is_corrupt)
    damaged: set[int] = set()
    broken = False
    for pts, key in order:
        bad = delivered.get(pts, True)          # never delivered, or delivered corrupt
        if bad:
            damaged.add(pts)
        elif key:
            broken = False
        elif broken:
            damaged.add(pts)
        broken |= bad
    return damaged


def damaged_frames_issues(extra: dict, name: str, damaged: set, pts, times) -> None:
    """decoded_damage of a camera as frames_damaged issues on extra, one per run, with its span in the episode."""
    pts = np.asarray(pts)
    hit = np.flatnonzero(np.isin(pts, np.fromiter(damaged, dtype=np.int64, count=len(damaged))))
    if not len(hit):
        return
    for run in np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1):
        k, t0, t1 = len(run), float(times[run[0]]), float(times[run[-1]])
        when = f"at {t0:.2f} s" if k == 1 else f"from {t0:.2f} s to {t1:.2f} s"
        add_issue(extra, "frames_damaged",
                  f"{k} frame{'s' if k != 1 else ''} of the camera {name} {'are' if k != 1 else 'is'} damaged in the file, {when}; the "
                  "decoder shows another picture in their place, so they may not show that moment.",
                  camera=name, t0_s=t0, t1_s=t1)


def placeholder_frames(own: dict, kmaps: dict) -> dict:
    """{view: [[first, last], ...]}: the anchor frames at which each camera shows a placeholder, a black frame written
    where its image did not decode (FrameWriter.placeholders), as runs of frame indices (label/episode.py frame_runs).
    own {view: its own placeholder frame indices}; kmaps {view: its frame for each anchor frame} for a camera paired to
    the anchor by time, any other sharing the anchor's frame index. Labelling treats each as a frame that did not
    decode, so the model is never shown a placeholder as footage (label/episode.py frames)."""
    from label import episode as me
    out = {}
    for v, js in own.items():
        js = np.asarray(sorted(js), dtype=np.int64)
        km = kmaps.get(v)
        ks = np.flatnonzero(np.isin(np.asarray(km), js)) if km is not None else js
        if len(ks):
            out[v] = me.frame_runs(ks)
    return out


# How FrameWriter encodes pictures, so one source always packs to the same bytes on any machine and in any process (a
# packed file's bytes are part of the episode's identity, label/evidence_access.py source_proof):
# - threads 1: with x264's threads the same pictures encoded to different bytes from run to run on a busy machine;
#   episodes are converted in parallel processes, which is where the speed comes from.
# - cpu-independent: x264 otherwise runs SIMD code for its macroblock-tree arithmetic on x86 that rounds differently
#   from the C code, so the same pictures packed to other bytes on x86 than on ARM, and could differ between x86 CPUs.
#   On ARM it changes nothing.
X264_OPTIONS = {"crf": "18", "preset": "veryfast", "threads": "1", "x264-params": "cpu-independent=1"}


def exact_yuv420p(im):
    """A PIL RGB picture as the yuv420p frame x264 is given, converted by swscale's bit-exact arithmetic (ACCURATE_RND
    and BITEXACT, one thread). Its default conversion takes SIMD code on x86 that rounds differently from the C code,
    and which code runs is process state (FFmpeg's CPU flags), so the same picture gave other pixels on x86 than on
    ARM. On ARM the bit-exact conversion gives the same pixels as the default one did."""
    import av
    from av.video.reformatter import Interpolation
    exact = Interpolation.BILINEAR | Interpolation.ACCURATE_RND | Interpolation.BITEXACT
    return av.VideoFrame.from_image(im).reformat(format="yuv420p", interpolation=exact, threads=1)


class FrameWriter:
    """One camera's frames streamed to an mp4 at their real times as they are read, so an MCAP is never
    held in memory. Annex-B H.264/H.265 is copied without re-encoding, starting at the first keyframe
    (earlier frames cannot be decoded); JPEG/PNG frames are encoded to H.264 at the first frame's size.

    An image that does not decode (or a row with no image, missing) is never written as a neighbour's picture: its
    time is kept in bad, which the reader flags with its span (bad_frames_issues). Where a camera's frames are one
    per row of a table (a LeRobot data file, an HDF5 episode: blank=True), a black frame is written in its place, so
    every row after it stays on its own frame and the camera keeps as many frames as its table has rows. A camera with
    real frame times (an MCAP) skips it, and its state is placed on the frames' own times."""

    def __init__(self, out: Path, fmt: str, blank: bool = False, fine_clock: bool = False):
        self.out, self.fmt, self.pts, self.kind = out, fmt, [], None
        self.raw = self.enc = self.dst = None
        self.raw_message_ends = []
        self.pending_headers, self.nonpictures = bytearray(), []
        self.packet_decoder, self.reference_damaged = None, False
        self.ownership_raw, self.ownership_ends = None, []
        self.held = []                    # encoded packets waiting for the next frame's time (_mux)
        self.blank, self.bad, self.waiting = blank, [], []    # waiting: blank frames before the first decoded one
        self.fine_clock = fine_clock
        self.source_sizes = set()

    def _at(self, t_s: float) -> int:
        p = int(round(t_s * TIME_BASE_DEN))
        last = max(self.pts[-1:] + self.waiting[-1:], default=None)
        return last + 1 if last is not None and p <= last else p   # a repeated or backwards stamp stays in order

    def add(self, t_s: float, frame: bytes) -> None:
        if not frame:
            self._bad(self._at(t_s))
            return
        if self.kind is None:
            head = frame[:4]
            annexb = head.startswith(b"\x00\x00\x00\x01") or head[:3] == b"\x00\x00\x01"
            self.kind = codec_of(frame, self.fmt) if (annexb or self.fmt in ("h264", "h265", "hevc")) else "image"
        p = self._at(t_s)
        if self.kind == "image":
            self._image(p, frame)
            return
        headers = list(nal_units(frame))
        types = {(header >> 1) & 0x3f for header in headers} if self.kind == 'hevc' else {header & 0x1f for header in headers}
        has_picture = bool(types & (set(range(32)) if self.kind == 'hevc' else {1, 2, 3, 4, 5}))
        if not has_picture:
            self.nonpictures.append(p)
            parameters = {32, 33, 34} if self.kind == 'hevc' else {7, 8}
            if types & parameters:
                if len(self.pending_headers) + len(frame) <= 1 << 20:
                    self.pending_headers.extend(frame)
                else:
                    self._bad(p)
                    self.pending_headers.clear()
            return
        keyframe = is_keyframe(frame, self.kind)
        if self.pending_headers and keyframe:
            frame = bytes(self.pending_headers) + frame
            self.pending_headers.clear()
        if self.ownership_raw is None:
            if not keyframe:
                return
            self.ownership_raw = self.out.with_suffix('.ownership.' + self.kind).open('wb')
        self.ownership_raw.write(frame)
        self.ownership_ends.append(self.ownership_raw.tell())
        if not self._packet_readable(frame, keyframe):
            self._bad(p)
            return
        if self.raw is None:
            self.raw = open(self.out.with_suffix("." + self.kind), "wb")
        self.raw.write(frame)
        self.raw_message_ends.append(self.raw.tell())
        self.pts.append(p)

    def _packet_readable(self, payload: bytes, keyframe: bool) -> bool:
        """A picture is kept only when the decoder says it is clean. After damage (a picture that does not decode, or
        one lost before it reached the writer, lost), the pictures that follow may reference it, so they are refused
        until the decoder itself recovers: at an IDR, or at the recovery point an intra-refresh stream uses instead,
        which the decoder marks as a key frame. Waiting for an IDR alone dropped the rest of an intra-refresh
        recording after one bad packet, as its only IDR is its first picture."""
        import av
        if self.packet_decoder is None:
            self.packet_decoder = av.CodecContext.create('hevc' if self.kind == 'hevc' else 'h264', 'r')
            self.packet_decoder.thread_count = 1
            self.packet_decoder.options = {'err_detect': 'explode'}
        elif self.reference_damaged and keyframe:
            self.packet_decoder.flush_buffers()          # an IDR needs nothing from before it
        try:
            pictures = self.packet_decoder.decode(av.Packet(payload))
        except av.error.FFmpegError:
            self.reference_damaged = True
            return False
        if self.reference_damaged:
            if keyframe or any(picture.key_frame and not picture.is_corrupt for picture in pictures):
                self.reference_damaged = False
            else:
                return False
        self.reference_damaged = any(picture.is_corrupt for picture in pictures)
        return not self.reference_damaged

    def lost(self, t_s: float) -> None:
        """A picture of this camera lost before it reached the writer (an MCAP message that could not be read). Its
        time is flagged, and a coded stream's later pictures, which may reference it, wait for the decoder to
        recover (_packet_readable); a lost JPEG costs only itself."""
        if self.kind not in (None, "image"):
            self.reference_damaged = True
        self._bad(self._at(t_s))

    def add_image(self, t_s: float, im) -> None:
        """A picture already decoded (a raw image message), encoded to H.264 like JPEG frames; None is a frame that
        could not be decoded."""
        self.kind = "image"
        p = self._at(t_s)
        if im is None:
            self._bad(p)
            return
        self._image(p, im)

    def placeholders(self) -> list[int]:
        """The indices, among the frames written, of the black frames written in place of images that did not decode
        (blank only; the others are skipped and have no frame)."""
        if not self.blank or not self.pts:
            return []
        return np.searchsorted(np.asarray(self.pts), np.asarray(self.bad, dtype=np.int64)).tolist()

    def missing(self, t_s: float) -> None:
        """A row of the camera with no image at all."""
        self.kind = self.kind or "image"
        self._bad(self._at(t_s))

    def _bad(self, p: int) -> None:
        self.bad.append(p)
        if not self.blank:
            return
        if self.enc is None:
            self.waiting.append(p)
        else:
            self._encode(p, None)

    def _image(self, p: int, frame) -> None:
        import io
        from PIL import Image
        try:
            im = frame.convert("RGB") if isinstance(frame, Image.Image) else Image.open(io.BytesIO(frame)).convert("RGB")
        except (OSError, ValueError):
            self._bad(p)
            return
        self._encode(p, im)

    def _encode(self, p: int, im) -> None:
        """One picture (None: a black frame) encoded at time p, the encoder opened at the first picture's size."""
        import av
        if im is not None and len(self.source_sizes) < 2:
            self.source_sizes.add(im.size)
        from PIL import Image
        if self.enc is None:
            self.dst = av.open(str(self.out), "w", options={"movie_timescale": str(TIME_BASE_DEN)}
                               if self.fine_clock else {})
            self.enc = self.dst.add_stream("libx264", rate=30, time_base=Fraction(1, TIME_BASE_DEN))
            self.enc.width, self.enc.height = im.width - im.width % 2, im.height - im.height % 2
            self.enc.pix_fmt = "yuv420p"
            self.enc.codec_context.time_base = Fraction(1, TIME_BASE_DEN)
            self.enc.options = dict(X264_OPTIONS)
            for q in self.waiting:
                self._encode(q, None)
            self.waiting = []
        size = (self.enc.width, self.enc.height)
        if im is None:
            im = Image.new("RGB", size)
        elif im.size != size:
            im = im.resize(size)
        fr = exact_yuv420p(im)
        fr.pts, fr.time_base = p, Fraction(1, TIME_BASE_DEN)
        self.pts.append(p)
        self._mux(self.enc.encode(fr))

    def _mux(self, packets, last: bool = False) -> None:
        """Encoded packets into the mp4 in the order the encoder gives them, each lasting the step to the next frame's
        time and the last frame the step before it, as copied frames do (close): the encoder gives every frame 1/30 s
        at any rate, which ended a 15 fps camera's file half a frame early. A packet waits until the frame after it
        has come in."""
        import bisect
        self.held += list(packets)
        while self.held:
            pkt = self.held[0]
            i = min(bisect.bisect_left(self.pts, int(pkt.pts)), len(self.pts) - 1)
            if i + 1 < len(self.pts):
                pkt.duration = self.pts[i + 1] - self.pts[i]
            elif last:
                pkt.duration = self.pts[i] - self.pts[i - 1] if i else TIME_BASE_DEN // 30
            else:
                return
            self.dst.mux(self.held.pop(0))

    def close(self) -> int:
        """Finish the file; returns the number of frames written."""
        import av
        if self.ownership_raw is not None:
            self.ownership_raw.close()
            ownership_path = Path(self.ownership_raw.name)
            from prepare.remux import check_message_ownership
            try:
                # Validate original message ownership before decoder recovery can remove damaged pictures.
                check_message_ownership(ownership_path, self.kind, self.ownership_ends)
            except BaseException:
                if self.raw is not None:
                    self.raw.close()
                    Path(self.raw.name).unlink(missing_ok=True)
                raise
            finally:
                ownership_path.unlink(missing_ok=True)
        if self.kind == "image" and self.enc is not None:
            self._mux(self.enc.encode(), last=True)
            self.dst.close()
        elif self.raw is not None:
            self.raw.close()
            raw = self.out.with_suffix("." + self.kind)
            try:
                with av.open(str(raw), format=self.kind) as src, av.open(str(self.out), "w") as dst:
                    ist = src.streams.video[0]
                    from prepare.remux import check_packet_order, check_message_ownership
                    check_packet_order(raw, self.kind)
                    check_message_ownership(raw, self.kind, self.raw_message_ends)
                    ost = dst.add_stream_from_template(ist)
                    ost.time_base = Fraction(1, TIME_BASE_DEN)
                    i = 0
                    pts = self.pts
                    for pkt in beating(src.demux(ist)):
                        if not pkt.size or i >= len(pts):
                            continue
                        pkt.stream, pkt.time_base = ost, ost.time_base
                        pkt.pts = pkt.dts = pts[i]
                        # the step to the next frame, the last repeating the one before: the raw stream's own
                        # duration (0, or a 25 fps guess) could end the edit list where the last frame starts
                        pkt.duration = (pts[i + 1] - pts[i] if i + 1 < len(pts) else
                                        pts[i] - pts[i - 1] if i else TIME_BASE_DEN // 30)
                        dst.mux(pkt)
                        i += 1
                self.pts = self.pts[:i]
            finally:
                raw.unlink(missing_ok=True)
        return len(self.pts)


def trim_episode(ep: Path, max_s: float) -> dict:
    """Cut prepared frame rows to the first max_s seconds, retaining original source clocks and metadata."""
    from label import episode as me
    e = me.load(ep)
    ctx = e["context"]
    if ctx.get("unshown_cameras"):
        from prepare.camera_clock import unshown_span
        ctx["unshown_cameras"] = unshown_span(ep, ctx["unshown_cameras"], 0.0, max_s,
                                             float(ctx.get("clock_zero_s") or 0.0))
    a = me.anchor(e)
    n = int(e["sources"][a]["n_frames"])
    t = np.array([me.frame_time(e, k) for k in range(n)])
    keep = max(1, int(np.searchsorted(t, max_s - 1e-6)))
    src = e["sources"]
    for v, s_ in src.items():
        km = e["kmap"].get(v)
        if v == a:
            s_["n_frames"] = keep
        elif km is not None:
            s_["n_frames"] = int(km[keep - 1]) + 1
            np.save(ep / s_["kmap"], np.asarray(km[:keep], dtype=np.int32))
        else:
            s_["n_frames"] = min(int(s_["n_frames"]), keep)
    if e.get("times") is not None:
        tz = dict(e["times"])
        if ctx.get("presentation_times"):
            from prepare.camera_clock import load_times
            tz = load_times(ep, ctx, recorded=True)
        for v in src:
            if v in tz:
                tz[v] = tz[v][:src[v]["n_frames"]]
            if f"{v}_pts" in tz:
                tz[f"{v}_pts"] = tz[f"{v}_pts"][:src[v]["n_frames"]]
        np.savez(ep / ctx["real_times"], **tz)
        if ctx.get("presentation_times"):
            with np.load(ep / ctx["presentation_times"]) as z:
                np.savez(ep / ctx["presentation_times"], **{v: z[v][:src[v]["n_frames"]]
                                                          for v in z.files if v in src})
    for name in ("state.npz", "signals.npz"):
        if (ep / name).exists():
            # These are prepared anchor rows, including assumed/coarse placements, as in pieces.write_pieces.
            # Native independent source arrays and their clocks remain in their original sidecars or files.
            with np.load(ep / name) as z:
                arrays = {key: z[key][:keep] for key in z.files}
            np.savez(ep / name, **arrays)
    if keep < n:
        # Full-window verdicts and scales cannot summarize the shorter window. Conversion measures them again;
        # standalone trims let consumers derive them from the retained rows instead of using stale contacts.
        ctx.pop("contacts", None)
        for signal in ctx.get("signals") or []:
            for field in ("touch", "rest", "swing", "scale_note"):
                signal.pop(field, None)
    step = float(np.median(np.diff(t))) if n > 1 else 1 / 30
    ctx["trimmed"] = {"to_s": round(float(t[keep - 1]) + step, 3), "of_s": round(float(t[-1]) + step, 3)}
    # a data issue that starts past the new end is about footage no longer labelled; one across it ends there
    issues = []
    for i in ctx.get("reader_issues") or []:
        if i.get("t0_s") is not None and i["t0_s"] >= ctx["trimmed"]["to_s"]:
            continue
        if i.get("t1_s") is not None and i["t1_s"] > ctx["trimmed"]["to_s"]:
            i = {**i, "t1_s": ctx["trimmed"]["to_s"]}
        issues.append(i)
    if "reader_issues" in ctx:
        ctx["reader_issues"] = issues
    held = {v: r for v, r in ((v, me.runs_within(r, 0, keep)) for v, r in (ctx.get("placeholder_frames") or {}).items())
            if r}
    ctx.pop("placeholder_frames", None)
    if held:
        ctx["placeholder_frames"] = held
    for u in ctx.get("unshown_cameras") or []:
        if u.get('clock_alignment') == 'unverified':
            continue
        # a camera the model is not shown keeps its frames up to the same time, at its own rate
        rate = float(declared_fps(u) or episode_fps(ctx, ep_dir=ep)[0])
        u["n_frames"] = int(min(u["n_frames"], max(0, np.ceil((ctx["trimmed"]["to_s"] - u["start_s"]) * rate))))
    ctx["n_state_frames"] = keep
    ctx["duration_s"] = ctx["trimmed"]["to_s"]
    (ep / "sources.json").write_text(json.dumps(src, indent=1))
    write_atomic(ep / "context.json", ctx, indent=1, default=str)
    return ctx


# ---------------------------------------------------------------- entry point

def plan(root: Path, grouping: dict | None = None, ownership_context: dict | None = None) -> tuple[dict, list[dict]]:
    """(what was detected, one item per episode) for every format the upload holds (detect), each planned by its own
    reader, then the sensor files no episode took and the files no reader opened named in det["missing"], so nothing
    in the upload goes unmentioned."""
    root = Path(root)
    det = detect(root)
    det.setdefault("used", [])
    det.setdefault("missing", [])
    parts = det["parts"] if det["format"] == "mixed" else [det]
    if len(parts) > 1:
        det["used"].append("The upload holds " + _and_words([PART_WORDS[p["format"]] for p in parts])
                           + "; each was read.")
    items = []
    for part in parts:
        part.setdefault("used", [])
        part.setdefault("missing", [])
        items += _plan_part(part, root, grouping, packaging=ownership_context is None)
        if part is not det:
            det["used"] += part["used"]
            det["missing"] += part["missing"]
            if part.get("version"):
                det["version"] = part["version"]
    table_reads = {"dir": root, "missing": det["missing"], "metadata_read": set(), "metadata_issues": []}
    det["annotation_tables"] = annotation_tables(root, table_reads)
    original_items = ownership_items(root, items, ownership_context)
    if ownership_context is None:
        loose = [p for part in parts if part["format"] == "video" for p in part["files"]]
        original_items = items + unassigned_video_names(items, loose)
    root_name = ownership_root_name(root, ownership_context)
    assign_episode_names(items, original_items, root, ownership_context, root_name=root_name)
    if ownership_context is not None:
        selected = {id(it) for it in items}
        for kind in dict.fromkeys(it["kind"] for it in original_items):
            group = [it for it in original_items if it["kind"] == kind]
            if not any(id(it) in selected for it in group):
                continue
            packaging = {"used": []}
            _mark_packaging(packaging, group)
            det["used"] += packaging["used"]
            if len(parts) == 1 and packaging.get("packaging"):
                det["packaging"] = packaging["packaging"]
    attach_structured_notes(items, original_items, root=root, root_name=root_name)
    note_issues = {issue["text"] for it in items
                   for view in ([it] if it["kind"] == "video" else [it["side_notes"]] if it.get("side_notes") else [])
                   for issue in episode_notes(view)["issues"]}
    det["missing"] += sorted(note_issues)
    sensors = [Path(p) for p in det.get("state") or []]
    # a folder's episodes are counted across every format, so one sensor file never joins two episodes as its own
    assign_sensors(items, sensors)
    if sensors:
        # what became of each sensor file is said after conversion (convert, sensor_lines), once it is known
        taken = {Path(p) for it in items for p in (it.get("state") or []) + (it.get("state_shared") or [])}
        lost = [p for p in sensors if p not in taken]
        if lost:
            det["missing"].append(f"{_and_words([p.relative_to(root).as_posix() for p in lost])} "
                                  f"{'hold' if len(lost) != 1 else 'holds'} no camera, and no episode's footage shares "
                                  f"{'their' if len(lost) != 1 else 'its'} folder to place the data against, so "
                                  f"{'they were' if len(lost) != 1 else 'it was'} not read.")
    det["used"] += possible_duplicates(root, items)
    absent_files = absent_take_notes(items)
    retained = absent_files & opened_notes(items)
    absent = sorted(p.relative_to(root).as_posix() for p in absent_files - retained)
    if absent:
        det["missing"].append(f"{len(absent)} file{'s' if len(absent) != 1 else ''} named for a take that is not in "
                              f"the upload, so {'they were' if len(absent) != 1 else 'it was'} not read: "
                              + _and_words(absent) + ".")
    if retained:
        names = sorted(p.relative_to(root).as_posix() for p in retained)
        det["missing"].append(f"{len(names)} file{'s' if len(names) != 1 else ''} named for a take that is not in "
                              "the upload and for uploaded episodes; kept only on the identified uploaded owners "
                              f"({_and_words(names)}).")
    tables = unread_tables(root, det, items)
    if tables:
        det["missing"].append(f"{len(tables)} table{'s' if len(tables) != 1 else ''} of numbers that no episode "
                              "reads: " + _and_words(tables[:12])
                              + (f" and {len(tables) - 12} more" if len(tables) > 12 else "") + ".")
    from prepare.annotations import mark_source_context_read
    mark_source_context_read(root, items)
    assign_rig_descriptions(root, items)
    unread = unread_files(root, det, items)
    if unread:
        det["missing"].append(f"{len(unread)} file{'s' if len(unread) != 1 else ''} that no reader opens: "
                              + _and_words(unread[:12]) + (f" and {len(unread) - 12} more" if len(unread) > 12 else "")
                              + ".")
    if len(parts) > 1:
        det["format"] = " and ".join(p["format"] for p in parts)
    return det, items


def ownership_root_name(root: Path, context: dict | None) -> str:
    """The original root folder is a separate filename fact, absent from relative manifest paths."""
    implicit_name = root.resolve().name if root.name in {"", ".", ".."} else root.name
    name = context.get("root_name", implicit_name) if context is not None else implicit_name
    if not isinstance(name, str) or not name or name in {".", ".."} or any(c in name for c in ("/", "\\", "\0")):
        raise ValueError("the original upload root name is not a folder name")
    return name


def assign_episode_names(items: list[dict], original_items: list[dict], root: Path, context: dict | None,
                         *, root_name: str) -> None:
    """Allocate output identities from the original plan, so omitted sources never change collision suffixes.

    The same episode_dirs rule handles full and selected uploads. MCAP names that normalize alike must also keep
    separate directories rather than overwrite the first recording.
    """
    episodes = [it for it in original_items if it["kind"] != "video_alias"]
    original_files = None
    if context is not None and "original_files" in context:
        rels = context["original_files"]
        if (not isinstance(rels, list) or any(not isinstance(rel, str) or not rel or "\\" in rel
                or Path(rel).is_absolute() or any(part in {"", ".", ".."} for part in rel.split("/")) for rel in rels)
                or len(rels) != len(set(rels))):
            raise ValueError("the original upload file manifest is not a list of relative filenames")
        original_files = {root / rel for rel in rels if not hidden(root / rel, root)}
    if context is not None and original_files is None and any(
            it["kind"] == "video" and any(Path(p).name == "raw_video.mp4" for p in it["files"]) for it in episodes):
        raise ValueError("original video identity requires the original upload file manifest")
    if original_files is not None and any(
            Path(p) not in original_files for it in original_items
            for p in it.get("files", [it["file"]] if "file" in it else [])):
        raise ValueError("an original source is absent from the original upload file manifest")
    selected = {id(it) for it in items}
    names = []
    for it in episodes:
        name = it["name"]
        if it["kind"] == "video":
            annotations = video_annotation_paths(it, original_files)
            if original_files is not None and id(it) in selected and annotations != video_annotation_paths(it):
                raise ValueError("a selected video no longer matches its original annotation filenames")
            if annotations:
                folder = Path(it["files"][0]).parent
                if context is not None and "root_name" not in context and folder == root:
                    raise ValueError("original annotated video identity requires the original upload root name")
                name = root_name if folder == root else folder.name
                if id(it) in selected:
                    it["recorded_episode_name"] = name
        names.append(name)
    for it, path in zip(episodes, episode_dirs(Path("."), names)):
        if id(it) in selected:
            it["output_name"] = path.name


def ownership_items(root: Path, items: list[dict], context: dict | None) -> list[dict]:
    """Keep outside note ownership from a trusted original upload registry when only a subset is read.

    Container groups come from server inspection, never filename guesses. These descriptors supply names only;
    absent containers are not opened and never become converted episodes. Every selected container must match its
    inspected groups exactly, so stale context cannot silently assign another episode's notes.
    """
    if context is None:
        return items
    if not isinstance(context, dict) or type(context.get("version")) is not int or context["version"] != 1:
        raise ValueError("the original upload ownership context has an unsupported version")
    rows = context.get("episodes")
    if not isinstance(rows, list):
        raise ValueError("the original upload ownership context has no episode list")
    descriptors = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("kind") not in {"hdf5", "mcap", "video_alias"}:
            raise ValueError("the original upload ownership context has an unsupported episode")
        rel = row.get("file")
        if (not isinstance(rel, str) or not rel or "\\" in rel or Path(rel).is_absolute()
                or any(part in {"", ".", ".."} for part in rel.split("/"))):
            raise ValueError("an original upload ownership path is not a relative file path")
        if hidden(root / rel, root):
            continue
        kind = row["kind"]
        suffixes = H5_EXT if kind == "hdf5" else {".mcap"} if kind == "mcap" else VIDEO_EXT
        if Path(rel).suffix.lower() not in suffixes:
            raise ValueError("an original upload ownership file has the wrong container type")
        if kind == "video_alias":
            key = kind, rel, ""
            if key in descriptors:
                raise ValueError("the original upload ownership context repeats a video filename")
            descriptors[key] = {"kind": kind, "file": root / rel}
            continue
        group = row.get("group", "")
        if (not isinstance(group, str) or "\\" in group
                or group and any(part in {"", ".", ".."} for part in group.split("/"))
                or kind == "mcap" and group):
            raise ValueError("an original upload ownership group is not a container group path")
        name = Path(rel).with_suffix("").as_posix() + ("/" + group.rsplit("/", 1)[-1] if group else "")
        if row.get("name") != name:
            raise ValueError("an original upload ownership name disagrees with its container and group")
        key = kind, rel, group
        if key in descriptors:
            raise ValueError("the original upload ownership context repeats a container group")
        seconds = row.get("seconds")
        if seconds is not None and (type(seconds) not in {int, float} or not np.isfinite(seconds) or seconds < 0):
            raise ValueError("an original inspected container length is not finite nonnegative seconds")
        descriptors[key] = {"kind": kind, "name": name, "file": root / rel, "group": group, "seconds": seconds}
    selected = {(it["kind"], Path(it["file"]).relative_to(root).as_posix(), it.get("group", "")): it
                for it in items if it["kind"] in {"hdf5", "mcap"}}
    # HDF5 inspection covers every group in a selected file, rather than only a guessed selected episode.
    for key in selected:
        if key not in descriptors:
            raise ValueError("a selected container group is absent from the original upload ownership context")
    files = {(kind, rel) for kind, rel, _ in selected}
    if any(key[:2] in files and key not in selected for key in descriptors):
        raise ValueError("a selected container no longer matches its original inspected groups")
    registry_videos = original_video_items(root, items, context, descriptors)
    structured = [selected.get(key, descriptor) for key, descriptor in descriptors.items() if key[0] != "video_alias"]
    # Detection plans LeRobot first, then MCAP, HDF5 and loose video. Preserve inspected group order within a file.
    structured.sort(key=lambda it: (0 if it["kind"] == "mcap" else 1, str(it["file"])))
    return [it for it in items if it["kind"] not in {"hdf5", "mcap", "video"}] + structured + registry_videos


def original_video_items(root: Path, items: list[dict], context: dict, descriptors: dict) -> list[dict]:
    """Rebuild original filename groups and note registries, retaining identities for complete selected groups.

    Declared original lengths settle filename grouping only. Selected source headers override those declarations;
    missing media are never opened or converted. An unmatched camera set is stale or incomplete grouping context,
    rather than evidence that the selected footage belongs to another original episode.
    """
    rels = sorted(key[1] for key in descriptors if key[0] == "video_alias")
    selected = [it for it in items if it["kind"] == "video"]
    if not rels and not selected:
        return []
    lengths = context.get("declared_video_seconds", {})
    if not isinstance(lengths, dict) or any(r not in rels for r in lengths):
        raise ValueError("original video length declarations do not match the original filenames")
    if any(v is not None and (type(v) not in {int, float} or not np.isfinite(v) or v <= 0) for v in lengths.values()):
        raise ValueError("original video length declarations must be positive finite seconds or unknown")
    lengths = dict(lengths)
    choices = context.get("grouping", {})
    if (not isinstance(choices, dict) or any(not isinstance(d, str) or Path(d).is_absolute()
            or "\\" in d or d and any(p in {"", ".", ".."} for p in d.split("/"))
            or choice not in {"takes", "cameras"} for d, choice in choices.items())):
        raise ValueError("original video grouping declarations are not folder choices")
    actual = {}
    for it in selected:
        files = frozenset(Path(p) for p in it["files"])
        actual[files] = it
        for file in files:
            rel = file.relative_to(root).as_posix()
            if rel not in rels:
                raise ValueError("a selected video is absent from the original filename registry")
            try:
                lengths[rel] = _duration(file)
            except Exception:  # noqa: BLE001 - PyAV on upload bytes; a length unknown here is measured on conversion
                lengths[rel] = None
    original = plan_video({"files": [root / r for r in rels]}, root, choices, declared_lengths=lengths)
    found = set()
    registry = []
    for it in original:
        files = frozenset(it["files"])
        if files in actual:
            current = actual[files]
            # Reuse the complete original grouping rule for names, views and outside note owners.
            for field in ("name", "dir", "cams", "note_folder", "series"):
                current[field] = it[field]
            # Removing another colour source cannot make an originally unmatched depth file into paired footage.
            current["depth"] = {color: depth for color, depth in it["depth"].items() if depth.is_file()}
            current["unshown"] = [path for path in it["unshown"] if path.is_file()]
            registry.append(current)
            found.add(files)
        else:
            registry.append(it)
    if found != set(actual):
        raise ValueError("selected cameras do not match the original video grouping")
    return registry + unassigned_video_names(original, [root / rel for rel in rels])


def unassigned_video_names(items: list[dict], files: list[Path]) -> list[dict]:
    """Unassigned sensor videos still own their filenames and never become another episode's shared task."""
    owned = {Path(p) for it in items if it["kind"] == "video"
             for p in list(it["files"]) + list(it.get("unshown") or []) + list(it.get("depth", {}).values())}
    return [{"kind": "video_alias", "file": Path(p)} for p in files if Path(p) not in owned]


def attach_structured_notes(items: list[dict], registry_items: list[dict] | None = None,
                            *, root: Path | None = None, root_name: str | None = None) -> None:
    """Outside notes use the same filename ownership and task ranks as video notes. A container name identifies
    every episode inside that container; a LeRobot episode uses its recorded index, never a camera number."""
    registry_items = items if registry_items is None else registry_items
    selected = {id(it) for it in items}
    by_folder = collections.defaultdict(list)
    for it in registry_items:
        if it["kind"] in ("mcap", "hdf5"):
            d, file = Path(it["file"]).parent, Path(it["file"])
            aliases = [file.stem] + ([it["group"].rsplit("/", 1)[-1]] if it.get("group") else [])
        elif it["kind"] == "lerobot":
            d = Path(it["root"]["dir"])
            aliases = [f"episode_{it['row']['eidx']:06d}", f"{it['row']['eidx']:06d}"]
            file = d / aliases[0]
        else:
            continue
        by_folder[d].append((it, file, aliases))
    for d, entries in by_folder.items():
        takes = set(TAKE_NUMBER_WORDS)
        videos_here = [it for it in registry_items if it["kind"] == "video" and item_folder(it) == d]
        for it in videos_here:
            if it.get("note_folder"):
                takes.update(it["note_folder"]["names"].takes)
        aliases_in_folder = [alias for _, _, aliases in entries for alias in aliases]
        for alias in aliases_in_folder:
            ws = tokens(alias)
            for i, word in enumerate(ws):
                if (m := TAKE_WORD.match(word)) and (m[2] or (i + 1 < len(ws) and ws[i + 1].isdigit())):
                    takes.add(m[1])
        names = collections.defaultdict(set)
        for it, _, aliases in entries:
            for alias in aliases:
                names[name_words(alias, takes)].add(it["name"])
        for it in registry_items:
            if it["kind"] == "video_alias" and it["file"].parent == d:
                names[name_words(it["file"].stem, takes)].add(None)
            elif it["kind"] == "video" and item_folder(it) == d:
                nf = it.get("note_folder")
                if nf:
                    for words, owners in nf["names"].names.items():
                        names[name_words(" ".join(words), takes)] |= owners
                else:
                    for file in it["files"]:
                        names[name_words(Path(file).stem, takes)].add(it["name"])
        registry = FolderNames(frozenset(takes), {w: frozenset(v) for w, v in names.items() if w}, {},
                               name_words(root_name if d == root and root_name is not None else d.name, takes), frozenset({6}) if any(it["kind"] == "lerobot" for it, _, _ in entries) else frozenset())
        for it in videos_here:
            if id(it) not in selected:
                continue
            nf = it.get("note_folder")
            if nf is None:
                nf = {"dir": d, "name": Path(it["files"][0]).stem, "episode": it["name"]}
                it["note_folder"] = nf
            previous = nf.get("names")
            # Known container groups also exclude unrelated video tasks. Camera whole-name rules keep their scope.
            nf["names"] = FolderNames(registry.takes, registry.names,
                previous.whole if previous else {}, registry.own,
                registry.bare_digits | (previous.bare_digits if previous else frozenset()))
        reserved = None
        for it, file, aliases in entries:
            if id(it) not in selected:
                continue
            videos = (it.get("row") or {}).get("videos") or {}
            camera_files = [Path(v[0] if isinstance(v, tuple) else v) for v in videos.values()]
            it["side_notes"] = {"files": [file], "camera_files": camera_files, "side_metadata": True,
                                "metadata_issues": (it.get("root") or {}).get("metadata_issues", []),
                                "metadata_dirs": [d / "meta"] if it["kind"] == "lerobot" else [],
                                # one folder's reserved paths, found once and shared (read only) by its episodes
                                "metadata_reserved": (reserved if reserved is not None else
                                                      (reserved := lerobot_metadata_paths(d)))
                                if it["kind"] == "lerobot" else set(),
                                "note_folder": {"dir": d, "name": aliases[0], "aliases": aliases,
                                                "episode": it["name"], "names": registry}}


def add_side_notes(ep: Path, ctx: dict, item: dict, *, write: bool = True) -> dict:
    """Recorded task text keeps priority. Applicable outside files remain attributed claims from the uploader.
    write=False leaves context.json to the caller (convert writes an episode's context once)."""
    got = episode_notes(item)
    for issue in got["issues"] + item.get("metadata_issues", []):
        add_issue(ctx, issue["kind"], issue["text"])
    notes = dict(got["notes"])
    if not ctx.get("instruction") and got["instruction"]:
        ctx["instruction"] = got["instruction"]
        ctx["instruction_note"] = "This instruction is the task text the uploader sent with the episode."
        (ep / "instruction.txt").write_text(ctx["instruction"] + "\n")
    if notes:
        previous = ctx.get("uploader_notes", ctx.get("uploader_annotation"))
        set_uploader_notes(ctx, {"recorded notes": previous, "outside files": notes} if previous else notes, files=True)
    if got["disagree"]:
        priority = " The recorded instruction keeps priority." if ctx.get("instruction") else ""
        add_issue(ctx, "task_files_disagree", f"{_and_words(got['disagree'])} name different outside tasks, "
                                             f"so each stays an attributed note.{priority}")
    if got["read"]:
        previous = ctx.setdefault("source", {}).get("note_files", [])
        names = [str(p.relative_to(item["note_folder"]["dir"])) for p in got["read"]]
        ctx["source"]["note_files"] = list(dict.fromkeys(previous + names))
    if write:
        write_atomic(ep / "context.json", ctx, indent=1, default=str)
    return ctx


def possible_duplicates(root: Path, items: list[dict]) -> list[str]:
    """Notes on MCAP recordings with videos of the same length beside them (SAME_LENGTH_S, SAME_LENGTH_FRAC): a
    recorder can export an MCAP's cameras as mp4 files, so they may be the same footage read twice as separate
    episodes. Both are kept; the note says so."""
    out = []
    for m in (it for it in items if it.get("kind") == "mcap" and it.get("seconds")):
        same = [it for it in items if it.get("kind") == "video" and it.get("seconds")
                and item_folder(it) == item_folder(m) and _same_length([m["seconds"], it["seconds"]])]
        if same:
            vids = _and_words(sorted(Path(f).name for it in same for f in it["files"]))
            out.append(f"{Path(m['file']).relative_to(root).as_posix()} and {vids} beside it have the same length and "
                       "may be the same footage, an MCAP and its video exports; both were read, as separate episodes.")
    return out


PART_WORDS = {"lerobot": "a LeRobot dataset", "mcap": "MCAP recordings", "hdf5": "HDF5 recordings",
              "video": "plain videos"}
# what a reader reads beside the data files it plans: notes, metadata and tables (the uploader's annotations,
# annotation_tables), each video's frame times (frame_times) and archives (open_archives)
NOTE_EXT = {".json", ".jsonl", ".txt", ".md", ".yaml", ".yml", ".csv", ".tsv", ".xml", ".toml", ".ini", ".cfg"}


def _and_words(xs: list[str]) -> str:
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1] if xs else ""


def opened_notes(items: list[dict]) -> set[Path]:
    """The notes convert_video reads beside an episode's videos, exactly: every note file (episode_notes, note_files),
    the .json of the episode folder that gave its task, and each .json beside a depth video that gives a depth scale
    (depth_scales). Owned structured action and device notes are read by recorded_video_notes. Unrelated files
    remain listed by unread_files."""
    out = set()
    for it in items:
        out |= {Path(path) for path in it.get('scope_metadata_read') or []}
        if it.get("side_notes"):
            out |= set(episode_notes(it["side_notes"])["read"])
        if it.get("kind") != "video":
            continue
        out |= set(episode_notes(it)["read"])
        out |= set(recorded_video_notes(it)["read"])
        for dp in (it.get("depth") or {}).values():
            out |= set(depth_scales(Path(dp).parent))
    return out


def absent_take_notes(items: list[dict]) -> set[Path]:
    """The .json files of episodes' folders naming a take that is not in the upload (named_for). Uploaded owners
    still read them; the report names the absent take apart from the files no reader opens."""
    return {p for it in items for view in ([it] if it.get("kind") == "video" else [it["side_notes"]] if it.get("side_notes") else [])
            for p in episode_notes(view)["absent"]}


LEROBOT_PARTS = ("meta", "data", "videos", "images", "audio")


def lerobot_own(p: Path, rdirs: list[Path]) -> bool:
    """Whether a file is one a LeRobot dataset's reader opens: under its meta, data, videos or images folder. Any other
    file of its root (a README, a dataset card, a script) is not read by us, and is named so, as the upload page names
    it as not sent."""
    return any(r in p.parents and p.relative_to(r).parts[0] in LEROBOT_PARTS for r in rdirs)


TABLE_TEXT_ROWS = 1000     # the rows of a table looked at to tell notes (a cell of text) from a table of numbers


def _table_has_text(p: Path) -> bool:
    """Whether one of a CSV or TSV table's first TABLE_TEXT_ROWS rows holds text (_has_text): notes, which
    annotation_tables reads for the rows that name an episode."""
    import csv
    try:
        with open(p, newline="", errors="replace") as fh:
            reader = csv.DictReader(fh, delimiter=table_separator(p))
            return any(_has_text(r) for _, r in zip(range(TABLE_TEXT_ROWS), reader))
    except (OSError, csv.Error):  # a table that does not read holds no text notes; annotation_tables names it
        return False


def unread_tables(root: Path, det: dict, items: list[dict]) -> list[str]:
    """The upload's CSV and TSV tables of numbers that no episode reads, each "path (why)": a table is read as signals
    beside the videos of its episode (plan_video "series"), so one in a folder with no video episode, or whose name
    gives none of the takes of the video episodes beside it, is read nowhere; it had gone unmentioned, as
    unread_files counts every table as read by annotation_tables, which reads only the rows that hold text. A
    table of a LeRobot dataset is the dataset's."""
    root = Path(root)
    parts = det["parts"] if det.get("parts") else [det]
    rdirs = [Path(r) for p in parts for r in p.get("roots") or []]
    taken = {Path(p) for it in items for p in it.get("series") or []}
    video_dirs = {item_folder(it) for it in items if it.get("kind") == "video"}
    out = []
    for p in files_under(root):
        if p.suffix.lower() not in (".csv", ".tsv") or p in taken or lerobot_own(p, rdirs):
            continue
        if _table_has_text(p):
            continue
        why = ("its name gives none of the takes of the video episodes in its folder" if p.parent in video_dirs else
               "no video episode is in its folder, where a table is read as the episode's signals")
        out.append(f"{p.relative_to(root).as_posix()} ({why})")
    return out


def unread_files(root: Path, det: dict, items: list[dict]) -> list[str]:
    """The upload's files (relative paths) that no reader opens. Opened are the files of a LeRobot dataset, videos,
    MCAP and HDF5 files (a sensor file no episode takes is named apart), archives, tables (annotation_tables reads
    every CSV, TSV and JSON Lines file), a video's frame times (a .npy whose name says time beside it) and the notes
    convert_video reads beside an episode (opened_notes). Any other file, a notes file included, is listed, as is
    an unread LeRobot metadata path or a JSON Lines file with no readable row. Dataset cards and scripts outside
    the recorded LeRobot parts remain listed."""
    root = Path(root)
    parts = det["parts"] if det.get("parts") else [det]
    rdirs = [Path(r) for p in parts for r in p.get("roots") or []]
    vid_dirs = {Path(p).parent for p in files_under(root) if p.suffix.lower() in VIDEO_EXT}
    notes = {_resolved(p) for p in opened_notes(items) | absent_take_notes(items)}
    notes |= {p for it in items for p in (it.get("root") or {}).get("metadata_read", ())}
    notes |= {(root / name).resolve() for name, _ in det.get("annotation_tables", [])}
    notes |= {Path(p).resolve() for it in items for p in it.get("rig_descriptions_naming") or ()}
    out = []
    for p in files_under(root):
        x = p.suffix.lower()
        internal = any(r in p.parents and p.relative_to(r).parts[0] in ("data", "videos", "images", "audio") for r in rdirs)
        if internal or _resolved(p) in notes:
            continue
        if any(_resolved(p) in lerobot_metadata_paths(r) for r in rdirs):
            out.append(p.relative_to(root).as_posix())
            continue
        if x == ".jsonl" and next(_jsonl_rows(p), None) is None:
            out.append(p.relative_to(root).as_posix())
            continue
        if x in VIDEO_EXT or x in H5_EXT or x in TABLE_EXT or x == ".mcap" or ARCHIVE_RE.search(p.name):
            continue
        if x == ".npy" and p.parent in vid_dirs and says_frame_times(p.stem):
            continue
        out.append(p.relative_to(root).as_posix())
    return out


def _plan_part(det: dict, root: Path, grouping: dict | None, *, packaging: bool = True) -> list[dict]:
    """The items of one format of the upload (detect), with its notes added to det."""
    if det["format"] == "lerobot":
        items, used, missing, roots = plan_lerobot(det, root)
        det["used"] += used
        det["missing"] += missing
        det["version"] = ", ".join(sorted({r["version"] for r in roots}))
        return items
    if det["format"] == "mcap":
        items = plan_mcap(det, root)
        det["used"].append(f"{len(items)} MCAP files, one episode each." if len(items) != 1 else "1 MCAP file, one episode.")
        if any(it["seconds"] is None for it in items):
            det["missing"].append("Some MCAP files end early, before their index; they were scanned message by message.")
    elif det["format"] == "hdf5":
        items = plan_hdf5(det, root)
        nf = len(det["files"])
        det["used"].append(f"{nf} HDF5 file{'s' if nf != 1 else ''}, "
                           f"{len(items)} episode{'s' if len(items) != 1 else ''}.")
    else:
        items = plan_video(det, root, grouping)
        det["used"].append(f"{len(items)} video episodes." if len(items) != 1
                           else "1 video episode.")
    if packaging:
        _mark_packaging(det, items)
    return items


def item_folder(it: dict) -> Path:
    """The folder an episode's files sit in: a video episode's first video's, an MCAP's or an HDF5 file's own."""
    return Path(it["files"][0]).parent if it.get("files") else Path(it["file"]).parent


def assign_rig_descriptions(root: Path, items: list[dict]) -> None:
    """Each episode's description files (prepare/value_names.py description_files): the YAML and JSON files of its
    folder and of every folder above it up to the upload's root, and a LeRobot dataset's meta/info.json, in
    it["rig_descriptions"], with the upload's root in it["rig_root"]. Those that declare any value names are in
    it["rig_descriptions_naming"], so the report counts them as read (unread_files); a robots_realtime station.yaml is
    one."""
    from prepare.value_names import claims_in, description_files, read_description
    declares: dict[str, bool] = {}
    listed: dict[tuple, list[str]] = {}         # the episodes of one folder share its listing
    for it in items:
        lerobot = (it.get("root") or {}).get("dir") if it.get("kind") in ("lerobot", "recording") else None
        files = it.get("files")
        if lerobot:
            folder, extra = Path(lerobot), [Path(lerobot) / "meta" / "info.json"]
        elif isinstance(files, (list, tuple)) and files:
            folder, extra = Path(files[0]).parent, []
        elif isinstance(files, dict) and files:
            # a packed recording's files by camera, each a path or (path, start, end)
            first = next(iter(files.values()))
            folder, extra = Path(first[0] if isinstance(first, (list, tuple)) else first).parent, []
        elif isinstance(it.get("file"), (str, Path)):
            folder, extra = Path(it["file"]).parent, []
        else:
            continue
        key = (str(folder), tuple(str(p) for p in extra))
        if key not in listed:
            listed[key] = description_files(folder, root, extra)
        files = list(listed[key])
        it["rig_descriptions"], it["rig_root"] = files, str(root)
        for f in files:
            if f not in declares:
                doc = read_description(Path(f))
                declares[f] = isinstance(doc, (dict, list)) and bool(claims_in(doc, f, (), ("names", "units")))
        it["rig_descriptions_naming"] = [f for f in files if declares[f]]


def episodes_near(items: list[dict], folder: Path, root: Path) -> list[dict]:
    """The episodes of a folder (item_folder), or, when it holds none, those in and below the nearest folder above it,
    up to the upload's root, that holds any. The browser uses the same rule in read.js inspectVideos."""
    here = [it for it in items if item_folder(it) == folder]
    if here:
        return here
    for up in folder.parents:
        if up != root and root not in up.parents:
            break
        below = [it for it in items if item_folder(it) == up or up in item_folder(it).parents]
        if below:
            return below
    return []


def item_take(it: dict) -> str:
    """The take an episode's file name gives (name_parts): cam_high_ep3 gives ep3, run2 gives run2."""
    return name_parts(Path(it["files"][0] if it.get("files") else it["file"]).stem)["take"]


def assign_sensors(items: list[dict], sensors: list[Path]) -> None:
    """Each episode's sensor files (MCAP or HDF5 with no camera, detect), as table_signals pairs a table: it["state"]
    holds the sensor files of its folder when the folder holds that one episode, and in a folder of several episodes
    the files whose name gives its take (glove_run2.h5 goes with run2.mp4). A file of such a folder whose name gives
    no episode's take is it["state_shared"] of every episode there: its own clock places it on the one it recorded,
    and without a clock in common it is listed with the reason (split_sensors). The episodes of a folder are counted
    across every format, so a folder of run.mp4 and cam.h5 holds two."""
    per_folder: dict[Path, list[dict]] = {}
    for it in items:
        if it.get("kind") in ("video", "mcap", "hdf5"):    # a LeRobot dataset's own files are its own
            per_folder.setdefault(item_folder(it), []).append(it)
    for it in items:
        it.setdefault("state", [])
        it.setdefault("state_shared", [])
    for p in sensors:
        eps = per_folder.get(p.parent) or []
        if len(eps) == 1:
            eps[0]["state"].append(p)
            continue
        take = name_parts(p.stem)["take"]
        mine = [it for it in eps if take and item_take(it) == take]
        for it in mine:
            it["state"].append(p)
        if not mine:
            for it in eps:
                it["state_shared"].append(p)


SENSOR_TIMES_KEPT = 8       # the sensor files whose times are kept once read: an episode's own and shared ones


def sensor_times(p: Path) -> np.ndarray | None:
    """A sensor file's own times in seconds, sorted: an MCAP's message log times (from its summary's first and last
    time and count, or scanned when it has no summary or its summary cannot be read, a file cut short, whose
    messages before the cut are then its times), an HDF5 file's longest clock (h5_streams); None when it has none.
    The times of a file are read once while it is unchanged (_file_times, by its inode, size, and modification and
    change times, so a file copied over it at the same size and modification time is read again), since placing it,
    flagging its cut and placing it from both starts each ask for them, and a cut file is scanned whole; they come
    read only, so no caller changes them for the next."""
    try:
        st = os.stat(p)
    except OSError:
        return None
    return _file_times(str(Path(p).resolve()), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _same_sensor_file(p, inode, size, mtime_ns, ctime_ns) -> bool:
    st = os.stat(p)
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) == (inode, size, mtime_ns, ctime_ns)


@cached_while_unchanged(SENSOR_TIMES_KEPT, _same_sensor_file)
def _file_times(p: str, inode: int, size: int, mtime_ns: int, ctime_ns: int) -> np.ndarray | None:
    """sensor_times of the file at p, as it is with this inode, size, and modification and change times; kept only
    when the file still has them once it is read."""
    t = _read_file_times(Path(p))
    if t is not None:
        t.setflags(write=False)
    return t


def _read_file_times(p: Path) -> np.ndarray | None:
    try:
        if Path(p).suffix.lower() == ".mcap":
            from mcap.reader import make_reader
            try:
                with open(p, "rb") as fh:
                    s = make_reader(fh, validate_crcs=True).get_summary()
            except Exception:  # noqa: BLE001 - mcap on upload bytes; cut short, no footer to find the summary by
                s = None                  # cut short: no footer to find the summary by
            st = s.statistics if s is not None else None
            if st and st.message_count:
                return np.linspace(st.message_start_time, st.message_end_time, max(int(st.message_count), 1)) / 1e9
            t = np.sort(np.array([m.log_time for _, _, m in _mcap_stream(Path(p))], dtype=np.float64)) / 1e9
            return t if len(t) else None
        with open_hdf5(p) as f:
            clocks = [np.sort(t[np.isfinite(t)]) for t in h5_streams(f, "")["clock"].values() if len(t)]
        clocks = [t for t in clocks if len(t)]
        return max(clocks, key=len) if clocks else None
    except Exception:  # noqa: BLE001 - mcap or h5py on upload bytes; no times is explained by no_time_why
        return None


def no_time_why(p: Path) -> str:
    """Why a sensor file gave no times (sensor_times): it could not be opened at all, it is cut short before its first
    message (sensor_cut), or it opened and holds none."""
    try:
        if Path(p).suffix.lower() == ".mcap":
            with open(p, "rb") as fh:
                if fh.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
                    raise ValueError("not an MCAP file")
            if sensor_cut(p):
                return "it is cut short before its first message, so nothing in it could be read"
        else:
            with open_hdf5(p):
                pass
    except Exception:  # noqa: BLE001 - mcap or h5py on upload bytes; returns the reason it is named with
        return "it could not be opened; it may be damaged or cut short"
    return NO_TIME_WHY


NO_TIME_WHY = "no time in it to place it on the footage by"     # a whole sensor file that holds no time (no_time_why)


def unreadable_sensors(unplaced: list) -> list[tuple[str, str]]:
    """[(name, what happened to it)] of an episode's sensor MCAP files that could not be read at all (unplaced, as
    split_sensors gives them; no_time_why: it could not be opened, or it is cut short before its first message). A
    whole file that holds no message (NO_TIME_WHY) holds nothing a state could lack, and is not one."""
    return [(Path(p).name, why.removeprefix("it ")) for p, why in unplaced
            if Path(p).suffix.lower() == ".mcap" and why != NO_TIME_WHY and sensor_times(p) is None]


def damaged_files(lost: list) -> list[tuple[str, str]]:
    """[(name, what happened to it)] of the MCAP files damaged inside whose channels could not be read where the
    footage needs them (lost, as mcap_joint_streams appends them: path, channels, whether any message was read)."""
    head = "is damaged inside, though its index is whole, so "
    return [(Path(p).name, head + f"nothing on the declared channels {_and_words(chans)} could be read") for p, chans, read in lost]


def unread_sensors_note(bad: list[tuple[str, str]], others: str | None) -> StateNote | None:
    """The state note of an episode with a sensor file whose content is unknown (bad: each file's name and what
    happened to it, unreadable_sensors and damaged_files), or None. What such a file held is unknown, so a state of the
    other files (others, as the note names them, or None when there are none) may lack an arm it recorded, and a state
    of one arm on a two arm rig tells the model one arm works: the episode has no arm state and is labelled from the
    cameras, every channel of the other files kept as a signal ("unreadable"). The note does not say what the file
    held, since a tactile pad, a leader's commands or a log is no arm."""
    if not bad:
        return None
    note = "Labelled from the cameras, because " + "; ".join(f"{name} {why}" for name, why in bad)
    if any("declared channels" not in why for _, why in bad):
        note += f". What {'they record' if len(bad) > 1 else 'it records'} is unknown"
    if others:
        note += f", so {others} are not read as the arm state, and their channels are given as signals"
    return StateNote(note + ".", "unreadable")


def h5_state_arrays(p: Path) -> list[str]:
    """The arrays of an HDF5 file that are named as the state (H5_STATE_NAME, outside an action group)."""
    try:
        with open_hdf5(p) as f:
            return sorted(s["name"] for s in h5_streams(f, "")["signal"]
                          if H5_STATE_NAME.search(s["name"]) and not H5_ACTION_GROUP.search(s["name"]))
    except Exception:  # noqa: BLE001 - h5py on upload bytes; a file that does not open is named by no_time_why
        return []


def assumed_arms(paths: list[Path], clocked: dict) -> list[tuple[str, list[str]]]:
    """[(name, its arm channels)] of the sensor files placed from both starts (split_sensors) that record a working
    arm: an MCAP channel of an arm's joints (mcap_joint_streams) that is not a command channel (names_action, which
    gives the action, never the state) and not a third arm beside a left and a right arm (third_arms, with the arms
    of the files on the footage's clock, clocked), or an HDF5 array named as the state (h5_state_arrays). Such an arm
    is never the recorded state, so a state of the other files would lack it (state_blockers)."""
    out = []
    for p in map(Path, paths):
        if p.suffix.lower() == ".mcap":
            own = {f"{k} ({p.name})": v for k, v in mcap_joint_streams([p]).items()}
            third = set(third_arms({**clocked, **own}))
            arms = sorted({_topic(own, k) for k in own if k not in third and not names_action(_topic(own, k))})
        else:
            arms = h5_state_arrays(p)
        if arms:
            out.append((p.name, arms))
    return out


def assumed_arms_note(arms: list[tuple[str, list[str]]], others: str | None, lead: bool = True) -> StateNote | None:
    """The state note of an episode with a working arm only on a clock placed from both starts (assumed_arms), beside
    files on the footage's clock (others, as the note names them): that arm is never the state, and a state of the
    others alone would lack it, so the episode has no arm state ("assumed_clock"). lead starts the note as every state
    note starts, and is left off when it follows another (state_blockers)."""
    if not arms:
        return None
    many = len(arms) > 1
    note = (_and_words([f"{name} records an arm ({', '.join(chans)})" for name, chans in arms])
            + f" on {'clocks' if many else 'a clock'} the footage does not share, so "
            + f"{'they were' if many else 'it was'} placed on the footage from both starts, an assumed alignment that "
            "is never read as the arm state.")
    if others:
        note += (f" A state of {others} alone would lack {'those arms' if many else 'that arm'}, so every arm channel "
                 "is given as a signal.")
    return StateNote(("Labelled from the cameras, because " if lead else "Also, ") + note, "assumed_clock")


def collided_arms(extra: dict, notes: list) -> StateNote | None:
    """The notes of arm channels that several files record at overlapping times, or with nothing to tell them apart
    (merge_streams), into the episode's reader_issues, and why no arm state is read: which recording is the arm is
    unknown, so every arm channel is given as a signal. None when there are none."""
    for note in notes:
        add_issue(extra, **note)
    if not notes:
        return None
    return StateNote("Labelled from the cameras, because " + "; ".join(n["what"] for n in notes)
                     + ". Which recording is the arm is unknown, so every arm channel is given as a signal.", "layout")


def state_blockers(bad: list[tuple[str, str]], arms: list[tuple[str, list[str]]],
                   others: str | None, outside: list[tuple[str, str, list[str]]] = ()) -> StateNote | None:
    """Why no arm state is read beside an episode's sensor files, or None: a file whose content is unknown (bad,
    unread_sensors_note) or a working arm only on an assumed clock (arms, assumed_arms_note). An arm state is given
    only when every arm the episode's sensor files may hold was read on the footage's clock, since a state that lacks
    one tells the model the arms it has did all the work. Both are named when both apply; the reason is the first."""
    first = unread_sensors_note(bad, others)
    then = assumed_arms_note(arms, others, lead=first is None)
    if first and then:
        return StateNote(f"{first} {then}", first.why)
    prior = first or then
    if outside:
        why = "short" if all(reason.endswith(OUTSIDE_FOOTAGE) for _, reason, _ in outside) else "layout"
        note = StateNote("Labelled from the cameras, because " + "; ".join(
            f"{name} records an arm ({', '.join(chans)}), but {why}" for name, why, chans in outside)
            + ". A state of the other files would lack that arm, so every arm channel is given as a signal.", why)
        return StateNote(f"{prior} {note}", prior.why) if prior else note
    return prior


def unplaced_arms(unplaced: list, clocked: dict) -> list[tuple[str, str, list[str]]]:
    """Readable working arms not placed on the footage, with the file's placement reason. Declared outside times
    do not prove a separate take, so a follower here blocks a complete state just as an assumed arm does."""
    arms = dict(assumed_arms([p for p, _ in unplaced if sensor_times(p) is not None], clocked))
    return [(Path(p).name, why, arms[Path(p).name]) for p, why in unplaced if Path(p).name in arms]


def sensor_cut(p: Path) -> bool:
    """Whether an MCAP sensor file is cut short: a whole one ends with the MCAP magic after its footer."""
    if Path(p).suffix.lower() != ".mcap":
        return False
    try:
        with open(p, "rb") as fh:
            fh.seek(0, 2)
            if fh.tell() < 2 * len(MCAP_MAGIC):
                return True
            fh.seek(-len(MCAP_MAGIC), 2)
            return fh.read() != MCAP_MAGIC
    except OSError:
        return False


def recorder_clock(t) -> bool:
    """Whether times count on a recorder's clock, from boot or the epoch (far from zero in their own steps), so the
    times of another file on that clock can be compared with them. Times that count from their own start (0, 0.033,
    ...) share no clock with anything: two such files are lined up only by assuming they started together."""
    if t is None:
        return False
    ok, step, size = _clock_facts(np.asarray(t, dtype=np.float64))
    return len(ok) > 1 and step > 0 and size > FAR_FROM_ZERO_STEPS * step


def sensor_clock_namespace(path: Path, basis: str, reference_records=()) -> tuple[str | None, str | None, np.ndarray | None]:
    """Read the selected clock's declared namespace before admitting any sidecar's timed consumers."""
    namespaces, selected_times, records_by_topic = set(), [], {}
    if path.suffix.lower() == '.mcap':
        from mcap.exceptions import McapError
        wanted = [topic for topic, schema in mcap_channels(path)
                  if not CAMERA_SCHEMA.search(schema) and not names_text(topic)
                  and not bookkeeping_why(topic, schema)]
        decoders, factories, count = {}, _decoders(), 0
        try:
            with path.open('rb') as stream:
                for schema, channel, message in mcap_messages(stream, path, wanted):
                    count += 1
                    if basis == 'arrival':
                        if message.log_time <= 0:
                            return None, 'sidecar recorder log time is unavailable', None
                        namespace = channel.metadata.get('log_clock_id')
                    else:
                        if channel.id not in decoders:
                            decoders[channel.id] = _decoder_for(channel.message_encoding, schema, factories)
                        decoder = decoders[channel.id]
                        if decoder is None:
                            return None, 'sidecar capture domain cannot be decoded', None
                        try:
                            decoded = decoder(message.data)
                        except (McapSchemaError, ValueError, EOFError):
                            return None, 'sidecar capture domain cannot be decoded', None
                        capture, error = mcap_capture_stamp(decoded, schema=schema, message_encoding=channel.message_encoding)
                        if capture is None or error:
                            return None, 'sidecar has no compatible capture clock', None
                        namespace = mcap_clock_record(decoded, channel, message, capture)['capture_clock_id']
                    chosen = message.log_time if basis == 'arrival' else capture
                    selected_times.append(chosen / 1e9)
                    if basis == 'capture':
                        records_by_topic.setdefault(channel.topic, []).append(
                            mcap_clock_record(decoded, channel, message, capture))
                    if namespace is not None and (not isinstance(namespace, str) or not namespace.strip()):
                        return None, 'sidecar clock namespace is malformed', None
                    namespaces.add(namespace)
        except (OSError, McapError):
            return None, 'sidecar clock domain could not be read', None
        if basis == 'capture' and any(mcap_text_clock_proof(
                'capture', {'capture'}, list(reference_records), rows, same_recorder=False) is None
                for rows in records_by_topic.values()):
            return None, 'sidecar capture domain lacks shared declared or causal publication proof', None
        if not count:
            return None, 'sidecar contains no readable timed numeric stream', None
    else:
        keys = ('log_clock_id',) if basis == 'arrival' else ('capture_clock_id', 'clock_id')
        try:
            with open_hdf5(path) as source:
                root_ids = [source.attrs[key] for key in keys if key in source.attrs]
                declarations = root_ids + [dataset.attrs[key] for _, dataset in _h5_datasets(source)
                                            for key in keys if key in dataset.attrs]
                if basis == 'arrival' and not declarations:
                    return None, 'native HDF5 clocks declare no recorder-log domain', None
                for value in declarations:
                    if isinstance(value, bytes):
                        value = value.decode('utf-8', 'strict')
                    if not isinstance(value, str) or not value.strip():
                        return None, 'sidecar clock namespace is malformed', None
                    namespaces.add(value)
        except (OSError, UnicodeDecodeError):
            return None, 'sidecar clock domain could not be read', None
        if not namespaces:
            return None, 'native HDF5 clocks lack an explicit compatible clock namespace', None
        native_times = sensor_times(path)
        selected_times = list(native_times) if native_times is not None else []
    if len(namespaces) != 1:
        return None, 'sidecar streams declare incompatible clock namespaces', None
    return next(iter(namespaces)), None, np.asarray(selected_times, dtype=np.float64)


def split_sensors(item: dict, q, clocked: bool, *, clock_domain: dict | None = None) -> tuple[list[Path], list[Path], list[tuple[Path, str]]]:
    """(placed by their own clock, placed from both starts, not placed with why) for an episode's sensor files
    (assign_sensors): its own files (item["state"]) and those it shares with the other episodes of its folder
    (item["state_shared"]). A file is placed by its clock when the footage's frame times q are on a recorder's clock
    (clocked: capture times, an MCAP's log times, an HDF5 camera's clock) and the file's times are on one too and
    overlap the footage; when both are on a recorder's clock and the file covers none of the footage, it is listed
    as recorded outside the footage. This alone never proves it is a separate take. Otherwise an own file is placed from both starts, an
    alignment that is assumed (its signals are marked so and never read as the arm state), while a shared file is
    listed on the episode with the reason: it could be any of the folder's episodes' recording, and placing it from
    both starts on each would be a guess."""
    by_clock, assumed, unplaced = [], [], []
    on_clock = bool(clocked) and q is not None and recorder_clock(q)
    own = [Path(x) for x in item.get("state") or []]
    for p in own + [Path(x) for x in item.get("state_shared") or [] if Path(x) not in own]:
        if clock_domain is not None:
            if not clock_domain.get('resolved'):
                unplaced.append((p, 'the footage has no resolved clock domain; native sidecar evidence is untimed'))
                continue
            namespace, error, selected_times = sensor_clock_namespace(
                p, clock_domain['basis'], clock_domain.get('reference_records', ()))
            if error or namespace != clock_domain.get('namespace'):
                unplaced.append((p, error or 'sidecar clock namespace differs from the footage; numeric overlap is not domain proof'))
                continue
        t = selected_times if clock_domain is not None else sensor_times(p)
        domain_places_clock = bool(clock_domain and clock_domain.get('namespace') is not None)
        comparable = on_clock or domain_places_clock
        if t is None or not len(t):
            unplaced.append((p, no_time_why(p)))
        elif comparable and (recorder_clock(t) or domain_places_clock) and overlaps(t, np.asarray(q, dtype=np.float64)):
            by_clock.append(p)
        elif comparable and (recorder_clock(t) or domain_places_clock):
            # comparable clocks whose spans do not meet: keep the disagreement visible
            unplaced.append((p, outside_words(t, np.asarray(q, dtype=np.float64))))
        elif p in own:
            assumed.append(p)
        else:
            unplaced.append((p, "several episodes share its folder, its name gives none of their takes, and it shares "
                                "no clock with this episode's footage to tell whether it recorded it"))
    return by_clock, assumed, unplaced


def h5_original_metadata(f, group: str, episode_groups: list) -> dict:
    """Original non-image fields, including arrays without a usable episode clock."""
    from prepare.hdf_metadata import inventory
    recording, shared = [], []
    for name, ds in _h5_datasets(f):
        local = not group or name.startswith(group + '/')
        if not local and any(e and (name == e or name.startswith(e + '/')) for e in episode_groups):
            continue
        if h5_kind(name, ds) not in ('camera', 'depth'):
            (recording if local else shared).append(name)
    return inventory(f, group, recording, shared, episode_groups)


def note_sensors(extra: dict, signals: Signals, by_clock: list, assumed: list, unplaced: list,
                 q: np.ndarray | None = None) -> None:
    """What became of an episode's sensor files: their names (source "sensors", which says sensor data was read or
    tried, label/episode.py), how each was placed or why it was not (source "sensor_files", which convert gathers into
    the report), and each file not placed listed among the signals left out with the reason. A placed MCAP file cut
    short (sensor_cut) is read up to the cut, a data issue (sensor_file_cut) giving the span of the footage its
    messages cover (span_on_footage; q, the footage's frame times on the file's clock when it was placed by its clock,
    and from its own start when it was placed from both starts)."""
    files = [*by_clock, *assumed, *(p for p, _ in unplaced)]
    if not files:
        return
    for path in dict.fromkeys(Path(p) for p in files if Path(p).suffix.lower() in H5_EXT):
        if any(a.get('source') == str(path) and a.get('recorded_hdf5_metadata')
               for a in extra.get('recorded_sensor_fields') or []):
            continue
        try:
            with open_hdf5(path) as f:
                metadata = h5_original_metadata(f, '', [])
            extra.setdefault('recorded_sensor_fields', []).append(
                {'source': str(path), 'recorded_hdf5_metadata': metadata})
        except Exception as error:  # noqa: BLE001 - h5py on upload bytes raises many types; named as sensor_metadata_not_read
            add_issue(extra, 'sensor_metadata_not_read',
                      f'Original metadata from {path.name} could not be inventoried ({type(error).__name__}).')
    for p in [*by_clock, *assumed]:
        if not sensor_cut(p):
            continue
        t = sensor_times(p)
        issue = {"kind": "sensor_file_cut", "what": f"{Path(p).name} is cut short, so only the messages written "
                                                    "before the cut were read"}
        if t is not None:
            # the span its messages cover, in seconds of the footage and within it (span_on_footage)
            zero = float(q[0]) if p in by_clock and q is not None and len(q) else float(t[0])
            length = float(q[-1] - q[0]) if q is not None and len(q) else float(t[-1] - t[0])
            t0, t1 = span_on_footage(float(t[0]), float(t[-1]), zero, length)
            issue.update(t0_s=t0, t1_s=t1, what=issue["what"] + f"; its messages cover {t0:.1f} s to {t1:.1f} s of "
                                                                 "the footage")
        coverage_q = np.asarray(q, dtype=np.float64) if q is not None else np.array([])
        if p in assumed and t is not None and len(coverage_q):
            coverage_q = coverage_q - coverage_q[0] + t[0]
        issue["footage_complete"] = bool(t is not None and message_coverage(t[0], t[-1], coverage_q))
        if issue["footage_complete"]:
            issue["what"] += "; its readable messages cover the whole footage"
        signals.issues.append(issue)
    extra.setdefault("source", {})["sensors"] = [Path(p).name for p in files]
    how = {Path(p).name: "placed by its own clock" for p in by_clock}
    how.update({Path(p).name: "placed from both starts" for p in assumed})
    how.update({Path(p).name: f"not placed: {why}" for p, why in unplaced})
    extra["source"]["sensor_files"] = how
    signals.left_out += [(Path(p).name, why) for p, why in unplaced]
    for p, why in unplaced:
        if why.endswith(OUTSIDE_FOOTAGE):
            signals.issues.append({"kind": "sensor_outside_footage", "what": f"{Path(p).name}: {why}"})


ASSUMED_START = ("{} (from {}) was placed on the footage from both starts, since the two share no clock, so its "
                 "alignment assumes a common start")


def mark_assumed(sig: Signals, source: str | None = None, names=None) -> Signals:
    """The signals names of sig (all of them by default) marked as placed from both starts: meta "aligned_by"
    ALIGNED_ASSUMED, which the prompt and the board state beside it, and one data issue per signal
    (signal_alignment_assumed, Signals.note) naming it and the file it came from (source, or the file it was read
    from). The issue travels with the signal, so a later rename renames it too."""
    for k in list(sig) if names is None else names:
        sig.meta.setdefault(k, {})["aligned_by"] = ALIGNED_ASSUMED
        sig.note("signal_alignment_assumed", ASSUMED_START.format(k, source or sig.origins.get(k, "a sensor file")), k)
    return sig


def sensors_from_start(paths: list[Path], t_video: np.ndarray, extra: dict) -> Signals:
    """The signals of sensor files that share no clock with the footage, each file placed from both starts as
    table_signals places a table: its own first reading at the anchor camera's first frame (t_video, the anchor's
    seconds from its first frame). Every signal so placed is marked (mark_assumed), and an arm's channels stay
    signals, never the recorded state: a state is read only where the alignment is recorded."""
    out = Signals()
    t_video = np.asarray(t_video, dtype=np.float64)
    for p in paths:
        p = Path(p)
        t = sensor_times(p)
        if t is None:
            out.left_out.append((p.name, no_time_why(p)))
            continue
        q = float(t[0]) + t_video
        got = mcap_signals([p], q) if p.suffix.lower() == ".mcap" else h5_file_signals([p], q, len(q))
        got.origins.update({k: p.name for k in got if k not in got.origins})
        merge_signals(out, mark_assumed(got, p.name))
    return out


TABLE_EXT = {".csv", ".tsv", ".jsonl"}
TABLE_MAX_BYTES = 20_000_000
TABLE_MAX_ROWS_PER_EPISODE = 20


def annotation_tables(root: Path, reads: dict | None = None) -> list[tuple[str, list[dict]]]:
    """[(file name, rows)] of every table in the upload (CSV, TSV, JSON Lines): a dataset's per-episode metadata kept
    beside its data (OpenTouch's final_annotations/eat_ygf_p1_merged.csv, one row per clip with its object, action,
    grip and description). A table over TABLE_MAX_BYTES had been ignored; its rows that hold text are read now, up to
    TABLE_NOTE_ROWS_MAX of them."""
    import csv
    out = []
    for p in files_under(root):
        if p.suffix.lower() not in TABLE_EXT:
            continue
        big = p.stat().st_size > TABLE_MAX_BYTES
        bad = []
        try:
            if p.suffix.lower() == ".jsonl":
                rows = [r for r in read_jsonl(p, reads) if isinstance(r, dict)] if not big else \
                    [r for r in _jsonl_rows(p, bad) if _has_text(r)][:TABLE_NOTE_ROWS_MAX]
            else:
                with open(p, newline="", errors="replace") as fh:
                    reader = csv.DictReader(fh, delimiter=table_separator(p))
                    # a table over TABLE_MAX_BYTES is read row by row for the rows that hold text, the ones that can
                    # name an episode; a large table of numbers is a recording (table_signals), not notes
                    rows = list(reader) if not big else [r for _, r in zip(range(TABLE_NOTE_ROWS_MAX), (
                        r for r in reader if _has_text(r)))]
        except Exception as error:  # noqa: BLE001 - any table that does not read is named with why, the others are read
            if reads is not None:
                metadata_failure(reads, p, plain_error(error))
            continue
        if bad and reads is not None:
            lines = _and_words([str(n) for n in bad[:20]] + ([f"{len(bad) - 20} more"] if len(bad) > 20 else []))
            metadata_failure(reads, p, f"lines {lines} were not JSON; valid rows were kept")
        if rows:
            out.append((p.relative_to(root).as_posix(), rows))
    return out


TABLE_NOTE_ROWS_MAX = 100_000


def _jsonl_rows(p: Path, bad: list | None = None):
    """The JSON object rows of a JSON Lines file, read line by line. A line that is not JSON is skipped and its number
    put on bad, when given, so the caller can name it as read_jsonl does."""
    with open(p, errors="replace") as fh:
        for n, line in enumerate(fh, 1):
            try:
                r = json.loads(line)
            except ValueError:
                if bad is not None and line.strip():
                    bad.append(n)
                continue
            if isinstance(r, dict):
                yield r


def _has_text(row: dict) -> bool:
    """Whether a table row holds a cell of text that is not a number (a name, a task, a note). A number written with a
    decimal comma (DECIMAL_COMMA, 0,033) or with dots that can only be between thousands (THOUSANDS_PROOF, 1.234,56
    or 1.100.000) is a number, as the table reader reads it in any table (column_numbers), never a note."""
    for v in row.values():
        if isinstance(v, str) and v.strip() and not (DECIMAL_COMMA.match(v) or THOUSANDS_PROOF.match(v)):
            try:
                float(v)
            except ValueError:
                return True
    return False


def table_rows_for(tables: list, item: dict) -> list[dict]:
    """The rows of the upload's tables that name this episode: a cell holding its file's name and, for an episode that
    is one group of a file, that group's name too (eat_ygf_p1::demo_00 names demo_00 of eat_ygf_p1.hdf5), as a whole
    word. Rows that name every episode alike (a file shared by all) are not one episode's."""
    parts = [x for x in str(item["name"]).split("/") if x]
    if not parts:
        return []
    need = [parts[-1]] if len(parts) == 1 else [parts[-2], parts[-1]]
    if item.get("kind") == "hdf5" and item.get("group"):
        need = [Path(item["file"]).stem, item["group"].rsplit("/", 1)[-1]]
    pats = [re.compile(r"(^|[^A-Za-z0-9])" + re.escape(w) + r"($|[^A-Za-z0-9])") for w in need]
    got = []
    for name, rows in tables:
        for r in rows:
            cells = [str(v) for v in r.values() if isinstance(v, (str, int, float)) and str(v)]
            if all(any(pt.search(c) for c in cells) for pt in pats):
                got.append({"table": name, **{k: v for k, v in r.items() if v not in (None, "")}})
    return got[:TABLE_MAX_ROWS_PER_EPISODE] if 0 < len(got) <= TABLE_MAX_ROWS_PER_EPISODE * 5 else []


def add_table_notes(ep: Path, ctx: dict, rows: list[dict], *, write: bool = True) -> dict:
    """The table rows that name an episode, added to its uploader notes (claims the model checks against the video),
    and a task text among them (a column named for the task) as its instruction when it has none. write=False leaves
    context.json to the caller (convert writes an episode's context once)."""
    if not rows:
        return ctx
    prev = ctx.get("uploader_notes", ctx.get("uploader_annotation"))
    if isinstance(prev, str):
        try:
            prev = json.loads(prev)                        # notes already written as JSON stay one object, not a string
        except ValueError:
            pass
    set_uploader_notes(ctx, {"notes": prev, "table rows": rows} if prev else {"table rows": rows})
    if not ctx.get("instruction"):
        task = next((str(v).strip() for r in rows for k, v in r.items() if TASK_KEY.search(str(k))
                     and isinstance(v, str) and 0 < len(v.strip()) < 400), None)
        if task:
            ctx["instruction"] = task
            ctx["instruction_note"] = "This instruction is the task text in a table the uploader sent with the episode."
            (ep / "instruction.txt").write_text(task + "\n")
    ctx.setdefault("source", {})["tables"] = sorted({r["table"] for r in rows})
    if write:
        write_atomic(ep / "context.json", ctx, indent=1, default=str)
    return ctx


def _mark_packaging(det: dict, items: list[dict]) -> None:
    w = fixed_window([it["seconds"] for it in items])
    if not w:
        return
    for it in items:
        if it["seconds"] is not None and abs(it["seconds"] - w) <= FIXED_WINDOW_TOLERANCE_S:
            it["fixed_window_s"] = w
    det["used"].append(f"The files share one length ({w:g} s), so they are read as continuous footage cut into files, "
                       "and a file that starts or ends mid-activity is not reported as cut off.")
    det["packaging"] = {"fixed_window_s": w}


def plain_error(e: Exception) -> str:
    """Why an episode could not be read, in words for the uploader. Our own ValueErrors are written that way;
    library errors are named by what they mean for the file."""
    msg = str(e).strip()
    mod = type(e).__module__ or ""
    if isinstance(e, FileNotFoundError):
        return "a file it refers to was not in the upload"
    if mod.startswith("av") or "Invalid data found" in msg or "moov atom" in msg:
        return "its video could not be decoded; the file may be damaged or cut short"
    if mod.startswith("pyarrow") or "Parquet" in msg or "parquet" in msg:
        return "its data file could not be opened; the file may be damaged or cut short"
    if mod.startswith("mcap") or "magic" in msg.lower():
        return "the MCAP file could not be opened; it may be damaged or not an MCAP file"
    if isinstance(e, ValueError) and msg and len(msg) < 300:
        return msg
    return "it could not be opened (" + type(e).__name__ + ")"


def single_file_members(root: Path) -> dict[str, list[Path]]:
    """The named source, its owned notes and clocks, and existing shared scope declarations.

    Neighboring recordings, generic task notes and unrelated per-recording metadata
    are outside a direct-file input. Scope uses the same recorded declarations as
    preparation. Review snapshots every included member before reusing preparation.
    """
    root = Path(root)
    if ARCHIVE_RE.search(root.name):
        return {'files': [root], 'scope': []}
    listing = files_by_name(root.parent)
    notes = [path for extension in NOTE_OWN_EXT
             for path in listing.get((root.stem + extension).lower(), []) if path != root]
    clocks = frame_time_files(root) if root.suffix.lower() in VIDEO_EXT else []
    from prepare.annotations import scope_records
    return {'files': list(dict.fromkeys([root, *notes, *clocks])),
            'scope': [path for path, _ in scope_records(root)]}


def archive_read_root(root: Path, out: Path) -> Path:
    """Stage selected files and directory archives in an owned tree without writing to sources.

    Ordinary source files stay linked rather than copied. Keep the original root
    name and relative layout so publisher ownership and adjacent metadata agree.
    Prepared references can use the expanded tree for the life of the job.
    """
    if root.is_file() and not ARCHIVE_RE.search(root.name):
        import tempfile
        staging = out.parent / 'upload_selected'
        staging.mkdir(parents=True, exist_ok=True)
        selected = Path(tempfile.mkdtemp(prefix='file-', dir=staging)) / ownership_root_name(root.parent, None)
        selected.mkdir()
        for source in single_file_members(root)['files']:
            (selected / source.name).symlink_to(source.resolve())
        return selected
    if not root.is_dir():
        return root
    staging = out.parent / 'upload_unpacked'
    excluded = [out, staging]
    files = [p for p in files_under(root)
             if not any(p.is_relative_to(path) for path in excluded)]
    if not any(ARCHIVE_RE.search(p.name) for p in files):
        return root
    import tempfile
    staging.mkdir(parents=True, exist_ok=True)
    expanded = Path(tempfile.mkdtemp(prefix='archives-', dir=staging)) / root.name
    expanded.mkdir()
    for source in files:
        target = expanded / source.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source.resolve())
    return expanded


def convert(root: Path, rig: str, out: Path, dataset: str, max_seconds: float, grouping: dict | None = None,
            ownership_context: dict | None = None) -> dict:
    """Convert an upload into episode sidecars under out/, taking episodes in order until max_seconds of
    footage. Returns a report of what was accepted, skipped and why, and what was read and what was not."""
    if rig not in RIGS:
        raise ValueError(f"rig must be one of {RIGS}")
    root, out = Path(root), Path(out)
    selected_file = root if root.is_file() and not ARCHIVE_RE.search(root.name) else None
    root = archive_read_root(root, out)
    root, opened, apart = open_archives(root, out.parent / "upload_unpacked")
    # a ROS 2 bag stored as SQLite (.db3) is the same messages as an MCAP one in another container, so it is copied
    # into an MCAP and read by the MCAP reader (prepare/ros2_bag.py)
    from prepare import ros2_bag
    root, bag_notes = ros2_bag.stage(root, out.parent / "upload_unpacked")
    opened = opened + bag_notes
    from prepare.hdf_metadata import authorized_sources
    with authorized_sources([*files_under(root), *(p for folder in apart for p in files_under(folder))]), \
            upload_listings(out):
        return _convert_upload(root, rig, out, dataset, max_seconds, grouping, ownership_context,
                               selected_file, opened, apart)


def _convert_upload(root, rig, out, dataset, max_seconds, grouping, ownership_context, selected_file, opened,
                    apart=()):
    """Plan and read the staged upload, and each member whose owner the archive does not prove (apart) as an upload of
    its own. Every item is paired with the upload it belongs to, its source (its root, its tables, its declared
    metadata), and everything joined to an episode after it is read comes from that source alone, so no file, folder or
    table of one upload describes a recording of another."""
    from prepare.annotations import source_context, merge_source_contexts
    alone, alone_notes = [], []
    for folder in apart:
        # a member read on its own is an upload of its own, so whatever stops it being planned (no recording, metadata
        # that contradicts itself) costs that member alone and is named, never the upload it was recovered from
        try:
            folder_det, folder_items = plan(folder)
            declared = source_context(folder, rig)
        except UploadInputError as error:
            alone_notes.append(f"{folder.name}, read on its own, holds no recording: {error}.")
            continue
        except Exception as error:  # noqa: BLE001 - a folder that does not plan is named in the notes
            alone_notes.append(f"{folder.name}, read on its own, was left out: {error}")
            continue
        source = {"tables": folder_det.get("annotation_tables", []), "declared": declared, "metadata_root": folder}
        for it in folder_items:
            it["name"] = f"name_unverified/{folder.name}/{it['name']}"
            it.pop("output_name", None)
            alone.append((it, source))
    try:
        det, items = plan(root, grouping, ownership_context)
    except UploadInputError as e:
        if alone:
            det, items = {"format": "archive members", "used": [], "missing": [str(e)]}, []
        elif not opened:
            raise
        # what the archives said (a member left out, an archive cut short) is why the upload holds nothing readable
        elif not files_under(root):
            raise UploadInputError("nothing in the upload could be unpacked: " + " ".join(opened)) from e
        else:
            raise UploadInputError(f"{e}. {' '.join(opened)}") from e
    upload = {"tables": det.get("annotation_tables", []), "declared": source_context(selected_file or root, rig),
              "metadata_root": selected_file.parent if selected_file else root.parent if root.is_file() else root}
    pairs = [(it, upload) for it in items] + alone
    det.setdefault("missing", []).extend(alone_notes)
    out.mkdir(parents=True, exist_ok=True)
    report = {"format": det["format"], "version": det.get("version"), "rig": rig,
              "episodes": [], "skipped": [], "failed": [], "notes": [],
              "used": opened + list(det.get("used") or []), "missing": list(det.get("missing") or [])}
    if det.get("packaging"):
        report["packaging"] = det["packaging"]
    archive_damage = [note for note in opened if getattr(note, 'kind', None) == 'damage']
    report['missing'].extend(archive_damage)
    past = f"past the first {max_seconds / 60:g} minutes"
    full = False
    # The names in out before the next read, kept here as reads add and this loop removes folders, rather than listed
    # for every episode: listing a folder of tens of thousands of episodes once per episode grew with their square. A
    # read writes one folder, out/<episode_id>, and a failed read is cleaned up by what it left beside those names.
    names = set(os.listdir(out))
    work = _EpisodeWork(len(pairs))
    try:
        report = _read_and_finish(pairs, report, rig, out, dataset, max_seconds, root, archive_damage, past, full,
                                  names, work)
    finally:
        work.close()
    return report


def _read_and_finish(pairs, report, rig, out, dataset, max_seconds, root, archive_damage, past, full, names, work):
    """convert's loop over the planned episodes and the measures across them (_convert_upload)."""
    from prepare.annotations import source_context, merge_source_contexts
    total = 0.0
    for it, source in pairs:
        known = it["seconds"] if it["seconds"] is not None else 0.0      # unknown until converted; measured below
        first = not report["episodes"]
        if full or (total + known > max_seconds + 1 and not first):
            # an episode that does not fit what is left of the minutes is listed, and the later ones are still tried,
            # in upload order, as the upload page chooses them (read.js chooseEpisodes)
            report["skipped"].append({"name": it["name"], "why": past})
            continue
        try:
            item_root = (it.get('root') or {}).get('dir')
            own_context = {}
            if item_root:
                own_issues = []
                with part(own_issues, "the recording's folder metadata"):
                    own_context = source_context(Path(item_root), rig)
            scope = merge_source_contexts(rig, source["declared"], own_context)
            ctx = read_episode(it, rig, out, dataset, scope)
        except Exception as e:  # noqa: BLE001 - one episode's failure is named in the report, the others go on
            # Every optional part of an episode has its own boundary (part), so what reaches here is an episode
            # none of whose cameras could be shown, or a reader fault. Either way it costs this episode alone: any
            # exception, not a list of expected types, is reported with its type, and what the reader left half
            # written is removed so no later step mistakes it for an episode.
            import shutil
            left = set(os.listdir(out)) - names
            for name in left:
                shutil.rmtree(out / name, ignore_errors=True)
            names |= {name for name in left if os.path.lexists(out / name)}
            why = plain_error(e) if isinstance(e, (ValueError, OSError)) else f"it could not be read ({type(e).__name__}: {e})"
            report["failed"].append({"name": it["name"], "why": why})
            print(f"convert: {it['name']}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        names.add(ctx['episode_id'])
        context_path = out / ctx['episode_id'] / 'context.json'
        if item_root and own_issues:
            add_part_issues(ctx, own_issues)
            work.write(context_path, ctx)
        if archive_damage:
            for damage in archive_damage:
                add_issue(ctx, 'archive_damaged', damage)
            work.write(context_path, ctx)
        # an HDF5 reader merges the upload's scope with the file's own (convert_hdf5), so its context already holds the
        # declared task mode the two agree on, and none when they disagree
        if 'task_mode' in scope and it['kind'] != 'hdf5':
            ctx.setdefault('task_mode', scope['task_mode'])
        if 'collection_note' in scope and it['kind'] != 'hdf5':
            notes = [scope['collection_note']]
            if ctx.get('collection_note') and ctx['collection_note'] not in notes:
                notes.append(ctx['collection_note'])
            ctx['collection_note'] = '\n'.join(notes)
        # Each step below changed ctx and then wrote all of it to context.json, up to five whole writes an episode.
        # Nothing between them reads the file, so only the last write is made, once (stale), with the same bytes.
        stale = False
        if (ctx.get('source') or {}).get('atomic_action_spans') and declares_openaoe(root, scope):
            openaoe_notes(ctx, Path(str((it.get("files") or [""])[0])).parent.name)
            stale = True
        if len(scope) > 1:
            from prepare.annotations import represented_scope
            it['scope_metadata_read'] = represented_scope(ctx, [source["metadata_root"],
                                                                *([Path(item_root)] if item_root else [])])
            stale = True
        if it.get("side_notes"):
            ctx = add_side_notes(out / ctx["episode_id"], ctx, it["side_notes"], write=False)
            stale = True
        metadata_issues = (it.get("root") or {}).get("metadata_issues", [])
        if metadata_issues:
            for issue in metadata_issues:
                add_issue(ctx, issue["kind"], issue["text"])
                if issue["text"] not in report["missing"]:
                    report["missing"].append(issue["text"])
            stale = True
        if source["tables"]:
            rows = table_rows_for(source["tables"], it)
            ctx = add_table_notes(out / ctx["episode_id"], ctx, rows, write=False)
            stale = stale or bool(rows)
        if stale:
            work.write(context_path, ctx)
        secs = float(episode_seconds(ctx, ep_dir=out / ctx["episode_id"]))
        if first and secs > max_seconds + 1:
            # one recording longer than the whole limit: its first max_seconds are labelled, never nothing
            work.wait(context_path)
            ctx = trim_episode(out / ctx["episode_id"], max_seconds)
            report["used"].append(f"{it['name']} is {secs / 60:.1f} minutes long; its first {max_seconds / 60:g} minutes "
                                  "were labelled.")
            secs = float(ctx["duration_s"])
        if total + secs > max_seconds + 1:
            # the measured length is longer than the file's header claimed: never label past the cap, and never delete
            # what fits under it; its first minutes up to the cap are labelled, as the first episode's are
            room = max_seconds - total
            work.wait(context_path)
            if room >= TRIM_MIN_S:
                ctx = trim_episode(out / ctx["episode_id"], room)
                report["used"].append(f"{it['name']} is {secs / 60:.1f} minutes long, longer than its file's header "
                                      f"says; its first {float(ctx['duration_s']):.1f} seconds were labelled, up to "
                                      f"the {max_seconds / 60:g} minute limit.")
                secs = float(ctx["duration_s"])
                total += secs
                report["episodes"].append(episode_row(it, ctx, secs))
                full = True               # the minutes are used up: every later episode is listed
            else:
                import shutil
                shutil.rmtree(out / ctx["episode_id"], ignore_errors=True)
                if not os.path.lexists(out / ctx["episode_id"]):
                    names.discard(ctx["episode_id"])
                report["skipped"].append({"name": it["name"], "why": past})
            continue
        total += secs
        report["episodes"].append(episode_row(it, ctx, secs))
        # within a second of the limit the minutes are used up, as the upload page counts them (read.js
        # chooseEpisodes): a later episode is listed, never converted and then deleted for not fitting
        full = full or total >= max_seconds - 1
    work.drain()
    ids = [e["episode_id"] for e in report["episodes"]]
    # every accepted episode's files read once, on the workers, for the report's sensor lines and the measures below
    readings = work.map(functools.partial(_episode_readings, str(out)), ids)
    used, missing = _sensor_report(report["episodes"], [r["sensor_files"] for r in readings])
    report["used"] += used
    report["missing"] += missing
    notes = sorted({e["state_note"] for e in report["episodes"] if e.get("state_note")})
    report["notes"] += notes
    report["seconds"] = round(total, 2)
    _measure_across(out, ids, readings, work)
    return report


def sensor_lines(out: Path, episodes: list[dict]) -> tuple[list[str], list[str]]:
    """(used, missing) report lines saying exactly what became of each sensor file (source "sensor_files", written by
    note_sensors): on how many episodes it was placed by its own clock, placed from both starts, or listed with the
    reason. A file listed on every episode it went with is in missing, any other in used."""
    files = []
    for e in episodes:
        try:
            ctx = json.loads((Path(out) / e["episode_id"] / "context.json").read_text())
        except (OSError, ValueError):  # named when the board is built (context_unreadable)
            files.append(None)
            continue
        files.append((ctx.get("source") or {}).get("sensor_files") or {})
    return _sensor_report(episodes, files)


def _sensor_report(episodes: list[dict], files: list) -> tuple[list[str], list[str]]:
    """sensor_lines from each episode's sensor_files as its context.json gives them (None: it does not read)."""
    by: dict[str, dict[str, list[str]]] = {}
    for e, sensor_files in zip(episodes, files):
        for name, how in (sensor_files or {}).items():
            by.setdefault(name, {}).setdefault(how, []).append(e["name"])
    used, missing = [], []
    count = lambda xs: f"{len(xs)} episode{'s' if len(xs) != 1 else ''}"
    for name, hows in sorted(by.items()):
        parts = []
        for how, eps in sorted(hows.items()):
            if how == "placed by its own clock":
                parts.append(f"placed by its own clock on {count(eps)}")
            elif how == "placed from both starts":
                parts.append(f"placed from both starts on {count(eps)}, so its alignment there is assumed")
            else:
                parts.append(f"listed on {count(eps)} and not read, since {how.split(': ', 1)[-1]}")
        line = f"{name}, a sensor file with no camera: " + "; ".join(parts) + "."
        (missing if all(h.startswith("not placed") for h in hows) else used).append(line)
    return used, missing


TRIM_MIN_S = 1.0       # an episode is trimmed to the room left under the cap only when at least this much is left


def episode_row(it: dict, ctx: dict, secs: float) -> dict:
    """An accepted episode's line in the conversion report."""
    return {"name": it["name"], "episode_id": ctx["episode_id"], "seconds": round(secs, 2),
            "cameras": {v: c.get("name") for v, c in ctx["cameras"].items()},
            "state_kind": ctx["state_kind"], "state_note": ctx.get("state_note"),
            "instruction": ctx.get("instruction"), "fps": stored_fps(ctx),
            "unsplit": bool(ctx.get("unsplit")), "packaging": ctx.get("packaging")}


def measure_contacts(out: Path, ids: list[str]) -> int:
    """Each episode's contacts (label/contacts.py), found with the upload's signal scales and written as
    context["contacts"], so the labeller, the checks and the board read one list. Returns how many were found."""
    total = 0
    for i in ids:
        if not (Path(out) / i / "signals.npz").exists():
            continue
        found, said = _finish_episode(str(out), (i, None, {}, True))
        if said:
            print(said, file=sys.stderr)
        total += found
    return total


DEPTH_RANGE_FRAMES = 6        # depth frames per episode read to measure a camera's range across the upload


def measure_depth_ranges(out: Path, ids: list[str]) -> dict:
    """For each camera whose depth has no stated unit, the range of its readings across every episode of the upload (the
    2nd to 98th percentile, label/depth.scale_range), written as "range" into each episode's depth.json, so a shade of
    grey is the same reading in every episode (label/depth.py). Metric depth needs none: it has one fixed scale."""
    from label import depth as dp
    from label import episode as me
    frames, where = {}, {}
    for i in ids:
        d = Path(out) / i
        if not (d / "depth.json").exists():
            continue
        try:
            ep = me.load(d)
        except Exception:  # noqa: BLE001, S112 - named when it is labelled; the range is read from the others
            continue
        streams = {**(ep.get("depth") or {}), **(ep.get('additional_depth') or {})}
        for v, e in streams.items():
            if e.get("scale_m") and e.get("kind") != "disparity":
                continue
            key = ((ep['sources'].get(v) or {}).get('camera_key') or e.get('source') or v)
            n = int(ep["sources"][me.anchor(ep)]["n_frames"])
            ks = sorted({int(x) for x in np.linspace(0, max(n - 1, 0), DEPTH_RANGE_FRAMES)})
            frames.setdefault(key, []).extend(dp.at_anchor(ep, streams, v, ks).values())
            where.setdefault(key, []).append((d, v))
    ranges = {}
    for key, fs in frames.items():
        r = dp.scale_range(fs)
        if r is None:
            continue
        ranges[key] = [round(r[0], 6), round(r[1], 6)]
        for d, v in where[key]:
            dj = json.loads((d / "depth.json").read_text())
            dj[v]["range"] = ranges[key]
            dj[v]["range_note"] = f"measured across the {len(where[key])} episodes of this upload"
            (d / "depth.json").write_text(json.dumps(dj, indent=1))
    return ranges


SIGNAL_SCALE_ROWS = 200_000   # rows per signal read across the upload to measure its rest and swing


def measure_signal_scales(out: Path, ids: list[str]) -> dict:
    """For each signal (by name), its resting level per value and its typical swing measured across every episode of the
    upload (label/signals.py), written into each episode's context.json signal entry as "rest" and "swing", so the
    activity of a glove's pressure, and the colour of its map on the board, mean the same raw distance from rest in
    every episode: a light touch in one episode never looks like a hard grip in another."""
    rows, where = {}, {}
    for i in ids:
        d = Path(out) / i
        p = d / "context.json"
        if not (d / "signals.npz").exists() or not p.exists():
            continue
        ctx = json.loads(p.read_text())
        with np.load(d / "signals.npz") as z:
            for s in ctx.get("signals") or []:
                # a wide signal is summarised in the prompt, and a rest per value of thousands is not one to show
                if s["key"] in z.files and int(s.get("dims") or 0) <= SIGNAL_MAX_VALUES:
                    rows.setdefault(s["name"], []).append(np.asarray(z[s["key"]], dtype=np.float64))
                    where.setdefault(s["name"], []).append(d)
    scales = _signal_scales(rows)
    for name, sc in scales.items():
        for d in set(where[name]):
            p = d / "context.json"
            ctx = json.loads(p.read_text())
            for s in ctx.get("signals") or []:
                if s["name"] == name:
                    s.update(rest=sc["rest"], swing=sc["swing"], scale_note=f"measured across the {sc['episodes']} "
                                                                             "episodes of this upload")
            write_atomic(p, ctx, indent=1, default=str)
    return scales


def _signal_scales(rows: dict) -> dict:
    """{signal name: {"rest", "swing", "episodes"}} from {name: [each episode's rows]} (measure_signal_scales)."""
    from label import signals as sg
    scales = {}
    for name, arrs in rows.items():
        if len({a.shape[1] for a in arrs}) != 1:
            continue                       # one name with different widths in different episodes: no shared scale
        a = np.concatenate(arrs)
        if len(a) > SIGNAL_SCALE_ROWS:
            a = a[:: int(np.ceil(len(a) / SIGNAL_SCALE_ROWS))]
        # which end is rest is read from where each episode starts and ends, never from the episodes joined
        rest = sg.resting_level(a, ends=sg.recording_ends(arrs))
        _, swing = sg._distance(a, rest)
        scales[name] = {"rest": [round(float(x), 6) for x in rest], "swing": round(float(swing), 6),
                        "episodes": len(arrs)}
    return scales


def measure_gripper_range(out: Path, ids: list[str]) -> list | None:
    """The gripper's full range [shut, open] in the upload's own unit, measured across all its episodes (the 0.5th
    to 99.5th percentile of every gripper reading, so a stray sample does not stretch it), written as
    "gripper_range" into each episode with recorded state whose reader did not declare one. The still-span test
    (label/state.py) takes 1% of it as the gripper's tolerance, so a gripper recorded 0 to 100 or in metres is judged
    as one recorded 0 to 1 is. One episode's own range would not do: a gripper that never moves in it has a range of
    only its noise. Returns the range, or None when no episode has state."""
    eps = [out / i for i in ids if (out / i / "state.npz").exists()]
    ctxs = {d: json.loads((d / "context.json").read_text()) for d in eps}
    todo = [d for d, c in ctxs.items() if c.get("state_kind") in ("joints", "ee_pose") and "gripper_range" not in c]
    if not todo:
        return None
    vals = []
    for d in todo:
        with np.load(d / "state.npz") as z:
            st = z["state"]
        width = state_arm_width(ctxs[d])
        if st.ndim == 2 and st.shape[1] % width == 0:
            vals.append(np.asarray(st[:, width - 1::width], dtype=np.float64).ravel())
    rng = _gripper_range(vals)
    if rng is None:
        return None
    for d in todo:
        c = ctxs[d]
        c["gripper_range"] = rng
        c["gripper_range_note"] = f"measured across the {len(todo)} episodes of this upload"
        write_atomic(d / "context.json", c, indent=1, default=str)
    return rng


def _gripper_range(vals: list) -> list | None:
    """[shut, open] from each episode's gripper readings (measure_gripper_range), or None when there are none."""
    if not vals:
        return None
    v = np.concatenate(vals)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return [round(float(np.percentile(v, 0.5)), 6), round(float(np.percentile(v, 99.5)), 6)]


# ---------------------------------------------------------------- convert's per-episode file work, on worker processes
#
# Past its reads, convert writes each episode's context.json and reads every episode's files again to measure ranges
# across the upload (_measure_across). On a network volume each file opened costs milliseconds, and context.json is
# written as indented JSON, which Python encodes without its C encoder, so done one episode at a time this was about
# 0.14s an episode: 3.4h for an upload of 87k episodes. Each of these steps reads or writes one episode's files only, so
# they run on PARALLEL workers (forked processes) while the loop goes on in order, and every file still ends with the
# bytes the one-at-a-time code wrote: a write is queued with a copy of the context taken when it is asked for, a later
# step that reads the file waits for it (_EpisodeWork.wait), and the measures collect their results in episode order.

CONVERT_WORKERS: int | None = None    # worker processes; None: ARGUS_CONVERT_WORKERS, else the CPUs this process may use
PARALLEL_FROM = 64                    # an upload of fewer episodes does this work in its own process
QUEUED_WRITES = 512                   # context writes queued at once, beyond which the loop waits for the oldest


def convert_workers() -> int:
    if CONVERT_WORKERS:
        return int(CONVERT_WORKERS)
    if os.environ.get("ARGUS_CONVERT_WORKERS"):
        return max(1, int(os.environ["ARGUS_CONVERT_WORKERS"]))
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


class _EpisodeWork:
    """Writes and reads of single episodes' files for one convert, on a pool of forked worker processes when the
    upload holds PARALLEL_FROM episodes or more (and the platform forks safely, Linux), in this process otherwise."""

    def __init__(self, episodes: int):
        self.pool, self.pending = None, collections.OrderedDict()
        workers = convert_workers()
        if episodes >= PARALLEL_FROM and workers > 1 and sys.platform.startswith("linux"):
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor
            from label import contacts, episode, signals  # noqa: F401 - imported before the fork, not in each worker
            self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"))
            self.workers = workers

    def write(self, path: Path, ctx: dict) -> None:
        """write_atomic(path, ctx, indent=1, default=str), as ctx is now, after any write of path still queued."""
        self.wait(path)
        if self.pool is None:
            write_atomic(path, ctx, indent=1, default=str)
            return
        import pickle
        try:
            blob = pickle.dumps(ctx, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:  # noqa: BLE001 - a context that does not pickle is written here, as it always was
            write_atomic(path, ctx, indent=1, default=str)
            return
        while len(self.pending) >= QUEUED_WRITES:
            self.pending.popitem(last=False)[1].result()
        self.pending[Path(path)] = self.pool.submit(_write_context, str(path), blob)

    def wait(self, path: Path) -> None:
        """Return once a queued write of path is on disk (raising what it raised)."""
        fut = self.pending.pop(Path(path), None)
        if fut is not None:
            fut.result()

    def drain(self) -> None:
        while self.pending:
            self.pending.popitem(last=False)[1].result()

    def map(self, fn, items: list) -> list:
        """[fn(x) for x in items], in order, on the workers when there are any."""
        if self.pool is None:
            return [fn(x) for x in items]
        return list(self.pool.map(fn, items, chunksize=max(1, min(64, len(items) // (self.workers * 8) or 1))))

    def close(self) -> None:
        if self.pool is not None:
            try:
                self.drain()
            finally:
                self.pool.shutdown(wait=True)
                self.pool = None


def _write_context(path: str, blob: bytes) -> None:
    import pickle
    write_atomic(Path(path), pickle.loads(blob), indent=1, default=str)


def _episode_readings(out: str, i: str) -> dict:
    """What the report and the measures across the upload read of one accepted episode: its context's sensor_files
    (None when it does not read, as sensor_lines skips it), its gripper readings when measure_gripper_range would
    measure it, its signal rows as measure_signal_scales takes them, and whether it has depth.json and signals.npz.
    A context.json that does not read raises where those functions raised."""
    d = Path(out) / i
    p = d / "context.json"
    got = {"sensor_files": None, "gripper_todo": False, "gripper": None, "signals": [],
           "depth": (d / "depth.json").exists(), "contacts": (d / "signals.npz").exists()}
    try:
        ctx, error = json.loads(p.read_text()), None
    except (OSError, ValueError) as e:
        ctx, error = None, e
    if ctx is not None:
        got["sensor_files"] = (ctx.get("source") or {}).get("sensor_files") or {}
    if (d / "state.npz").exists():
        if error is not None:
            raise error
        if ctx.get("state_kind") in ("joints", "ee_pose") and "gripper_range" not in ctx:
            got["gripper_todo"] = True
            with np.load(d / "state.npz") as z:
                st = z["state"]
            width = state_arm_width(ctx)
            if st.ndim == 2 and st.shape[1] % width == 0:
                got["gripper"] = np.asarray(st[:, width - 1::width], dtype=np.float64).ravel()
    if got["contacts"] and p.exists():
        if error is not None:
            raise error
        with np.load(d / "signals.npz") as z:
            for s in ctx.get("signals") or []:
                if s["key"] in z.files and int(s.get("dims") or 0) <= SIGNAL_MAX_VALUES:
                    got["signals"].append((s["name"], np.asarray(z[s["key"]], dtype=np.float64)))
    return got


def _measure_across(out: Path, ids: list[str], readings: list[dict], work: _EpisodeWork) -> None:
    """measure_gripper_range, measure_depth_ranges, measure_signal_scales and measure_contacts over the accepted
    episodes, with the same files as running them one after another: the ranges come from readings (one read of each
    episode, _episode_readings), and each episode's context.json is then written once with all of them
    (_finish_episode), not once per measure and once more per signal."""
    out = Path(out)
    todo = [i for i, r in zip(ids, readings) if r["gripper_todo"]]
    rng = _gripper_range([r["gripper"] for r in readings if r["gripper"] is not None]) if todo else None
    grip = {i: (rng, f"measured across the {len(todo)} episodes of this upload") for i in todo} if rng else {}
    measure_depth_ranges(out, [i for i, r in zip(ids, readings) if r["depth"]])
    rows, where = {}, {}
    for i, r in zip(ids, readings):
        for name, a in r["signals"]:
            rows.setdefault(name, []).append(a)
            where.setdefault(name, []).append(i)
    scales = _signal_scales(rows)
    per = {}
    for name, sc in scales.items():
        for i in set(where[name]):
            per.setdefault(i, {})[name] = sc
    jobs = [(i, grip.get(i), per.get(i, {}), r["contacts"]) for i, r in zip(ids, readings)]
    for _, said in work.map(functools.partial(_finish_episode, str(out)), jobs):
        if said:
            print(said, file=sys.stderr)


def _finish_episode(out: str, job: tuple) -> tuple[int, str | None]:
    """One episode's part of _measure_across: (episode id, (gripper range, its note) or None, {signal name: scale},
    whether to find its contacts). Its context.json is written once, as measure_gripper_range, measure_signal_scales
    and then measure_contacts would leave it. Returns (contacts found, the line measure_contacts prints or None)."""
    from label import contacts as lc
    from label import episode as me
    i, grip, scales, contacts = job
    d = Path(out) / i
    p = d / "context.json"
    ctx = None
    if grip is not None or scales:
        ctx = json.loads(p.read_text())
        if grip is not None:
            ctx["gripper_range"] = grip[0]
            ctx["gripper_range_note"] = grip[1]
        for s in ctx.get("signals") or []:
            sc = scales.get(s["name"])
            if sc is not None:
                s.update(rest=sc["rest"], swing=sc["swing"], scale_note=f"measured across the {sc['episodes']} "
                                                                         "episodes of this upload")
    if not contacts:
        if ctx is not None:
            write_atomic(p, ctx, indent=1, default=str)
        return 0, None
    try:
        # the episode as the file will read once written, so the contacts are found with its scales
        ep = me.load(d, None if ctx is None else json.loads(json.dumps(ctx)))
        sig = ep.get("signals") or {}
        n = len(next(iter(sig.values()))) if sig else 0
        found = lc.find(sig, ep.get("signal_meta") or {}, np.array([me.frame_time(ep, k) for k in range(n)]))
    except Exception as e:  # noqa: BLE001 - one episode whose contacts cannot be measured is named, the rest go on
        said = f"contacts: {i}: {type(e).__name__}: {e}"
        # the episode says its contacts were not measured, so no contact list never reads as no contact. One whose
        # context does not read is reported when it is built (context_unreadable)
        if ctx is None:
            try:
                ctx = json.loads(p.read_text())
            except (OSError, ValueError):
                return 0, said
        add_issue(ctx, "part_unreadable", f"The contacts could not be measured from the recorded signals "
                  f"({type(e).__name__}); the episode keeps its cameras and signals without them.")
        write_atomic(p, ctx, indent=1, default=str)
        return 0, said
    if ctx is None:
        ctx = json.loads(p.read_text())
    ctx["contacts"] = found
    write_atomic(p, ctx, indent=1, default=str)
    return len(found), None
