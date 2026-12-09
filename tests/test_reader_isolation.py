"""A native read that never returns, or that kills its process, costs that read alone.

Each episode is read in a child process (prepare.isolation). A child that stops making progress is stopped, and one
that dies is reported, so neither can hang or crash the upload or the server that prepares it.
"""
import os
import signal
import time

import pytest

from prepare.isolation import ReaderStopped, cameras_only, run_isolated


@pytest.fixture(autouse=True)
def _in_a_child_process(_uploads_read_in_this_process, monkeypatch):
    monkeypatch.setenv('ARGUS_READER_ISOLATION', '1')        # these tests are of the child process itself


def doubles(value):
    return value * 2, os.getpid()


def raises():
    raise ValueError('the recording names no camera')


def never_returns():
    time.sleep(3600)


def crashes():
    os.kill(os.getpid(), signal.SIGSEGV)


def reports_mode():
    return cameras_only()


def writes_slowly(folder, seconds):
    from pathlib import Path
    target = Path(folder) / 'episode' / 'video.bin'
    target.parent.mkdir(parents=True)
    with target.open('wb') as stream:
        for _ in range(int(seconds * 4)):
            stream.write(b'x' * 64)
            stream.flush()
            time.sleep(.25)
    return 'done'


def test_a_result_comes_back_from_another_process():
    value, pid = run_isolated(doubles, 21)
    assert value == 42 and pid != os.getpid()


def test_an_error_comes_back_with_its_type():
    with pytest.raises(ValueError, match='names no camera'):
        run_isolated(raises)


def test_a_read_that_never_returns_is_stopped():
    start = time.monotonic()
    with pytest.raises(ReaderStopped, match='stopped responding'):
        run_isolated(never_returns, stall_s=1.5)
    assert time.monotonic() - start < 30


def test_a_reader_that_crashes_its_process_is_reported():
    with pytest.raises(ReaderStopped, match='signal'):
        run_isolated(crashes)


def test_output_written_by_the_child_counts_as_progress(tmp_path):
    assert run_isolated(writes_slowly, str(tmp_path), 3, watch=tmp_path, stall_s=1.5) == 'done'


def records_pid_and_never_returns(path):
    from pathlib import Path
    Path(path).write_text(str(os.getpid()))
    time.sleep(3600)


def test_a_killed_parent_never_leaves_its_reader_running(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    pid_file = tmp_path / 'child.pid'
    script = ('import sys; sys.path[:0] = sys.argv[1:3]; from prepare.isolation import run_isolated; '
              'from test_reader_isolation import records_pid_and_never_returns as f; run_isolated(f, sys.argv[3])')
    parent = subprocess.Popen([sys.executable, '-c', script, str(Path(__file__).parents[1]),
                               str(Path(__file__).parent), str(pid_file)])
    deadline = time.monotonic() + 30
    while not pid_file.exists() and time.monotonic() < deadline:
        time.sleep(.1)
    child = int(pid_file.read_text())
    parent.kill()
    parent.wait()
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return
        time.sleep(.2)
    os.kill(child, signal.SIGKILL)
    pytest.fail('the reader outlived its killed parent')


def test_the_second_attempt_reads_cameras_only():
    assert run_isolated(reports_mode) is False
    assert run_isolated(reports_mode, mode='cameras') is True


def test_an_hdf5_attribute_read_that_never_returns_costs_the_parts_not_the_camera(tmp_path, monkeypatch):
    # Corpus mutant n0145, seed 5145: metadata bytes flipped so that reading one attribute in HDF5's C library
    # never returns. The whole upload hung; now the episode is read again with its cameras alone.
    import gzip
    import json
    from pathlib import Path
    from prepare import formats, isolation
    monkeypatch.setattr(isolation, 'READER_STALL_S', 4)
    monkeypatch.setenv('ARGUS_READER_ISOLATION', '1')
    upload = tmp_path / 'upload'
    upload.mkdir()
    (upload / 'episode_1.hdf5').write_bytes(gzip.decompress(
        (Path(__file__).parent / 'fixtures' / 'hdf_attribute_read_hangs.h5.gz').read_bytes()))
    report = formats.convert(upload, 'teleop_arms', tmp_path / 'out', 'hang', 900)
    assert len(report['episodes']) == 1 and not report['failed'], report
    ctx = json.loads((tmp_path / 'out' / report['episodes'][0]['episode_id'] / 'context.json').read_text())
    assert ctx['cameras']
    assert any(i['kind'] == 'part_unreadable' and 'cameras alone' in i['what'] for i in ctx['reader_issues'])


def _anon_mb() -> float:
    with open('/proc/self/status') as status:
        for line in status:
            if line.startswith('RssAnon:'):
                return int(line.split()[1]) / 1024
    raise AssertionError('no RssAnon in /proc/self/status')


@pytest.mark.skipif(not os.path.exists('/proc/self/status'), reason='reads the memory of this process from /proc')
def test_reading_episodes_in_child_processes_keeps_the_parent_memory_flat(tmp_path, monkeypatch):
    # lerobot/berkeley_autolab_ur5 (1000 rows in meta/episodes) grew the converting process by about 24MB per episode:
    # every child reader passed back the item it was given, the dataset's root (every metadata row) included, and each
    # episode's item kept its own copy. Here a root of a few MB grew the parent by that much per episode read; the
    # reads after the first now leave it within a few MB.
    import json
    import av
    import numpy as np
    import pandas as pd
    from prepare import formats
    monkeypatch.setenv('ARGUS_READER_ISOLATION', '1')
    camera, fps, frames, rows = 'observation.images.image', 30, 15, 400
    upload = tmp_path / 'upload'
    (upload / 'meta' / 'episodes' / 'chunk-000').mkdir(parents=True)
    (upload / 'meta' / 'info.json').write_text(json.dumps({'codebase_version': 'v3.0', 'fps': fps, 'features': {
        camera: {'dtype': 'video', 'shape': [36, 64, 3]}, 'observation.state': {'dtype': 'float32', 'shape': [3]}}}))
    video = upload / 'videos' / camera / 'chunk-000' / 'file-000.mp4'
    video.parent.mkdir(parents=True)
    with av.open(str(video), 'w') as container:
        stream = container.add_stream('mpeg4', rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 36, 'yuv420p'
        picture = np.zeros((36, 64, 3), np.uint8)
        for k in range(rows * frames):
            frame = av.VideoFrame.from_ndarray(picture, format='rgb24')
            frame.pts = k
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    # the per-episode statistics columns of a LeRobot v3 episode list, as ur5's carry
    stats = {f'stats/feature_{k}/{name}': [np.full(6, k, np.float64)] * rows
             for k in range(20) for name in ('min', 'max', 'mean', 'std', 'count')}
    pd.DataFrame({'episode_index': range(rows), 'length': [frames] * rows, 'tasks': [['pick']] * rows,
                  f'videos/{camera}/chunk_index': [0] * rows, f'videos/{camera}/file_index': [0] * rows,
                  f'videos/{camera}/from_timestamp': [k * frames / fps for k in range(rows)],
                  f'videos/{camera}/to_timestamp': [(k + 1) * frames / fps for k in range(rows)], **stats}
                 ).to_parquet(upload / 'meta' / 'episodes' / 'chunk-000' / 'file-000.parquet')
    read, after = formats.read_episode, []

    def measured(*args, **kwargs):
        ctx = read(*args, **kwargs)
        after.append(_anon_mb())
        return ctx
    monkeypatch.setattr(formats, 'read_episode', measured)
    report = formats.convert(upload, 'teleop_arms', tmp_path / 'out', 'memory', 5.5)
    assert len(report['episodes']) >= 8 and not report['failed'], report
    grown = after[-1] - after[0]
    assert grown < 15, f'the converting process grew {grown:.0f}MB over {len(after) - 1} episodes: {after}'
