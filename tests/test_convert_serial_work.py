"""convert's work past its reads stays a bounded amount per episode, and doing it once per episode, on worker processes,
leaves the same files as doing it step by step.

On an upload of 87k episodes this work was the slow part of a conversion whose reads are spread over many machines:
the episodes folder was listed once per episode, an episode's notes looked for in folders listed again for every
episode, and each episode's context.json written once per step and once per signal. These tests count that work on a
real LeRobot upload, with its reads replayed from a first conversion as the upload pipeline replays them."""
import filecmp
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prepare import formats
from test_ingestion_v5 import encoded_video
from test_prepare import joint_names

EPISODES = 12


def lerobot_upload(root: Path, episodes: int = EPISODES, length: int = 4, fps: int = 10) -> None:
    """A LeRobot v3 upload: one camera, arm state and a three-value force signal per frame, a task per episode."""
    cam, force = 'observation.images.front', 'observation.force'
    info = {'codebase_version': 'v3.0', 'fps': fps, 'features': {
        cam: {'dtype': 'video', 'shape': [72, 96, 3]},
        'observation.state': {'dtype': 'float32', 'shape': [7], 'names': joint_names((None,))},
        force: {'dtype': 'float32', 'shape': [3], 'names': ['fx', 'fy', 'fz']}}}
    (root / 'meta').mkdir(parents=True)
    (root / 'meta/info.json').write_text(json.dumps(info))
    encoded_video(root / 'videos' / cam / 'chunk-000/file-000.mp4', length * episodes + 2, fps)
    rows, values = [], []
    rng = np.random.default_rng(7)
    for index in range(episodes):
        rows.append({'episode_index': index, 'length': length, 'tasks': [f'stack cup {index % 3}'],
                     'data/chunk_index': 0, 'data/file_index': 0,
                     'dataset_from_index': index * length, 'dataset_to_index': (index + 1) * length,
                     f'videos/{cam}/chunk_index': 0, f'videos/{cam}/file_index': 0,
                     f'videos/{cam}/from_timestamp': index * length / fps,
                     f'videos/{cam}/to_timestamp': (index + 1) * length / fps})
        for local in range(length):
            values.append({'episode_index': index, 'frame_index': local, 'timestamp': local / fps,
                           'observation.state': [float(local), 0., 0., 0., 0., 0., float(rng.uniform(0, 80))],
                           force: [float(x) for x in rng.normal(0, 1, 3)]})
    (root / 'meta/episodes/chunk-000').mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(root / 'meta/episodes/chunk-000/file-000.parquet')
    (root / 'data/chunk-000').mkdir(parents=True)
    pd.DataFrame(values).to_parquet(root / 'data/chunk-000/file-000.parquet')


@pytest.fixture
def replayed(tmp_path, monkeypatch):
    """(upload, first conversion's folder, a replay of its reads): read_episode replaced by a copy of what the first
    conversion read, so a convert does only the work past its reads, as the upload pipeline's adopt pass does."""
    up, first = tmp_path / 'up', tmp_path / 'first'
    lerobot_upload(up)
    reads = {}
    real = formats.read_episode

    def keep(it, rig, out, dataset, scope):
        ctx = real(it, rig, out, dataset, scope)
        reads[it['name']] = (ctx, shutil.copytree(out / ctx['episode_id'], tmp_path / 'reads' / ctx['episode_id']))
        return ctx

    monkeypatch.setattr(formats, 'read_episode', keep)
    report = formats.convert(up, 'teleop_arms', first, 'serial work', 1e9)
    assert len(report['episodes']) == EPISODES and not report['failed'], report

    def replay(it, rig, out, dataset, scope):
        ctx, folder = reads[it['name']]
        shutil.copytree(folder, out / ctx['episode_id'])
        return json.loads(json.dumps(ctx, default=str))

    monkeypatch.setattr(formats, 'read_episode', replay)
    return up, first


def same_tree(a: Path, b: Path) -> None:
    names = sorted(str(p.relative_to(a)) for p in a.rglob('*'))
    assert names == sorted(str(p.relative_to(b)) for p in b.rglob('*'))
    for name in names:
        if (a / name).is_file():
            assert filecmp.cmp(a / name, b / name, shallow=False), name


def test_work_past_the_reads_is_bounded_per_episode(replayed, tmp_path, monkeypatch):
    """The episodes folder is listed a fixed number of times, not once per episode, and so is each upload folder;
    and an episode's context.json is written at most twice (once with its notes, once with the measures across the
    upload), where it was written once per step and once more per signal."""
    up, _ = replayed
    out = tmp_path / 'out'
    monkeypatch.setattr(formats, 'PARALLEL_FROM', 10 ** 9, raising=False)   # counted in this process
    listed, writes = [], []
    real_listdir, real_iterdir, real_write = os.listdir, Path.iterdir, formats.write_atomic

    def listdir(path='.'):
        listed.append(Path(path))
        return real_listdir(path)

    def iterdir(self):
        listed.append(Path(self))
        return real_iterdir(self)

    def write(path, *args, **kwargs):
        writes.append(Path(path))
        return real_write(path, *args, **kwargs)

    monkeypatch.setattr(formats.os, 'listdir', listdir)
    monkeypatch.setattr(Path, 'iterdir', iterdir)
    monkeypatch.setattr(formats, 'write_atomic', write)
    report = formats.convert(up, 'teleop_arms', out, 'serial work', 1e9)
    assert len(report['episodes']) == EPISODES
    ctxs = [json.loads((out / e['episode_id'] / 'context.json').read_text()) for e in report['episodes']]
    # the steps this counts all ran: notes added, gripper range, the force signal's scale and the contacts measured
    assert all(c.get('gripper_range') and 'contacts' in c for c in ctxs)
    assert all(any('swing' in s for s in c['signals']) for c in ctxs)
    assert sum(p == out for p in listed) <= 2, sum(p == out for p in listed)
    upload_listings = [p for p in listed if up in p.parents or p == up]
    per_folder = {p: upload_listings.count(p) for p in upload_listings}
    assert max(per_folder.values()) <= 5 < EPISODES, per_folder      # a fixed number of passes, not one per episode
    per_episode = {}
    for p in writes:
        if p.name == 'context.json':
            per_episode[p.parent.name] = per_episode.get(p.parent.name, 0) + 1
    assert max(per_episode.values()) <= 2, per_episode


@pytest.mark.skipif(not os.sys.platform.startswith('linux'), reason='worker processes are forked on Linux only')
def test_worker_processes_leave_the_files_the_steps_leave_one_by_one(replayed, tmp_path, monkeypatch):
    """The same upload converted with its per-episode work on worker processes, and in this process, leaves the same
    bytes; and the measures across the upload, done in one write per episode, leave what the four measures leave run
    one after another on the same episodes."""
    up, _ = replayed
    before = tmp_path / 'before_measures'
    real_measure = formats._measure_across

    def snapshot(out, ids, readings, work):
        if not before.exists():
            shutil.copytree(out, before)
        return real_measure(out, ids, readings, work)

    monkeypatch.setattr(formats, '_measure_across', snapshot)
    monkeypatch.setattr(formats, 'PARALLEL_FROM', 10 ** 9)
    inline = formats.convert(up, 'teleop_arms', tmp_path / 'inline', 'serial work', 1e9)
    monkeypatch.setattr(formats, 'PARALLEL_FROM', 2)
    monkeypatch.setattr(formats, 'CONVERT_WORKERS', 3)
    pools, real_init = [], formats._EpisodeWork.__init__

    def init(self, episodes):
        real_init(self, episodes)
        pools.append(self.pool)

    monkeypatch.setattr(formats._EpisodeWork, '__init__', init)
    pooled = formats.convert(up, 'teleop_arms', tmp_path / 'pooled', 'serial work', 1e9)
    assert pools and all(p is not None for p in pools)
    assert json.dumps(inline, default=str) == json.dumps(pooled, default=str)
    same_tree(tmp_path / 'inline', tmp_path / 'pooled')
    ids = [e['episode_id'] for e in inline['episodes']]
    formats.measure_gripper_range(before, ids)
    formats.measure_depth_ranges(before, ids)
    formats.measure_signal_scales(before, ids)
    formats.measure_contacts(before, ids)
    same_tree(before, tmp_path / 'inline')
