"""episode_metadata keeps parquet rows in arrow (annotations.RowTable) and builds each claim when its owner is read.
A full plan of lerobot/droid_1.0.1 (95k episodes in seven meta/episodes tables of 331 columns) held every row as Python
objects, about 157KB an episode, and went past 21GB. The claims built from arrow must equal the ones pandas gave."""
import datetime
import decimal
import json
import pickle

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from prepare import annotations
from prepare import formats as f


def _same(a, b):
    """Equal, with a null read as NaN equal to itself."""
    dump = lambda x: json.dumps(x, sort_keys=True, default=repr)
    return dump(a) == dump(b)


def _owned_as_before(meta):
    """episode_metadata as it was before RowTable: every row of every table read whole by pandas."""
    meta = annotations.Path(meta)
    owned, unassigned = {}, []
    paths = set(meta.glob('*.jsonl')) | set(meta.glob('*.parquet')) | set((meta / 'episodes').rglob('*.parquet'))
    for path in sorted(paths):
        try:
            rows = (annotations._jsonl_rows(path, f.read_jsonl, unassigned) if path.suffix == '.jsonl'
                    else annotations._parquet_rows(path))
        except Exception as error:  # noqa: BLE001
            unassigned.append({'source': str(path), 'why': f'metadata table read failed ({error})'})
            continue
        catalog = annotations._episode_catalog(path, meta) or f.names_annotation(path.name)
        for number, row in rows:
            if 'episode_index' not in row and not catalog:
                continue
            claim = {'source': str(path), 'row': number, 'fields': annotations.metadata_value(row)}
            try:
                owner = f.recorded_index(row.get('episode_index'))
            except (TypeError, ValueError) as error:
                unassigned.append({**claim, 'why': f'{error}; no episode owner can be established'})
                continue
            owned.setdefault(owner, {}).setdefault(str(path), []).append(claim)
    unassigned.sort(key=lambda x: (x["source"], x.get("row", x.get("line", 1) - 1)))
    return owned, unassigned


def _awkward_table(n=40):
    """Cells whose pandas form depends on the whole column: integers with a null somewhere read as float, a bool
    column with a null reads as object; plus lists, nested lists, bytes, times, decimals and dictionary text."""
    ints = list(range(n))
    with_null = [None if i == 7 else i * 3 for i in range(n)]
    return pa.table({
        'episode_index': ints,
        'length': with_null,
        'flag': [None if i == 3 else bool(i % 2) for i in range(n)],
        'tasks': [[f'task {i}', 'shared'] for i in range(n)],
        'stats/observation.state/min': [[float(-i), -1.5, 0.0] for i in range(n)],
        'stats/observation.state/max': [[float(i), 99.5, 100.0] for i in range(n)],
        'stats/observation.images.cam/mean': [[[[0.5]], [[0.25]], [[0.125]]] for _ in range(n)],
        'blob': [bytes([i % 256, 1, 2]) for i in range(n)],
        'when': pa.array([datetime.datetime(2026, 1, 1) + datetime.timedelta(seconds=i) for i in range(n)],
                         pa.timestamp('us')),
        'price': pa.array([decimal.Decimal(f'{i}.25') for i in range(n)], pa.decimal128(10, 2)),
        'place': pa.array([f'lab {i % 3}' for i in range(n)]).dictionary_encode(),
    })


def _meta(tmp_path, tables):
    meta = tmp_path / 'meta'
    (meta / 'episodes' / 'chunk-000').mkdir(parents=True)
    for name, table in tables.items():
        pq.write_table(table, meta / name)
    return meta


@pytest.mark.parametrize('limit', [1 << 20, 0])
def test_claims_built_from_arrow_equal_the_ones_pandas_gave_from_the_whole_table(tmp_path, monkeypatch, limit):
    # limit 0 keeps every table in a memory-mapped arrow copy, as a DROID-sized one is
    monkeypatch.setattr(annotations, 'LAZY_TABLE_BYTES', limit, raising=False)
    monkeypatch.setenv('ARGUS_METADATA_CACHE', str(tmp_path / 'cache'))
    named = pd.DataFrame({'note': ['a', 'b', 'c']}, index=pd.RangeIndex(5, 8, name='episode_index'))
    bad = pa.table({'episode_index': [1, -4, None], 'note': ['x', 'y', 'z']})
    meta = _meta(tmp_path, {'episodes/chunk-000/file-000.parquet': _awkward_table(),
                            'episodes/chunk-000/file-001.parquet': bad,
                            'notes.parquet': pa.Table.from_pandas(named),
                            'other.parquet': pa.table({'x': [1, 2]})})
    (meta / 'episodes_stats.jsonl').write_text('{"episode_index": 2, "stats": {"action": {"min": [1]}}}\nnot json\n')
    owned, unassigned = annotations.episode_metadata(meta, f.read_jsonl)
    want, want_unassigned = _owned_as_before(meta)
    assert isinstance(owned, annotations.EpisodeMetadata)
    assert list(owned) == list(want) and _same({k: owned[k] for k in owned}, want)
    assert _same(unassigned, want_unassigned) and len(unassigned) == 3  # -4, the null owner, the line not JSON
    assert owned[0][str(meta / 'episodes/chunk-000/file-000.parquet')][0]['fields']['length'] == 0.0  # float, as before
    # an episode's reader gets the mapping pickled: the copy comes back, or is made again where it is missing
    again = pickle.loads(pickle.dumps(owned))
    for copy in (tmp_path / 'cache').glob('*.arrow'):
        copy.unlink()
    assert _same({k: again[k] for k in again}, want)


def test_planning_holds_and_pickles_episode_rows_as_arrow_not_python(tmp_path, monkeypatch):
    # 2,000 episodes with 300 statistics columns, as DROID's tables have: as Python claims they pickled to about 100MB,
    # and every episode's reader received that pickle
    monkeypatch.setenv('ARGUS_METADATA_CACHE', str(tmp_path / 'cache'))
    n = 2000
    cols = {'episode_index': list(range(n)), 'length': [100] * n}
    for k in range(300):
        cols[f'stats/feature{k}/mean'] = [[0.5, 0.25, 0.125]] * n
    meta = _meta(tmp_path, {'episodes/chunk-000/file-000.parquet': pa.table(cols)})
    owned, _ = annotations.episode_metadata(meta, f.read_jsonl)
    assert len(owned) == n
    assert len(pickle.dumps(owned)) < 1_000_000
    assert owned[1999][str(meta / 'episodes/chunk-000/file-000.parquet')][0]['fields']['stats/feature299/mean'] == \
        [0.5, 0.25, 0.125]


def test_recorded_extremes_read_from_columns_equal_the_ones_read_from_claims(tmp_path, monkeypatch):
    monkeypatch.setattr(annotations, 'LAZY_TABLE_BYTES', 0, raising=False)
    monkeypatch.setenv('ARGUS_METADATA_CACHE', str(tmp_path / 'cache'))
    meta = _meta(tmp_path, {'episodes/chunk-000/file-000.parquet': _awkward_table()})
    (meta / 'episodes_stats.jsonl').write_text(
        '{"episode_index": 2, "stats": {"observation.state": {"min": [1, 2, 3], "max": [4, 5, 6]}}}\n')
    owned, _ = annotations.episode_metadata(meta, f.read_jsonl)
    want, _ = _owned_as_before(meta)
    for feature in ('observation.state', 'action'):
        got = f.lerobot_recorded_extremes({'episode_metadata': owned}, feature)
        before = f.lerobot_recorded_extremes({'episode_metadata': want}, feature)
        assert len(got) == len(before) and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(got, before))
    assert len(f.lerobot_recorded_extremes({'episode_metadata': owned}, 'observation.state')) == 2 * 40 + 2


def test_recorded_extremes_are_read_only_when_a_motor_range_is_decided():
    calls = []

    def extremes():
        calls.append(1)
        return []
    state = np.zeros((10, 2))
    # joints that no motor-range reading applies to never read every episode's extremes
    f.lerobot_motor_range(state, ['x', 'y'], None, None, 'teleop_arms', extremes=extremes, action_extremes=extremes)
    assert calls == []
