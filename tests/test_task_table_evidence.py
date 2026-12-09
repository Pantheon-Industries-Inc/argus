"""A LeRobot v2 task table opens an evidence inspection only for an episode whose own task row conflicts.

Every episode of fractal, DROID and bridge was inspected, and so labelled alone, because the reader kept
meta/tasks.jsonl whole and never marked a row of it represented; those tables also carry one empty task row each."""
import json

import numpy as np

from prepare import formats as f
from test_formats import _lerobot


def _prepared(tmp_path, tasks, own):
    root = tmp_path / 'source'
    _lerobot(root, {e: {'task_index': np.full(30, t)} for e, t in own.items()})
    path = root / 'meta/info.json'
    info = json.loads(path.read_text())
    info['features'].pop('observation.state')
    path.write_text(json.dumps(info))
    (root / 'meta/tasks.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in tasks))
    out = tmp_path / 'prepared'
    report = f.convert(root, 'teleop_arms', out, 'rgb', 900)
    return {e['episode_id']: json.loads((out / e['episode_id'] / 'context.json').read_text()) for e in report['episodes']}


def test_a_task_table_opens_an_inspection_only_for_an_episode_whose_own_row_conflicts(tmp_path):
    """DROID's row 0 and fractal's row 577 are empty: an episode pointing to one has nothing to inspect. Two rows that
    give one index different tasks are a real conflict, and only the episode pointing to it is inspected."""
    from label.source_eligibility import needs_extra_evidence
    tasks = [{'task_index': 0, 'task': 'pick the apple'}, {'task_index': 1, 'task': ''},
             {'task_index': 2, 'task': 'close the drawer'}, {'task_index': 3, 'task': 'open the drawer'},
             {'task_index': 3, 'task': 'wipe the table'}]
    ctx = _prepared(tmp_path, tasks, {0: 0, 1: 1, 2: 2, 3: 3})
    by_task = {c['episode_index']: c for c in ctx.values()}
    assert len(by_task) == 4
    # the table is kept whole for every episode, with the empty row in it
    for c in by_task.values():
        table = next(v for k, v in c['recorded_metadata'].items() if k.endswith('tasks.jsonl'))
        assert table[1] == {'task_index': 1, 'task': ''}
    assert [needs_extra_evidence(by_task[e]) for e in range(4)] == [False, False, False, True]


def test_a_clean_task_table_opens_no_inspection(tmp_path):
    from label.source_eligibility import needs_extra_evidence
    tasks = [{'task_index': i, 'task': t} for i, t in enumerate(['pick', 'place', 'stack'])]
    ctx = _prepared(tmp_path, tasks, {0: 2})
    assert [needs_extra_evidence(c) for c in ctx.values()] == [False]


def test_a_dry_run_record_says_which_episodes_join_a_grouped_request(tmp_path):
    """The data site counts a job's requests from the dry run before it spends (its quote check): an episode whose own
    task row conflicts is labelled alone, the others (an empty row included) can join a group."""
    from label import harness
    tasks = [{'task_index': 0, 'task': 'pick the apple'}, {'task_index': 1, 'task': ''},
             {'task_index': 2, 'task': 'open the drawer'}, {'task_index': 2, 'task': 'wipe the table'}]
    ctx = _prepared(tmp_path, tasks, {0: 0, 1: 1, 2: 2})
    out = tmp_path / 'prepared'
    alone = {}
    for name, c in ctx.items():
        saved = harness.label_episode(out / name, tmp_path / f'{name}.json', api_key='dry-run', timeout=60, dry_run=True,
                                      model='openai/gpt-6.1-sol', reasoning='high', max_tokens=2000)
        alone[c['episode_index']] = saved['group_alone']
    assert alone[0] is None and alone[1] is None
    assert alone[2] == 'its sensor evidence is inspected'
