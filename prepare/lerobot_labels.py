"""Recorded LeRobot task tables and publisher claims keep their original field ownership."""
from copy import deepcopy
from pathlib import Path

from prepare.annotations import index_tables, original
from prepare.frame_rate import declared_fps, episode_fps


TABLE_COLUMNS = {'tasks': 'task_index', 'subtasks': 'low_level_task_index',
                 'human_subtasks': 'human_role_subtask_index'}
PUBLISHER_COLUMNS = frozenset({'is_error_segment', 'is_intervention_segment', 'is_high_jerk_segment'})
PUBLISHER_FIELDS = PUBLISHER_COLUMNS | {'task_status'}


def publisher_columns(columns):
    """Exact recorded QC flag columns belong to publisher claims, outside numeric judgment signals."""
    return {column for column in columns if column in PUBLISHER_COLUMNS}


def scoped_index_tables(meta, columns, read_jsonl):
    """Named format tables retain their task_index key while binding to their recorded frame column."""
    columns = list(columns)
    tables = index_tables(meta, list(dict.fromkeys(columns + ['task_index'])), read_jsonl)
    out = {}
    for (column, path), table in tables.items():
        owner = TABLE_COLUMNS.get(Path(path).stem)
        if column == 'task_index' and owner is not None:
            if owner not in columns:
                continue
            if owner != column and (owner, path) in tables:
                continue
            table = deepcopy(table)
            for record in table['labels'].values():
                for claim in record['claims']:
                    claim['table_key'] = 'task_index'
            out[(owner, path)] = table
        elif column is None or column in columns:
            out[(column, path)] = table
    return out


def _judgment_notes(value, *, annotation_spans=False):
    if isinstance(value, dict):
        projected = {key: _judgment_notes(cell, annotation_spans=annotation_spans or key == 'recorded annotation spans')
                     for key, cell in value.items() if key not in PUBLISHER_FIELDS}
        notes = projected.get('notes')
        if annotation_spans and isinstance(notes, dict) and isinstance(projected.get('label'), str) \
                and notes.get('task') == projected['label']:
            notes.pop('task')
            if not notes:
                projected.pop('notes')
        return projected
    if isinstance(value, list):
        return [_judgment_notes(cell, annotation_spans=annotation_spans) for cell in value]
    return value


def _flag_spans(values, fps):
    result, start = [], None
    for row, value in enumerate(list(values) + [False]):
        if value and start is None:
            start = row
        elif not value and start is not None:
            result.append([round(start / fps, 2), round(row / fps, 2)])
            start = None
    return result


def own_indices(df, column):
    """The table indices this episode's frames point to through column, or None when that cannot be read: the
    column is absent or a cell is not an index."""
    from prepare.formats import recorded_index
    if df is None or column not in df:
        return None
    try:
        return {recorded_index(original(v)) for v in df[column].to_numpy()}
    except (TypeError, ValueError):
        return None


def episode_rows(rows, column, df):
    """A LeRobot task table as one episode keeps it: the rows its frames point to through column, under their row
    number in the source, and how many rows the source holds. DROID 1.0.1's tasks.jsonl has 49,607 rows, and keeping it
    whole put every other episode's tasks in each episode's context (4.4MB of a 57MB context.json). The whole table
    stays at its source path. When the episode's own indices cannot be read, the table is kept whole."""
    from prepare.formats import recorded_index
    own = own_indices(df, column)
    if own is None or not isinstance(rows, list):
        return original(rows)
    kept = {}
    for number, row in enumerate(rows):
        try:
            index = recorded_index(row.get('task_index')) if isinstance(row, dict) else None
        except (TypeError, ValueError):
            index = None            # no frame can point to a row without an index
        if index in own:
            kept[str(number)] = original(row)
    return {'rows_in_source': len(rows), 'rows': kept,
            'kept': f'the rows whose task_index this episode\'s {column} frames point to; the whole table is at '
                    'its source path'}


def episode_index_table(table, own):
    """An index table (prepare/annotations.py index_tables) as one episode keeps it: the labels its frames point to,
    with every claim for them, the issues about those indices and every row whose index does not read (no frame can
    point to it, so each episode names it), beside how many indices and issues the whole table at its source holds.
    When the episode's own indices cannot be read, the table is kept whole."""
    if own is None:
        return original(table)
    labels = {index: record for index, record in table['labels'].items() if index in own}
    issues = [issue for issue in table['issues'] if 'row' in issue or issue.get('value') in own]
    return {**original({'labels': labels, 'issues': issues}), 'indices_in_source': len(table['labels']),
            'issues_in_source': len(table['issues']),
            'kept': 'the indices this episode\'s frames point to; the whole table is at its source path'}


def _empty(claims):
    """Whether every row recorded for one index holds no value: an empty or blank task and nothing else."""
    return all(all(v is None or (isinstance(v, str) and not v.strip()) for v in c['fields'].values()) for c in claims)


def represent_table_rows(ctx, path, table, column, df):
    """Mark a retained task table's rows represented (table as episode_rows keeps it), so the table alone never opens
    an evidence inspection (label/source_eligibility.py needs_extra_evidence). The episode keeps only the rows its
    frames point to, and a row that holds one task text reaches the prompt as the instruction or a recorded step. An
    empty row (no field holds a value) has nothing an inspection could read, so it is represented too, and the
    reader's issue for it stays on the episode. Only a row the episode points to that conflicts (rows for one index
    that disagree, or several text fields) stays unrepresented, so only that episode is inspected. DROID, fractal and
    bridge each carry one empty task row, and 22% of DROID 1.0.1's episodes (145h of 511h) point to it; before this
    every episode of a LeRobot v2 dataset with a tasks.jsonl was inspected and labelled alone. When the episode's own
    indices cannot be read, the table is kept whole and nothing is marked."""
    from collections import defaultdict
    from label.source_eligibility import mark_json
    from prepare.annotations import _label
    from prepare.formats import recorded_index
    own = own_indices(df, column)
    if own is None or not isinstance(table, dict) or not isinstance(table.get('rows'), dict):
        return
    represented = ctx.setdefault('represented_source_members', {})
    for key in ('rows_in_source', 'kept'):
        mark_json(represented, str(path), '/' + key)
    if not table['rows']:
        mark_json(represented, str(path), '/rows')   # no row for the episode's indices: nothing to inspect
        return
    claims, numbers = defaultdict(list), defaultdict(list)
    for number, row in table['rows'].items():
        if not isinstance(row, dict):
            continue
        try:
            index = recorded_index(row.get('task_index'))
        except (TypeError, ValueError):
            index = None            # no frame can point to a row without an index
        claims[index].append({'fields': {k: v for k, v in row.items() if k != 'task_index'}})
        numbers[index].append(number)
    for index, at in numbers.items():
        if _label(claims[index])['why'] is not None and not _empty(claims[index]):
            continue
        for number in at:
            mark_json(represented, str(path), f'/rows/{number}')


def retain_metadata(ctx, root, df, data_path):
    """Retain owned instructions and typed publisher rows while projecting safe judgment notes."""
    from prepare import formats
    owner = ctx.get('episode_index')
    owned = root.get('episode_metadata', {}).get(owner, {})
    high_level = []
    publisher = deepcopy(ctx.get('publisher_labels') or {})
    claims = {}
    for path, rows in owned.items():
        for row in rows:
            fields = row.get('fields') or {}
            instruction = fields.get('high_level_instruction')
            if isinstance(instruction, str) and instruction.strip():
                high_level.append((instruction.strip(), path))
            selected = {key: original(value) for key, value in fields.items() if key in PUBLISHER_FIELDS}
            if selected:
                claims.setdefault(path, []).append({**original(row), 'fields': selected})
    unique = set(text for text, _ in high_level)
    if len(unique) == 1:
        ctx['instruction'] = high_level[0][0]
        ctx['instruction_note'] = 'The instruction is the owned episode high_level_instruction field, a recorded claim to check.'
        ctx['instruction_source'] = high_level[0][1]
    elif high_level:
        ctx.pop('instruction', None)
        ctx.pop('instruction_note', None)
        formats.add_issue(ctx, 'metadata_unreadable', 'Owned high_level_instruction claims conflict; original metadata is retained without an inferred instruction.')
    if claims:
        publisher['metadata'] = claims
        statuses = [row['fields']['task_status'] for rows in claims.values() for row in rows
                    if 'task_status' in row['fields']]
        if statuses and all(status == statuses[0] for status in statuses):
            publisher['task_status'] = statuses[0]
    recorded = ctx.setdefault('recorded_metadata', {})
    for stem, column in TABLE_COLUMNS.items():
        path = Path(root['dir']) / 'meta' / (stem + '.jsonl')
        if path.exists():
            recorded[str(path)] = episode_rows(formats.read_jsonl(path, root), column, df)
            root['metadata_read'].add(path.resolve())
            represent_table_rows(ctx, path, recorded[str(path)], column, df)
    if df is not None:
        columns = {}
        for column in sorted(publisher_columns(df.columns)):
            values = df[column].to_numpy()
            columns[column] = {'source': str(data_path), 'column': column, 'dtype': str(values.dtype),
                               'values': original(values)}
        if columns:
            publisher['columns'] = columns
            publisher['row_clock'] = {key: original(df[key].to_numpy()) for key in ['timestamp', 'frame_index'] if key in df}
            fps = episode_fps(ctx, default=None)[0] or declared_fps(root)
            if fps:
                for column, target in [('is_error_segment', 'error_spans_s'),
                                       ('is_intervention_segment', 'intervention_spans_s'),
                                       ('is_high_jerk_segment', 'high_jerk_spans_s')]:
                    if column in columns:
                        publisher[target] = _flag_spans(columns[column]['values'], fps)
                publisher['computed_span_note'] = 'Span seconds are computed from row positions and nominal fps; original row clocks and flags are retained separately.'
    if publisher:
        ctx['publisher_labels'] = publisher
    notes = ctx.get('uploader_notes')
    if notes:
        safe = _judgment_notes(notes)
        if safe != notes:
            ctx['recorded_uploader_notes'] = deepcopy(notes)
            ctx['uploader_notes'] = safe
            ctx.pop('uploader_annotation', None)
            formats.set_uploader_notes(ctx, safe)
    return ctx
