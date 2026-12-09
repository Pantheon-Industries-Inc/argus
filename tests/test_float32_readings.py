"""Receipts print a float32 reading at the shortest decimal that reads back as it (issue 285).

A numeric receipt used to print each float32 reading as its float64 expansion, -0.0015339808305725455 for a recorded
-0.0015339808, about a third more text that every later request reads again. Times keep full precision, because the
model cites them back and windows and findings match them to 1e-9, so a finding cites exactly the sample it cited before.
"""
import json

import numpy as np

from label import evidence_access as ea
from tests.test_tactile_contract import episode


def access_for(tmp_path, raw):
    np.savez(tmp_path / 'signals.npz', pad=raw)
    ep = episode({'pressure': raw.copy()}, [{'name': 'pressure', 'key': 'pad', 'shape': [2], 'unit': 'ADC'}])
    ep['dir'] = tmp_path
    # frame times of a 30fps recording, which no float32 holds exactly (20/30 is 0.6666666666666666)
    ep['times']['exo'] = np.arange(len(raw)) / 30
    access = ea.Access(ep, plan={'n': len(raw)})
    field = next(row for row in access.inventory() if row['name'] == 'pressure')
    return access, field['id']


def test_float32_readings_print_short_and_read_back_exactly(tmp_path):
    n = 90
    raw = np.column_stack([np.arange(n), -0.0015339808305725455 * (1 + np.sin(np.arange(n) / 7))]).astype(np.float32)
    access, field_id = access_for(tmp_path, raw)
    receipt = access.inspect({'field_id': field_id, 'mode': 'samples', 'columns': [1]})
    text = ea.packed(receipt)
    rows = receipt['rows']
    # each value is written at the shortest decimal that reads back as the recorded float32
    for row, (value,) in zip(rows, receipt['values']):
        assert np.float32(value) == raw[row, 1]
        assert json.dumps(value) == str(raw[row, 1])
    assert '-0.0015339808,' in text or '-0.0015339808]' in text
    assert '-0.0015339808305725455' not in text
    long = json.dumps(ea.clean(raw[rows, 1]))
    assert len(json.dumps(receipt['values'])) < 0.8 * len(long)
    # times keep full precision, so the model cites the same numbers as before
    assert receipt['times_s'] == ea.clean(access.times()[rows])
    assert any(float(np.float32(t)) != t for t in receipt['times_s'])
    # a finding citing two supplied times binds to exactly those samples, and the plot still matches the receipt
    finding = {'headline': 'The recorded response changes', 'start_s': receipt['times_s'][1],
               'end_s': receipt['times_s'][4], 'adds_beyond_video': True,
               'evidence': [{'evidence_id': receipt['id'], 'time_s': [receipt['times_s'][1], receipt['times_s'][4]],
                             'columns': [1]}]}
    bound = access.bind([finding])
    assert [ref['time_s'] for f in bound['findings'] for ref in f['evidence']] == \
        [[receipt['times_s'][1], receipt['times_s'][4]]]
    row = next(row for row in bound['series'] if row['id'] == receipt['id'] + ':1')
    assert row['plot']['values'] == ea.readings(raw[:, 1])
    assert [row['plot']['values'][k] for k in rows] == [value for (value,) in receipt['values']]


def test_float64_readings_are_unchanged(tmp_path):
    n = 90
    raw = np.column_stack([np.arange(n), np.sin(np.arange(n) / 7)])
    access, field_id = access_for(tmp_path, raw)
    receipt = access.inspect({'field_id': field_id, 'mode': 'samples', 'columns': [1]})
    assert receipt['values'] == [[v] for v in ea.clean(raw[receipt['rows'], 1])]
