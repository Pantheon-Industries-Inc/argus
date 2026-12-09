"""A length on the board reads in the unit that keeps its digits. The hands-out-of-view filter line once said
"48.2% of 0.0h" for a 40s upload, because it always wrote hours to one decimal."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not shutil.which('node'), reason='no node')
HERE = Path(__file__).resolve().parent
SCRIPT = r"""
const {src, piece} = require(process.argv[1])();
eval(piece('fmtHours') + piece('lengthText'));
console.log(JSON.stringify({texts: JSON.parse(process.argv[2]).map(lengthText),
                            filter_line: src.includes('% of ${lengthText(handsOut.seconds)} with per-hand labels')}));
"""
LENGTHS = [(40, '40s'), (59.4, '59s'), (60, '1.0min'), (750, '12.5min'), (3600, '1.0h'), (11520, '3.2h')]


def _board():
    p = subprocess.run(['node', '-e', SCRIPT, str(HERE / 'page_functions.js'), json.dumps([s for s, _ in LENGTHS])],
                       capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def test_a_length_reads_in_seconds_minutes_or_hours():
    assert _board()['texts'] == [want for _, want in LENGTHS]


def test_the_hands_out_of_view_filter_line_writes_its_length_with_length_text():
    assert _board()['filter_line']
