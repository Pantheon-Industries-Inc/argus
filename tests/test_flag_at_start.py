"""A flag placed before the timeline's first moment (a camera clock that began before the main camera, in labels saved
before checks/capture_qc.py placed such events at the start) is shown and seeks at 0s (board/index.html atStart)."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
PAGE = (HERE.parent / 'board' / 'index.html').read_text()
pytestmark = pytest.mark.skipif(not shutil.which('node'), reason='no node')

SCRIPT = r'''
const {piece} = require(process.argv[1])();
const code = ['fmtT', 'atStart'].map(piece).join('')
  + `${process.argv[2]}.map(t => [atStart(t), fmtT(atStart(t))])`;
console.log(JSON.stringify(eval(code)));
'''


def placed(times):
    p = subprocess.run(['node', '-e', SCRIPT, str(HERE / 'page_functions.js'), json.dumps(times)],
                       text=True, capture_output=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def test_a_flag_before_the_start_is_placed_at_the_start_and_later_ones_keep_their_time():
    assert placed([-0.25, '-0.25', 0, 3.7, '3.7']) == [[0, '0.0s'], [0, '0.0s'], [0, '0.0s'], [3.7, '3.7s'],
                                                       [3.7, '3.7s']]


def test_the_check_rows_and_issue_rows_seek_and_show_through_it():
    # the recording-check rows (data-t and "@ t") and the data issue rows (their t) all pass the time through atStart
    assert re.search(r'cqFlags\.map\(f => `<div class="di-row high"\$\{f\.t_s != null \? ` data-t="\$\{esc\(atStart\(f\.t_s\)\)\}"',
                     PAGE)
    assert '<span class="di-t">@ ${esc(fmtT(atStart(f.t_s)))}' in PAGE
    assert "const t = (x.t_s != null && !isNaN(parseFloat(x.t_s))) ? atStart(x.t_s) : null;" in PAGE
