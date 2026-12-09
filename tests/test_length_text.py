"""A length on the board reads in the unit that keeps its digits. The hands-out-of-view filter line once said
"48.2% of 0.0h" for a 40s upload, because it always wrote hours to one decimal.

Run: python3 tests/test_length_text.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = r"""
const {src, piece} = require(process.argv[1])();
eval(piece('fmtHours') + piece('lengthText'));
const want = [[40, '40s'], [59.4, '59s'], [60, '1.0min'], [750, '12.5min'], [3600, '1.0h'], [11520, '3.2h']];
const bad = want.filter(([s, w]) => lengthText(s) !== w).map(([s, w]) => `${s}s: ${lengthText(s)}, want ${w}`);
if (!src.includes('% of ${lengthText(handsOut.seconds)} with per-hand labels')) bad.push('the filter line does not use lengthText');
if (bad.length) { console.log(bad.join('\n')); process.exit(1); }
"""


def main() -> int:
    r = subprocess.run(["node", "-e", SCRIPT, str(HERE / "page_functions.js")])
    print("all checks passed" if r.returncode == 0 else "failed")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
