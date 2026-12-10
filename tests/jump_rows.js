// The episode page's row for a flagged one-frame leap (board/index.html jumpRow): a named arm keeps its own wording in
// its own unit, a named SO-101 arm in motor range (unit "% of range") included, and only a leap of a recorded state
// whose values carry no names (the actor "recorded state") reads as that state's value.
//
//   node tests/jump_rows.js [PAGE]     (default board/index.html)
//
// Prints nothing and exits 0 when every case holds; prints each failure and exits 1 otherwise.
'use strict';
const {piece} = require('./page_functions')(process.argv[2]);
const stubs = 'const famName = s => s; const fmtT = t => String(t);';
const T = new Function(stubs + piece('esc') + piece('jumpRow') + 'return {jumpRow};')();

let bad = 0;
const check = (ok, what, html) => { if (!ok) { bad++; console.log('FAIL: ' + what + '\n' + html); } };

const so101 = T.jumpRow({actor: 'left', unit: '% of range', step: 41.2, typical_p95: 1.3, camera: 'wrist',
                         t_s: 4.2, image_change_at: 1.1, image_change_window_median: 1.0, visual_jump: false}, 'r');
check(so101.includes("The left arm's recorded motion leaps 41.2 % of range in one frame"),
  'a named arm in motor range keeps its arm wording', so101);
check(!so101.includes("recorded state's value"), 'a named arm is never worded as an unnamed state', so101);

const unnamed = T.jumpRow({actor: 'recorded state', value: 'motor_2', unit: '% of range', step: 50.1, typical_p95: 0.8,
                           camera: 'cam_high', t_s: 2.0, image_change_at: 1.0, image_change_window_median: 1.0,
                           visual_jump: false}, 'r');
check(unnamed.includes("The recorded state's value motor_2 leaps 50.1% of its range in one frame"),
  'an unnamed state names the value that leapt', unnamed);

const cm = T.jumpRow({actor: 'right', unit: 'cm', step: 3.5, typical_p95: 0.2, camera: 'wrist', t_s: 1,
                      image_change_at: 1, image_change_window_median: 1, visual_jump: false}, 'r');
check(cm.includes("The right gripper's recorded motion leaps 3.5 cm in one frame"), 'a gripper in cm keeps its wording', cm);

process.exit(bad ? 1 : 0);
