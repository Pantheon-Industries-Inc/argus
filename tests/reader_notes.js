// The board's provenance line (board/serve.py readerNotesHtml): an episode read again with its cameras alone, why and
// what it did not read, then
// what the model was not shown of the upload in the page's own fold (the .pub-fold toggled by its .pub-show button,
// which says the counts by kind; the items one per line, each escaped); nothing for an episode the reader read whole.
//
//   node tests/reader_notes.js [PAGE_SOURCE]     (default board/serve.py)
//
// Prints nothing and exits 0 when every case holds; prints each failure and exits 1 otherwise.
'use strict';
const fs = require('fs');
const path = require('path');

const src = require('./page_functions')(process.argv[2]).src;
const e0 = src.indexOf('\nfunction esc('), e1 = src.indexOf('\nfunction isNullish(');
const r0 = src.indexOf('\nfunction readerNotesHtml(');
if (e0 < 0 || e1 < e0 || r0 < 0) { console.log('no esc or readerNotesHtml in the page'); process.exit(1); }
const r1 = src.indexOf('\n}\n', r0) + 3;
const T = new Function(src.slice(e0, e1) + src.slice(r0, r1) + 'return {readerNotesHtml};')();

let bad = 0;
const check = (ok, what) => { if (!ok) { bad++; console.log('FAIL: ' + what); } };
const count = (h, what) => h.split(what).length - 1;
const note = 'Labelled from the video: the recorded state has 16 values per frame.';
const many = (n, p) => Array.from({length: n}, (_, i) => p + i);

check(T.readerNotesHtml(null) === '' && T.readerNotesHtml(undefined) === '', 'no notes draw nothing');
check(T.readerNotesHtml({}) === '' && T.readerNotesHtml({left_out: {}}) === '', 'an empty record draws nothing');

// the lists folded away, closed by default; the reader's note on the recorded state is never drawn here, in the
// episode's header (the episode's Checks say it once, quietly: checksSection)
const h = T.readerNotesHtml({state_note: note + ' <b>',
  left_out: {cameras: ['observation.images.cam_high_mask'], signals: ['recorder_time_ns (a clock) <x>']}});
check(!h.includes('rn-note') && !h.includes('16 values per frame'), 'no state note in the header: ' + h);
check(count(h, '<div class="pub-fold rn-fold">') === 1 && !/class="[^"]*\bshown\b/.test(h) && !h.includes('<details'),
  'one fold of the page\'s own kind, closed');
check(h.includes('<button class="ck-more pub-show" type="button" aria-expanded="false" data-closed="The model was not '
  + 'shown 1 camera and 1 signal" data-open="Hide the 1 camera and 1 signal the model was not shown">The model was not '
  + 'shown 1 camera and 1 signal</button>'), 'the button counts each kind, singular for one, and flips when open');
check(h.includes('<div class="rn-k">Cameras</div><div class="rn-i">observation.images.cam_high_mask</div>'),
  'a kind under its heading, cameras first');
check(h.includes('<div class="rn-k">Signals</div><div class="rn-i">recorder_time_ns (a clock) &lt;x&gt;</div>'),
  'each item escaped');
check(h.indexOf('Cameras</div>') < h.indexOf('Signals</div>'), 'cameras before signals');
check(!h.includes('The reader left out') && !h.includes('Arrays</div>'), 'no wording from before, no empty kind');

// plural rules and joining
const p = T.readerNotesHtml({left_out: {cameras: many(7, 'c'), signals: many(38, 's')}});
check(p.includes('>The model was not shown 7 cameras and 38 signals</button>'), 'two kinds joined with and');
check(count(p, '<div class="rn-i">') === 45, 'one item per line, one element each');
const q = T.readerNotesHtml({left_out: {cameras: ['a'], signals: ['s', 't'], arrays: ['x', 'y', 'z'], depth: ['d']}});
check(q.includes('>The model was not shown 1 camera, 2 signals, 3 arrays and 1 depth stream</button>')
  && q.includes('data-open="Hide the 1 camera, 2 signals, 3 arrays and 1 depth stream the model was not shown"'),
  'three or more kinds joined with commas and a final and');
check(q.includes('<div class="rn-k">Arrays</div>') && q.includes('<div class="rn-k">Depth streams</div>'),
  'arrays and depth streams have their headings');
check(T.readerNotesHtml({left_out: {depth: ['d', 'e']}}).includes('>The model was not shown 2 depth streams</button>'),
  'depth streams plural');

// a note alone draws nothing in the header, a list alone has no note line
const n = T.readerNotesHtml({state_note: note});
check(n === '', 'a note alone draws nothing in the header: ' + n);
const l = T.readerNotesHtml({left_out: {arrays: ['a (1 x 2)', 'b']}});
check(!l.includes('rn-note') && l.includes('>The model was not shown 2 arrays</button>')
  && l.includes('<div class="rn-i">a (1 x 2)</div><div class="rn-i">b</div>'), 'a list alone, without a note');

// a kind whose value is not a list (an older or hand edited qa file) is passed over, never a crash
const safe = rn => { try { return T.readerNotesHtml(rn); } catch (e) { return 'threw ' + e.message; } };
const odd = safe({left_out: {cameras: 'cam_high', signals: ['s'], arrays: {a: 1}, depth: 3}});
check(odd.includes('>The model was not shown 1 signal</button>') && !odd.includes('cam_high')
  && !odd.includes('Cameras</div>') && !odd.includes('Arrays</div>') && !odd.includes('Depth streams</div>'),
  'a kind whose value is not a list is passed over: ' + odd);
check(safe({left_out: {cameras: 'cam_high'}}) === '', 'only kinds that are not lists draw nothing');

// an episode read again with its cameras alone leads, saying why and every part it did not read, escaped
const why = 'its reader stopped responding (no progress for 300s) and was stopped';
const alone = T.readerNotesHtml({cameras_only: {why, left_unread: ['the decoding check of the camera exo <x>',
  "the videos' recorded clocks (exo_timestamp.npy)"]}, state_note: note});
check(alone.startsWith('<div class="rn-note rn-cameras-only">Read with its cameras alone, as ' + why + ', so it did '
  + "not read the decoding check of the camera exo &lt;x&gt; and the videos&#39; recorded clocks (exo_timestamp.npy).</div>")
  && !alone.includes('16 values per frame'), 'a read with the cameras alone first, with why and what it did not read: ' + alone);
check(T.readerNotesHtml({cameras_only: {why, left_unread: []}}) === '<div class="rn-note rn-cameras-only">Read with '
  + 'its cameras alone, as ' + why + '.</div>', 'with nothing left unread it says why alone');
check(safe({cameras_only: {why, left_unread: 'all'}}).startsWith('<div class="rn-note rn-cameras-only">Read with its '
  + 'cameras alone, as ' + why + '.</div>'), 'a list that is not a list is passed over');

process.exit(bad ? 1 : 0);
