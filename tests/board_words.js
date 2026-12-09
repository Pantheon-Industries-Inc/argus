// What a reader of an episode page sees, from the page's script as served (tests/page_sandbox.js): the first
// episode's left and right columns, its sensors panel and the page title, as JSON. With "off" as the third argument
// the board does not name its model (BOARD.model_attribution false, as data.pantheon.inc builds its boards).
//
//   node tests/board_words.js PAGE.html BASE_URL [off]
//   node tests/board_words.js --drop          (dropMissingCamera on stub cells: prints what it left)
//   node tests/board_words.js --sensor        (two sensor lane titles)
//   node tests/board_words.js --caption       (the caption row of a step with no arm and no contribution)
'use strict';
const args = process.argv.slice(2);

if (args[0] === '--caption') {
  // the caption under the video for a step the model gave no arm and no contribution
  const {piece} = require('./page_functions')();
  const row = new Function('const ARM_NOUN = "arms"; const buildPhrase = () => "grasp the cube";' + piece('esc')
    + piece('fmtT') + piece('armLabel') + piece('contribText') + piece('contribClass') + piece('captionRowHtml')
    + 'return captionRowHtml;')();
  process.stdout.write(JSON.stringify({html: row({t_s: 11, arm: '', contribution: ''}),
                                       advancing: row({t_s: 11, arm: 'left', contribution: 'Advancing'})}));
  process.exit(0);
}

if (args[0] === '--sensor') {
  // a sensor lane's title for six joint values with no recorded units that move once, and one whose overview clips
  const {piece} = require('./page_functions')();
  const what = new Function(piece('fmtT') + piece('placementText') + piece('snWhat') + 'return snWhat;')();
  process.stdout.write(JSON.stringify({once: what({dims: 6, act: true, units_undeclared: true, rests_and_rises: true,
                                                   spans: [[10.9, 17.2]]}),
                                       blip: what({dims: 2, act: false, units_undeclared: true, rests_and_rises: true,
                                                   spans: [[8.21, 8.24], [9.0, 9.5]]}),
                                       clipped: what({dims: 1, unit: 'N', touch: true, spans: [],
                                                      sampling: {method: 'bucket extrema', extrema_complete: false}})}));
  process.exit(0);
}

if (args[0] === '--drop') {
  // a camera row with the main camera, a section heading and one side camera whose clip the server does not have
  const {piece} = require('./page_functions')();
  const drop = new Function(piece('dropMissingCamera') + 'return dropMissingCamera;')();
  const cls = names => ({s: new Set(names), contains(c) { return this.s.has(c); }, add(c) { this.s.add(c); }});
  const row = {classList: cls(['cam-row', 'cam-row-grippers']), kids: []};
  const el = (names, extra) => Object.assign({classList: cls(names), parentElement: row,
    remove() { row.kids.splice(row.kids.indexOf(this), 1); },
    get nextElementSibling() { return row.kids[row.kids.indexOf(this) + 1] || null; }}, extra || {});
  const match = (k, sel) => sel === '.cam-section' ? k.classList.contains('cam-section')
    : sel === '.cam-cell:not(.cam-exo)' ? k.classList.contains('cam-cell') && !k.classList.contains('cam-exo') : false;
  row.querySelectorAll = sel => row.kids.filter(k => match(k, sel));
  row.querySelector = sel => row.kids.find(k => match(k, sel)) || null;
  const main = el(['cam-cell', 'cam-exo']), head = el(['cam-section']), side = el(['cam-cell', 'cam-wrist']);
  row.kids.push(main, head, side);
  const video = cell => ({closest: () => cell, error: null});
  const sideVideo = video(side);
  const out = {};
  out.loading = drop(sideVideo);                                       // no error yet: the poster shows, the cell stays
  sideVideo.error = {code: 2};
  out.network = drop(sideVideo);                                       // a dropped connection is not a missing clip
  const mainVideo = video(main);
  mainVideo.error = {code: 4};
  out.main = drop(mainVideo);                                          // the main camera is never taken off
  sideVideo.error = {code: 4};
  out.missing = drop(sideVideo);
  out.left = row.kids.map(k => [...k.classList.s].join(' '));
  out.single = row.classList.contains('cam-row-single');
  process.stdout.write(JSON.stringify(out));
  process.exit(0);
}

const [pagePath, base, attribution] = args;
const P = require('./page_sandbox')(pagePath, base, {expose: `
${attribution === 'off' ? 'BOARD.model_attribution = false;' : ''}
globalThis.__w = {eps: () => ALL_EPS, sn: () => SN_INDEX, loadSensors};
`});
const {ctx, doc, settle} = P;
(async () => {
  P.run();
  await ctx.loadEpisodes(); await settle();
  const W = ctx.__w, e = W.eps()[0];
  await ctx.setDataset(e.dataset, e.file); await settle();
  if ((W.sn() || {})[e.file]) { await W.loadSensors(e.file); await settle(); }
  const out = {left: doc.getElementById('left-col').innerHTML, right: doc.getElementById('right-col').innerHTML,
               sensors: doc.getElementById('sn-slot').innerHTML, failure: P.failure()};
  process.stdout.write(JSON.stringify(out));
  process.exit(out.failure ? 1 : 0);
})().catch(err => { console.error(err && err.stack || err); process.exit(1); });
