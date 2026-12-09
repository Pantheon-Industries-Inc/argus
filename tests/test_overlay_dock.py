"""The notes over the footage (a state change, a recovery, a sensor anomaly, a sensor finding) keep their places.

board/index.html gives each note one slot of one fixed size (overlayDockGeometry), keeps every note in the slot it took
while it shows (overlayDockAssign, overlayDockStep), fades a note in and out where it stands, and puts what does not fit
behind "+N more". The first test drives those functions through many random timelines of 0 to 20 notes at many frame
sizes, with seeks and speed changes, and checks the overlay's rules on every frame: every note that shows is reachable,
the notes keep out of the middle third of the image and cover at most 30% of it, a note never moves or changes size
while it shows, and no two notes share a slot. The second plays a built board's episode in headless Chrome at a phone's
width and two desktop widths and measures the same rules on the drawn page, frame by frame. On the page before this
dock, notes slid diagonally across the footage whenever one came or went, a remaining note slid into the place of one
that left, and the notes covered up to 78% of the image."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path

import pytest

from board import clips, serve
from test_board_serve import _output, _serve
from test_layout_fits import _devtools, chrome

HERE = Path(__file__).parent
SOURCE = HERE.parent / 'board/index.html'

PROPERTIES = r"""
const assert = require('assert');
const {src, piece} = require(process.argv[1])(process.argv[2]);
const consts = src.match(/^const OV_[^\n]*$/gm).join('\n');
const api = new Function(consts + piece('overlayDockGeometry') + piece('overlayDockAssign') + piece('overlayDockStep')
  + 'return {overlayDockGeometry, overlayDockAssign, overlayDockStep, OV_SHARE, OV_FADE_MS, OV_MIN_SHOW_S, OV_SLOT_H};')();
const {overlayDockGeometry, overlayDockStep, OV_SHARE, OV_MIN_SHOW_S} = api;
let seed = 7;
const rnd = () => { seed = (seed + 0x6D2B79F5) | 0; let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x; return ((x ^ (x >>> 14)) >>> 0) / 4294967296; };
const pick = a => a[Math.floor(rnd() * a.length)];
const disjoint = (a, b) => a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
let frames = 0, overs = 0, bands = 0, mores = 0, holds = 0;
for (let trial = 0; trial < 600; trial++) {
  // a frame: the drawn image somewhere in its cell, a top row of some height, a caption band or none, the band under it
  const W = Math.round(280 + rnd() * 1700), H = Math.round(W / pick([16 / 9, 4 / 3, 1, 3 / 4, 9 / 16]));
  const image = {l: Math.round(rnd() * 60), t: Math.round(rnd() * 30), w: W, h: H};
  const top = image.t + 8 + Math.round(rnd() * 70);
  const bottom = image.t + H - 70 - (rnd() < .5 ? Math.round(rnd() * 0.3 * H) : 0);
  const reserved = rnd() * 0.12 * W * H;
  const band = {x: 0, top: image.t + H + 6, w: W + 2 * image.l};
  // the notes: 0 to 20 of them, some shorter than a glance, at random times, ranks and orders
  const k = Math.floor(rnd() * 21);
  const notes = Array.from({length: k}, (_, i) => {
    const t0 = rnd() * 10, d = rnd() < .3 ? 0.02 + rnd() * 0.28 : 0.3 + rnd() * 4;
    return {key: 'n' + i, t0, t1: t0 + d, rank: Math.floor(rnd() * 5)};
  });
  let most = 0;
  for (const a of notes) most = Math.max(most, notes.filter(b => b.t0 <= a.t0 && a.t0 < b.t1).length);
  const g = {image, top, bottom, reserved, side: rnd() < .5 ? 'left' : 'right', band, most};
  const geo = overlayDockGeometry(g);
  // the slots: one size, apart, out of the middle third, within the image and the 30% budget, or in the band
  if (!most) { assert.equal(geo.mode, 'none'); continue; }
  assert.notEqual(geo.mode, 'none', JSON.stringify(g));
  assert(geo.slots.length >= 1);
  for (const [i, a] of geo.slots.entries()) {
    assert.equal(a.w, geo.slots[0].w); assert.equal(a.h, geo.slots[0].h);
    for (const b of geo.slots.slice(i + 1)) assert(disjoint(a, b), 'two slots overlap');
  }
  if (geo.mode === 'over') {
    overs++;
    const area = geo.slots.reduce((s, a) => s + a.w * a.h, 0);
    assert(area + reserved <= OV_SHARE * W * H + 1, `notes cover ${((area + reserved) / W / H * 100).toFixed(1)}%`);
    for (const a of geo.slots) {
      assert(a.x >= image.l && a.x + a.w <= image.l + W && a.y >= top && a.y + a.h <= bottom + 1e-6, 'a slot leaves its room');
      assert(a.x + a.w <= image.l + W / 3 || a.x >= image.l + 2 * W / 3, 'a slot reaches the middle third');
    }
  } else {
    bands++;
    for (const a of geo.slots)
      assert(a.x >= band.x && a.x + a.w <= band.x + band.w && a.y >= band.top && a.y + a.h <= band.top + geo.bandH);
  }
  // play it: 16ms frames at a speed that changes, with seeks forward and back
  const placed = new Map(), n = geo.slots.length, rank = new Map(notes.map(x => [x.key, x.rank]));
  let t = 0, rate = 1;
  for (let step = 0; step < 900; step++) {
    if (rnd() < .01) t = rnd() * 11;
    if (rnd() < .01) rate = pick([0.25, 0.5, 1, 1.5, 2, 4]);
    const showing = notes.filter(x => t >= x.t0 && t < x.t1).map(({key, rank}) => ({key, rank}));
    const before = new Map([...placed].map(([key, p]) => [key, p.slot]));
    const res = overlayDockStep(placed, showing, t, n);
    frames++;
    if (res.more.length) mores++;
    holds += res.held.length;
    // reachable: every note that shows has a slot or is listed in "+N more", which has a slot of its own
    for (const {key} of showing)
      assert(placed.has(key) || (res.more.includes(key) && res.moreSlot >= 0), `note ${key} shows nowhere at t=${t.toFixed(2)}`);
    // exclusive: a slot holds one note or "+N more"
    const used = [...placed.values()].map(p => p.slot);
    if (res.moreSlot >= 0) used.push(res.moreSlot);
    assert.equal(new Set(used).size, used.length, 'two notes share a slot');
    assert(used.every(s => s >= 0 && s < n));
    // stable: a note that showed a frame ago and still shows has the same slot, and only a note that left a slot fades
    for (const [key, p] of placed) if (before.has(key)) assert.equal(p.slot, before.get(key), `note ${key} moved`);
    for (const key of res.leaving) assert(before.has(key) && !placed.has(key));
    for (const key of res.entering) assert(!before.has(key) && placed.has(key));
    // the notes that matter most show first: nothing listed in "+N more" outranks a note in a slot
    if (res.more.length) {
      const shownRanks = [...placed.keys()].filter(k => !res.held.includes(k)).map(k => rank.get(k));
      for (const key of res.more) assert(shownRanks.every(r => r <= rank.get(key)), 'a lesser note took the slot');
    }
    // timing: a note in a slot is a label running now, or one kept for OV_MIN_SHOW_S since it came
    for (const [key, p] of placed) {
      const x = notes.find(y => y.key === key);
      assert((t >= x.t0 && t < x.t1) || (t >= p.shownAt && t - p.shownAt < OV_MIN_SHOW_S), `note ${key} outlives its label`);
    }
    t += 0.016 * rate;
  }
}
assert(overs > 100 && bands > 50 && mores > 100 && holds > 100, JSON.stringify({overs, bands, mores, holds}));
console.log(JSON.stringify({frames, overs, bands, mores, holds}));
"""


@pytest.mark.skipif(not shutil.which('node'), reason='no node')
def test_notes_keep_their_slots_on_random_timelines_at_every_frame_size():
    subprocess.run(['node', '-e', PROPERTIES, str(HERE / 'page_functions.js'), str(SOURCE)], check=True)


STEP_END = r"""
const assert = require('assert');
const {src, piece} = require(process.argv[1])(process.argv[2]);
const consts = src.match(/^const (OV_|FLAG_)[^\n]*$/gm).join('\n');
const until = new Function(consts + piece('timeOf') + piece('flagWindows') + piece('flagWindowsToNextStep')
  + 'return (changes, steps) => flagWindowsToNextStep(flagWindows(changes), steps);')();
const near = (a, b, why) => assert(Math.abs(a - b) < 1e-9, `${why}: ${a} != ${b}`);
// steps: place the pen 10 to 14s, reach for the next 14 to 17s, place it 17 to 21s
const steps = [{t0: 10}, {t0: 14}, {t0: 17}];
// "stored in the drawer organizer" at 14s, the moment the reach starts: gone by 14.5s, not at 15.5s
let [w] = until([{t_s: 14, to: 'stored in drawer organizer'}], steps);
near(w.t0, 13.7, 'starts'); near(w.t1, 14.5, 'leaves as the reach starts');
// a change mid-step shows until the next step starts, capped by the 1.5s hold
[w] = until([{t_s: 11}], steps); near(w.t1, 12.5, 'hold');
[w] = until([{t_s: 13.2}], steps); near(w.t1, 14, 'next step');
// after the last step starts, the hold alone ends it; a later change still ends the earlier one
[w] = until([{t_s: 19}], steps); near(w.t1, 20.5, 'last step');
const two = until([{t_s: 11}, {t_s: 11.6}], steps); near(two[0].t1, 11.3, 'a later change');
"""


@pytest.mark.skipif(not shutil.which('node'), reason='no node')
def test_a_state_change_note_leaves_when_the_next_step_starts():
    subprocess.run(['node', '-e', STEP_END, str(HERE / 'page_functions.js'), str(SOURCE)], check=True)


# ---------------------------------------------------------------------------------------------------------------
# The drawn page: an episode with many notes at once, played in headless Chrome.

FINDINGS = [  # sensor findings in the shape label/sensor_evidence.py writes, overlapping each other and the notes
    {"start_s": 0.4, "end_s": 2.6, "headline": "The left gripper closes before lifting.",
     "detail": "Its wrist stays nearly unchanged while the right gripper stays closed.",
     "confidence": "high", "adds_beyond_video": True},
    {"start_s": 1.0, "end_s": 1.15, "headline": "A brief sound transient occurs as the jaws meet.",
     "detail": "Both microphones show a short rise.", "confidence": "medium", "adds_beyond_video": True},
    {"start_s": 2.0, "end_s": 4.6, "headline": "The right gripper opens while turning.",
     "detail": "The left jaw stays at the same sampled position as both wrists change orientation.",
     "confidence": "high", "adds_beyond_video": True},
    {"start_s": 3.1, "end_s": 5.2, "headline": "The left wrist lowers the cup.",
     "detail": "The wrist angle falls steadily.", "confidence": "medium", "adds_beyond_video": True},
]


def _clip6(path: Path, size: str) -> None:
    """A 6s clip of ffmpeg's test picture at SIZE, encoded as the board's clips are."""
    subprocess.run([clips.find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30",
                    "-t", "6", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags",
                    "+faststart", str(path)], check=True)


def busy_board(tmp: Path, clip_dir: Path) -> tuple[Path, str]:
    """A board of one teleop episode, built by board/build.py, whose notes crowd the footage: state changes 0.2s apart,
    a recovery and a failed one, and four sensor findings, one of them shorter than a glance."""
    board = tmp / "boards" / "b"
    ep = tmp / "episodes" / "molmo" / "episode_000000"
    ep.mkdir(parents=True)
    (ep / "context.json").write_text(json.dumps({"dataset": "allenai/MolmoAct2-BimanualYAM-Dataset",
                                                 "profile": "teleop_arms", "duration_s": 6.0}))
    run = tmp / "runs" / "molmo" / "r1"
    (run / "out").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"run_id": "r1", "code": "abc1234", "kind": "full", "status": "done",
                                              "slice": str(ep.parent)}))
    out = _output(ep, "openai/gpt-6-astra", False)
    out["labels"]["state_changes"] = [
        {"t_s": 1.0, "object": "plastic cup", "from": "resting on the tabletop", "to": "held in the left gripper"},
        {"t_s": 2.2, "object": "lid", "from": "closed on the cup", "to": "tilted up on one side"},
        {"t_s": 2.4, "object": "lid", "from": "tilted up on one side", "to": "lifted off the cup"}]
    out["labels"]["recovery"] = [
        {"failure_t_s": 1.5, "failure": "The first grasp slips off the lid's rim.", "recovered": True,
         "recovered_at_s": 3.0, "correction": "The gripper regrasps the rim further in.", "how_to_fix": None},
        {"failure_t_s": 4.0, "failure": "The rim-manipulation attempt does not open the lid.", "recovered": False,
         "recovered_at_s": None, "correction": None,
         "how_to_fix": "Hold the cup body, secure the lid's edge and peel it until it separates."}]
    out["config"].update(views=["exo"], cam_labels=["top"])
    (run / "out" / f"{ep.name}.json").write_text(json.dumps(out))
    clip = clips.clip_path(clip_dir, ep.name, "exo")
    clip.parent.mkdir(parents=True, exist_ok=True)
    _clip6(clip, "640x480")
    board.mkdir(parents=True)
    (board / "manifest.json").write_text(json.dumps({"board": "busy", "datasets": [
        {"dataset": "molmo", "run": str(run), "episodes": str(ep.parent)}]}))
    from board import build
    build.build(board)
    files = sorted((board / "qa").glob("episode_*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text())
    doc["sensor_evidence"] = {"version": 1, "findings": FINDINGS}
    files[0].write_text(json.dumps(doc))
    return board, files[0].name


# Every box over the main camera, every animation frame: where it is, whether it shows, and the drawn image's box.
SAMPLER = r"""
window.__ov = [];
const ids = new WeakMap(); let next = 0;
const kinds = ['state-toast', 'recovery-overlay', 'sensor-overlay', 'sensor-finding-card', 'ov-more', 'video-overlay',
  'score-chip', 'prog-overlay'];
const sel = kinds.map(k => '.' + k).join(', ');
const tick = () => {
  const v = document.getElementById('video'), cell = v && v.closest('.cam-cell');
  if (cell) {
    const cs = getComputedStyle(cell), cr = cell.getBoundingClientRect(), fx = k => parseFloat(cs.getPropertyValue(k)) || 0;
    const img = {l: cr.left + fx('--fx-left'), t: cr.top + fx('--fx-top')};
    img.w = cr.right - fx('--fx-right') - img.l; img.h = cr.bottom - fx('--fx-bottom') - img.t;
    const boxes = [];
    for (const el of cell.querySelectorAll(sel)) {
      if (!ids.has(el)) ids.set(el, next++);
      const s = getComputedStyle(el), r = el.getBoundingClientRect();
      const op = +s.opacity;
      if (s.display === 'none' || s.visibility === 'hidden' || op < 0.02 || r.width < 1 || r.height < 1) continue;
      boxes.push({id: ids.get(el), cls: kinds.find(k => el.classList.contains(k)), x: r.left, y: r.top, w: r.width,
                  h: r.height, op, over: s.position !== 'static', ghost: el.classList.contains('ov-ghost')});
    }
    window.__ov.push({t: v.currentTime, img, boxes, seeking: v.seeking});
  }
  if (!window.__ovStop) requestAnimationFrame(tick);
};
requestAnimationFrame(tick);
// play from the start, seek back into the busiest moment, play faster, seek ahead, play to the end
const v = document.getElementById('video');
v.muted = true; v.currentTime = 0; v.play();
const at = (t, f) => new Promise(res => { const c = () => v.currentTime >= t || v.ended ? res(f()) : setTimeout(c, 5); c(); });
(async () => {
  await at(2.7, () => { v.currentTime = 1.1; });
  await new Promise(r => setTimeout(r, 300));
  await at(2.0, () => { v.playbackRate = 2; });
  await at(3.4, () => { v.playbackRate = 1; v.currentTime = 4.05; });
  await new Promise(r => { v.addEventListener('ended', r, {once: true}); setTimeout(r, 8000); });
  window.__ovStop = true;
})();
"""


def _play(browser: str, base: str, file: str, width: int, height: int) -> list[dict]:
    """Every frame's boxes (SAMPLER) while FILE's episode plays in a page WIDTH x HEIGHT px."""
    with tempfile.TemporaryDirectory() as profile:
        send, close = _devtools(browser, ["--headless=new", "--disable-gpu", "--no-sandbox", "--no-first-run",
                                          "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                                          "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required",
                                          f"--user-data-dir={profile}", f"--window-size={max(width, 500)},{height}",
                                          "about:blank"])
        try:
            deadline = time.monotonic() + 120
            target = send("Target.createTarget", {"url": "about:blank"}, deadline=deadline)["targetId"]
            session = send("Target.attachToTarget", {"targetId": target, "flatten": True}, deadline=deadline)["sessionId"]
            send("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1,
                                                        "mobile": width < 600}, session, deadline=deadline)
            send("Page.enable", {}, session, deadline=deadline)
            send("Page.navigate", {"url": f"{base}/?ep={urllib.parse.quote(file)}"}, session, deadline=deadline)

            def value(expr: str):
                return send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True},
                            session, deadline=deadline).get("result", {}).get("value")
            while not value("(() => { const v = document.getElementById('video'); return !!v && v.readyState >= 2 "
                            "&& !!document.querySelector('.cam-exo'); })()"):
                assert time.monotonic() < deadline, f"the episode never loaded at {width}px"
                time.sleep(0.2)
            time.sleep(0.5)
            value(SAMPLER)
            while not value("window.__ovStop === true"):
                assert time.monotonic() < deadline, f"the episode never played to its end at {width}px"
                time.sleep(0.25)
            return value("window.__ov")
        finally:
            close()


def _defects(frames: list[dict]) -> list[str]:
    """The overlay's rules broken on the drawn frames: a note that moves or changes size while it shows, two boxes
    that overlap (a note fading out under the one that takes its slot, in the same box, is a crossfade and allowed),
    and boxes over the image that cover more than 30% of it or reach into its middle third."""
    bad, last = [], {}
    for f in frames:
        im, boxes = f["img"], f["boxes"]
        notes = [b for b in boxes if b["cls"] in ("state-toast", "recovery-overlay", "sensor-overlay",
                                                  "sensor-finding-card", "ov-more")]
        for b in notes:
            p = last.get(b["id"])
            if p and max(abs(p[k] - b[k]) for k in ("x", "y", "w", "h")) > 0.5:
                bad.append(f"t={f['t']:.2f} {b['cls']} moved or resized from {p} to "
                           f"{ {k: round(b[k]) for k in ('x', 'y', 'w', 'h')} }")
        last = {b["id"]: {k: round(b[k]) for k in ("x", "y", "w", "h")} for b in notes}
        for i, a in enumerate(boxes):
            for b in boxes[i + 1:]:
                ox = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                oy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                same = max(abs(a[k] - b[k]) for k in ("x", "y", "w", "h")) <= 0.5
                if ox > 1 and oy > 1 and not ((a["ghost"] or b["ghost"]) and same):
                    bad.append(f"t={f['t']:.2f} {a['cls']} overlaps {b['cls']} by {ox:.0f}x{oy:.0f}px")
        covered = 0.0
        for b in boxes:
            if not b["over"] or b["ghost"]:
                continue
            w = min(b["x"] + b["w"], im["l"] + im["w"]) - max(b["x"], im["l"])
            h = min(b["y"] + b["h"], im["t"] + im["h"]) - max(b["y"], im["t"])
            if w <= 1 or h <= 1:
                continue
            covered += w * h
            cw = min(b["x"] + b["w"], im["l"] + 2 * im["w"] / 3) - max(b["x"], im["l"] + im["w"] / 3)
            ch = min(b["y"] + b["h"], im["t"] + 2 * im["h"] / 3) - max(b["y"], im["t"] + im["h"] / 3)
            if cw > 1 and ch > 1:
                bad.append(f"t={f['t']:.2f} {b['cls']} reaches into the middle of the footage by {cw:.0f}x{ch:.0f}px")
        if covered > 0.30 * im["w"] * im["h"] + 1:
            bad.append(f"t={f['t']:.2f} boxes cover {100 * covered / (im['w'] * im['h']):.0f}% of the footage")
    return bad


@pytest.mark.skipif(chrome() is None, reason=f"no Google Chrome or Chromium on this {platform.system()} machine")
@pytest.mark.skipif(clips.tools.ffmpeg_or_none() is None, reason="no ffmpeg to make the clip")
@pytest.mark.parametrize("width,height", [(390, 844), (1200, 900), (1440, 900)])
def test_notes_on_a_playing_episode_never_move_overlap_or_crowd_the_footage(tmp_path, monkeypatch, width, height):
    board, file = busy_board(tmp_path, tmp_path / "clips")
    httpd, url = _serve(monkeypatch, board, tmp_path / "clips")
    try:
        frames = _play(chrome(), url, file, width, height)
    finally:
        httpd.shutdown()
        httpd.server_close()
    # the episode played through its busy middle, with several notes at once
    assert len(frames) > 100 and max(f["t"] for f in frames) > 5.0, len(frames)
    notes = [sum(b["cls"] in ("state-toast", "recovery-overlay", "sensor-finding-card", "ov-more") for b in f["boxes"])
             for f in frames]
    assert max(notes) >= 3, max(notes)
    bad = _defects(frames)
    assert not bad, f"{len(bad)} defects at {width}px, the first:\n" + "\n".join(bad[:15])
