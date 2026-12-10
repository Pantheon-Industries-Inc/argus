"""The board's customer view holds the design system it was built to: every piece of text at 12px or more, every chip the
site's one pill in one of its three fills, no internal label, and every episode card painted.

Each check opens the oversized board of tests/test_layout_fits.py in headless Chrome, at a phone's width and a desktop's,
once as each episode opens and once with every fold open, waits for the page's own layout check to finish (so the
episode is fully drawn), then measures the page inside its frame:
- text: every element that holds visible text, and every SVG text, has a computed font size of 12px or more;
- chips: every small labelled box (a short line of text on its own fill or border, under 30px tall) is the site's pill
  (web/style.css .tag: 24px tall, 6px corners, 12px Geist 500), filled white, solid black (#171717) or the danger tint
  (#ffeeef), and nothing else: no green, amber, blue, purple or grey tint;
- times: a time on the page (0.0s, 3.1s) is set in Geist with tabular figures, never in Geist Mono, which is kept for
  code and ids;
- labels: the mono face sits only on identifiers a customer reads or copies (code, the board's key, the raw episode
  id, field and stream names), and no label is drawn in capitals, small capitals or tracked out as an eyebrow, both in
  the stylesheet and as the page draws it;
- cameras: at every width the second camera of the grid stands right under the main one (the grid's 2px gap), with
  no caption or band between them;
- words: the customer view never shows a label that names our internals ("Frame grids shown to the model",
  "Deterministic checks", "units not recorded", "every check run on this episode"), and the episode header never
  carries a check's state note;
- cards: in a list short enough to paint whole (200 cards or fewer), every episode card in the rail is painted and
  none is left for Chrome to skip under content-visibility, measured in a frame short enough that some cards lie below
  its view. A card Chrome skips is an empty box wherever Chrome decides it is off screen: in a board embedded low on
  a job page, and in a full-page capture.
- embedded: in a host page that sizes its frame to the height the board posts (as Data Review's job page does), the
  board in a 992px frame has no scroll of its own, the frame is as tall as the board, and its video stays no taller
  than the host's window.
Without Chrome or ffmpeg the rendered checks are skipped, and the stylesheet check always runs."""
from __future__ import annotations

import html
import json
import platform
import re
import tempfile
import time
import urllib.parse
from pathlib import Path

import pytest

from board import clips, serve
from test_board_serve import _serve
from test_layout_fits import FramedHandler, _devtools, chrome, oversized_board

WIDTHS = (390, 1440)
EMBED_W, EMBED_H = 992, 658

# a host page that frames the board as Data Review's job page does and sizes the frame to the height the board posts
HOST = """<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0">
<iframe id="f" src="{src}" style="display:block;border:0;width:{w}px;height:{h}px"></iframe>
<pre id="layout-result"></pre>
<script>
const f = document.getElementById('f'), out = document.getElementById('layout-result');
addEventListener('message', e => {{
  if (e.source !== f.contentWindow || !e.data || e.data.type !== 'argus-board:height') return;
  f.style.height = e.data.height + 'px';
  f.contentWindow.postMessage({{type: 'argus-board:sized', vh: innerHeight / 100}}, '*');
}});
setInterval(() => {{
  const p = f.contentDocument && f.contentDocument.getElementById('layout-check');
  if (p && p.dataset.state === 'done') {{ out.textContent = p.textContent; out.dataset.state = 'done'; }}
}}, 200);
</script></body></html>"""

EMBED = r"""
(() => {
  const f = document.getElementById('f'), doc = f.contentDocument, se = doc.scrollingElement;
  const vid = doc.getElementById('video');
  return JSON.stringify({frame: f.clientHeight, body: Math.ceil(doc.body.getBoundingClientRect().height),
    scroll: se.scrollHeight - se.clientHeight, video: vid ? Math.round(vid.getBoundingClientRect().height) : null,
    window: innerHeight});
})()
"""


class DesignHandler(FramedHandler):
    """FramedHandler, and /embed-host?src=PATH&w=W&h=H: the page at PATH framed in HOST, W x H px to start."""

    def do_GET(self):
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path != "/embed-host":
            return super().do_GET()
        q = dict(urllib.parse.parse_qsl(parsed.query))
        body = HOST.format(src=html.escape(q["src"]), w=int(q["w"]), h=int(q["h"])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
HEIGHT = 900
CARD_HEIGHT = 240

# the measurement, run in the board's frame once its layout check is done
MEASURE = r"""
(() => {
  const doc = document.getElementById('f').contentDocument, win = doc.defaultView;
  const shown = el => { const r = el.getBoundingClientRect(); const s = win.getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'
      && el.checkVisibility({opacityProperty: false, visibilityProperty: true}); };
  const ownText = el => [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
  const path = el => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
    + (typeof el.className === 'string' && el.className ? '.' + el.className.trim().split(/\s+/).join('.') : '');
  const small = [];
  for (const el of doc.querySelectorAll('body *')) {
    if (!ownText(el) || !shown(el)) continue;
    const px = parseFloat(win.getComputedStyle(el).fontSize);
    // an SVG's text is drawn at its font size times the drawing's scale
    let scale = 1;
    const svg = el.closest('svg');
    if (svg && svg.viewBox && svg.viewBox.baseVal && svg.viewBox.baseVal.width) {
      scale = svg.getBoundingClientRect().width / svg.viewBox.baseVal.width;
      const par = svg.getAttribute('preserveAspectRatio') || '';
      if (!par.startsWith('none')) scale = Math.min(scale, svg.getBoundingClientRect().height / svg.viewBox.baseVal.height);
    }
    if (px * scale < 11.95) small.push(`${path(el)} ${(px * scale).toFixed(1)}px ${JSON.stringify(el.textContent.trim().slice(0, 30))}`);
  }
  // a chip: a box under 30px tall holding one short line of text and no control, drawn with its own fill or border
  // and rounded corners
  const chips = new Map(), fills = new Map();
  for (const el of doc.querySelectorAll('body *')) {
    if (!shown(el) || el.closest('button, input, select, textarea, svg, .pc, .ms-dialog, pre, code')) continue;
    if (['BUTTON', 'A', 'INPUT', 'SELECT', 'LABEL', 'SUMMARY', 'DETAILS'].includes(el.tagName)) continue;
    const s = win.getComputedStyle(el), r = el.getBoundingClientRect();
    const text = el.textContent.trim();
    if (!text || text.length > 40 || r.height >= 30 || r.height < 12 || el.querySelector('div, p, ul, table')) continue;
    // a block box is a row or a card, unless it is an item of a flex or grid row, which the browser reports as block
    // (a step's contribution beside its time, a count in a row of counts)
    const pd = el.parentElement ? win.getComputedStyle(el.parentElement).display : '';
    if ((s.display.startsWith('block') || s.display === 'flex' || s.display === 'grid') && !/flex|grid/.test(pd)) continue;
    const fill = s.backgroundColor !== 'rgba(0, 0, 0, 0)' && s.backgroundColor !== 'transparent';
    const border = parseFloat(s.borderTopWidth) > 0 && !s.borderTopColor.endsWith(', 0)');
    if (!(fill || border) || parseFloat(s.borderTopLeftRadius) <= 0) continue;
    const mono = /mono/i.test(s.fontFamily.split(',')[0]);
    const radius = parseFloat(s.borderTopLeftRadius) >= r.height / 2 - 0.5 ? 'round' : `${parseFloat(s.borderTopLeftRadius)}px`;
    const sig = `${Math.round(r.height)}px tall, ${radius} corners, ${s.fontSize} ${mono ? 'mono' : 'sans'} ${s.fontWeight}`;
    if (!chips.has(sig)) chips.set(sig, []);
    chips.get(sig).push(`${path(el)} ${JSON.stringify(text.slice(0, 24))}`);
    if (!fills.has(s.backgroundColor)) fills.set(s.backgroundColor, []);
    fills.get(s.backgroundColor).push(`${path(el)} ${JSON.stringify(text.slice(0, 24))}`);
  }
  // a time on its own (0.0s, 12.5s) in monospace
  const monoTimes = [...doc.querySelectorAll('body *')].filter(el => ownText(el) && shown(el)
    && /^\d+(\.\d+)?s$/.test(el.textContent.trim()) && /mono/i.test(win.getComputedStyle(el).fontFamily.split(',')[0]))
    .map(el => `${path(el)} ${JSON.stringify(el.textContent.trim())}`);
  // a label set in capitals or small capitals, or tracked out as an eyebrow, as the page draws it
  const caps = [...doc.querySelectorAll('body *')].filter(el => ownText(el) && shown(el)).filter(el => {
    const s = win.getComputedStyle(el);
    return s.textTransform === 'uppercase' || s.fontVariantCaps !== 'normal'
      || parseFloat(s.letterSpacing) > 0.011 * parseFloat(s.fontSize);
  }).map(el => `${path(el)} ${JSON.stringify(el.textContent.trim().slice(0, 24))}`);
  // the space between the main camera's video and the next camera's in the grid
  const grid = doc.querySelector('.cam-row.cam-grid');
  const vids = grid ? [...grid.querySelectorAll(':scope > .cam-cell')].filter(shown).map(c => c.querySelector('video'))
    .filter(Boolean) : [];
  const camGap = vids.length > 1 ? Math.round(vids[1].getBoundingClientRect().top - vids[0].getBoundingClientRect().bottom)
    : null;
  const words = ['Frame grids shown to the model', 'Deterministic checks', 'units not recorded',
                 'every check run on this episode'];
  const body = doc.body.innerText;
  const internal = words.filter(w => body.includes(w));
  const head = doc.getElementById('current-ep-reader');
  if (head && head.querySelector('.rn-note')) internal.push('a state note in the episode header: ' + head.innerText.slice(0, 60));
  const cards = [...doc.querySelectorAll('#ep-list .ep-card')];
  const unpainted = cards.length <= 200
    ? cards.filter(c => win.getComputedStyle(c).contentVisibility !== 'visible'
        || !c.checkVisibility({contentVisibilityAuto: true})).map(c => c.dataset.file) : [];
  // a card wholly outside the frame's view, where a card Chrome may skip would be skipped
  const below = cards.filter(c => c.getBoundingClientRect().top > win.innerHeight).length;
  return JSON.stringify({small, chips: [...chips.entries()], fills: [...fills.entries()], internal, cards: cards.length, unpainted, below, monoTimes, caps,
    camGap});
})()
"""

PILL = "24px tall, 6px corners, 12px sans 500"
# the pill's three fills (the site's tokens.css): white, solid black (--fg) for a success, the danger tint for a problem
FILLS = {"rgb(255, 255, 255)", "rgb(23, 23, 23)", "rgb(255, 238, 239)"}


def measure(browser: str, base: str, page: str, width: int, height: int = HEIGHT, timeout: float = 90.0,
            host: str = "layout-frame", script: str = MEASURE) -> dict:
    """SCRIPT (MEASURE) of PAGE in a frame WIDTH x HEIGHT px on the HOST page, once the page's own layout check
    (?check=layout) has finished."""
    src = page + ("&" if "?" in page else "?") + "check=layout"
    frame = f"{base}/{host}?" + urllib.parse.urlencode({"src": src, "w": width, "h": height})
    with tempfile.TemporaryDirectory() as profile:
        send, close = _devtools(browser, ["--headless=new", "--disable-gpu", "--no-sandbox", "--no-first-run",
                                          "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
                                          "--hide-scrollbars", "--disable-extensions", f"--user-data-dir={profile}",
                                          f"--window-size={max(width, 500) + 40},{height + 200}", "about:blank"])
        try:
            target = send("Target.createTarget", {"url": frame}, deadline=time.monotonic() + 60)["targetId"]
            deadline = time.monotonic() + timeout
            session = send("Target.attachToTarget", {"targetId": target, "flatten": True},
                           deadline=deadline)["sessionId"]
            done = ("(() => { const p = document.getElementById('layout-result');"
                    " return !!(p && p.dataset.state === 'done'); })()")
            while not send("Runtime.evaluate", {"expression": done, "returnByValue": True}, session,
                           deadline=deadline).get("result", {}).get("value"):
                assert time.monotonic() < deadline, f"the page at {width}px of {page} never finished drawing"
                time.sleep(0.2)
            if host == "embed-host":
                time.sleep(2)           # the frame takes the board's last posted height
            got = send("Runtime.evaluate", {"expression": script, "returnByValue": True}, session, deadline=deadline)
            assert "exceptionDetails" not in got, got
            return json.loads(got["result"]["value"])
        finally:
            close()


def two_cameras(board, clip_dir, file: str) -> None:
    """Give the episode FILE of BOARD a wrist camera beside its top camera, with its own clip in CLIP_DIR, so the page
    draws the two in one grid."""
    qa = board / "qa" / file
    rec = json.loads(qa.read_text())
    assert rec.get("camera_views") == ["exo"], rec.get("camera_views")
    rec["camera_views"], rec["camera_labels"] = ["exo", "left"], ["top", "left wrist"]
    qa.write_text(json.dumps(rec))
    stem = file.rsplit(".", 1)[0]
    clip = clips.clip_path(clip_dir, stem, "left")
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(clips.clip_path(clip_dir, stem, "exo").read_bytes())


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """MEASURE of every episode of the oversized board at each width, as it opens and with every fold open."""
    if chrome() is None or clips.tools.ffmpeg_or_none() is None:
        pytest.skip(f"no Google Chrome, Chromium or ffmpeg on this {platform.system()} machine")
    tmp = tmp_path_factory.mktemp("design")
    board, files = oversized_board(tmp, tmp / "clips")
    two_cameras(board, tmp / "clips", files[0])
    mp = pytest.MonkeyPatch()
    mp.setattr(serve, "Handler", DesignHandler)
    httpd, url = _serve(mp, board, tmp / "clips")
    try:
        out = []
        for f in files:
            for w in WIDTHS:
                for opened in (False, True):
                    page = f"/?ep={urllib.parse.quote(f)}" + ("&open=all" if opened else "")
                    out.append((f"{w}px {f}{' (every fold open)' if opened else ''}", measure(chrome(), url, page, w)))
        # the cards, in a frame short enough that the rail runs past its bottom
        short = [(f"{w}px x {CARD_HEIGHT}px", measure(chrome(), url, f"/?ep={urllib.parse.quote(files[0])}", w,
                                                       CARD_HEIGHT)) for w in WIDTHS]
        # the board embedded in a host page that sizes its frame
        embedded = [(f, measure(chrome(), url, f"/?embed=1&ep={urllib.parse.quote(f)}", EMBED_W, EMBED_H,
                                host="embed-host", script=EMBED)) for f in files]
        yield out, short, embedded
    finally:
        httpd.shutdown()
        httpd.server_close()
        mp.undo()


def test_no_text_under_12px(measured):
    measured = measured[0]
    bad = [f"{where}: {s}" for where, m in measured for s in m["small"]]
    assert not bad, "\n".join(bad)


def test_every_chip_is_the_site_pill(measured):
    measured = measured[0]
    bad = [f"{where}: {sig}: {', '.join(els[:4])}" for where, m in measured for sig, els in m["chips"] if sig != PILL]
    assert not bad, "\n".join(bad)


def test_every_chip_is_white_black_or_the_danger_tint(measured):
    measured = measured[0]
    # the check can fail: the board draws chips of every meaning (outcomes, issues, mistakes, contributions, counts)
    assert all(m["fills"] for _, m in measured), "no chip measured"
    bad = [f"{where}: {fill}: {', '.join(els[:4])}" for where, m in measured for fill, els in m["fills"]
           if fill not in FILLS]
    assert not bad, "\n".join(bad)


def test_no_internal_label_in_the_customer_view(measured):
    measured = measured[0]
    bad = [f"{where}: {w}" for where, m in measured for w in m["internal"]]
    assert not bad, "\n".join(bad)


def test_every_episode_card_is_painted(measured):
    measured = measured[1]
    # the check can fail: every frame holds cards, and some of them lie below its view
    assert all(m["cards"] and m["below"] for _, m in measured), [(w, m["cards"], m["below"]) for w, m in measured]
    bad = [f"{where}: {', '.join(m['unpainted'])}" for where, m in measured if m["unpainted"]]
    assert not bad, "\n".join(bad)


def test_times_are_not_monospace(measured):
    measured = measured[0]
    bad = [f"{where}: {t}" for where, m in measured for t in m["monoTimes"]]
    assert not bad, "\n".join(bad)


# the selectors that may set the mono face: identifiers a customer reads or copies, never a heading, a group title or
# a label written in words
IDENTIFIERS = {"code", ".mono", ".ph-board", "#current-ep-raw", ".dictionary-name", "#current-ep-reader .rn-i",
               ".pub-list .pub-kv .pub-k"}


def test_mono_only_on_identifiers_and_no_capital_labels():
    page = (Path(__file__).resolve().parents[1] / "board" / "index.html").read_text()
    css = re.sub(r"/\*.*?\*/", "", page[page.index("<style"):page.index("</style>")], flags=re.S)
    bad = []
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        sel = sel.strip()
        sels = {x.strip() for x in sel.split(",")}
        if re.search(r"var\(--mono\)|monospace", body) and not sel.endswith(":root") and not sels <= IDENTIFIERS:
            bad.append(f"the mono face on {sel!r}, which is not an identifier")
        # a sentence's first capital (::first-letter) is sentence case, not a capitals label
        if re.search(r"uppercase|small-caps", body) and not sel.endswith("::first-letter"):
            bad.append(f"capitals on {sel!r}")
        for v in re.findall(r"letter-spacing:\s*([\d.]+)em", body):
            if float(v) > 0.01:
                bad.append(f"{sel!r} tracked out by {v}em as an eyebrow")
    assert not bad, "\n".join(bad)


def test_no_label_drawn_in_capitals(measured):
    measured = measured[0]
    bad = [f"{where}: {c}" for where, m in measured for c in m["caps"]]
    assert not bad, "\n".join(bad)


def test_second_camera_stands_right_under_the_main_one(measured):
    measured = measured[0]
    gaps = [(where, m["camGap"]) for where, m in measured if m["camGap"] is not None]
    # the check can fail: the board has an episode with a second camera in the grid
    assert gaps, "no episode of the board shows two cameras in the grid"
    bad = [f"{where}: {g}px between the cameras" for where, g in gaps if not 0 <= g <= 2]
    assert not bad, "\n".join(bad)


def test_embedded_board_has_no_scroll_of_its_own(measured):
    measured = measured[2]
    bad = []
    for where, m in measured:
        if m["frame"] <= EMBED_H or abs(m["frame"] - m["body"]) > 1:
            bad.append(f"{where}: the host never sized the frame to the board ({m})")
        if m["scroll"] > 1:
            bad.append(f"{where}: the board scrolls {m['scroll']}px inside its frame")
        if m["video"] is not None and m["video"] > m["window"]:
            bad.append(f"{where}: the video grew with the frame to {m['video']}px in a {m['window']}px window")
    assert not bad, "\n".join(bad)
