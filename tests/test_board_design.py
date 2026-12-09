"""The board's customer view holds the design system it was built to: every piece of text at 12px or more, every chip one
of two shapes, no internal label, and every episode card painted.

Each check opens the oversized board of tests/test_layout_fits.py in headless Chrome, at a phone's width and a desktop's,
once as each episode opens and once with every fold open, waits for the page's own layout check to finish (so the
episode is fully drawn), then measures the page inside its frame:
- text: every element that holds visible text, and every SVG text, has a computed font size of 12px or more;
- chips: every small labelled box (a short line of text on its own fill or border, under 30px tall) is either the tag
  (20px tall, 4px corners, 12px Geist Mono) or the status pill (22px tall, fully round, 12px Geist), and nothing else;
- words: the customer view never shows a label that names our internals ("Frame grids shown to the model",
  "Deterministic checks", "units not recorded", "every check run on this episode"), and the episode header never
  carries a check's state note;
- cards: in a list short enough to paint whole (200 cards or fewer), every episode card in the rail is painted and
  none is left for Chrome to skip under content-visibility, measured in a frame short enough that some cards lie below
  its view. A card Chrome skips is an empty box wherever Chrome decides it is off screen: in a board embedded low on
  a job page, and in a full-page capture.
Without Chrome or ffmpeg the test is skipped."""
from __future__ import annotations

import json
import platform
import tempfile
import time
import urllib.parse

import pytest

from board import clips, serve
from test_board_serve import _serve
from test_layout_fits import FramedHandler, _devtools, chrome, oversized_board

WIDTHS = (390, 1440)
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
  const chips = new Map();
  for (const el of doc.querySelectorAll('body *')) {
    if (!shown(el) || el.closest('button, input, select, textarea, svg, .pc, .ms-dialog, pre, code')) continue;
    if (['BUTTON', 'A', 'INPUT', 'SELECT', 'LABEL', 'SUMMARY', 'DETAILS'].includes(el.tagName)) continue;
    const s = win.getComputedStyle(el), r = el.getBoundingClientRect();
    const text = el.textContent.trim();
    if (!text || text.length > 40 || r.height >= 30 || r.height < 12 || el.querySelector('div, p, ul, table')) continue;
    if (s.display.startsWith('block') || s.display === 'flex' || s.display === 'grid') continue;
    const fill = s.backgroundColor !== 'rgba(0, 0, 0, 0)' && s.backgroundColor !== 'transparent';
    const border = parseFloat(s.borderTopWidth) > 0 && !s.borderTopColor.endsWith(', 0)');
    if (!(fill || border) || parseFloat(s.borderTopLeftRadius) <= 0) continue;
    const mono = /mono/i.test(s.fontFamily.split(',')[0]);
    const radius = parseFloat(s.borderTopLeftRadius) >= r.height / 2 - 0.5 ? 'round' : `${parseFloat(s.borderTopLeftRadius)}px`;
    const sig = `${Math.round(r.height)}px tall, ${radius} corners, ${s.fontSize} ${mono ? 'mono' : 'sans'} ${s.fontWeight}`;
    if (!chips.has(sig)) chips.set(sig, []);
    chips.get(sig).push(`${path(el)} ${JSON.stringify(text.slice(0, 24))}`);
  }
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
  return JSON.stringify({small, chips: [...chips.entries()], internal, cards: cards.length, unpainted, below});
})()
"""

TAG = "20px tall, 4px corners, 12px mono 500"
STATUS = "22px tall, round corners, 12px sans 500"


def measure(browser: str, base: str, page: str, width: int, height: int = HEIGHT, timeout: float = 90.0) -> dict:
    """MEASURE of PAGE in a frame WIDTH x HEIGHT px, once the page's own layout check (?check=layout) has finished."""
    src = page + ("&" if "?" in page else "?") + "check=layout"
    frame = f"{base}/layout-frame?" + urllib.parse.urlencode({"src": src, "w": width, "h": height})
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
            got = send("Runtime.evaluate", {"expression": MEASURE, "returnByValue": True}, session, deadline=deadline)
            assert "exceptionDetails" not in got, got
            return json.loads(got["result"]["value"])
        finally:
            close()


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """MEASURE of every episode of the oversized board at each width, as it opens and with every fold open."""
    if chrome() is None or clips.tools.ffmpeg_or_none() is None:
        pytest.skip(f"no Google Chrome, Chromium or ffmpeg on this {platform.system()} machine")
    tmp = tmp_path_factory.mktemp("design")
    board, files = oversized_board(tmp, tmp / "clips")
    mp = pytest.MonkeyPatch()
    mp.setattr(serve, "Handler", FramedHandler)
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
        yield out, short
    finally:
        httpd.shutdown()
        httpd.server_close()
        mp.undo()


def test_no_text_under_12px(measured):
    measured = measured[0]
    bad = [f"{where}: {s}" for where, m in measured for s in m["small"]]
    assert not bad, "\n".join(bad)


def test_every_chip_is_the_tag_or_the_status_pill(measured):
    measured = measured[0]
    bad = [f"{where}: {sig}: {', '.join(els[:4])}" for where, m in measured for sig, els in m["chips"]
           if sig not in (TAG, STATUS)]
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
