"""No client-side timeout ends a reply the provider is still sending, and a dead connection is closed within minutes
(label/harness.py OPENROUTER_SILENT_LIMIT_S).

A fake provider on localhost answers the way OpenRouter answers a request that is not streamed: headers at once, then a
whitespace byte about every 3s while the model works (measured 2026-12-09 on GPT-6.2 Sol at high reasoning), then the
reply. Every duration is written in real seconds and multiplied by SCALE, so a 20 minute reply takes about 5 seconds
here."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from label import harness
from label.errors import DispatchError

SCALE = 0.004                 # test seconds per real second
KEEPALIVE_EVERY_S = 3         # a keepalive byte this often while the model works, as OpenRouter sends them
REASONING_S = 300             # how long keepalives come before the reply, or before the connection dies
REPLY = {'id': 'gen-fake', 'model': 'openai/gpt-6.1-sol', 'provider': 'OpenAI',
         'choices': [{'finish_reason': 'stop', 'message': {'content': '{"timeline": []}'}}],
         'usage': {'cost': 0.5, 'prompt_tokens': 10, 'completion_tokens': 5}}


class _Provider:
    """A local chat-completions endpoint whose reply shape each test sets: keepalives for keepalive_s, then
    silence for silent_s (forever when None), then the reply, unless the request is an evidence selection."""

    def __init__(self, silent_s):
        self.silent_s = silent_s
        self.finals = 0
        self.stop = threading.Event()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                from tests.test_label import _accounted_evidence_selection
                selection = _accounted_evidence_selection(body['messages'][0]['content'])
                if selection is not None:
                    self.wfile.write(json.dumps(selection).encode())
                    return
                provider.finals += 1
                sent = 0.0
                while sent < REASONING_S * SCALE and not provider.stop.is_set():
                    self.wfile.write(b'\n')            # whitespace before a JSON body, as a keepalive
                    self.wfile.flush()
                    provider.stop.wait(KEEPALIVE_EVERY_S * SCALE)
                    sent += KEEPALIVE_EVERY_S * SCALE
                if provider.silent_s is None:
                    provider.stop.wait(60)
                    return
                provider.stop.wait(provider.silent_s * SCALE)
                self.wfile.write(json.dumps(REPLY).encode())

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}/api/v1/chat/completions'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def provider(monkeypatch):
    made = []

    def make(silent_s):
        made.append(_Provider(silent_s))
        monkeypatch.setattr(harness, 'OPENROUTER_URL', made[-1].url)
        return made[-1]
    yield make
    for p in made:
        p.close()


def _short_limit(monkeypatch):
    # the measured floor, scaled with every other duration; raising=False so the test runs, and fails, on a harness
    # without it
    monkeypatch.setattr(harness, 'OPENROUTER_SILENT_LIMIT_S', 185 * SCALE, raising=False)


@pytest.mark.parametrize('reasoning_s', [300, 1200], ids=['5min-reply', '20min-reply'])
def test_a_live_reply_is_never_cut_off(provider, monkeypatch, reasoning_s):
    """A reply that keeps sending a byte every 3s is never cut, however long it takes in total."""
    _short_limit(monkeypatch)
    monkeypatch.setattr(sys.modules[__name__], 'REASONING_S', reasoning_s)
    provider(0)
    resp = harness.call_model_once([{'type': 'text', 'text': 'label this'}], 'openai/gpt-6.2-sol', 'high',
                                   'sk-or-fake', 1000, 0)
    assert resp['choices'][0]['message']['content'] == '{"timeline": []}'


def test_a_default_openrouter_request_waits_minutes_not_hours_for_a_byte(monkeypatch):
    """2026-12-09: a request whose connection went dead held its episode, with the socket timeout at 6060s. An
    OpenRouter request's socket now waits at most a minute past Cloudflare's own 125s idle limit, about 60 times the
    longest gap measured between bytes of a live reply; a request sent straight to OpenAI keeps the long wait."""
    waits = {}

    def urlopen(req, timeout=None):
        waits[req.full_url] = timeout
        raise TimeoutError('timed out')
    monkeypatch.setattr(harness.urllib.request, 'urlopen', urlopen)
    for key in ('sk-or-fake', 'sk-fake'):
        with pytest.raises(DispatchError):
            harness.call_model_once([{'type': 'text', 'text': 'label this'}], 'openai/gpt-6.2-sol', 'high', key, 1000, 0)
    assert 30 * 3.1 <= waits[harness.OPENROUTER_URL] <= 185
    assert waits[harness.OPENAI_URL] >= 6000


def test_a_silent_connection_is_closed_as_ours(provider, monkeypatch):
    # the fake provider stops sending anything after its keepalives
    _short_limit(monkeypatch)
    provider(None)
    with pytest.raises(DispatchError) as caught:
        harness.call_model_once([{'type': 'text', 'text': 'label this'}], 'openai/gpt-6.2-sol', 'high',
                                'sk-or-fake', 1000, 0)
    error = caught.value
    assert error.client_timeout and error.stage == 'unknown' and not error.verified_unpaid
    assert 'our client closed the connection after 0.74s' in str(error)


def test_our_timeout_is_recorded_apart_from_a_provider_failure(provider, monkeypatch, resends_used_up,
                                                               inspect_every_field, tmp_path):
    from tests.test_label import _packed_episode
    _short_limit(monkeypatch)
    provider(None)
    ep, _ = _packed_episode(tmp_path)
    out = tmp_path / 'out'
    assert harness.run_batch([ep], out, keys=['sk-or-fake'], concurrency=1, force=False, model='openai/gpt-6-astra',
                             reasoning='medium', max_tokens=2000, timeout=1, cell_w=128, max_spend=20) == 1
    record = json.loads((out / f'noreply_{ep.name}.json').read_text())
    assert record['no_reply_kind'] == 'client_timeout' and record['final_dispatch_outcome'] == 'unverified'
    assert 'our client closed the connection' in record['no_reply']
    assert harness.client_timeout(record) and harness.provider_failure(record) is None
    monkeypatch.setattr(harness, 'AUTO_RESENDS', 2)
    assert harness.auto_resend(record).startswith('our client closed a dead connection')
    from board.to_board import label_failed
    assert label_failed(record)['no_reply_kind'] == 'client_timeout'



def test_a_dead_connection_is_sent_again_once_and_both_holds_stay_against_the_cap(provider, monkeypatch, tmp_path):
    """A request whose connection goes dead is closed, sent again once, and then left for --retry-received: never a
    third time. OpenRouter may have billed the cut-off attempt, so its hold stays in the billing history and against
    the spend cap; the customer pays for labelled episodes only, so nothing reaches them twice."""
    from tests.test_label import _packed_episode
    _short_limit(monkeypatch)
    monkeypatch.setattr(harness, 'AUTO_RESEND_DELAYS_S', (0.0, 0.0))
    monkeypatch.setattr(harness, 'openrouter_generation', lambda *a, **k: None)   # the cut-off charge stays unknown
    made = provider(None)
    ep, _ = _packed_episode(tmp_path)
    out = tmp_path / 'out'
    assert harness.run_batch([ep], out, keys=['sk-or-fake'], concurrency=1, force=False, model='openai/gpt-6-astra',
                             reasoning='medium', max_tokens=2000, timeout=0, cell_w=128, max_spend=20) == 1
    assert made.finals == 2
    record = json.loads((out / f'noreply_{ep.name}.json').read_text())
    assert harness.client_timeout(record) and harness.dispatched_attempts(record) == 2
    held = record['final_cost_history']
    assert len(held) == 1 and held[0]['final_reserved_usd'] > 0
    assert harness.auto_resend(record) is None
    assert harness.resend_limit('our client closed a dead connection: timed out') == 1

@pytest.mark.parametrize('no_reply, ours', [
    ('DispatchError: model call failed after 1 HTTP attempts: TimeoutError: The read operation timed out', True),
    ('DispatchError: model call failed after 1 HTTP attempts: IncompleteRead: IncompleteRead(561 bytes read)', False),
    ('DispatchError: model call failed after 6 HTTP attempts: HTTP 504: {"error": "TimeoutError upstream"}', False),
    ('final model call has no verified response', False),
])
def test_records_written_before_the_kind_was_named(no_reply, ours):
    record = {'parse_ok': False, 'final_dispatch_outcome': 'unverified', 'no_reply': no_reply}
    assert bool(harness.client_timeout(record)) is ours
    assert (harness.provider_failure(record) is None) is ours
