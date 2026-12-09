"""OpenRouter's rate limit waits 30 to 60 s on a budget of its own; a key out of credit or at its budget cap is retired,
and a run whose every key is retired that way stops sending and exits 75 for its caller to relaunch."""
import io
import json
import types
import urllib.error

import numpy as np
import pytest

from label import harness
import complete_reply
from conftest import ROOMY_CAP

SOL = 'openai/gpt-6-sol'
TEXT = [{'type': 'text', 'text': 'field descriptors'}]
OK = {'usage': {'cost': .01}, 'choices': [{'finish_reason': 'stop', 'message': {'content': '{}'}}]}
BUDGET_403 = {'error': {'code': 403, 'message': 'Key limit exceeded',
                        'metadata': {'limit_source': 'openrouter_key_limit'}}}
MODERATION_403 = {'error': {'code': 403, 'message': 'Your chosen model requires moderation and your input was flagged',
                            'metadata': {'reasons': ['harassment'], 'flagged_input': 'text'}}}
CREDIT_402 = {'error': {'code': 402, 'message': 'Insufficient credits',
                        'metadata': {'limit_source': 'openrouter_credits'}}}


def rejection(request, status, body, headers=None):
    return urllib.error.HTTPError(request.full_url, status, 'rejected', headers or {},
                                  io.BytesIO(json.dumps(body).encode()))


def replies(monkeypatch, *steps):
    """urlopen answering each send with the next step: an exception to raise or a dict to reply with; the last repeats."""
    sent, slept = [], []
    def provider(request, timeout):
        sent.append(request.get_header('Authorization'))
        step = steps[min(len(sent), len(steps)) - 1]
        step = step(request) if callable(step) else step
        if isinstance(step, Exception):
            raise step
        return io.BytesIO(json.dumps(step).encode())
    monkeypatch.setattr(harness.urllib.request, 'urlopen', provider)
    monkeypatch.setattr(harness.time, 'sleep', slept.append)
    return sent, slept


def test_http_429_waits_30_to_60_seconds_then_sends_again(monkeypatch, capsys):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 429, {'error': {'message': 'Rate limit exceeded'}}), OK)
    assert harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)['choices']
    assert len(sent) == 2 and len(slept) == 1 and 30 <= slept[0] <= 60
    assert 'rate limited (429): waiting' in capsys.readouterr().err


@pytest.mark.parametrize('stated,waited', [('90', 90.0), ('300', harness.RATE_LIMIT_MAX_WAIT_S)])
def test_a_longer_retry_after_is_honored_up_to_the_cap(monkeypatch, stated, waited):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 429, {}, {'Retry-After': stated}), OK)
    harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert slept == [waited]


def test_a_429_inside_a_200_reply_takes_the_rate_limit_wait(monkeypatch):
    refused = {'error': {'code': 429, 'message': 'model is temporarily rate-limited upstream'}}
    sent, slept = replies(monkeypatch, refused, OK)
    harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == 2 and len(slept) == 1 and 30 <= slept[0] <= 60


def test_a_zero_cost_rate_limited_provider_error_takes_the_rate_limit_wait(monkeypatch):
    failed = {'usage': {'cost': 0}, 'choices': [{'finish_reason': 'error',
              'error': {'code': 502, 'message': 'Provider returned error: Rate-limited upstream, retry shortly'}}]}
    sent, slept = replies(monkeypatch, failed, OK)
    harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == 2 and len(slept) == 1 and 30 <= slept[0] <= 60


def test_other_zero_cost_provider_errors_keep_the_short_backoff(monkeypatch):
    failed = {'usage': {'cost': 0}, 'choices': [{'finish_reason': 'error', 'error': {'message': 'upstream overloaded'}}]}
    sent, slept = replies(monkeypatch, failed, OK)
    harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert slept == [1.0]


def test_a_lasting_rate_limit_stops_after_its_attempts_unpaid(monkeypatch):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 429, {}))
    with pytest.raises(harness.DispatchError) as raised:
        harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == harness.RATE_LIMIT_ATTEMPTS == 8
    assert len(slept) == 7 and all(30 <= s <= 60 for s in slept)
    assert raised.value.verified_unpaid is True and not isinstance(raised.value, harness.KeyExhausted)


def test_a_500_keeps_the_old_backoff(monkeypatch):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 500, {}))
    with pytest.raises(harness.DispatchError):
        harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == harness.UNPAID_ATTEMPTS and slept == [4, 8, 16]


def test_a_budget_cap_403_retires_the_key_unpaid(monkeypatch):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 403, BUDGET_403))
    with pytest.raises(harness.KeyExhausted) as raised:
        harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == 1 and slept == []
    assert raised.value.verified_unpaid and raised.value.out_of_credit


def test_a_moderation_403_stays_a_refusal(monkeypatch):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 403, MODERATION_403))
    with pytest.raises(harness.DispatchError) as raised:
        harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == 1 and not isinstance(raised.value, harness.KeyExhausted)
    assert raised.value.verified_unpaid and raised.value.http_status == 403


def test_the_pool_raises_credit_exhausted_only_when_a_retired_key_ran_out_of_credit():
    revoked = harness.KeyPool(['sk-or-a'])
    revoked.retire('sk-or-a', 'HTTP 401')
    assert revoked.take() is None
    spent = harness.KeyPool(['sk-or-a', 'sk-or-b'])
    spent.retire('sk-or-a', 'HTTP 401')
    spent.retire('sk-or-b', 'HTTP 402', credit=True)
    with pytest.raises(harness.CreditExhausted) as raised:
        spent.take()
    assert isinstance(raised.value, harness.KeyExhausted) and raised.value.verified_unpaid


def batch(tmp_path, monkeypatch, keys, refuse):
    """One recording labelled with these keys; refuse(key) gives (status, body) for a key the provider refuses."""
    from test_camera_timing import recording
    ep = recording(tmp_path, np.arange(12) / 30)
    sent = []
    def provider(request, timeout):
        key = request.get_header('Authorization').split()[-1]
        sent.append(key)
        refused = refuse(key)
        if refused:
            raise rejection(request, *refused)
        selection = 'FIELD INVENTORY' in json.dumps(json.loads(request.data)['messages'])
        content = {'requests': []} if selection else complete_reply.labels('The hand reaches.')
        return io.BytesIO(json.dumps({'usage': {'cost': .01}, 'choices': [{
            'finish_reason': 'stop', 'message': {'content': json.dumps(content)}}]}).encode())
    monkeypatch.setattr(harness.urllib.request, 'urlopen', provider)
    monkeypatch.setattr(harness.time, 'sleep', lambda seconds: None)
    out = tmp_path / 'out'
    rc = harness.run_batch([ep], out, keys=keys, concurrency=1, force=False, max_spend=ROOMY_CAP,
                           model=harness.DEFAULT_MODEL, reasoning='medium', max_tokens=100, timeout=1, cell_w=128)
    return rc, sent, out, ep


def test_a_402_with_another_key_left_fails_over(tmp_path, monkeypatch):
    rc, sent, out, ep = batch(tmp_path, monkeypatch, ['sk-or-empty', 'sk-or-good'],
                              lambda key: (402, CREDIT_402) if key == 'sk-or-empty' else None)
    assert rc == 0 and sent[0] == 'sk-or-empty' and set(sent[1:]) == {'sk-or-good'}


@pytest.mark.parametrize('status,body', [(402, CREDIT_402), (403, BUDGET_403)])
def test_the_last_key_out_of_credit_exits_75(tmp_path, monkeypatch, capsys, status, body):
    rc, sent, out, ep = batch(tmp_path, monkeypatch, ['sk-or-empty'], lambda key: (status, body))
    assert rc == harness.CREDIT_EXHAUSTED_EXIT == 75 and sent == ['sk-or-empty']
    assert 'CREDIT_EXHAUSTED: every key is out of credit or at its budget cap' in capsys.readouterr().err
    noreply = json.loads((out / f'noreply_{ep.name}.json').read_text())
    assert noreply['no_reply_kind'] == 'credit_exhausted' and noreply['no_reply'].startswith('every key is retired')


def test_every_key_revoked_is_a_failure_not_an_outage(tmp_path, monkeypatch):
    rc, sent, out, ep = batch(tmp_path, monkeypatch, ['sk-or-revoked'], lambda key: (401, {'error': {'code': 401}}))
    assert rc == 1


def test_the_run_wrapper_passes_75_on_and_says_why(tmp_path, monkeypatch, capsys):
    from label import run as run_mod
    monkeypatch.setattr(run_mod.subprocess, 'run', lambda *a, **kw: types.SimpleNamespace(returncode=75))
    monkeypatch.setattr(run_mod, 'stitch', lambda *a: None)
    monkeypatch.setattr(run_mod, 'finalize', lambda *a: None)
    info = {'kind': 'dry', 'run_id': 'r', 'status': 'exit 75', 'cost_usd': 0, 'episodes_done': 0,
            'episodes_failed': 0, 'footage_hours': 0, 'usd_per_hour': None}
    assert run_mod.finish(tmp_path, info, ['true'], tmp_path, 'w') == 75
    assert 'CREDIT_EXHAUSTED:' in capsys.readouterr().err


IN_FLIGHT_402 = {'error': {'code': 402, 'message': 'This request would exceed your available credits given your current '
                                                   'in-flight requests. Retry after in-flight requests settle, or add credits.',
                           'metadata': {'reason': 'in_flight_budget_exhausted',
                                        'limit_source': 'openrouter_in_flight_budget'}}}
WEIGHT_402 = {'error': {'code': 402, 'message': 'This request alone would exceed your available credits.',
                        'metadata': {'reason': 'weight_exceeds_budget', 'limit_source': 'openrouter_credits'}}}


def test_a_full_in_flight_budget_waits_and_sends_again_without_retiring_the_key(monkeypatch):
    """OpenRouter refuses a request past the account's in-flight budget with 402 (in_flight_budget_exhausted), which
    the harness read as a key out of credit: under many requests at once it retired every key and paused the job."""
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 402, IN_FLIGHT_402, {'Retry-After': '5'}), OK)
    assert harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)['choices']
    assert len(sent) == 2 and len(slept) == 1 and 30 <= slept[0] <= 60


def test_a_lasting_full_budget_stops_unpaid_and_leaves_the_key(monkeypatch):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 402, IN_FLIGHT_402))
    with pytest.raises(harness.DispatchError) as raised:
        harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == harness.RATE_LIMIT_ATTEMPTS and not isinstance(raised.value, harness.KeyExhausted)
    assert raised.value.verified_unpaid is True


def test_a_request_larger_than_the_whole_budget_is_still_out_of_credit(monkeypatch):
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 402, WEIGHT_402))
    with pytest.raises(harness.KeyExhausted) as raised:
        harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)
    assert len(sent) == 1 and slept == [] and raised.value.out_of_credit


def test_a_full_in_flight_budget_waits_at_the_flex_tier_too(monkeypatch):
    from label import tier
    tier.configure('flex', True)
    try:
        sent, slept = replies(monkeypatch, lambda r: rejection(r, 402, IN_FLIGHT_402), OK)
        assert harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)['choices']
        assert len(sent) == 2 and len(slept) == 1 and 30 <= slept[0] <= 60
    finally:
        tier.configure(None, False)


def test_the_in_flight_case_is_read_from_its_limit_source(monkeypatch):
    """OpenRouter says to branch on metadata.limit_source; a body naming only it still takes the wait."""
    only_source = {'error': {'code': 402, 'message': 'busy', 'metadata': {'limit_source': 'openrouter_in_flight_budget'}}}
    sent, slept = replies(monkeypatch, lambda r: rejection(r, 402, only_source), OK)
    assert harness.call_model_once(TEXT, SOL, 'low', 'sk-or-test', 10, 5)['choices']
    assert len(sent) == 2 and len(slept) == 1
