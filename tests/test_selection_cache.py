"""The evidence selection rounds are sent so the provider can read them from its cache.

The provider caches a prompt only up to a cache breakpoint. Before this, a selection round began with the episode's own
recording context and carried no breakpoint, so none of 148 selection calls on a 31-episode ALOHA run read a cached
token, though round 2 repeats round 1's whole prompt (label/evidence_access.py selection_request).
"""
import io
import json

import numpy as np

from label import evidence_access as ea, harness, policy
from test_camera_timing import recording
import complete_reply


def _parts(body):
    return body['messages'][0]['content']


def answer(content):
    usage = {'prompt_tokens': 1000, 'completion_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 0},
             'completion_tokens_details': {'reasoning_tokens': 0}, 'cost': .01}
    return io.BytesIO(json.dumps({'usage': usage, 'choices': [{
        'finish_reason': 'stop', 'message': {'content': json.dumps(content)}}]}).encode())


def _breakpoints(parts):
    return [i for i, part in enumerate(parts) if 'cache_control' in part]


def _rounds(tmp_path, monkeypatch, key):
    ep = recording(tmp_path, np.arange(12) / 30)
    bodies = []

    def provider(request, timeout):
        if request.get_method() == 'GET':
            return io.BytesIO(json.dumps({'data': {'id': policy.SOL, 'endpoints': [{
                'context_length': 50000, 'pricing': {'prompt': '.000004', 'completion': '.00001'}}]}}).encode())
        body = json.loads(request.data)
        selection = 'FIELD INVENTORY' in json.dumps(body['messages'])
        bodies.append((selection, body))
        first = sum(s for s, _ in bodies) == 1
        return answer({'requests': [{'field_id': 'unknown-field', 'mode': 'metadata'}]} if selection and first
                      else {'requests': []} if selection else complete_reply.labels('The hand reaches.'))
    monkeypatch.setattr(harness.urllib.request, 'urlopen', provider)
    assert harness.run_batch([ep], tmp_path / 'out', keys=[key], concurrency=1, force=False, model=policy.SOL,
                             reasoning='medium', max_tokens=100, timeout=1, cell_w=128, max_spend=5.) == 0
    return [body for selection, body in bodies if selection]


def test_selection_rounds_put_the_fixed_instructions_first_and_reuse_round_one(tmp_path, monkeypatch):
    rounds = _rounds(tmp_path, monkeypatch, 'sk-or-test')
    assert len(rounds) == 2
    for body in rounds:
        parts = _parts(body)
        # the fixed instructions alone come before the first breakpoint: nothing of the episode
        assert parts[0]['type'] == 'text' and parts[0]['text'] == ea.SELECTION
        assert parts[0]['cache_control'] == {'type': 'ephemeral'}
        first, second = _breakpoints(parts)
        assert first == 0
        # the episode's context and frames sit between the two breakpoints, the inventory closes them
        assert parts[1]['text'].startswith('RECORDING CONTEXT')
        assert parts[second]['text'].startswith('FIELD INVENTORY\n')
    one, two = (_parts(body) for body in rounds)
    end = _breakpoints(one)[1]
    # round 2 is round 1's prompt, unchanged up to its second breakpoint, followed by what round 1 inspected
    assert end == len(one) - 1
    assert two[:end + 1] == one
    assert len(two) > len(one) and 'cache_control' not in json.dumps(two[end + 1:])


def test_a_direct_openai_call_carries_no_breakpoint(tmp_path, monkeypatch):
    rounds = _rounds(tmp_path, monkeypatch, 'sk-test')
    assert len(rounds) == 2
    for body in rounds:
        assert 'cache_control' not in json.dumps(body)
        assert _parts(body)[0]['text'] == ea.SELECTION
