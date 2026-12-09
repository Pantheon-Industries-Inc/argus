"""A capped batch holds what a final call can really cost, not the full --max-tokens (issue 286).

The final call used to send and reserve --max-tokens (64,000) of output, $0.64 on GPT-6.2 Sol, while Sol at high effort
wrote 11,366 to 14,039 tokens on React-lerobot. On four React episodes each final call held about $1.1 for a bill of
$0.23 to $0.33, so a capped run refused work its real spend allowed. A final call now first sends and reserves
policy.output_limit(FINAL_ANSWER_TOKENS[evidence], effort), and a reply cut off at that limit is sent again at the full
--max-tokens, which then reserves the full limit.
"""
import io
import json
import shutil

import pytest

from label import harness, policy
from test_label import _packed_episode
import complete_reply

SOL = 'openai/gpt-6.2-sol'


@pytest.fixture(autouse=True)
def _reader_in_process(monkeypatch):
    monkeypatch.setenv('ARGUS_READER_ISOLATION', '0')
    monkeypatch.setattr(harness, 'AUTO_RESEND_DELAYS_S', (0.0, 0.0))


def episodes(tmp_path, n, tag):
    """n prepared episodes, named episode_000000 onwards, each with its own packed sources."""
    root = tmp_path / tag
    root.mkdir()
    for i in range(n):
        src = tmp_path / f'{tag}_src{i}'
        src.mkdir()
        ep, _ = _packed_episode(src)
        shutil.move(str(ep), root / f'episode_{i:06d}')
    return sorted(root.iterdir())


def kind(request):
    text = json.dumps(json.loads(request.data)['messages'])
    return ('selection' if 'FIELD INVENTORY' in text else
            'cards' if 'A person will watch this recording with short cards' in text else 'final')


def reply(content, cost, finish='stop', out=None):
    usage = {'cost': cost, **({'completion_tokens': out} if out else {})}
    return io.BytesIO(json.dumps({'usage': usage, 'choices': [{
        'finish_reason': finish, 'message': {'content': content}}]}).encode())


def install(monkeypatch, sent, final):
    """A provider that answers every selection with no requests and each final call with final(limit)."""
    def transport(request, timeout):
        body = json.loads(request.data)
        what = kind(request)
        sent.append((what, body['max_completion_tokens']))
        if what == 'selection':
            return reply(json.dumps({'requests': []}), .002)
        if what == 'cards':
            return reply(json.dumps({'cards': []}), .002)
        return final(body['max_completion_tokens'])
    monkeypatch.setattr(harness.urllib.request, 'urlopen', transport)


def run(eps, out, **extra):
    return harness.run_batch(eps, out, keys=['sk-or-fixture'], concurrency=1, force=False, model=SOL,
                             reasoning='high', max_tokens=64000, timeout=1, cell_w=128, **extra)


def spy_holds(monkeypatch, holds):
    bound = harness.final_cost_bound
    def spy(content, max_tokens, **kw):
        value = bound(content, max_tokens, **kw)
        holds.append((max_tokens, value))
        return value
    monkeypatch.setattr(harness, 'final_cost_bound', spy)


def test_a_capped_batch_labels_every_episode_its_real_spend_allows(tmp_path, monkeypatch):
    # Each final call is billed $0.30 for 14,000 output tokens, as Sol high was on React-lerobot. A first pass with a
    # roomy cap measures the prompt part of one final hold. The capped pass then allows the first bill, the second
    # call's prompt part and 24,000 output tokens ($0.24), and $0.10 to spare: a hold of the full 64,000 ($0.64)
    # overruns it, so the old reservation refused the second episode although the cap covered what it really cost.
    sent, holds = [], []
    install(monkeypatch, sent, lambda limit: reply(json.dumps(complete_reply.labels('A hand reaches.')), .30,
                                                   out=14000))
    spy_holds(monkeypatch, holds)
    assert run(episodes(tmp_path, 1, 'probe'), tmp_path / 'probe_out', max_spend=50.) == 0
    assert [what for what, _ in sent] == ['final']        # no selection here, so only final holds count
    prompt = max(value - limit * 1e-5 for limit, value in holds)
    sent.clear()
    holds.clear()
    cap = .30 + prompt + 24_000 * 1e-5 + .10
    assert run(episodes(tmp_path, 2, 'units'), tmp_path / 'out', max_spend=cap) == 0
    out = tmp_path / 'out'
    assert sorted(p.name for p in out.glob('episode_*.json')) == ['episode_000000.json', 'episode_000001.json']
    assert not list(out.glob('noreply_*.json'))
    first = policy.output_limit(harness.FINAL_ANSWER_TOKENS["cameras"], 'high')
    assert first == 24_000 and [limit for what, limit in sent if what == 'final'] == [first, first]
    # every final hold is priced at the limit that call sent, never the full --max-tokens
    assert {limit for limit, _ in holds} == {first}
    billed = sum(harness.episode_cost(json.loads(p.read_text())) for p in out.glob('episode_*.json'))
    assert billed == pytest.approx(.60) and billed <= cap


def test_a_reply_cut_off_at_the_first_limit_is_sent_again_at_the_full_limit(tmp_path, monkeypatch):
    sent, holds = [], []
    def final(limit):
        if limit < 64000:
            return reply('{"task_summary": "A hand rea', .32, finish='length', out=limit)
        return reply(json.dumps(complete_reply.labels('A hand reaches.')), .45, out=40000)
    install(monkeypatch, sent, final)
    spy_holds(monkeypatch, holds)
    assert run(episodes(tmp_path, 1, 'units'), tmp_path / 'out', max_spend=5.) == 0
    assert [limit for what, limit in sent if what == 'final'] == [24_000, 64_000]
    # each send reserved the limit it carried
    assert [limit for limit, _ in holds] == [24_000, 64_000]
    record = json.loads((tmp_path / 'out' / 'episode_000000.json').read_text())
    assert record['parse_ok'] is True
    # the cut-off send stays on the bill
    assert harness.episode_cost(record) == pytest.approx(.32 + .45)
    assert [a.get('finish_reason') for a in record['final_cost_history']] == ['length']


def test_a_reply_cut_off_at_the_full_limit_is_not_sent_again(tmp_path, monkeypatch):
    sent = []
    install(monkeypatch, sent, lambda limit: reply('{"task_summary": "A hand rea', .10, finish='length', out=limit))
    assert run(episodes(tmp_path, 1, 'units'), tmp_path / 'out', max_spend=5.) != 0
    assert [limit for what, limit in sent if what == 'final'] == [24_000, 64_000]


def test_the_first_limit_is_set_per_evidence_kind():
    """Each evidence kind has its own first limit (FINAL_ANSWER_TOKENS), so a receipts-based cut for one kind leaves
    the other alone. OpenRouter holds every request's output limit against the account's in-flight budget, so the first
    limit decides how many requests one balance keeps in flight: 312 at 32,000 and 425 at 24,000 on a $256 balance."""
    assert harness.evidence_kind({'inspection_reason': 'touch'}) == 'touch'
    assert harness.evidence_kind({'native_tactile_frames': 12}) == 'touch'
    assert harness.evidence_kind({'inspection_reason': 'unrepresented', 'native_tactile_frames': 0}) == 'cameras'
    assert harness.final_output_limit(64000, 'high', {}, 'cameras') == 24_000
    assert harness.final_output_limit(64000, 'high', {}, 'touch') == 24_000
    cut = {**harness.FINAL_ANSWER_TOKENS, 'cameras': 8000}
    import unittest.mock
    with unittest.mock.patch.object(harness, 'FINAL_ANSWER_TOKENS', cut):
        assert harness.final_output_limit(64000, 'high', {}, 'cameras') == 16_000
        assert harness.final_output_limit(64000, 'high', {}, 'touch') == 24_000
    # a unit cut off before is sent at the full limit, whatever its kind
    cut_off = {'final_cost_history': [{'finish_reason': 'length'}]}
    assert harness.final_output_limit(64000, 'high', cut_off, 'touch') == 64_000


def test_an_ego_part_first_asks_for_room_for_every_instant_it_covers():
    """An Egocentric-10K part of 204s (408 instants at ego's 0.5s sampling) wrote 42,550 output tokens from GPT-6.1 Sol
    at high effort. The flat first limit of 24,000 cut every such part off and sent it twice, so each ego part was paid
    and waited for twice. Its first limit now covers what the part writes, and other rigs keep the flat limit."""
    def fields(rig, instants):
        return {'annotation_policy': {'rig': rig}, 'config': {'n_timesteps': instants}}
    # output tokens GPT-6.1 Sol wrote at high effort on Egocentric-10K parts, by the instants each part sampled
    measured = {408: 42_550, 473: 28_198, 287: 24_542, 280: 19_671, 178: 22_015, 177: 17_845}
    for instants, written in measured.items():
        assert harness.final_output_limit(64000, 'high', fields('ego_head', instants)) >= written
    # a part at the longest ego length (330s, 660 instants) asks for the whole --max-tokens, never more
    assert harness.final_output_limit(64000, 'high', fields('ego_head', 660)) == 64_000
    # a short ego clip, teleop and UMI keep the flat first limit at any part length
    assert harness.final_output_limit(64000, 'high', fields('ego_head', 40)) == 24_000
    assert harness.final_output_limit(64000, 'high', fields('teleop_arms', 300)) == 24_000
    assert harness.final_output_limit(64000, 'high', fields('handheld_gripper', 450)) == 24_000
    # a cut-off reply is still sent again at the full limit
    cut_off = {**fields('ego_head', 100), 'final_cost_history': [{'finish_reason': 'length'}]}
    assert harness.final_output_limit(64000, 'high', cut_off) == 64_000
