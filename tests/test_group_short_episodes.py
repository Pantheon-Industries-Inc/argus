"""Short episodes sent several to a request (label/groups.py, harness --group-short-episodes).

On 2026-12-09, at GPT-6.1 Sol flex and high effort, one request per episode cost $8.16 of output per footage hour on
SO-101 (7s episodes) and $12.17 on UMI (9s episodes), mostly reasoning that every request repeats. Ten episodes to a
request cost $3.62 and $4.47. These tests run the real harness against a fake provider on localhost: one request holds
both episodes, each episode gets its own record with its own labels and its share of the one charge, and an episode
the reply leaves out is labelled alone with the group's charge carried in its billing history."""
import json
import re
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from label import groups, harness
from label.dictionary_stage import output_spend, output_spend_complete
from tests import complete_reply

EPISODE = re.compile(r'=== EPISODE (episode_\d+) ===')
GROUP_COST, ALONE_COST = 0.30, 0.20


class _Provider:
    """Answers a grouped request with one object per episode it names (leaving out those in omit), and a request of
    one episode with that episode's object. Every task summary names its episode, so a label carried into the wrong
    record shows."""

    def __init__(self):
        self.finals, self.omit, self.turn_away, self.turn_away_status = [], set(), 0, 503
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                provider.finals.append(body)
                if provider.turn_away:
                    # the provider refuses the request before it runs (no capacity, overloaded): nothing is billed
                    provider.turn_away -= 1
                    data = json.dumps({'error': {'code': provider.turn_away_status, 'message': 'refused'}}).encode()
                    self.send_response(provider.turn_away_status)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                text = '\n'.join(part.get('text', '') for part in body['messages'][0]['content']
                                 if part.get('type') == 'text')
                names = EPISODE.findall(text)
                if names:
                    content = json.dumps({'episodes': {n: complete_reply.labels(f'Summary of {n}.', request=text)
                                                       for n in names if n not in provider.omit}})
                    cost = GROUP_COST
                else:
                    content = complete_reply.text('Summary of the episode sent alone.', request=text)
                    cost = ALONE_COST
                data = json.dumps({'id': f'gen-{len(provider.finals)}', 'model': 'openai/gpt-6-astra',
                                   'provider': 'OpenAI', 'choices': [{'finish_reason': 'stop',
                                                                      'message': {'content': content}}],
                                   'usage': {'cost': cost, 'prompt_tokens': 1000, 'completion_tokens': 200}}).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.url = f'http://127.0.0.1:{self.server.server_address[1]}/api/v1/chat/completions'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def provider(monkeypatch):
    p = _Provider()
    monkeypatch.setattr(harness, 'OPENROUTER_URL', p.url)
    yield p
    p.close()


def _two_episodes(tmp_path):
    from tests.test_label import _packed_episode
    first, _ = _packed_episode(tmp_path)
    root = tmp_path / 'units'
    root.mkdir()
    shutil.move(str(first), root / 'episode_000007')
    shutil.copytree(root / 'episode_000007', root / 'episode_000008')
    return [root / 'episode_000007', root / 'episode_000008']


def _run(tmp_path, episodes, **kw):
    out = tmp_path / 'out'
    code = harness.run_batch(episodes, out, keys=['sk-or-fake'], concurrency=2, force=False,
                             model='openai/gpt-6-astra', reasoning='medium', max_tokens=20000, timeout=5, cell_w=128,
                             max_spend=20, group_short_episodes=5, **kw)
    return code, out


def _record(out, ep):
    return json.loads((out / f'{ep.name}.json').read_text())


def test_short_episodes_share_one_request_and_keep_their_own_records(provider, tmp_path):
    episodes = _two_episodes(tmp_path)
    code, out = _run(tmp_path, episodes)
    assert code == 0
    assert len(provider.finals) == 1                      # both episodes in one request
    sent = '\n'.join(p.get('text', '') for p in provider.finals[0]['messages'][0]['content'] if p.get('type') == 'text')
    assert EPISODE.findall(sent) == ['episode_000007', 'episode_000008']
    # the shared instructions go once, each episode's own description twice in all
    assert sent.count('HOW TO LABEL.') == 1 and sent.count('THE EPISODE TO LABEL.') == 2
    shares = []
    for ep in episodes:
        record = _record(out, ep)
        assert record['parse_ok'] is True and harness.annotation_complete(record)
        assert record['labels']['task_summary'] == f'Summary of {ep.name}.'      # its own object, no other's
        assert record['group']['members'] == ['episode_000007', 'episode_000008']
        assert record['group']['usage']['cost_usd'] == pytest.approx(GROUP_COST)
        if 'camera_observations' in record:
            assert record['camera_observations']['provenance']['method'] == harness.GROUP_METHOD
        # the record is checked and rebuilt like any other: its receipt names its own images
        assert record['config']['request_images']['dispatch_status'] == 'response_received'
        shares.append(record['usage']['est_cost_usd'])
        assert not (out / f'noreply_{ep.name}.json').exists()
    # one charge, split by footage, adds up to what the provider billed
    assert sum(shares) == pytest.approx(GROUP_COST)
    assert output_spend_complete(out) and output_spend(out) == pytest.approx(GROUP_COST)
    # a resume finds both done and sends nothing
    code, _ = _run(tmp_path, episodes)
    assert code == 0 and len(provider.finals) == 1


def test_an_episode_the_group_reply_leaves_out_is_labelled_alone_carrying_its_share(provider, tmp_path):
    episodes = _two_episodes(tmp_path)
    provider.omit = {'episode_000008'}
    code, out = _run(tmp_path, episodes)
    assert code == 0
    assert len(provider.finals) == 2
    alone = '\n'.join(p.get('text', '') for p in provider.finals[1]['messages'][0]['content'] if p.get('type') == 'text')
    assert not EPISODE.findall(alone)                     # the second request is that episode's own
    kept, resent = _record(out, episodes[0]), _record(out, episodes[1])
    assert kept['labels']['task_summary'] == 'Summary of episode_000007.'
    assert resent['labels']['task_summary'] == 'Summary of the episode sent alone.'
    group_charge = resent['final_cost_history'][0]
    assert group_charge['group']['members'] == ['episode_000007', 'episode_000008']
    assert 'no object' in group_charge['no_reply']
    share = group_charge['usage']['est_cost_usd']
    assert share + kept['usage']['est_cost_usd'] == pytest.approx(GROUP_COST)
    assert harness.episode_cost(resent) == pytest.approx(share + ALONE_COST)
    assert output_spend(out) == pytest.approx(GROUP_COST + ALONE_COST)


def _names_sent(body):
    return EPISODE.findall('\n'.join(p.get('text', '') for p in body['messages'][0]['content'] if p.get('type') == 'text'))


def test_a_group_the_provider_turns_away_stays_a_group_and_is_never_sent_one_at_a_time(provider, tmp_path, monkeypatch):
    # A grouped request the provider turned away before it ran (no capacity, rate limited, overloaded) sent its
    # episodes one at a time in the same run, ten requests to a provider that had just refused one, and a resume found
    # them sent before and labelled them alone again: SO-101 at $11.31 per footage hour against $6.42 grouped. Turned
    # away, a group bills nothing, so its episodes stay unlabelled and unpaid, and a resume sends the group again.
    monkeypatch.setattr(harness.time, 'sleep', lambda s: None)
    episodes = _two_episodes(tmp_path)
    provider.turn_away = 10 ** 6
    code, out = _run(tmp_path, episodes)
    assert code != 0 and provider.finals
    assert all(_names_sent(body) == ['episode_000007', 'episode_000008'] for body in provider.finals)
    for ep in episodes:
        assert not (out / f'{ep.name}.json').exists()
        noreply = json.loads((out / f'noreply_{ep.name}.json').read_text())
        assert noreply['final_dispatch_outcome'] == 'not dispatched' and harness.episode_cost(noreply) == 0
        assert harness.never_billed(harness.billing_record(out, f'{ep.name}.json'))
    assert output_spend(out) == 0
    provider.turn_away = 0
    provider.finals.clear()
    code, out = _run(tmp_path, episodes)
    assert code == 0 and [_names_sent(body) for body in provider.finals] == [['episode_000007', 'episode_000008']]
    for ep in episodes:
        record = _record(out, ep)
        assert record['parse_ok'] is True and record['labels']['task_summary'] == f'Summary of {ep.name}.'
    assert output_spend(out) == pytest.approx(GROUP_COST)


def test_a_group_refused_for_any_other_reason_still_goes_one_at_a_time(provider, tmp_path, monkeypatch):
    # an invalid request (400) also bills nothing, but sent again as a group it fails the same way: only a refusal for
    # lack of room (harness.turned_away) holds the group back, and only those episodes carry no_reply_kind turned_away
    monkeypatch.setattr(harness.time, 'sleep', lambda s: None)
    episodes = _two_episodes(tmp_path)
    provider.turn_away, provider.turn_away_status = 1, 400
    code, out = _run(tmp_path, episodes)
    assert code == 0 and [len(_names_sent(body)) for body in provider.finals] == [2, 0, 0]
    assert all(_record(out, ep)['parse_ok'] is True for ep in episodes)
    provider.finals.clear()
    (tmp_path / 'again').mkdir()
    episodes = _two_episodes(tmp_path / 'again')
    provider.turn_away, provider.turn_away_status = 10 ** 6, 400
    code, out = _run(tmp_path / 'again', episodes)
    for ep in episodes:
        assert json.loads((out / f'noreply_{ep.name}.json').read_text()).get('no_reply_kind') != 'turned_away'
    provider.turn_away, provider.turn_away_status = 10 ** 6, 429
    (tmp_path / 'away').mkdir()
    episodes = _two_episodes(tmp_path / 'away')
    code, out = _run(tmp_path / 'away', episodes)
    for ep in episodes:
        assert json.loads((out / f'noreply_{ep.name}.json').read_text())['no_reply_kind'] == 'turned_away'


def test_a_group_held_above_the_spend_cap_is_sent_in_parts_that_fit(provider, tmp_path, monkeypatch, capsys):
    # staging release 3 (2026-12-09): a group of seven held $5.54 against a label call's $5.40 share of the cap, so
    # the reservation was refused and all seven went one at a time; a group that does not fit is split, never dropped
    episodes = _two_episodes(tmp_path)
    for name in ('episode_000009', 'episode_000010'):
        shutil.copytree(episodes[0], episodes[0].parent / name)
        episodes.append(episodes[0].parent / name)
    monkeypatch.setattr(harness, 'group_bound', lambda ids, *a, **kw: (0.9 * len(ids), 20000))
    out = tmp_path / 'out'
    code = harness.run_batch(episodes, out, keys=['sk-or-fake'], concurrency=2, force=False,
                             model='openai/gpt-6-astra', reasoning='medium', max_tokens=20000, timeout=5, cell_w=128,
                             max_spend=2.5, group_short_episodes=5)
    assert code == 0
    sent = [EPISODE.findall('\n'.join(p.get('text', '') for p in body['messages'][0]['content']
                                       if p.get('type') == 'text')) for body in provider.finals]
    assert sorted(map(len, sent)) == [2, 2]
    assert all(_record(out, ep)['parse_ok'] is True for ep in episodes)
    log = capsys.readouterr().out
    assert ('grouping: 4 episodes in one request would hold $3.60, over the $2.50 the spend cap leaves; '
            'sent as 2+2') in log


def test_the_log_says_why_each_episode_left_out_of_a_group_went_alone(provider, tmp_path, monkeypatch, capsys):
    episodes = _two_episodes(tmp_path)
    monkeypatch.setattr(groups, 'ineligible', lambda request, fields: 'its sensor evidence is inspected')
    code, out = _run(tmp_path, episodes)
    assert code == 0 and len(provider.finals) == 2
    assert 'grouping: labelled one at a time because its sensor evidence is inspected (2)' in capsys.readouterr().out


def test_without_the_flag_each_episode_is_its_own_request(provider, tmp_path):
    episodes = _two_episodes(tmp_path)
    out = tmp_path / 'out'
    harness.run_batch(episodes, out, keys=['sk-or-fake'], concurrency=2, force=False, model='openai/gpt-6-astra',
                      reasoning='medium', max_tokens=20000, timeout=5, cell_w=128, max_spend=20)
    assert len(provider.finals) == 2 and 'group' not in _record(out, episodes[0])


def test_an_unanswered_grouped_call_settles_each_member_at_its_share(tmp_path):
    # a grouped call whose reply was lost holds a share of the bound in each member's claim; when OpenRouter's
    # generation record arrives, each member is charged its share of the generation, never the whole of it
    out = tmp_path / 'out'
    out.mkdir()
    for name, share in (('episode_000001', 0.25), ('episode_000002', 0.75)):
        (out / f'noreply_{name}.json').write_text(json.dumps({
            'episode_dir': str(tmp_path / name), 'final_dispatch_outcome': 'unverified', 'final_reserved_usd': 1.0,
            'final_generation_id': 'gen-group', 'group': {'id': 'g', 'members': ['episode_000001', 'episode_000002'],
                                                         'share': share}}))
    lookup = lambda generation, keys: {'id': generation, 'total_cost': 0.4, 'finish_reason': 'stop'}
    settled = harness.resolve_unanswered_charges(out, ['sk-or-fake'], lookup=lookup)
    assert settled['resolved'] == 2
    charges = [json.loads((out / f'noreply_{n}.json').read_text())['final_reserved_usd']
               for n in ('episode_000001', 'episode_000002')]
    assert charges == pytest.approx([0.1, 0.3])
    assert settled['released_usd'] == pytest.approx(2.0 - 0.4)


def test_groups_hold_at_most_the_asked_count_and_450s_of_one_instruction_set():
    def members(n, seconds, key='a'):
        return [(f'{key}{i}', key, seconds, 3, 1e5) for i in range(n)]
    assert [len(g) for g in groups.plan(members(12, 8.0), max_images=500, max_bytes=5e7)] == [5, 5, 2]
    assert [len(g) for g in groups.plan(members(12, 8.0), max_images=500, max_bytes=5e7, max_episodes=10)] == [10, 2]
    assert [len(g) for g in groups.plan(members(5, 100.0), max_images=500, max_bytes=5e7)] == [4, 1]
    mixed = groups.plan(members(3, 8.0, 'a') + members(2, 8.0, 'b'), max_images=500, max_bytes=5e7)
    assert mixed == [['a0', 'a1', 'a2'], ['b0', 'b1']]
    assert [len(g) for g in groups.plan(members(4, 8.0), max_images=7, max_bytes=5e7)] == [2, 2]


def test_only_plain_short_episodes_are_grouped():
    content = [{'type': 'text', 'text': 'HOW TO LABEL.'}, {'type': 'text', 'text': 'THE EPISODE TO LABEL.'}]
    plain = {'config': {'timesteps_s': [0.0, 1.0, 8.0]}}
    assert groups.ineligible({'content': content}, plain) is None
    assert 'longer' in groups.ineligible({'content': content}, {'config': {'timesteps_s': [0.0, 61.0]}})
    assert 'part' in groups.ineligible({'content': content}, {**plain, 'piece': True})
    assert 'sensor' in groups.ineligible({'content': content}, {**plain, 'sensor_evidence': {'sensors': ['tactile']}})
    assert 'inspected' in groups.ineligible({'content': content, 'evidence_access': object()}, plain)


def test_a_group_reply_splits_into_each_episodes_own_object():
    reply = {'episodes': {'episode_000001': {'task_summary': 'one'}, 'episode_000003': {'task_summary': 'three'}}}
    got = groups.split(reply, ['episode_000001', 'episode_000002', 'episode_000003'], ['start_s', 'end_s'])
    assert got['episode_000002'] is None
    assert got['episode_000001'] == {'task_summary': 'one', 'timeline_columns': ['start_s', 'end_s']}
    with pytest.raises(ValueError):
        groups.split({'episode_000001': {}}, ['episode_000001'], [])
    assert sum(groups.shares({'a': 7.0, 'b': 3.0, 'c': 0.0}).values()) == 1.0
