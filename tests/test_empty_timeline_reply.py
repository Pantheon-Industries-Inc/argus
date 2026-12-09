"""Real replies that left the timeline empty (label/harness.py derive_idle_timeline, auto_resend, resend_note).

On staging, a paid job on imstevenpmwork/omx_sentry_1 got GPT-6.2 Sol replies for all 7 episodes, and the board marked
3 of them label_failed. Each of the 3 is valid, finished JSON (finish_reason stop) whose cameras show only a seated
person: the model wrote "timeline": [] and a data issue over the whole clip that no robot is visible, where for the
other 4 episodes of the same footage it wrote one idle step. The completeness rule read the empty timeline as missing
work. tests/fixtures/omx_sentry_empty_timeline.json holds the replies as they came, with the request fields that
judge them, and one more from labelling the same footage again, whose whole-clip issue is untimed.
"""
import json
from pathlib import Path

import pytest

from label import completeness, harness, prompts
from test_completion_gate import TASKS, provider, reply, run_options

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' / 'omx_sentry_empty_timeline.json').read_text())
FAILED = ('episode_000002', 'episode_000004', 'episode_000005', 'untimed_episode_000004')


def request(name):
    episode = FIXTURE['episodes'][name]
    return {**episode['request'], 'config': {'timesteps_s': episode['timesteps_s'],
                                              'face_issues_timed': episode['face_issues_timed']}}


def record(name):
    episode = FIXTURE['episodes'][name]
    labels, ok = harness.read_reply(episode['response_text'], request(name))
    return {**request(name), 'finish_reason': 'stop', 'parse_ok': ok, 'labels': labels,
            'response_text': episode['response_text'], 'response': {'choices': [{'finish_reason': 'stop'}]}}


@pytest.mark.parametrize('name', FAILED)
def test_the_real_empty_timeline_replies_are_finished_annotations(name):
    episode = FIXTURE['episodes'][name]
    assert episode['saved_parse_ok'] is False and json.loads(episode['response_text'])['timeline'] == []
    labels, ok = harness.read_reply(episode['response_text'], request(name))
    assert ok is True and '_incomplete' not in labels
    (step,) = labels['timeline']
    instants = episode['timesteps_s']
    assert (step['start_s'], step['end_s']) == (instants[0], instants[-1])
    assert step['contribution'] == 'idle' and step['derived_from'] == 'empty_timeline'
    whole_clip = next(row for row in json.loads(episode['response_text'])['data_issues']
                      if row['category'] == 'observability_loss')
    assert step['notes'].endswith(whole_clip['issue'])
    assert harness.annotation_complete(record(name))
    # read again from its own labels, as the board and a resume do, it stays the same one step
    again, ok = harness.read_reply(json.dumps(labels), request(name))
    assert ok and again['timeline'] == labels['timeline']


def test_the_sibling_reply_with_its_own_idle_step_is_unchanged():
    labels, ok = harness.read_reply(FIXTURE['episodes']['episode_000000']['response_text'], request('episode_000000'))
    assert ok and len(labels['timeline']) == 1 and 'derived_from' not in labels['timeline'][0]


def _without(name, **change):
    text = json.loads(FIXTURE['episodes'][name]['response_text'])
    text.update(change)
    return harness.read_reply(json.dumps(text), request(name))


@pytest.mark.parametrize('change', [
    {'tasks': [{'start_s': 0.0, 'end_s': 4.9, 'task': 'pick up the cube', 'outcome': 'success'}]},
    {'key_events': [{'t_s': 1.0, 'label': 'grasp'}]},
    {'operator_mistakes': [{'t_s': 1.0, 'issue': 'missed grasp'}]},
])
def test_an_empty_timeline_beside_reported_work_stays_incomplete(change):
    labels, ok = _without('episode_000002', **change)
    assert ok is False and labels['_incomplete'] == ['the reply has no timeline']


def test_an_empty_timeline_with_no_issue_over_the_clip_stays_incomplete():
    text = json.loads(FIXTURE['episodes']['episode_000004']['response_text'])
    # the issue over the whole clip covers only its first second, and a face seen throughout says nothing of the work
    text['data_issues'] = [{**row, 'end_s': 1.0} if row['category'] == 'observability_loss' else row
                           for row in text['data_issues']]
    labels, ok = harness.read_reply(json.dumps(text), request('episode_000004'))
    assert ok is False and labels['_incomplete'] == ['the reply has no timeline']
    # untimed, only the format's tag for losing sight of the work counts: a missing task text says nothing of the footage
    text = json.loads(FIXTURE['episodes']['untimed_episode_000004']['response_text'])
    text['data_issues'] = [row for row in text['data_issues'] if row['category'] != 'observability_loss']
    assert any(row['t_s'] is None and row['end_s'] is None for row in text['data_issues'])
    labels, ok = harness.read_reply(json.dumps(text), request('untimed_episode_000004'))
    assert ok is False and labels['_incomplete'] == ['the reply has no timeline']
    # a reply with no timeline key at all is never given one
    labels, ok = harness.read_reply(json.dumps({k: v for k, v in json.loads(
        FIXTURE['episodes']['episode_000004']['response_text']).items() if k != 'timeline'}), request('episode_000004'))
    assert ok is False and labels['_incomplete'] == ['the reply has no timeline']


@pytest.mark.parametrize('rig', ['teleop_arms', 'handheld_gripper', 'ego_head'])
def test_every_rig_asks_for_a_timeline_that_is_never_empty(rig):
    text = ' '.join(prompts.fixed_instructions(rig, has_instruction=False).split())
    assert 'The timeline is never empty' in text


def test_a_resend_carries_what_was_wrong_with_the_reply_it_replaces():
    incomplete = {**request('episode_000002'), 'finish_reason': 'stop', 'parse_ok': False,
                  'response': {'choices': [{'finish_reason': 'stop'}]},
                  'labels': {'task_summary': 'x', '_incomplete': ['the reply has no timeline']}}
    note = harness.resend_note(incomplete)
    assert note.startswith('An earlier reply to this request could not be used: the reply has no timeline.')
    assert 'The timeline is never empty' in note
    assert harness.auto_resend(incomplete).startswith('the reply is not a usable annotation')
    # a reply cut at the output limit or a provider's failure carries no note: the model never finished its text
    assert harness.resend_note({**incomplete, 'finish_reason': 'length'}) is None
    assert harness.resend_note({**incomplete, 'response': None, 'final_dispatch_outcome': 'claimed'}) is None
    assert harness.resend_note(record('episode_000002')) is None      # a finished annotation needs no resend


def test_an_incomplete_reply_is_sent_again_once_with_its_problem_and_the_second_reply_kept(tmp_path, monkeypatch):
    from test_label import _packed_episode
    ep, _ = _packed_episode(tmp_path)
    out = tmp_path / 'out'
    proper = reply(timeline=((0.0, 600.0),), **TASKS)
    seen = []
    sent = provider(monkeypatch, ['{"task_summary":"A demonstration was recorded."}', proper])
    real_call = harness.call_model_once

    def call(content, *args, **kwargs):
        seen.append([part.get('text') for part in content if part.get('type') == 'text'][-1])
        return real_call(content, *args, **kwargs)
    monkeypatch.setattr(harness, 'call_model_once', call)
    monkeypatch.setattr(harness, 'AUTO_RESEND_DELAYS_S', (0.0, 0.0))
    assert harness.run_batch([ep], out, **run_options()) == 0
    assert sent.count('final') == 2
    assert seen[-1].startswith('An earlier reply to this request could not be used: the reply has no timeline')
    assert not seen[0].startswith('An earlier reply')
    saved = json.loads((out / f'{ep.name}.json').read_text())
    assert saved['parse_ok'] is True and harness.annotation_complete(saved)
    assert saved['config']['retry_note'] == seen[-1]
    # both attempts stay in the unit's billing history
    assert harness.dispatched_attempts(saved) == 2


def test_a_second_incomplete_reply_is_not_sent_a_third_time(tmp_path, monkeypatch):
    from test_label import _packed_episode
    ep, _ = _packed_episode(tmp_path)
    out = tmp_path / 'out'
    sent = provider(monkeypatch, ['{"task_summary":"A demonstration was recorded."}'])
    monkeypatch.setattr(harness, 'AUTO_RESEND_DELAYS_S', (0.0, 0.0))
    assert harness.run_batch([ep], out, **run_options()) == 1
    assert sent.count('final') == 2
    # a resume sends nothing more on its own
    assert harness.run_batch([ep], out, **run_options()) == 1
    assert sent.count('final') == 2
    marker = json.loads((out / f'stale_{ep.name}.json').read_text())
    assert marker['refresh'] == f'--retry-received {ep.name}'


def test_completeness_still_names_an_empty_timeline_it_is_given():
    """The rule itself is unchanged: only the reader turns a whole-clip report into its idle step."""
    assert completeness.timeline_gaps({'timeline': []}, request('episode_000002')) == ['the reply has no timeline']


def test_a_stitched_recording_stays_the_reply_when_a_part_was_sent_twice(tmp_path):
    """A long recording's stitched record carries each part's invoices (label/pieces.py _carry_part_billing). Once a
    part had a resend, its first send's invoice has attempt index 1 above the stitched record's 0, and the board read
    that invoice as the recording's reply: the board showed part 2's failed reply under the recording, and the
    stitched gap for part 2 was gone (tests/test_setup_matrix.py part_rejected)."""
    stitched = {'episode_dir': str(tmp_path / 'episodes' / 'episode_long_take'), 'parse_ok': True,
                'labels': {'timeline': []}, 'stitched': {'missing': [{'part': 2, 't0_s': 10.8, 't1_s': 20.0}]},
                'final_cost_history': [{'episode_dir': str(tmp_path / 'units' / 'episode_long_take__p02'),
                                        'final_attempt_index': 1, 'usage': {'est_cost_usd': 0.001},
                                        'response_text': '{"timeline": []}', 'part': 2}]}
    (tmp_path / 'episode_long_take.json').write_text(json.dumps(stitched))
    path, selected = harness.annotation_record(tmp_path, 'episode_long_take.json')
    assert path.name == 'episode_long_take.json'
    assert selected == stitched
