"""label/quality_cases.jsonl, the label-quality set: episodes whose correct label was settled by eye on the frames,
one JSON object a line. Each case names its dataset, episode and instruction, says what the frames show, gives the
correct verdict in the reply's own terms (prompts.py), and cites how it was settled."""
import json
import re
from pathlib import Path

CASES = Path(__file__).resolve().parents[1] / 'label' / 'quality_cases.jsonl'
OUTCOMES = {'success', 'success_then_undone', 'failure', 'partial', 'unclear'}
RELATIONS = {'aligned', 'narrower', 'broader', 'different', 'unrelated'}
FIELDS = {'dataset', 'episode', 'instruction', 'frames_show', 'verdict', 'source'}


def cases() -> list[dict]:
    rows = []
    for n, line in enumerate(CASES.read_text().splitlines(), 1):
        if line.strip():
            rows.append((n, json.loads(line)))
    return rows


def test_every_case_is_complete_and_uses_the_replys_own_verdict_terms():
    rows = cases()
    assert rows, 'the label-quality set is empty'
    prompts = (Path(__file__).resolve().parents[1] / 'label' / 'prompts.py').read_text()
    for value in OUTCOMES | RELATIONS:
        assert f'"{value}"' in prompts, f'{value} is no longer a verdict the reply can give'
    seen = set()
    for n, case in rows:
        assert set(case) == FIELDS, (n, sorted(set(case) ^ FIELDS))
        assert all(isinstance(case[k], str) and case[k].strip() for k in FIELDS - {'verdict'}), n
        assert re.fullmatch(r'episode_[A-Za-z0-9_]+', case['episode']), n
        v = case['verdict']
        assert v and set(v) <= {'task_completed', 'goal_alignment'}, (n, v)
        assert v.get('task_completed', 'unclear') in OUTCOMES, (n, v)
        assert v.get('goal_alignment', 'aligned') in RELATIONS, (n, v)
        key = (case['dataset'], case['episode'])
        assert key not in seen, f'line {n} repeats {key}'
        seen.add(key)


def test_a_case_is_checked_against_a_label_by_its_verdict_fields():
    """How a run's label is scored against a case: every verdict field must match the label's own."""
    n, case = cases()[0]
    label = {'completion': {'task_completed': case['verdict'].get('task_completed')},
             'goal_alignment': {'relation': case['verdict'].get('goal_alignment')}}
    assert meets(label, case)
    wrong = {'completion': {'task_completed': 'success'}, 'goal_alignment': {'relation': 'aligned'}}
    assert not meets(wrong, case)


def meets(label: dict, case: dict) -> bool:
    got = {'task_completed': (label.get('completion') or {}).get('task_completed'),
           'goal_alignment': (label.get('goal_alignment') or {}).get('relation')}
    return all(got[k] == v for k, v in case['verdict'].items())
