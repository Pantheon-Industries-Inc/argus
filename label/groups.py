"""Several short episodes in one labelling request, split back into one record per episode.

A short episode's request is mostly fixed cost: the shared instructions, and in the reply the reasoning that plans the
answer. Measured on 2026-12-09 at GPT-6.1 Sol flex, high effort, one request per episode wrote 1,408 reasoning tokens
per 7s SO-101 episode and 3,268 per 9s UMI episode; ten episodes to a request wrote 310 and 676 per episode. A grouped
request sends the shared instructions once, then the lines every episode's own text repeats, once, then each episode's
own text, frame grids and detail views under its own header, and asks for one object per episode on that episode's
own clock. The reply is split, and every episode's
object is read by the same parser as a reply to its own request (label.harness read_reply), so each episode keeps its
own record, labels, checks and board entry.

Only plain short episodes are grouped (ineligible): no sensor evidence or evidence inspection, no part of a long
recording, no resend of an earlier reply, and at most GROUP_EPISODE_MAX_S of footage. A group holds episodes with the
same shared instructions, at most the run's --group-short-episodes count and GROUP_MAX_S of footage. An episode the reply leaves
out or answers unusably, and every episode of a reply that is cut off or does not parse, is labelled again on its own
in the same run, carrying its share of the group's charge in its billing history.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re

# An episode longer than this is labelled alone: its own frames already outweigh the fixed part of a request.
GROUP_EPISODE_MAX_S = 60.0
# A group's footage and members: 450s is the part length a long recording is cut into (label/policy.py part_max_s).
GROUP_MAX_S = 450.0
# Five to a request is the default: on 20 UMI clips, ten to a request called a red triangular block a binder clip in
# three of five runs, which neither five to a request (two runs) nor one request per episode (four runs) did.
GROUP_EPISODES = 5
# The answer a grouped request asks room for, per episode: ten short UMI episodes wrote at most 2,351 output tokens
# each with reasoning, so this is over three times that. The harness caps it at --max-tokens.
ANSWER_TOKENS_PER_EPISODE = 8000
VERSION = 1


def answer_tokens(n: int) -> int:
    return ANSWER_TOKENS_PER_EPISODE * n


def ineligible(request: dict, fields: dict) -> str | None:
    """Why this episode is labelled alone, or None when it can join a group. request holds the request's content
    and evidence_access; fields are the record fields label_episode built, with piece set for a part of a recording."""
    if request.get('evidence_access') is not None:
        return 'its sensor evidence is inspected'
    if (fields.get('sensor_evidence') or {}).get('sensors'):
        return 'it has sensor evidence'
    if fields.get('piece'):
        return 'it is a part of a long recording'
    steps = (fields.get('config') or {}).get('timesteps_s') or []
    if not steps:
        return 'it has no sampled instants'
    if steps[-1] > GROUP_EPISODE_MAX_S:
        return f'it is longer than {GROUP_EPISODE_MAX_S:g}s'
    content = request.get('content') or []
    if len(content) < 2 or content[0].get('type') != 'text':
        return 'its request has no shared instructions first'
    return None


def shared_key(content: list) -> str:
    """Episodes whose requests open with the same instructions can share one request."""
    return hashlib.sha256(content[0]['text'].encode('utf-8')).hexdigest()


def plan(members: list[tuple[str, str, float, int, float]], *, max_images: int, max_bytes: float,
         max_episodes: int = GROUP_EPISODES) -> list[list[str]]:
    """Groups of episode names, in the order given. members: (name, shared key, seconds, images, image bytes)."""
    groups, open_by_key = [], {}
    for name, key, seconds, images, size in members:
        g = open_by_key.get(key)
        if (g is None or len(g['names']) >= max_episodes or g['s'] + seconds > GROUP_MAX_S
                or g['images'] + images > max_images or g['bytes'] + size > max_bytes):
            g = {'names': [], 's': 0.0, 'images': 0, 'bytes': 0.0}
            groups.append(g)
            open_by_key[key] = g
        g['names'].append(name)
        g['s'] += seconds
        g['images'] += images
        g['bytes'] += size
    return [g['names'] for g in groups]


def note(ids: list[str]) -> str:
    """The text after the shared instructions that says how a grouped request is laid out and answered."""
    n = len(ids)
    return (f"\n\nTHIS REQUEST HOLDS {n} SEPARATE EPISODES OF ONE DATASET, each a separate recording with its own "
            "text, frame grids and detail views below, marked '=== EPISODE <id> ==='. Label each episode exactly as "
            "the instructions above ask for one episode, from its own text and images only, with times on its own "
            "clock (each starts at 0). Episodes of one dataset look alike but differ: objects, colours, positions, how "
            "the work went and whether it succeeded. Never carry an object, event, time, outcome or issue from one "
            "episode into another; when an episode's own frames do not show something, say so for that episode.\n"
            'Return ONLY one JSON object of this shape: {"episodes": {"<episode id>": <the JSON object the '
            f"instructions ask for, for that episode>, ...}}}} with exactly these {n} episode ids, in this order: "
            f"{', '.join(ids)}.\n"
            "WRITE THE JSON COMPACTLY: one line, no indentation, no line breaks and no spaces after separators. The "
            "content is unchanged; only the layout is.")


# A line of an episode's own text is sent once for the whole group when every member's text holds it word for word
# and it is at least this long; shorter ones (a heading, "none.") stay where they are.
SHARED_MIN_CHARS = 200
# A shared line is left in each episode's text as a line of its own marker, so an episode whose own text already holds
# a line like that could not be read back: such a group repeats every line in full, as before.
MARKER_LINE = re.compile(r'\[S\d+\]')
SHARED_HEAD = ("TEXT THAT IS THE SAME FOR EVERY EPISODE IN THIS REQUEST, given once here instead of under each episode. "
               "Each piece is marked [S<number>]. Where an episode's own text below says [S<number>], that piece belongs "
               "there: read it in that place, exactly as if it were written out there.")


def _lines(part: dict) -> list[str]:
    return part['text'].split('\n') if part.get('type') == 'text' else []


def shared_lines(ids: list[str], contents: dict[str, list]) -> list[str]:
    """The lines of the episodes' own text (each request's parts after the shared instructions) that every one of ids
    holds word for word, in the first episode's order. On a 50-episode SO-101 job they held most of each episode's
    own text (its cameras, how its frames and motion rows read, the action semantics), sent once per member before."""
    if len(ids) < 2:
        return []
    per = [[q for part in contents[n][1:] for q in _lines(part)] for n in ids]
    if any(MARKER_LINE.fullmatch(q.strip()) for lines in per for q in lines):
        return []
    common = set(per[0]).intersection(*map(set, per[1:]))
    out = []
    for q in per[0]:
        if q in common and len(q) >= SHARED_MIN_CHARS and q not in out:
            out.append(q)
    return out


def _marked(part: dict, marks: dict[str, str]) -> dict:
    """part with each shared line replaced by its marker."""
    if part.get('type') != 'text':
        return part
    return {**part, 'text': '\n'.join(marks.get(q, q) for q in _lines(part))}


def content(ids: list[str], contents: dict[str, list]) -> list:
    """One request for the episodes ids from each episode's own request content (the harness's, unchanged): the
    shared instructions once, the lines every episode's own text repeats once (shared_lines, each marked [S<k>] and
    its marker left where it was in each episode), the note, then each episode's other parts after its own header."""
    first = contents[ids[0]][0]
    shared = shared_lines(ids, contents)
    marks = {q: f'[S{k}]' for k, q in enumerate(shared, 1)}
    parts = [first]
    if shared:
        parts.append({'type': 'text', 'text': SHARED_HEAD + '\n\n' + '\n\n'.join(f'{marks[q]} {q}' for q in shared)})
    parts.append({'type': 'text', 'text': note(ids)})
    for name in ids:
        own = contents[name]
        if own[0] != first:
            raise ValueError(f"{name} does not share the group's instructions")
        parts.append({'type': 'text', 'text': f'=== EPISODE {name} ==='})
        parts.extend(_marked(q, marks) for q in own[1:])
    parts.append({'type': 'text', 'text': f'=== END OF THE {len(ids)} EPISODES === Return the JSON object for every '
                                          'episode id, as the note before the episodes says.'})
    return parts


def split(reply, ids: list[str], timeline_columns: list[str]) -> dict[str, dict | None]:
    """Each episode's own object from a group reply, None for an episode the reply leaves out. Raises ValueError when
    the reply has no episodes object."""
    episodes = reply.get('episodes') if isinstance(reply, dict) else None
    if not isinstance(episodes, dict):
        raise ValueError('the group reply has no "episodes" object')
    out = {}
    for name in ids:
        own = episodes.get(name)
        if not isinstance(own, dict):
            out[name] = None
            continue
        own = copy.deepcopy(own)
        # the instructions fix this list; a reply that leaves it out of one episode loses nothing
        own.setdefault('timeline_columns', list(timeline_columns))
        out[name] = own
    return out


def shares(seconds: dict[str, float]) -> dict[str, float]:
    """Each member's share of the group's one charge, by footage, summing to exactly 1."""
    names = list(seconds)
    total = sum(max(0.0, s) for s in seconds.values())
    raw = {n: (max(0.0, seconds[n]) / total if total > 0 else 1 / len(names)) for n in names}
    raw[names[-1]] = 1.0 - sum(raw[n] for n in names[:-1])
    return raw


def text_for(own: dict) -> str:
    """An episode's object as the text the parser reads."""
    return json.dumps(own, ensure_ascii=False)
