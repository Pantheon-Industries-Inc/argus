"""Score gate runs: per rig, the cases met, the parse rate, the label consistency flags and the cost per footage hour.

    python -m gate score RUN [RUN ...] [--json FILE]

RUN is a run folder of `python -m gate label` (or of `python -m label` over a gate folder). Every number comes from
the run folders and the episodes they name; nothing is repaired. Per rig:

- cases: each episode with a fact in gate/cases.json is judged against its label (judge()). A reply that did not
  parse, and an episode of the rig's gate folder with no output at all (the harness failed before the model call),
  count as failures.
- parse: replies that parsed and hold the work their request asked for, of episodes asked.
- flags: episodes whose label contradicts itself (checks/label_consistency.py).
- cost: over the cost-sample episodes (role cost:<dataset>), per footage hour, billed and cold. The billed cost can
  be lower than a real run's: a request identical to one sent shortly before (the same episode labelled again) is
  served from the provider's prompt cache. In a real run each episode is sent once, so only the rig's shared
  instructions are ever read from the cache. The cold cost reprices every cache read beyond them (the smallest
  nonzero read of the rig in these runs) at the cache-write price, which is the cost of a first send.
  Unreceived or unverified calls do not become cost samples. Verified charges and unresolved reservations
  remain separate; incomplete invoice knowledge withholds the cost rate.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
from pathlib import Path

from board.label_projection import SEVERITY_RANK
from checks import label_consistency
from label.harness import PRICE_IN, DEFAULT_MODEL, OPENAI_PRICES, annotation_record, billing_view
from label.receipts import billing_summary
from prepare.frame_rate import episode_seconds

HERE = Path(__file__).resolve().parent
RIGS = ("teleop", "handheld", "ego")
SEV = SEVERITY_RANK
# the provider's prompt cache: a read at the default model's cached-input price, a write at 1.25 times its input price
CACHE_READ, CACHE_WRITE = OPENAI_PRICES[DEFAULT_MODEL.split('/', 1)[-1]][0][1], 1.25 * PRICE_IN
def literal_pattern(term: str, *, plural=False):
    """Literal words/phrases, with an explicit optional regular s plural for held objects."""
    suffix = 's?' if plural and not term.lower().endswith('s') else ''
    return re.compile(r'(?<!\w)' + re.escape(term) + suffix + r'(?!\w)', re.I)


def load_cases() -> dict:
    return {k: v for k, v in json.loads((HERE / "cases.json").read_text()).items() if not k.startswith("_")}


def load_selection() -> dict:
    return json.loads((HERE / "selection.json").read_text())["rigs"]


def case_for(name: str, cases: dict) -> dict | None:
    for k, v in cases.items():
        if fnmatch.fnmatch(name, k):
            return v
    return None


def duration_s(ep_dir: Path) -> float:
    """The episode's length (prepare/frame_rate.py episode_seconds: its duration_s, else the span of its capture
    times, else its frame count at its frame rate)."""
    c = json.loads((Path(ep_dir) / "context.json").read_text())
    return episode_seconds(c, ep_dir=ep_dir)


def texts_handled(labels: dict) -> list[str]:
    """What the label says is handled: the action, object and subgoal text of every timeline step, key events,
    head-camera tasks and the task summary."""
    out = []
    for s in labels.get("timeline") or []:
        if isinstance(s, dict):
            out += [str(s[k]) for k in ("action", "object", "subgoal", "label", "description") if s.get(k)]
    for s in labels.get("key_events") or []:
        if isinstance(s, dict):
            out += [str(s[k]) for k in ("label", "event", "description", "note") if s.get(k)]
    for t in labels.get("tasks") or []:
        if isinstance(t, dict):
            out += [str(t[k]) for k in ("task", "name", "description") if t.get(k)]
    if labels.get("task_summary"):
        out.append(str(labels["task_summary"]))
    return out


def _matches(items, patterns) -> list[dict]:
    return [i for i in items or [] if isinstance(i, dict)
            and any(fnmatch.fnmatch(str(i.get("category")), p) for p in patterns)]


# every kind of fact a case can state; a case with any other key is refused, so no fact is silently left unjudged
FACTS = {"outcome", "not_outcome", "align", "issue", "sev", "mistake", "named", "max_issue_sev", "held", "why"}


def judge(case: dict, labels: dict) -> tuple[bool, list[str]]:
    """(the label meets every fact of the case, why not). Every fact is read from the label's projection
    (board/label_projection.py), the same values the board shows: its effective outcome, its issues and their
    severity tiers. A reason starting "needs review:" can come with a met case; it marks what the label leaves open."""
    from board.label_projection import effective_outcome, issues, max_severity, open_at_cut, project, severity
    from board.polarity import asserted
    labels, _ = project(labels)
    unknown = set(case) - FACTS
    if unknown:
        raise ValueError(f"gate case states facts the scorer does not judge: {sorted(unknown)}")
    ok, why = [], []
    comp = labels.get("completion") or {}
    outcome = effective_outcome(comp.get("task_completed"))
    if labels.get("tasks") and not outcome:
        # a recording with no verdict of its own (several tasks): the one task judged against the instruction stands
        # for the asked work when there is exactly one; otherwise the set of the tasks' known outcomes (a task still under
        # way at a cut has none, open_at_cut)
        asked = [t for t in labels["tasks"] if isinstance(t, dict) and t.get("judged_against") == "instruction"]
        outcome = (effective_outcome(asked[0].get("outcome")) if len(asked) == 1 else
                   "tasks:" + ",".join(sorted({str(effective_outcome(t.get("outcome"))) for t in labels["tasks"]
                                               if not open_at_cut(t)})))
    if "outcome" in case:
        ok.append(outcome in case["outcome"])
        ok[-1] or why.append(f"outcome {outcome}")
    if "not_outcome" in case:
        # no verdict and no one task judged against the instruction: nothing says the asked work was not done, so a
        # fact about what the outcome must not be is unmet, never passed by default
        # (a label in the tasks format only: an older session label is judged as it always was)
        unjudged = isinstance(outcome, str) and outcome.startswith("tasks:") and "basis" in comp
        ok.append(not unjudged and outcome not in case["not_outcome"])
        ok[-1] or why.append(f"outcome {outcome}" + (" (no task judged against the instruction)" if unjudged else ""))
    if "align" in case:
        rel = (labels.get("goal_alignment") or {}).get("relation")
        ok.append(rel in case["align"])
        ok[-1] or why.append(f"alignment {rel}")
    if "issue" in case:
        matches = _matches(issues(labels, 'data_issues'), case['issue'])
        sevs = [severity(i) for i in matches]
        meets = bool(matches)
        if 'sev' in case:
            meets = any(SEV.get(tier, 0) >= SEV[case['sev']] for tier in sevs)
        ok.append(meets)
        meets or why.append('issue missing' if not matches else f'issue at {sevs}')
    if "mistake" in case:
        ok.append(bool(_matches(issues(labels, 'operator_mistakes'), case["mistake"])))
        ok[-1] or why.append("mistake missing")
    if "named" in case:
        # a word names what was handled only where its own text asserts it: "does not sew" and "never sews the
        # cloth" name no sewing (board/polarity.py, the reading the problem families use)
        texts = texts_handled(labels)
        groups = [[term] if isinstance(term, str) else term for term in case["named"]]
        if not all(isinstance(group, list) and group and all(isinstance(w, str) and w for w in group)
                   for group in groups):
            raise ValueError('named facts require words, phrases or explicit alternatives')
        miss = [' / '.join(group) for group in groups
                if not any(asserted(literal_pattern(w), text) for w in group for text in texts)]
        ok.append(not miss)
        miss and why.append(f"never names {miss}")
    if "max_issue_sev" in case:
        # the bound is on the highest rated severity, as the board counts it; an unrated issue has no tier, so it
        # cannot break the bound and is reported for review instead
        shown = issues(labels, 'data_issues')
        top = max_severity(shown)
        over = [(item.get('category'), severity(item)) for item in shown
                if severity(item) and SEV[severity(item)] > SEV[case['max_issue_sev']]]
        ok.append(top is None or SEV[top] <= SEV[case['max_issue_sev']])
        over and why.append(f"issues above {case['max_issue_sev']}: {over}")
        unrated = [item.get('category') for item in shown if severity(item) is None]
        unrated and why.append(f'needs review: {len(unrated)} unrated issues have no severity to bound: {unrated}')
    if "held" in case:
        texts = texts_handled(labels)
        wrong, right = case['held']['not_named'], case['held']['named']
        wrong_pattern, right_pattern = literal_pattern(wrong, plural=True), literal_pattern(right, plural=True)
        # The prompt defines timeline.object as the object acted on. Other prose
        # can quote instructions or deny a claim; its meaning requires review.
        objects = [step['object'] for step in labels.get('timeline') or []
                   if isinstance(step, dict) and isinstance(step.get('object'), str)]
        claimed = [text for text in objects if wrong_pattern.search(text)]
        references = [text for text in texts if wrong_pattern.search(text)]
        named = any(right_pattern.search(text) for text in objects)
        ok.append(not references and named)
        if claimed:
            why.append(f'claims {wrong} in timeline.object: {claimed[0][:80]}')
        elif references:
            why.append(f'needs review: {wrong} appears in prose; handling cannot be determined: {references[0][:80]}')
        if not named:
            if any(right_pattern.search(text) for text in texts):
                why.append(f'needs review: no structured timeline.object claim for {right}')
            else:
                why.append(f'never names a {right}')
    return all(ok), why


def score(runs: list[Path]) -> dict:
    cases, sel = load_cases(), load_selection()
    role = {x["name"]: (rig, x["role"]) for rig, xs in sel.items() for x in xs}
    per = {}

    def rig_stats(rig):
        return per.setdefault(rig, {"cases": 0, "met": 0, "asked": 0, "parsed": 0, "flags": 0, "cost": {},
                                    "cache_reads": [], 'cold_valid': True,
                                    "failures": [], "flagged": [], "unresolved": 0})
    seen = set()
    selected_runs = []
    owners = {}
    for run in runs:
        out = Path(run) / 'out'
        selected = []
        names = {file.stem.removeprefix('failed_').removeprefix('noreply_')
                 for file in out.glob('*.json') if not file.stem.startswith('stale_')}
        for name in sorted(names & role.keys()):
            chosen = annotation_record(out, name + '.json')
            if chosen is None:
                continue
            file, record = chosen
            if name in owners:
                raise ValueError(f'Duplicate gate episode {name}: {owners[name]} and {file}; score the runs separately')
            owners[name] = file
            selected.append((name, file, record))
        selected_runs.append((Path(run), selected))
    for run, selected in selected_runs:
        # a setup whose run wrote no output at all still scores, every episode as "no output"
        rj = Path(run) / "run.json"
        ds = str(json.loads(rj.read_text()).get("dataset") or "") if rj.exists() else ""
        if ds.startswith("gate_") and ds[5:] in sel:
            rig_stats(ds[5:])
        out = Path(run) / "out"
        for name, f, d in selected:
            seen.add(name)
            rig, r = role[name]
            p = rig_stats(rig)
            p["asked"] += 1
            sec = duration_s(Path(d["episode_dir"]))
            from compare.metrics import read_output
            response = read_output(f, d)
            if r.startswith("cost:"):
                c = p["cost"].setdefault(r[5:], {'billed_usd': 0.0, 'reserved_usd': 0.0,
                    'cost_complete': True, 'seconds': 0.0, 'episodes': 0, 'measured_usd': 0.0})
                billing = billing_summary(d, f)
                c['billed_usd'] += billing['billed_usd']
                c['reserved_usd'] += billing['reserved_usd']
                c['cost_complete'] &= billing['cost_complete']
                if billing['cost_complete'] and response['status'] in ('parsed', 'unparsed', 'incomplete', 'cut_off'):
                    c['seconds'] += sec
                    c['episodes'] += 1
                    c['measured_usd'] += billing['billed_usd']
                    p["cache_reads"].append(int((d.get("usage") or {}).get("cached_tokens") or 0))
                    # One current usage row cannot reconstruct cache repricing
                    # across retries or under a different model's tariff.
                    p['cold_valid'] &= (not billing_view(d).get('final_cost_history')
                                        and d.get('model') == DEFAULT_MODEL)
            if response['status'] != 'parsed':
                reason = {'unparsed': 'did not parse', 'incomplete': 'reply incomplete', 'cut_off': 'reply cut off',
                          'no_response': 'no response', 'pending': 'pending'}[response['status']]
                p["failures"].append(f'{name}: {reason}')
                if case_for(name, cases):
                    p["cases"] += 1
                continue
            p["parsed"] += 1
            labels = d.get("labels") or {}
            flags = [x["rule"] for x in label_consistency.check(labels, sec)]
            if flags:
                p["flags"] += 1
                p["flagged"].append(f"{name}: {', '.join(flags)}")
            case = case_for(name, cases)
            if case:
                met, why = judge(case, labels)
                p["unresolved"] += any(reason.startswith("needs review:") for reason in why)
                p["cases"] += 1
                p["met"] += met
                met or p["failures"].append(f"{name}: {'; '.join(why)}")
    # what the runs were asked: the episodes in each run's slice (run.json "slice"), when every slice is still there to
    # read; a run of part of a rig (a floor rerun, a repeat of one case) never asked the rest
    slices = []
    for run, _ in selected_runs:
        rj = Path(run) / "run.json"
        folder = json.loads(rj.read_text()).get("slice") if rj.exists() else None
        slices.append(Path(folder) if folder else None)
    asked = ({p.name for folder in slices for p in folder.iterdir() if p.is_dir()}
             if slices and all(folder is not None and folder.is_dir() for folder in slices) else None)
    # an episode of a scored rig that a run was asked and that has no output at all failed before the model answered;
    # one no scored run was asked is listed as such and counts nowhere
    for rig in list(per):
        for x in sel[rig]:
            if x["name"] not in seen:
                p = per[rig]
                if asked is not None and x["name"] not in asked:
                    p.setdefault("not_asked", []).append(x["name"])
                    continue
                p["asked"] += 1
                p["failures"].append(f"{x['name']}: no output (the harness failed before the model call)")
                if case_for(x["name"], cases):
                    p["cases"] += 1
    for p in per.values():
        billed = sum(c['billed_usd'] for c in p["cost"].values())
        measured = sum(c['measured_usd'] for c in p['cost'].values())
        reserved = sum(c['reserved_usd'] for c in p['cost'].values())
        complete = all(c['cost_complete'] for c in p['cost'].values())
        hours = sum(c['seconds'] for c in p["cost"].values()) / 3600
        reads = [x for x in p["cache_reads"] if x > 0]
        prefix = min(reads) if reads else 0
        cold = measured + sum(max(0, x - prefix) for x in p["cache_reads"]) * (CACHE_WRITE - CACHE_READ)
        p["cost_sample"] = {"episodes": sum(c['episodes'] for c in p["cost"].values()), "hours": round(hours, 3),
                            "billed_usd": round(billed, 6),
                            "cold_usd": round(cold, 6) if hours and complete and p['cold_valid'] else None,
                            'reserved_usd': reserved, 'cost_complete': complete,
                            "billed_per_hour": round(measured / hours, 1) if hours and complete else None,
                            "cold_per_hour": round(cold / hours, 1) if hours and complete and p['cold_valid'] else None,
                            "shared_prefix_tokens": prefix}
        p["cost_by_dataset"] = {ds: {"episodes": c['episodes'], "minutes": round(c['seconds'] / 60, 1),
                                     'billed_usd': round(c['billed_usd'], 6), 'reserved_usd': c['reserved_usd'],
                                     'cost_complete': c['cost_complete'],
                                     "billed_per_hour": round(c['measured_usd'] / (c['seconds'] / 3600), 1)
                                     if c['seconds'] and c['cost_complete'] else None}
                                for ds, c in sorted(p["cost"].items())}
        del p["cost"], p["cache_reads"], p['cold_valid']
    return per


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m gate score", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+", help="run folders")
    ap.add_argument("--json", type=Path, default=None, help="also write the full result here")
    a = ap.parse_args()
    per = score(a.runs)
    if not per:
        ap.error('No gate episodes found in these runs; use a gate selection to label the sample first.')
    for rig in RIGS:
        if rig not in per:
            continue
        p, c = per[rig], per[rig]["cost_sample"]
        rate = f"${c['billed_per_hour']}/h billed" if c['billed_per_hour'] is not None else 'cost rate unavailable'
        if c['cold_per_hour'] is not None:
            rate += f", ${c['cold_per_hour']}/h cold estimate"
        print(f"{rig:9s} cases {p['met']}/{p['cases']}  parse {p['parsed']}/{p['asked']}  flags {p['flags']}  "
              f"needs review {p['unresolved']}  cost sample {c['episodes']} episodes, {c['hours'] * 60:.1f} min: {rate}")
        if not c['cost_complete']:
            print(f"    Verified charges ${c['billed_usd']:.6f}; unresolved reservations ${c['reserved_usd']:.6f}.")
        for ds, x in p["cost_by_dataset"].items():
            rate = f"${x['billed_per_hour']}/h billed" if x['billed_per_hour'] is not None else 'cost rate unavailable'
            print(f"    {ds:15s} {x['episodes']:3d} episodes {x['minutes']:6.1f} min  {rate}")
        if p.get("not_asked"):
            print(f"    not in these runs: {len(p['not_asked'])} of the rig's episodes, left out of every count")
        for x in p["failures"]:
            print(f"    FAIL {x}")
        for x in p["flagged"]:
            print(f"    FLAG {x}")
    if a.json:
        a.json.write_text(json.dumps(per, indent=1))
    return 0
