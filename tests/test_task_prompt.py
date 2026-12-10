"""The shared instructions (label/prompts.py fixed_instructions) by what the dataset gives: a robot episode with an
instruction keeps main's episode prompt word for word and adds its list of tasks; one without asks only for tasks;
the dataset's own timed steps add the rules for judging a task against its step; and the head camera keeps main's
prompt except for the approved goal and capture-scope edits. tests/fixtures/main_prompts.json holds main's (58c452e) text."""
import json
import re
from pathlib import Path

import pytest

from label import prompts

ROOT = Path(__file__).resolve().parents[1]
MAIN = json.loads((ROOT / 'tests' / 'fixtures' / 'main_prompts.json').read_text())
CAPTURE_SCOPE_EDITS = json.loads((ROOT / 'tests/fixtures/ego_capture_scope_edits.json').read_text())
ROBOTS = ('teleop_arms', 'handheld_gripper')
RIGS = ROBOTS + ('ego_head',)
STRUCTURES = [(given, steps) for given in (True, False) for steps in (True, False)]


def flat(text: str) -> str:
    return ' '.join(text.split())


def text(rig, given, recorded=True, steps=False):
    return prompts.fixed_instructions(rig, has_instruction=given, recorded=recorded, has_steps=steps)


def main(rig, recorded=True):
    """main's text with the approved edits every rig shares (MISSED_GRASPS), and on the robot rigs the edits for
    contact without holding (UNHELD_CONTACT)."""
    text = MAIN[f'{rig}/{"recorded" if recorded else "video"}']
    assert text.count(REPETITION) == 1
    actor = {'teleop_arms': 'arm', 'handheld_gripper': 'gripper', 'ego_head': 'hand'}[rig]
    text = text.replace(REPETITION, MISSED_GRASPS.format(actor=actor))
    assert text.count(IDLE_LOW[0]) == 1
    text = text.replace(*IDLE_LOW)
    assert text.count(FACE_TIMED[0]) == 1
    text = text.replace(*FACE_TIMED)
    assert text.count(NAMING[0]) == 1
    text = text.replace(*NAMING)
    assert text.count(EMPTY_TIMELINE[0]) == 1
    text = text.replace(*EMPTY_TIMELINE)
    assert text.count(COMPACT_REPLY[0]) == 1
    text = text.replace(*COMPACT_REPLY)
    if rig != 'ego_head':
        for old, new in UNHELD_CONTACT + (UNHELD_CONTACT_HANDHELD if rig == 'handheld_gripper' else []):
            assert text.count(old) == 1, old[:60]
            text = text.replace(old, new)
    if rig in TWO_ACTORS:
        assert text.count(TWO_ACTORS_BEFORE) == 1
        text = text.replace(TWO_ACTORS_BEFORE, TWO_ACTORS[rig] + DIRECTION[rig] + CONTACT[rig] + TWO_ACTORS_BEFORE)
    return text




# An approved edit (2026-11-18) to every rig's timeline note: a step names which way the actor or the object moves, in
# the actor's own frame, when the frames show it plainly. The test holds its own copy, as for the edits below.
_FRAME = {'arm': "the robot's own frame", 'gripper': 'the frame of the person holding the gripper',
          'hand': "the wearer's own frame"}
DIRECTION = {rig: f"""- Name the direction of motion when the frames show it plainly. When a step moves the {actor} or an object,
  say which way in {_FRAME[actor]} (left or right, forward or back, up or down), never in a camera's frame.
  Leave it out when it is not plain; do not work it out.
""" for rig, actor in {'teleop_arms': 'arm', 'handheld_gripper': 'gripper', 'ego_head': 'hand'}.items()}

# An approved edit (2026-11-18) to every rig's naming rules: on ABC-130k episode_ce55ec68 the labels called a black
# jar cap dark green. Asked plainly about the same images, the model said black; in the larger views the camera's
# green cast on black objects shows, and in a scene of five similar containers each was named by its cap colour.
# The edit asks for colours judged from the clearest view, and lets look-alike or identical objects be told apart
# by any consistent reference without giving one a property it does not have. The test holds its own copy.
NAMING = (
    "  If you cannot tell what something is, describe it by shape/colour.\n- Ground visual",
    """  If you cannot tell what something is, describe it by shape/colour.
- When you name an object's colour, be sure of it: name it from the clearest, closest view of it you have,
  since a small or dark object in a low-resolution cell can look tinted.
- Some objects look alike or are identical. Refer to each one consistently, in whatever way works, but
  everything you say about an object must be true of it: never give it a property it does not have just to
  tell it apart.
- Ground visual""",
)

# An approved edit (2026-11-03) to every rig's timeline note: over 1,043 real steps of 12 UMI windows only 9
# left and right steps overlapped in time, so when the two grippers did different things at once (the left grasps one
# object while the right grasps another) usually only one of them was written. Each then gets its own step; one at
# rest while the other works gets none, an idle moment of both is written as before, and work on one object stays
# "both", as does the same action done by both at once, each on its own object. A "both" step still holds one action:
# without that sentence, paired runs on 30 real episodes wrote 8% fewer steps and 5% fewer distinct moments per minute,
# a hand-over or a run of regrasps on one held object going into one step (tests/test_density.py). It is worded
# conditionally, because a one-armed rig gets the same text. The test holds its own copy, as for the edits below.
TWO_ACTORS_BEFORE = '- Keep values terse: short action/object strings'
ACTOR = {'teleop_arms': 'arm', 'handheld_gripper': 'gripper', 'ego_head': 'hand'}
TWO_ACTORS = {rig: f"""- When two {actor}s act at the same moment and do DIFFERENT task-relevant actions on DIFFERENT objects,
  for example the left {actor} grasps one object while the right {actor} places another, write one step for each
  {actor}, with overlapping times. While one {actor} works, another at rest, parked or merely holding still gets no
  step of its own; when none works, the idle step is written as before. Two {actor}s working on one object stay
  one "both" step for one action, even when each does something different to it: one holds, steadies or braces it
  while the other works it. For example the left {actor} holds a jar while the right {actor} unscrews its lid. Two
  {actor}s doing the same action at the same moment, each on its own object (each squeezes a toy, each turns a ball),
  are also one "both" step, naming both objects. A "both" step holds one action and never merges what the granularity
  above keeps apart: each grasp, release, regrasp, withdrawal and return by either {actor}, and each change of which
  {actor} moves, starts a new step for the {actor} that does it. A hand-over is the giver's carry, the taker's grasp
  and the giver's release, each its own step.
""" for rig, actor in ACTOR.items()}


# An approved edit to the shared contribution rule (Eric, 2026-10-23): runs of missed grasps on a fine object were
# labelled as adjusting or repositioning. The sentence on repetition goes on to say a real correction advances, that
# returns to an object that never get their result are failed attempts, and gives missed grasps as one example among
# many. A further approved edit (Eric, 2026-11-10, PR 238): a failed try is named for the object its own frames show,
# since on a 10K laptop take the model called 3-12s of work on a part in the bay failed pickups of the screwdriver
# taken at 13s. A further approved edit (2026-11-10): what held looks like in the frames, since the 10K labels called
# a marker held and worked into its case, and a plug insert held steady, runs of failed grasps.
REPETITION = '  Repeated failed attempts at the same aim are wasteful, but repetition alone is not evidence of failure.\n'
MISSED_GRASPS = '''  Repeated failed attempts at the same aim are wasteful, but repetition alone is not evidence of failure: a few
  seconds spent straightening a piece already set in a bin, or turning a part into line, gets what it aims at and
  advances, however small the motions are. Equally, do not be overly lenient. When the {actor} keeps returning to
  the same object without ever getting the result those returns evidently aim at, each return is a failed attempt.
  One example among many, not a complete list: repeated missed grasps of a particularly fine object can look like
  small adjustments, but naming them "adjust", "reposition", "align" or "nudge" does not make them succeed; if the
  frames never show the object held, each try aimed at holding it failed. Those words fit whenever the object does
  end up where it was evidently meant to be. Held is read from the frames the same way: an object that stays in the
  {actor}'s grip as it moves, or as the scene shifts past it, is held, and pressing, seating, turning, carrying or
  handing over a held object is work on it, not a grasp attempt; a regrip that keeps or regains the object is part
  of that work. A try is missed where the grip closes and comes away without the object. A failed attempt is at an
  object the frames of that span show at the
  {actor}: name what the {actor} is at in those frames, never an object that only appears earlier or later, such as
  a tool picked up a few seconds on. If the target of a try cannot be made out, name what is visible at the {actor}
  and say in notes that the aim is unclear, rather than borrowing the target from a neighbouring step.
'''


# An approved edit to the shared severity scale (2026-11-03): idle stretches were filed as medium and high data issues,
# though idleness is trimmed and is never more than low (label/harness.py idle_issues_low holds the same rule). The
# test holds its own copy, as for the edits below.
IDLE_LOW = ('  it is would barely be affected. For operator mistakes',
            '  it is would barely be affected. An idle stretch is always a low data issue, since trimming it is all it'
            ' needs; a\n  frozen or black camera is a recording fault, not idleness. For operator mistakes')


# An approved edit to every rig's data issue format (2026-11-03): in 44 in-the-wild UMI recordings, 17 of 1,241 face
# issues came back with no times, so the face blur had to search every frame of the recording for them; a face issue
# now always gives its stretch (label/completeness.py face_gaps). The test holds its own copy, as for the edits below.
FACE_TIMED = ('     "t_s": <float when it starts, or null if it spans the episode>,\n',
              '     "t_s": <float when it starts, or null if it spans the episode (never for face_visible: each stretch a'
              ' face is seen is its own timed issue)>,\n')


# An edit (2026-12-09) to every rig's timeline rules: on staging, GPT-6.2 Sol left the timeline of 3 of
# 7 omx_sentry_1 episodes empty, whose cameras show no robot, and the board marked them label_failed
# (tests/test_empty_timeline_reply.py). The test holds its own copy, as for the edits above.
EMPTY_TIMELINE = ('- Cover the whole episode with no large unexplained gaps.\n',
                  '- Cover the whole episode with no large unexplained gaps. The timeline is never empty: where nothing\n'
                  '  of the task is seen (the cameras miss the work, or nothing happens), that stretch is one idle step\n'
                  '  whose action says what is seen.\n')


# An edit to the robot rigs' prompts (2026-10-24): every example action was a grasp-based phase, and the handheld
# gripper's contract named the gripper's housing as outside the acting part, so a gripper that pushed, poked or
# knocked an object it did not hold had no action to label it with. On a DiverseUMI take where the operator knocked a
# sponge off a cup again and again, Sol 6.1 labelled the span as rubbing the cup and Qwen3.8 Max as reseating the
# sponge, both as progress. The test holds its own copy, as for the edits above.
UNHELD_CONTACT = [
    ('release, a retreat). Do not collapse a multi-step activity into one',
     '''release, a retreat). Grasping is one way to act on an object, not the
only one: the end effector also acts through contact without holding,
with any part of itself, not only the part that holds. Such a contact
is an action phase like any other, named for what it does to
the object and judged by where the object ends up. Do not collapse a multi-step activity into one'''),
    ('  frames that are the same ongoing action.\n',
     '''  frames that are the same ongoing action. A contact that moves an object without holding it is
  such an event: each one is its own segment, and one that leaves the object where it was evidently
  not meant to be is an error, however brief.
'''),
]
UNHELD_CONTACT_HANDHELD = [
    ("  a demonstration collected to train robots. Gripper bodies and fingers, and people's hands, arms\n",
     "  a demonstration collected to train robots. Gripper bodies and jaws, and people's hands, arms\n"),
    ("  its own fingers and handle or strap, independent motion and an object held in its fingers are\n",
     "  its own jaws and handle or strap, independent motion and an object held in its jaws are\n"),
    ('''  gripper-only execution contract treats the fingers as the acting part, subject to explicit source task or actor rules.
  A task object moved by a bare hand, arm or the gripper's housing outside that contract is worth
  reporting: its change was not made by the declared acting part. This is an annotation contract,
  not an inferred limit of a physical robot. Anyone else touching the scene is reported as usual.
''',
     '''  gripper-only execution contract treats the whole gripper as the acting part, subject to explicit source task or actor rules:
  any part of it a robot carrying the same gripper would also have, such as its jaws, their tips and
  outer faces, or its housing, acts on objects whether or not it holds them. A task object moved by a
  person's bare hand, arm or body is outside that contract and worth reporting: its change was not made
  by the declared acting part. This is an annotation contract, not an inferred limit of a physical
  robot. Anyone else touching the scene is reported as usual.
'''),
]


# The owner's two approved edits to the head camera's prompt: its absolutes softened, so a short clip of one task is
# an ordinary case, and (with no annotated goal) the rule for naming each task's end state.
# Approved future Ego visibility change (2026-11-16).
EGO_VISIBILITY = (
    """- hands_visible is a per-step ground-truth: set it FALSE whenever NEITHER of the
  person's hands is actually in the supplied frame during that step, and TRUE when
  at least one hand (or a clearly hand-held object in the grip) is in shot. In
  first-person video the head/gaze often points away from the hands, so the hands drop
  below, behind, or out of the frame while the person leans in, looks over a shelf,
  reaches low, or turns away; in those steps you are inferring the hand action from
  body pose and context, not seeing it, so hands_visible is false. Judge it from what
  is actually in the frame for that step, not from whether an action is happening. Be
  honest and precise: it drives a viewer cue that marks exactly when the annotation is
  inferred rather than observed. Default TRUE only when a hand is genuinely visible.
""",
    """- Record left_hand_visible and right_hand_visible for BOTH of the person's anatomical
  hands in every step, regardless of which hand is acting. Use true when any part of
  that hand is visible (a partly visible hand counts), false when it is entirely out
  of the supplied frame, and null when visibility cannot be determined. A held object
  alone is not evidence that the hand itself is visible. Judge the supplied image,
  not the inferred action or whether a pose estimator found a hand.
  Split a timeline step when either hand's visibility changes, even if its action
  continues. Repeat the same visibility values on overlapping steps for that moment.
  Keep hands_visible as the aggregate: true if either hand is visible, false only
  when both are false, otherwise null. These fields drive the viewer's out-of-view cue.
""",
)

EGO_SOFTENED = [
    ('''single overall goal, especially in a longer clip; the person does a SEQUENCE of
  distinct activities. "arm"/left/right means the person's LEFT or RIGHT HAND. Do NOT
  force one global success/failure or one goal frame. Segment the clip into the
  distinct activities in `tasks`. (A short atomic clip that is genuinely one task
  simply yields ONE task, with its own goal frame.)''',
     '''single overall goal, especially in a longer clip; the person may do a sequence of
  distinct activities. "arm"/left/right means the person's LEFT or RIGHT HAND. Do not
  force one global success/failure or one goal frame when there are several activities.
  Segment the clip into the distinct activities in `tasks`. A short clip that is genuinely
  one task yields one task, with its own goal frame.'''),
]


# The second approved edit, word for word as PR 107 left it: a clip with no annotated goal names each task's end state.
# The test holds its own copy, so a change to it fails here until the copy is changed with an approved edit.
EGO_NO_GOAL = """
ABOUT THE TASKS. This clip comes with no annotated goal, so the end state of each of its tasks is yours to infer. Name
each as the most specific end state the person evidently worked toward (the blocks in a row, a tower, the cloth folded
in half, the cup in the bin), read from what their actions were evidently trying to achieve and not from how far they
got, never as a description that any motion would satisfy (moving, repositioning or rearranging the objects, or the
work coming to a stop). Each task's success_predicate states that end state, and whatever the work was evidently meant
to cover but did not is a shortfall in the outcome, not something outside the task. A task still under way when the
clip ends is named by the end state of the work the clip shows under way, and is unclear when that end is not shown; a
further step that would follow that work (setting the result down, packing, boxing or storing it, carrying it away) is
part of the task only when the clip shows it begin. When the actions fit no single end state, name the one that fits
best and say in the task's note what leaves it uncertain.
"""
# The third approved edit (Eric, 2026-10-21, audit_2026-10-21 S3): a clip with an annotated goal is asked one optional
# field, whether it reached the goal's end state, and nothing else changes.
EGO_GOAL_OUTCOME = """
THE ANNOTATED GOAL'S OUTCOME. Because the annotation gives a goal, also emit a top-level "goal_outcome" object saying
whether the clip reached that goal's end-state:
  {"outcome": "success" | "partial" | "failure" | "unclear",
   "success_predicate": "<the end-state that means the annotated goal is done>",
   "completed_at_s": <float: when that end-state is first reached, or null>,
   "note": "<why, if partial, failure or unclear>"}
Judge it against the annotated goal alone, from what the clip shows, whatever tasks you segment: success when the frames
show the goal's end-state; partial when only part of it is reached; failure when the frames show it is not reached,
including when the person does different work; unclear when the clip ends before it can be told or the view hides it.
The success_predicate is the whole end-state the goal names, never narrowed to the part the clip shows: when the goal's
work is still under way at the clip's end (more of its items left to do), the outcome is unclear, never a success at
the first finished item.
Keep it consistent with goal_alignment: success never sits beside a "different" or "unrelated" relation.
"""


@pytest.mark.parametrize('given', [True, False])
@pytest.mark.parametrize('recorded', [True, False])
@pytest.mark.parametrize('steps', [True, False])
def test_the_head_camera_prompt_is_mains_but_for_the_approved_edits(given, recorded, steps):
    """main's text, the softened framing, and in the slot before the timeline note either the goal's outcome (a clip
    with an annotated goal) or the end-state rule (one without), each pinned here as a literal: B6, the earlier test
    took the end-state block from the function under test, so PR 107 rewrote it and the test still passed."""
    expected = main('ego_head', recorded)
    expected = expected.replace(*EGO_VISIBILITY)
    expected = expected.replace('<hands_visible true | false>,',
                                '<hands_visible true | false | null>,\n     <left_hand_visible true | false | null>, <right_hand_visible true | false | null>,')
    for old, new in EGO_SOFTENED:
        assert expected.count(old) == 1, old[:60]
        expected = expected.replace(old, new)
    for old, new in CAPTURE_SCOPE_EDITS:
        assert expected.count(old) == 1, old[:60]
        expected = expected.replace(old, new)
    expected = expected.replace('"hands_visible", "hands_wearing"',
                                '"hands_visible", "left_hand_visible", "right_hand_visible", "hands_wearing"')
    lean = prompts.lean('ego_head')
    assert expected.count(lean) == 1
    expected = expected[:expected.index(lean)] + (EGO_GOAL_OUTCOME if given else EGO_NO_GOAL) + lean
    assert text('ego_head', given, recorded, steps) == expected
    # the goal's outcome is asked only with a goal, the end-state rule only without one
    assert ('"goal_outcome"' in text('ego_head', given, recorded, steps)) is given
    assert ('This clip comes with no annotated goal' in text('ego_head', given, recorded, steps)) is not given


def test_the_head_camera_keeps_its_own_segmentation_outcomes_and_no_undo():
    """Its tasks keep the schema's own fields and outcomes, its own rule for where a task begins, and no undo: the
    shared robot task rules never reach it."""
    for given in (True, False):
        s = text('ego_head', given)
        assert 'Segment by intent\n  shift: a new task begins when the person turns to a different objective.' in s
        assert 'success_then_undone' not in s and '"judged_against"' not in s and '\nTASKS. ' not in s
        assert 'belong to no task' not in s and 'recording context goal' not in s


# S1 (audit_2026-10-21): with an instruction, a task that stands in for it by doing other work also gets the outcome of
# the work it did, beside its outcome against the instruction
OWN_FIELDS = '''     "own_success_predicate": "<for a task judged against the instruction whose work is not the work it asks for: the end state of the work it evidently set out to do; otherwise null>",
     "own_outcome": "success" | "success_then_undone" | "failure" | "partial" | "unclear" | null,
'''
OWN_RULE = '''
- A task judged against the instruction whose work is not the work it asks for (it stands in for it) is also judged
  against the end state of the work it evidently set out to do, as a task with no instruction would be:
  own_success_predicate states that end state and own_outcome says whether the footage shows it reached, by the same
  rules. They never change the task's outcome against the instruction, or completion. Every other task leaves both
  null.'''


# An approved edit (Eric, 2026-10-23) to the handheld gripper's prompt only: after what keeps the task observable, a
# check of which hand each gripper camera is on. 317 of the 4,609 DiverseUMI 1K recordings have their two wrist
# streams exchanged at capture, and the labels named it on 272 of them, unasked; the prompt only listed "swapped"
# among a camera's faults. The test holds its own copy, as for the head camera's edits.
HANDHELD_SIDES_AFTER = '  the task state at such a moment cannot be established from any view, and the task did not intend it.\n'
HANDHELD_SIDES = """- WHICH HAND EACH GRIPPER CAMERA IS ON. Where the dataset names the hand that carries each of two gripper
  cameras, check that naming. The camera on the left hand sees the other gripper toward the right of its
  image, and the camera on the right hand toward the left. A top or side camera can also help, since when
  one hand makes a clear move there, the view that moves with it is that hand's camera. If both gripper
  views clearly show the opposite of their names across most of the recording, report a data issue tagged
  camera_side_mismatch, with two or three moments as evidence. When unsure, report nothing.
"""
# An approved edit (2026-10-31) after the handheld check: an operator holding a lit phone for 9s was filed as a low
# idle_stretch and shipped, and the fob that starts and stops a recording and fingers poking out of a strap are not
# phone use or bare-hand work. Extended the same night (Eric): a parked or removed gripper and a recognisable face are
# data issues too, and the timeline describing an event does not replace one
# (production labels wrote phone use and parked grippers into timeline text with no data issue). The test holds its own
# copy, as for the edits above. Then (Eric, 2026-11-01): any face at all is medium, tagged face_visible, so the pipeline
# blurs it rather than dropping the take. Then (2026-11-03): a detector pass on 15h of in-the-wild takes found 6.4% of the
# frames with a face outside every face_visible span (bystanders, faces in a mirror, a close face seen briefly), so the
# rule names those cases and asks for one occurrence per appearance. Then (2026-11-03): 17 of 1,241 face issues on the
# same takes came back with no times, one issue for a face that came and went, so each reappearance now gives the t_s
# and end_s of its stretch (label/completeness.py face_gaps). Then (Eric, 2026-11-12): bare-hand or human help is an issue only when
# the action or its duration is egregious, with the egregious actions listed, and a guess gets the benefit of the doubt.
HANDHELD_PHONES = """- PHONES, BARE HANDS, PARKED GRIPPERS AND FACES. Each of the following is a data issue over its span
  and goes in data_issues even when the timeline already describes it. These severities are minimums set by what the
  dataset may ship, not by the training-impact scale below; apply them even when a model would learn little wrong
  from the moment. The operator holding or using their own phone is at least medium severity. A gripper set down,
  parked or taken off while the demonstration goes on (the other gripper or a bare hand keeps working) is at least
  medium severity. Bare-hand work and another person's work are at least medium only when the action or its
  duration is egregious. These actions are egregious at any length: another person's hand in the work, such as
  picking something off the floor and putting it back on the table; anything put in or held by the mouth; a
  gripper taken off and the bare hand reaching for or moving task objects; with the gripper still worn, the hand
  itself closing round a task object and holding, carrying or stretching it while the jaws are open or off it;
  the operator dropping something and bending down to pick it up; a phone pulled out. Help that is not
  egregious, such as fingers brushing an object or briefly pulling or steadying it while the gripper is worn,
  is not an issue when it is brief; sustained
  fiddling, such as fingers working an object for tens of seconds, is at least medium. Fingers holding a tool or
  object below or beside open jaws are doing the work even when the jaws touch it, and sustained means across
  the whole span: fingers that keep coming back to the object through it count, though each touch is short.
  Judge the duration by common sense, not by a fixed count of seconds. In a wrist camera the other hand's
  fingers are often visible during a handoff, and a top camera rarely shows whether fingers touch an object;
  when it only appears, seems or may be so, give the benefit of the doubt: report nothing, or at most a low
  issue. Any
  face in any camera, whole or partial, anyone's, even printed, is medium (never higher), tagged exactly
  face_visible, over its span; report every one, and anything that may be a face: bystanders, faces in a mirror
  or screen, at a frame edge or seen for under a second, and the operator's own; report each reappearance as
  its own data issue with the t_s and end_s of that stretch: a face that comes and goes is several timed issues,
  never one issue without times.
  Not issues: a small phone-like fob on the table starts and stops the recording, and pressing it at the start or
  end, even with a gripper set down to do so, is normal and never phone use. Fingers poking out of the strap are how
  the rig is worn, including when the wrist cameras face each other during a handoff, unless they move a task
  object themselves.
"""
# The same night's two approved edits to main's handheld text, so it no longer contradicts the block above: a gripper
# set down while working with the other is not a mistake but is still a data issue, and the visible room is not a
# problem except for a recognisable face.
HANDHELD_EDITS = [
    ("  handle, sets one gripper down while working with the other, and lowers the grippers or points them\n"
     "  away at the end; these uses alone are not mistakes, and observed failures or wasted motion still\n",
     "  handle, sets one gripper down while working with the other, and lowers the grippers or points them\n"
     "  away at the end; these uses alone are not mistakes (a gripper set down while the demonstration goes\n"
     "  on is still a data issue, above), and observed failures or wasted motion still\n"),
    ("  The room around the task is sometimes visible; that is the surroundings, not a problem by itself.\n",
     "  The room around the task is sometimes visible; that is the surroundings, not a problem by itself,\n"
     "  except a face, which is a data issue (PHONES, BARE HANDS, PARKED GRIPPERS AND FACES, below).\n"),
]


# An approved edit (2026-12-09) to the robot rigs' completion rules: work that builds on the goal does not undo it, so
# "pick up the cube" followed by carrying it to the tray reads success, not success then undone. Measured on ALOHA
# cups_open (10 of 10 verdicts kept) and the SO-101 episode before it landed.
BUILT_ON_GOAL = ("  use it when the full predicate was actually seen to hold, not when the task merely came\n  close.\n",
                 "  use it when the full predicate was actually seen to hold, not when the task merely came\n  close.\n"
                 "  Later work that builds on the goal does not undo it. When the instruction names a stage of\n"
                 "  larger work the demonstrator carries on with (pick up the cube, then carry it to the tray\n"
                 "  and release it there), the goal's end state ends because the work moves past it, not\n"
                 "  because anything reverses it: the outcome is success, and completed_at_s is the frame the\n"
                 "  goal was reached, since the result counts as held while the work builds on it. An undo\n"
                 "  reverses or loses the result: a reset for the next attempt, a knock or a drop, or the object\n"
                 "  put back where it came from.\n")

def _robot_expected(rig, recorded, steps):
    """Main's episode prompt with the list of tasks after its completion, the task rules (and the step rules) before
    the granularity note, and that note naming the tasks; the handheld gripper's also has its camera side check."""
    expected = main(rig, recorded)
    if rig == 'handheld_gripper':
        assert expected.count(HANDHELD_SIDES_AFTER) == 1
        expected = expected.replace(HANDHELD_SIDES_AFTER, HANDHELD_SIDES_AFTER + HANDHELD_SIDES + HANDHELD_PHONES)
        for old, new in HANDHELD_EDITS:
            assert expected.count(old) == 1, old[:60]
            expected = expected.replace(old, new)
    assert expected.count(BUILT_ON_GOAL[0]) == 1
    expected = expected.replace(*BUILT_ON_GOAL)
    end = '    "reason": "<if not a clean success, why>"\n  },\n'
    assert expected.count(end) == 1
    note = '     "note": "<if not a clean success, why>"}'
    assert prompts.TASK_FIELDS.count(note) == 1
    expected = expected.replace(end, end + prompts.TASK_FIELDS.replace(note, OWN_FIELDS + note) + '\n')
    lean = prompts.lean(rig, has_instruction=True)
    old_lean = lean.replace('(completion, tasks, goal_alignment,', '(completion, goal_alignment,')
    assert expected.endswith(old_lean)
    return (expected[:-len(old_lean)] + prompts.task_rules(rig, has_instruction=True, has_steps=steps)
            + (prompts.step_rules(True) if steps else '') + lean)


@pytest.mark.parametrize('rig', ROBOTS)
@pytest.mark.parametrize('recorded', [True, False])
@pytest.mark.parametrize('steps', [True, False])
def test_a_robot_episode_with_an_instruction_keeps_mains_prompt_word_for_word_and_adds_its_tasks(rig, recorded,
                                                                                                 steps):
    """The completion judges the recording against the instruction exactly as the episode prompt always did: held
    through the end, a scene reset for the next attempt undoes it, unasked work never raises it."""
    got = text(rig, True, recorded, steps)
    assert got == _robot_expected(rig, recorded, steps)
    s = flat(got)
    for sentence in ('the recording kept running while the scene was reset for the next attempt',
                     'success_predicate is satisfied AND then stays satisfied through the end of the episode.',
                     'so a demo of a different task is a completion "failure" against the given goal',
                     'a scene reset for the next attempt still makes completion success_then_undone.'):
        assert sentence in s, sentence
    assert prompts.INSTRUCTION_RULES in got
    assert prompts.requested_outcome(rig, has_instruction=True, has_steps=steps) == 'completion.task_completed'


@pytest.mark.parametrize('rig', RIGS)
@pytest.mark.parametrize('given,steps', STRUCTURES)
@pytest.mark.parametrize('recorded', [True, False])
def test_only_the_handheld_gripper_is_asked_which_hand_each_camera_is_on(rig, given, steps, recorded):
    """Once, in the handheld gripper's prompt with or without an instruction, steps or recorded motion; never in a
    teleoperated arm's or a head camera's."""
    assert text(rig, given, recorded, steps).count('WHICH HAND EACH GRIPPER CAMERA IS ON') == (rig == 'handheld_gripper')


@pytest.mark.parametrize('rig', ROBOTS)
@pytest.mark.parametrize('given,steps', STRUCTURES)
def test_a_task_is_judged_only_against_claims_the_episode_has(rig, given, steps):
    s = flat(prompts.task_rules(rig, has_instruction=given, has_steps=steps))
    assert ('"subtask" when one of the dataset\'s timed steps covers it' in s) is steps
    assert ('"instruction" ' in s) is given
    assert '"own_end_state"' in s
    full = flat(text(rig, given, True, steps))
    assert ('ABOUT THE DATASET\'S TIMED STEPS' in full) is steps
    # goal_alignment: against the instruction when there is one, else the steps as a sequence, else none
    assert ('"goal_alignment"' in full) is (given or steps)
    assert ("comparing the dataset's steps, as one sequence, with the tasks you observed" in full) is (steps and not given)


@pytest.mark.parametrize('rig', ROBOTS)
@pytest.mark.parametrize('recorded', [True, False])
@pytest.mark.parametrize('steps', [True, False])
def test_a_robot_episode_without_an_instruction_asks_only_for_tasks(rig, recorded, steps):
    got = text(rig, False, recorded, steps)
    assert '"tasks": [' in got and '"completion"' not in got
    assert not re.findall(r'completion[.:]|\(completion,|completion (judges|above)|(before|change) completion', flat(got))
    s = flat(got)
    for sentence in ('a recording of one demonstration is one task.',
                     'in a cycle, where the objects are reset and the same work repeats, each repeat is its own task, '
                     'judged on its own.',
                     'never as a description that any motion would satisfy (moving, repositioning or rearranging the '
                     'objects).',
                     'Resetting or reusing its objects to start another task, or the next repeat of a cycle, is the start '
                     'of that work, not an undo.'):
        assert s.count(sentence) == 1, sentence
    assert prompts.requested_outcome(rig, has_instruction=False, has_steps=steps) == 'tasks'


@pytest.mark.parametrize('rig', RIGS)
@pytest.mark.parametrize('given,steps', STRUCTURES)
def test_every_undo_rule_says_when_a_result_must_hold(rig, given, steps):
    """No prompt says that a result taken apart is undone without saying how long it had to hold: the old no-instruction
    sentence did, and it contradicted the rule that resetting objects to start other work is no undo."""
    s = flat(text(rig, given, True, steps))
    assert 'When it was reached and later taken apart within the episode, the outcome is success_then_undone.' not in s
    assert 'taken apart within the clip' not in s
    if not given and rig != 'ego_head':
        assert ('When that end state was reached and then lost before the recording moved on to other work, the '
                'outcome is success_then_undone.') in s

# An approved edit (2026-12-10) to every rig's header: the reply is asked for as compact JSON, because a reply laid out
# like the shapes spent 22 to 29% of its answer tokens on whitespace.
COMPACT_REPLY = ('follows after them.\n\n',
                 'follows after them. Write the reply as compact JSON on one line, with no indentation, no line breaks '
                 'and no spaces after separators; the shapes below are spread over lines only to be read.\n\n')


@pytest.mark.parametrize('rig', RIGS)
@pytest.mark.parametrize('given', [True, False])
@pytest.mark.parametrize('recorded', [True, False])
def test_every_request_asks_for_its_reply_as_compact_json_before_any_shape(rig, given, recorded):
    got = text(rig, given, recorded)
    assert got.count('compact JSON on one line') == 1 and got.index('compact JSON') < got.index('{')


@pytest.mark.parametrize('rig', RIGS)
def test_the_rigs_words_survive(rig):
    for given in (True, False):
        got = text(rig, given)
        if rig == 'handheld_gripper':
            assert 'It is NOT when the grippers finish moving.' in got and 'by ONE gripper' in got
        if rig == 'teleop_arms':
            assert 'It is NOT when the arms finish moving.' in got and 'by ONE arm' in got
        if rig == 'ego_head':
            assert 'by ONE hand' in got and 'hands_visible' in got and 'demonstrator' not in got


@pytest.mark.parametrize('recorded', [True, False])
def test_a_head_camera_clip_with_no_annotated_goal_names_each_task_by_a_specific_end_state(recorded):
    """The robots' rule for naming a task with no instruction holds for every task a head-camera clip with no
    annotated goal infers; it changes no segmentation and no outcome."""
    rule = flat(prompts.no_instruction_rules('ego_head'))
    assert ('Name each as the most specific end state the person evidently worked toward' in rule
            and "Each task's success_predicate states that end state" in rule
            and 'never as a description that any motion would satisfy' in rule and 'the work coming to a stop' in rule)
    assert 'demonstrator' not in rule and 'episode' not in rule and 'success_then_undone' not in rule
    assert flat(text('ego_head', False, recorded)).count(rule) == 1 and rule not in flat(text('ego_head', True, recorded))


@pytest.mark.parametrize('rig', RIGS)
def test_the_in_context_example_is_in_the_format_it_closes(rig):
    """A --with-example run shows one complete annotation after the schema (label/prompts.py example_block); it holds
    every field the schema it closes asks a task for, and the completion when that schema asks for one."""
    example = json.loads((ROOT / 'configs' / 'examples' / f'example_{rig}.json').read_text())
    labels = example['labels']
    given = not str(example['context'].get('instruction') or '').startswith('(none')
    got = text(rig, given)
    task_fields = re.findall(r'"(\w+)":', got[got.index('"tasks": [') + 10:got.index('}', got.index('"tasks": ['))])
    assert labels['tasks'] and ('completion' in labels) is ('"task_completed"' in got)
    for task in labels['tasks']:
        assert set(task_fields) <= set(task), set(task_fields) - set(task)


@pytest.mark.parametrize('rig', ROBOTS)
@pytest.mark.parametrize('recorded', [True, False])
@pytest.mark.parametrize('steps', [True, False])
def test_a_task_standing_in_for_the_instruction_is_also_judged_on_its_own_work(rig, recorded, steps):
    """S1: a task that stands in for the instruction by doing other work had only its outcome against the instruction,
    so a competent demonstration of other work kept no outcome of its own. With an instruction the tasks ask for both;
    with none every task is already judged on its own end state, and that prompt is unchanged."""
    given = text(rig, True, recorded, steps)
    assert given.count(OWN_RULE) == 1 and given.count(OWN_FIELDS) == 1
    bare = text(rig, False, recorded, steps)
    assert 'own_outcome' not in bare and 'own_success_predicate' not in bare
    assert 'own_outcome' not in text('ego_head', True, recorded, steps)


@pytest.mark.parametrize('rig', RIGS)
@pytest.mark.parametrize('given', [True, False])
def test_each_side_gets_its_own_step_only_while_the_two_act_apart(rig, given):
    """Every rig's timeline note says when each side gets its own overlapping step, that a side at rest while the other
    works gets none, that an idle moment of both is still written, and that work on one object stays one "both"
    step; it sits in the granularity note."""
    s = flat(text(rig, given))
    actor = ACTOR[rig]
    assert flat(TWO_ACTORS[rig]) in s
    assert f'write one step for each {actor}, with overlapping times' in s
    assert 'when none works, the idle step is written as before' in s
    assert f'holds a jar while the right {actor} unscrews its lid' in s
    # one object held, steadied or braced by one side while the other works it stays one step for one action
    assert 'one holds, steadies or braces it while the other works it.' in s
    # a both step never merges what the granularity note keeps apart, and a hand-over is three steps: without this the
    # rule cost density (tests/test_density.py)
    assert 'never merges what the granularity above keeps apart' in s
    assert (f'each grasp, release, regrasp, withdrawal and return by either {actor}, and each change of which {actor} '
            f'moves, starts a new step for the {actor} that does it') in s
    assert "A hand-over is the giver's carry, the taker's grasp and the giver's release, each its own step." in s
    assert f'DIFFERENT task-relevant actions on DIFFERENT objects' in s
    # the same action by both at once, each on its own object, stays one "both" step: PR 187's A/B wrote 5 such
    # overlapping pairs with one action text on both sides in 40 UMI runs (each gripper squeezing its own duck, each
    # turning its own ball), where main wrote one "both" step in all 80
    assert (f'Two {actor}s doing the same action at the same moment, each on its own object (each squeezes a toy, '
            'each turns a ball), are also one "both" step, naming both objects.') in s
    assert s.index('TIMELINE GRANULARITY') < s.index(f'When two {actor}s act at the same moment')


@pytest.mark.parametrize('rig', RIGS)
def test_a_one_armed_rig_is_never_told_it_has_two(rig):
    """No field gives the number of arms (a single-arm FastUMI take is handheld_gripper, a one-arm teleop robot is
    teleop_arms), so the rule is conditional and no sentence of the prompt presumes two."""
    s = flat(text(rig, False))
    actor = ACTOR[rig]
    assert f'The two {actor}s' not in s and f'the two {actor}s' not in s
    assert f'When two {actor}s act at the same moment' in s


def test_a_robot_with_no_arms_has_no_such_rule_and_a_humanoid_keeps_it():
    legged = flat(prompts.fixed_instructions('teleop_arms', has_instruction=False, whole_body='legged_no_arms'))
    humanoid = flat(prompts.fixed_instructions('teleop_arms', has_instruction=False, whole_body='humanoid'))
    assert 'When two arms act at the same moment' not in legged
    assert 'Every timeline step has arm "body"' in legged
    assert flat(TWO_ACTORS['teleop_arms']) in humanoid


# An approved edit (2026-11-18) to every rig's timeline note: each contact names the part of the object it is at, when
# the frames show it plainly. The test holds its own copy, as for the edits above.
CONTACT = {rig: f"""- Name the part of the object each contact is at. In a step where the {actor} touches an object (grasping,
  pushing, pressing, pulling, placing, turning or any other contact), name the part it touches when the frames show
  it plainly: the middle, an edge or a corner of a card; the cap, body or base of a bottle; the ears, head or body of
  a stuffed animal; the handle or tip of a tool. For example "grasp the card by its corner", "push the bottle at its
  base". Leave the part out when it is not plain; do not work it out.
""" for rig, actor in {'teleop_arms': 'arm', 'handheld_gripper': 'gripper', 'ego_head': 'hand'}.items()}
