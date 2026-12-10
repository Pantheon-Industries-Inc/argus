"""Prepare a LeRobot dataset on your own disk (v2.0, v2.1 or v3.0) as episode sidecars.

    python -m prepare lerobot prepare --root DATASET --rig teleop_arms --out EPISODES [--episodes LIST]
        [--dataset NAME] [--whole-body humanoid|legged_no_arms] [--robot TEXT] [--jobs N] [--force]

DATASET is the dataset's folder (meta/info.json, the episode metadata, data/ and videos/). LIST, if given, has one
episode index per line; without it every episode whose files are present is prepared. --rig says what recorded
it: teleop_arms (one or two robot arms), handheld_gripper (one or two grippers carried by a person) or ego_head
(a camera worn on a person's head). --dataset is the name written into context.json and shown to the model
(default: the folder's name). --whole-body says the robot moves its whole body rather than only its arms: humanoid
for a legged robot with arms, legged_no_arms for one with no arms (a quadruped walking); the labels then use the
"body" arm and the whole-body wording (label/prompts.py). --robot replaces the metadata's robot_type, which the
model reads as the robot's description (default: the dataset's own robot_type).

It is read exactly as Data Review reads an uploaded LeRobot dataset (prepare/formats.py). Cameras are the
features of dtype "video" (or images stored in the data files), assigned to the harness views by name: a name
with a side and wrist, hand or gripper is that side's mounted camera, and the best-named other camera (top, head,
overhead, front) is the scene camera; up to three others are sent too (extra1 to extra3), the other eye of a stereo
camera and any beyond those are listed in context["source"]["unused_cameras"]. The state is
observation.state and the action is action, used when there are 7 values per arm or gripper (6 joints plus
gripper for teleop arms, x y z roll pitch yaw plus opening for handheld grippers), or an arm's values are named as
its joints and then its gripper (a Franka's seven, an SO-101's five); any other layout is labelled
from the video alone and the context says what the recording leaves out. The instruction is the episode's task text.

Writes EPISODES/episode_<index>/ with context.json, sources.json (pointing at the dataset's own mp4s), state.npz,
times.npz (only when a v2 video's frames are off the k / fps grid) and instruction.txt. Nothing is downloaded or
copied; only cameras stored as images in the data files are written to H.264, at their frame times.
"""
from __future__ import annotations

import json
from pathlib import Path

from prepare import cli
from prepare import formats
from label.atomic import write_atomic
from prepare.value_names import describing

RIGS = ("teleop_arms", "handheld_gripper", "ego_head")
WHOLE_BODY = {"humanoid": True, "legged_no_arms": "legged_no_arms"}


def main() -> int:
    ap, sub = cli.parser("lerobot", __doc__)
    p = cli.add_prepare(sub, "lerobot", "one episode index per line (default: every episode present)",
                        raw=False, episodes_required=False)
    p.add_argument("--root", type=Path, required=True, help="the LeRobot dataset's folder")
    p.add_argument("--rig", required=True, choices=RIGS, help="what recorded the dataset")
    p.add_argument("--dataset", default=None, metavar="NAME",
                   help="the dataset name written into context.json (default: the folder's name)")
    p.add_argument("--whole-body", choices=WHOLE_BODY, default=None,
                   help="the robot moves its whole body: humanoid (legs and arms) or legged_no_arms")
    p.add_argument("--robot", default=None, metavar="TEXT",
                   help="the robot's description shown to the model (default: the metadata's robot_type)")
    a = ap.parse_args()
    det = formats.detect(a.root)
    if det["format"] != "lerobot":
        raise SystemExit(f"{a.root} holds no LeRobot dataset (it reads as {det['format']}); "
                         "python -m prepare folder reads any format")
    plan, used, missing, _ = formats.plan_lerobot(det, a.root)
    # the description files and documentation an episode is read with, as the folder command reads them (convert_item)
    formats.assign_rig_descriptions(a.root, plan)
    items = {it["name"]: it for it in plan}
    for line in used + missing:
        print(line)
    if a.episodes:
        want = [f"{int(s):06d}" if s.strip().isdigit() else s.strip() for s in cli.read_list(a.episodes)]
        picks = [n for n in items if n in want or n.rsplit("/", 1)[-1] in want]
        absent = sorted(set(want) - {n.rsplit("/", 1)[-1] for n in picks} - set(picks))
        if absent:
            raise SystemExit(f"{len(absent)} listed episodes are not in {a.root} or their files are absent, "
                             f"e.g. {absent[:5]}")
    else:
        picks = list(items)
    name = a.dataset or a.root.resolve().name
    a.out.mkdir(parents=True, exist_ok=True)

    def one(n: str) -> str:
        if not a.force and (a.out / formats.episode_name(n) / "context.json").exists():
            return "skip"
        it = items[n]
        with describing(it.get("rig_descriptions"), it.get("rig_root")):
            (formats.convert_lerobot_item if it["kind"] == "lerobot" else formats.convert_recording)(
                it, a.rig, a.out, name)
        describe(a.out / formats.episode_name(n), a.whole_body, a.robot)
        return "ok"
    rc = cli.run(picks, one, a.jobs)
    # the gripper's range across the dataset, as Data Review measures it across an upload (formats.convert)
    formats.measure_gripper_range(a.out, [formats.episode_name(n) for n in picks])
    return rc

def describe(ep: Path, whole_body: str | None, robot: str | None) -> None:
    """Write the robot's body and description into the episode's context.json."""
    if not whole_body and not robot:
        return
    f = ep / "context.json"
    ctx = json.loads(f.read_text())
    if whole_body:
        ctx["whole_body"] = WHOLE_BODY[whole_body]
    if robot:
        ctx["robot_type"] = robot
    write_atomic(f, ctx, indent=1, default=str)


if __name__ == "__main__":
    raise SystemExit(main())
