"""The board build tells whether each episode folder holds context.json from the folder's identity, which it already
takes for the episode's key, instead of a stat of its own per episode (on a Modal Volume that stat was about 18ms, one
after another, most of the build at 4,400 episodes). The board must stay byte for byte the board the per-episode stat
gives, for real prepared and labelled episodes and for the folders where the two could differ: no context.json, one
only in a subfolder, one that is a folder, and an episode with no reply.

    python -m pytest -q tests/test_board_build_stats.py
"""
import json
import pathlib
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

from board import build as bb


def _job(job: Path, n: int = 7) -> Path:
    """n real prepared episodes, each labelled through the harness with a canned reply, and a board manifest whose
    run labels every episode."""
    import h5py
    import numpy as np
    from prepare import formats
    from label import harness
    root = job.parent / "source"         # outside the job: the episodes' sources.json names it, for both copies
    root.mkdir(parents=True)
    for i in range(n):
        with h5py.File(root / f"rec{i}.h5", "w") as source:
            source.attrs["fps"] = 10
            source.create_dataset("images/top", data=np.stack([
                np.full((48, 64, 3), [30 + row * 10, 80 + i, 120], np.uint8) for row in range(8 + i)]))
    report = formats.convert(root, "ego_head", job / "episodes", "example", 900)
    assert not report["failed"] and len(report["episodes"]) == n
    for i, e in enumerate(report["episodes"]):
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(
            {"timeline": [], "episode_summary": f"episode {i}"})}}], "usage": {"cost": .005}}
        with patch.object(harness, "call_model", return_value=reply):
            harness.label_episode(job / "episodes" / e["episode_id"], job / "run" / "out" / f"{e['episode_id']}.json",
                                  model="openai/gpt-6-astra", reasoning="medium", api_key="offline-fixture",
                                  max_tokens=100, timeout=1, cell_w=128)
    (job / "run" / "run.json").write_text(json.dumps({"run_id": "r1", "code": "c1", "kind": "label"}))
    (job / "manifest.json").write_text(json.dumps({"datasets": [
        {"dataset": "example", "episodes": "episodes", "run": "run", "labels_every_episode": True}]}))
    return job


def _edges(job: Path) -> dict:
    """The folders where a listed context.json and a stat of one could disagree, one episode each."""
    eps = sorted(p for p in (job / "episodes").iterdir() if p.is_dir())
    (job / "run" / "out" / f"{eps[0].name}.json").unlink()            # no reply: shown unlabelled
    (eps[1] / "context.json").unlink()                                 # labelled, but no context.json now
    (eps[2] / "context.json").rename(eps[2] / "context.moved")         # context.json only in a subfolder
    (eps[2] / "sub").mkdir()
    (eps[2] / "context.moved").rename(eps[2] / "sub" / "context.json")
    (eps[3] / "context.json").unlink()                                 # a folder named context.json
    (eps[3] / "context.json").mkdir()
    # signals in every folder: the build then keys a sensors file for each episode it takes to have a context.json
    # (build_keys.json "sensors"), so each of these answers shows in the board's files
    import numpy as np
    for ep in eps:
        np.savez(ep / "signals.npz", force=np.zeros(4, np.float32))
    return {"unlabelled": eps[0], "none": eps[1], "nested": eps[2], "folder": eps[3]}


def _tree(job: Path) -> dict:
    out = {}
    for top in ("qa", "sensors", "hands", "compare", "BUILT.json", "build_keys.json"):
        p = job / top
        for f in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else []):
            out[str(f.relative_to(job))] = f.read_bytes()
    return out


def _stat_per_episode(ep_dir, identity):
    """What the build asked before: a stat of each episode's context.json."""
    return (Path(ep_dir) / "context.json").exists()


@pytest.fixture
def pair(tmp_path):
    """The same job twice, each built in turn at the path it was labelled at (the keys hash the paths its replies
    and folders name)."""
    at = _job(tmp_path / "work")
    edges = _edges(at)
    shutil.copytree(at, tmp_path / "other", symlinks=True)
    at.rename(tmp_path / "plain")
    return tmp_path / "plain", tmp_path / "other", edges, at


def _build_at(job: Path, at: Path, **patches) -> dict:
    job.rename(at)
    try:
        with patch.multiple(bb, **patches) if patches else _nothing():
            bb.build(at)
        return _tree(at)
    finally:
        at.rename(job)


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_the_board_is_the_one_a_stat_per_episode_builds(pair):
    work, other, edges, at = pair
    now = _build_at(work, at)
    before = _build_at(other, at, has_context=_stat_per_episode)
    assert now.keys() == before.keys()
    for name in now:
        assert now[name] == before[name], name
    # the edge folders reached the board as the stat reads them: the folder named context.json counts as one
    built = json.loads((work / "BUILT.json").read_text())
    assert built["counts"]["example"]["episodes"] == 7
    assert (work / "qa" / f"{edges['unlabelled'].name}.json").is_file()


def test_a_rebuild_that_reuses_every_file_is_unchanged_too(pair):
    work, other, _, at = pair
    _build_at(work, at)
    _build_at(other, at, has_context=_stat_per_episode)
    again = _build_at(work, at)
    again_before = _build_at(other, at, has_context=_stat_per_episode)
    assert again == again_before


def test_a_build_of_reused_files_stats_no_context_json_its_identity_lists(pair):
    """The cost this removes: a stat of context.json per episode, which the finish on Modal paid for every episode,
    since its board files come built from the shards (a reused file reads nothing of its folder beyond the identity).
    Only the folders whose identity lists none and the scan for episodes with no reply may still ask."""
    work, _, edges, at = pair
    work.rename(at)
    bb.build(at)
    asked = []
    real = pathlib.Path.exists

    def exists(self, *a, **kw):
        if self.name == "context.json":
            asked.append(self.parent.name)
        return real(self, *a, **kw)
    with patch.object(pathlib.Path, "exists", exists):
        bb.build(at)
    listed = {p.name for p in (at / "episodes").iterdir() if (p / "context.json").is_file()}
    assert len(listed) == 4 and asked, asked
    assert set(asked) <= {edges["unlabelled"].name, edges["none"].name, edges["nested"].name, edges["folder"].name}, \
        sorted(set(asked))
