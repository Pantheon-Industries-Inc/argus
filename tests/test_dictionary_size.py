"""A job's data dictionary grows with its fields, not its episodes (issue #313). Each field's binding is written
once, so a 90k-episode job no longer writes a 1.9GB dictionary.json that the Data Review host reads whole on every
episode view, and the interpretation request no longer names every episode on every field. Every reader answers for
an episode as it did, and a dictionary saved in the per-episode form still reads the same."""
import json

import numpy as np

from test_dictionary import episode


def upload(root, n, *, odd_one=False):
    """n episodes with the same recorded fields; with odd_one, the last also records a field the others lack."""
    eps = []
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        signals = [("pressure", np.arange(6, dtype="f4").reshape(3, 2) + i, {"shape": [2], "source": "pad.h5/p"}),
                   ("force", np.ones((3, 3), dtype="f4"), {"shape": [3], "source": "ft.h5/f"})]
        if odd_one and i == n - 1:
            signals.append(("temperature", np.ones((3, 1), dtype="f4"), {"shape": [1], "source": "t.h5/t"}))
        eps.append(episode(root, f"episode_{i:06d}", signals, state=np.zeros((3, 7), dtype="f4"),
                           extra={"task": "pick the cup", "robot": {"model": "so101", "arm": "left"}}))
    return eps


def size(inv):
    return len(json.dumps(inv))


def test_the_dictionary_grows_with_its_fields_not_its_episodes(tmp_path):
    from label import dictionary as dd
    small, large = dd.inventory(upload(tmp_path / "a", 4)), dd.inventory(upload(tmp_path / "b", 40))
    assert len(small["fields"]) == len(large["fields"]) > 5
    # only the inventory's own list of episode names grows: one name each
    per_episode = (size(large) - size(small)) / 36
    assert per_episode < len('"episode_000000", ') + 2, per_episode
    request = lambda inv: len(dd.request(inv)[0]["text"].encode())
    assert request(large) - request(small) < 16, (request(small), request(large))


def test_the_per_episode_form_comes_back_exactly_and_keeps_its_digest(tmp_path):
    from label import dictionary as dd
    inv = dd.inventory(upload(tmp_path, 5, odd_one=True))
    full = dd.expand(inv)
    assert all(len(f["bindings"]) == len(f["episodes"]) for f in full["fields"] if f["kind"] == "signal")
    assert all(b["episode"] in f["episodes"] for f in full["fields"] for b in f["bindings"])
    assert dd.compact(full) == inv
    assert dd._digest({k: v for k, v in full.items() if k != "digest"}) == inv["digest"]
    odd = next(f for f in inv["fields"] if f["name"] == "temperature")
    assert odd["episodes"] == ["episode_000004"]
    assert dd.members(odd, inv["episodes"]) == ["episode_000004"]


def receipt(job, inv, compact=True):
    from label import dictionary as dd
    job.mkdir(parents=True, exist_ok=True)
    record = dd._base(inv if compact else dd.expand(inv), "success")
    record["entries"] = {f["id"]: {"meaning": f["name"] + " reading", "role": "touch", "provenance": "machine"}
                         for f in inv["fields"]}
    record["missing_fields"] = []
    (job / "dictionary.json").write_text(json.dumps(record))
    return record


def test_one_episode_s_view_holds_only_its_own_bindings_and_reads_the_same_from_either_form(tmp_path):
    from label import dictionary as dd
    from label.dictionary_editor import public_dictionary, for_episode
    from label.dictionary_context import apply_context, field_interpretation
    eps = upload(tmp_path / "eps", 5, odd_one=True)
    inv = dd.inventory(eps)
    compact_rec, old_rec = receipt(tmp_path / "new", inv), receipt(tmp_path / "old", inv, compact=False)
    assert (tmp_path / "new" / "dictionary.json").stat().st_size < (tmp_path / "old" / "dictionary.json").stat().st_size
    for ep in eps:
        new, old = public_dictionary(tmp_path / "new", ep.name), public_dictionary(tmp_path / "old", ep.name)
        assert new == old
        assert all(f["episodes"] == [ep.name] and [b["episode"] for b in f["bindings"]] == [ep.name]
                   for f in new["fields"] if f["kind"] == "signal")
        assert ("temperature" in [f["name"] for f in new["fields"]]) == (ep.name == "episode_000004")
        (tmp_path / "new" / "episodes" / ep.name).mkdir(parents=True)
        (tmp_path / "old" / "episodes" / ep.name).mkdir(parents=True)
        assert for_episode(tmp_path / "new" / "episodes" / ep.name, ep.name, private_bindings=True) == \
            for_episode(tmp_path / "old" / "episodes" / ep.name, ep.name, private_bindings=True)
        ctx = json.loads((ep / "context.json").read_text())
        a, b = apply_context(ctx, compact_rec, None, episode_id=ep.name), apply_context(ctx, old_rec, None, episode_id=ep.name)
        assert a == b
        assert field_interpretation(a, "pressure", "signal") == {"meaning": "pressure reading", "role": "touch",
                                                                 "provenance": "machine"}


def test_the_job_wide_view_counts_episodes_instead_of_listing_them(tmp_path):
    from label import dictionary as dd
    from label.dictionary_editor import public_dictionary
    inv = dd.inventory(upload(tmp_path / "eps", 5, odd_one=True))
    receipt(tmp_path / "job", inv)
    view = public_dictionary(tmp_path / "job")
    for f in view["fields"]:
        assert "episodes" not in f and all("episode" not in b for b in f["bindings"])
    pressure = next(f for f in view["fields"] if f["name"] == "pressure")
    assert pressure["episode_count"] == 5 and [b["episode_count"] for b in pressure["bindings"]] == [5]
    assert next(f for f in view["fields"] if f["name"] == "temperature")["episode_count"] == 1
