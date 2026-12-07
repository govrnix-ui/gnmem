import os
import subprocess

import pytest

from gnmem import GitNotesStore


def rec(i, t):
    return {"id": i, "text": t, "meta": {}}


@pytest.fixture
def s(tmp_path):
    return GitNotesStore(str(tmp_path / "r"))


def test_roundtrip(s):
    c = s.new_session("s1")
    s.put_session(c, [rec("a", "alpha"), rec("b", "beta")])
    assert sorted(r.text for r in s.records()) == ["alpha", "beta"]


def test_append_and_unicode(s):
    c = s.new_session("s1")
    s.append(c, rec("a", "café ✓"))
    s.append(c, rec("b", "line\nbreak"))
    assert sorted(r.text for r in s.records()) == ["café ✓", "line\nbreak"]


def test_as_of_and_history(s):
    c = s.new_session("s1")
    s.put_session(c, [rec("fav", "blue")])
    v1 = s.notes_log()[0]
    s.put_session(c, [rec("fav", "green")])
    assert [r.text for r in s.records()] == ["green"]
    assert [r.text for r in s.records(notes_commit=v1)] == ["blue"]
    assert s.history("fav") == ["blue", "green"]


def test_branch_isolation(s):
    c0 = s.new_session("base")
    s.put_session(c0, [rec("base", "shared")])
    s.git("checkout", "-q", "-b", "feature")
    c1 = s.new_session("feat")
    s.put_session(c1, [rec("f", "feature-only")])
    assert {r.id for r in s.records()} == {"base", "f"}
    assert {r.id for r in s.records(branch="main")} == {"base"}
    s.git("checkout", "-q", "main")
    s.git("merge", "-q", "--ff-only", "feature")
    assert {r.id for r in s.records()} == {"base", "f"}


def test_rebase_preserves_notes(s):
    s.new_session("base")
    s.git("checkout", "-q", "-b", "feature")
    c1 = s.new_session("feat")
    s.put_session(c1, [rec("f", "keep me")])
    s.git("checkout", "-q", "main")
    s.new_session("main moves")
    s.git("checkout", "-q", "feature")
    s.git("rebase", "-q", "main")
    assert s.head() != c1
    assert [r.text for r in s.records()] == ["keep me"]


def test_push_clone(s, tmp_path):
    c = s.new_session("s1")
    s.put_session(c, [rec("a", "alpha")])
    bare = str(tmp_path / "remote.git")
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", bare], check=True)
    s.git("push", "-q", bare, "main", s.ref)
    dst = str(tmp_path / "clone")
    subprocess.run(["git", "clone", "-q", bare, dst], check=True)
    t = GitNotesStore(dst, init=False)
    t.git("fetch", "-q", "origin", f"{s.ref}:{s.ref}")
    assert [r.text for r in t.records()] == ["alpha"]


def test_concurrent_merge_union(s, tmp_path):
    c = s.new_session("s1")
    s.put_session(c, [rec("a", "alpha")])
    bare = str(tmp_path / "remote.git")
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", bare], check=True)
    s.git("push", "-q", bare, "main", s.ref)
    other = str(tmp_path / "other")
    subprocess.run(["git", "clone", "-q", bare, other], check=True)
    o = GitNotesStore(other, init=False)
    o.git("fetch", "-q", "origin", f"{s.ref}:{s.ref}")
    s.append(c, rec("x", "from agent 1"))
    o.append(c, rec("y", "from agent 2"))
    o.git("push", "-q", bare, o.ref)
    s.git("fetch", "-q", bare, f"{s.ref}:refs/notes/incoming")
    s.git("notes", "--ref", s.ref, "merge", "-s", "cat_sort_uniq", "refs/notes/incoming")
    assert {r.id for r in s.records()} == {"a", "x", "y"}
