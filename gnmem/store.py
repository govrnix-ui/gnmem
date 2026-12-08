"""Git-notes memory store.

Each agent memory record is a JSON object. Records written during one
"session" are attached, as a git note under refs/notes/<namespace>, to the
commit that represents that session. The notes ref is itself a commit
history, so every write is versioned and any past memory state can be read
back ("as-of" reads). Records attached to commits are only visible from
branches that contain those commits (branch-scoped memory).
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass

EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
_ENV = {
    "GIT_AUTHOR_NAME": "gnmem", "GIT_AUTHOR_EMAIL": "gnmem@localhost",
    "GIT_COMMITTER_NAME": "gnmem", "GIT_COMMITTER_EMAIL": "gnmem@localhost",
}


@dataclass
class Record:
    id: str
    text: str
    meta: dict
    commit: str


class GitNotesStore:
    def __init__(self, path: str, namespace: str = "memory", init: bool = True):
        self.path = path
        self.ref = f"refs/notes/{namespace}"
        if init and not os.path.isdir(os.path.join(path, ".git")):
            os.makedirs(path, exist_ok=True)
            self.git("init", "-q", "-b", "main")
            self.git("config", "notes.rewriteRef", self.ref)
            self.git("config", "notes.rewriteMode", "cat_sort_uniq")

    # ---- plumbing -------------------------------------------------------
    def git(self, *args: str, input: str | None = None, env: dict | None = None) -> str:
        e = dict(os.environ, **_ENV, **(env or {}))
        r = subprocess.run(["git", "-C", self.path, *args], input=input,
                           capture_output=True, text=True, encoding="utf-8", env=e)
        if r.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
        return r.stdout

    def head(self) -> str | None:
        try:
            return self.git("rev-parse", "-q", "--verify", "HEAD").strip()
        except RuntimeError:
            return None

    def new_session(self, message: str, date: str | None = None) -> str:
        """Create an empty commit on the current branch to anchor a session."""
        parent = self.head()
        args = ["commit-tree", EMPTY_TREE, "-m", message]
        if parent:
            args[2:2] = ["-p", parent]
        env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date} if date else None
        sha = self.git(*args, env=env).strip()
        branch = self.git("symbolic-ref", "HEAD").strip()
        self.git("update-ref", branch, sha)
        return sha

    # ---- writes -----------------------------------------------------------
    def put_session(self, commit: str, records: list[dict]) -> None:
        """Write all records of a session as one note (one notes-ref commit)."""
        body = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records)
        self.git("notes", "--ref", self.ref, "add", "-f", "-F", "-", commit, input=body)

    def append(self, commit: str, record: dict) -> None:
        """Append one record to a commit's note (one notes-ref commit per record)."""
        self.git("notes", "--ref", self.ref, "append", "--no-separator", "-F", "-", commit,
                 input=json.dumps(record, ensure_ascii=False, sort_keys=True))

    # ---- reads ------------------------------------------------------------
    def _notes_at(self, notes_commit: str | None = None) -> list[tuple[str, str]]:
        """(blob, annotated_commit) pairs for the notes ref or a past notes commit."""
        tree = notes_commit or self.ref
        try:
            out = self.git("ls-tree", "-r", tree)
        except RuntimeError:
            return []
        pairs = []
        for line in out.splitlines():
            meta, path = line.split("\t")
            pairs.append((meta.split()[2], path.replace("/", "")))
        return pairs

    def _cat(self, blobs: list[str]) -> list[str]:
        if not blobs:
            return []
        r = subprocess.run(["git", "-C", self.path, "cat-file", "--batch"],
                           input=("\n".join(blobs) + "\n").encode(), capture_output=True)
        data, out, i = r.stdout, [], 0
        for _ in blobs:
            nl = data.index(b"\n", i)
            size = int(data[i:nl].split()[2])
            out.append(data[nl + 1:nl + 1 + size].decode())
            i = nl + 1 + size + 1
        return out

    def records(self, notes_commit: str | None = None, branch: str | None = "HEAD") -> list[Record]:
        """All records visible from `branch` (None = all), optionally as of a past notes commit."""
        pairs = self._notes_at(notes_commit)
        if branch is not None:
            try:
                reach = set(self.git("rev-list", branch).split())
            except RuntimeError:
                reach = set()
            pairs = [p for p in pairs if p[1] in reach]
        out = []
        for (blob, commit), body in zip(pairs, self._cat([b for b, _ in pairs])):
            for line in body.splitlines():
                if line.strip():
                    d = json.loads(line)
                    out.append(Record(d["id"], d["text"], d.get("meta", {}), commit))
        return out

    def notes_log(self) -> list[str]:
        """Commits of the notes ref, newest first: the version history of memory."""
        try:
            return self.git("rev-list", self.ref).split()
        except RuntimeError:
            return []

    def history(self, record_id: str) -> list[str]:
        """Every distinct text a record id has had, oldest first."""
        seen, out = set(), []
        for nc in reversed(self.notes_log()):
            for r in self.records(nc, branch=None):
                if r.id == record_id and r.text not in seen:
                    seen.add(r.text)
                    out.append(r.text)
        return out
