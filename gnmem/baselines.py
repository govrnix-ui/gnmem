"""Baseline stores with the same record interface: JSONL file and SQLite."""
from __future__ import annotations

import json
import os
import sqlite3

from .store import Record


class JSONLStore:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def put_session(self, commit: str, records: list[dict]) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(dict(r, commit=commit), ensure_ascii=False) + "\n")

    def records(self) -> list[Record]:
        out = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                out.append(Record(d["id"], d["text"], d.get("meta", {}), d["commit"]))
        return out


class SQLiteStore:
    def __init__(self, path: str):
        self.path = path
        self.db = sqlite3.connect(path)
        self.db.execute("create table if not exists mem(id text, text text, meta text, sess text)")

    def put_session(self, commit: str, records: list[dict]) -> None:
        self.db.executemany("insert into mem values(?,?,?,?)",
                            [(r["id"], r["text"], json.dumps(r.get("meta", {})), commit) for r in records])
        self.db.commit()

    def records(self) -> list[Record]:
        return [Record(i, t, json.loads(m), s) for i, t, m, s in self.db.execute("select * from mem")]

    def close(self) -> None:
        self.db.close()
