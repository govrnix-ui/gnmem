"""E3-E5: systems cost of the git-notes store vs JSONL and SQLite, scaling, and
recovery of memories lost to lossy consolidation through the notes history."""
import json, os, shutil, subprocess, sys, tempfile, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnmem import GitNotesStore, JSONLStore, SQLiteStore, BM25
from locomo_retrieval import sessions, turn_text


def dir_bytes(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)


def locomo_sessions(D):
    out = []
    for s in D:
        for i, date, turns in sessions(s["conversation"]):
            out.append([{"id": f"{s['sample_id']}:{t['dia_id']}", "text": turn_text(date, t), "meta": {}} for t in turns])
    return out


def ingest_read(sess, root, reps=5):
    """E3: ingest all sessions, then time full cold reads; sizes on disk."""
    res = {}
    g = GitNotesStore(os.path.join(root, "git"))
    t0 = time.perf_counter()
    for i, recs in enumerate(sess):
        g.put_session(g.new_session(f"s{i}"), recs)
    res["git-notes"] = {"ingest_s": time.perf_counter() - t0}
    for name, mk in (("jsonl", lambda: JSONLStore(os.path.join(root, "m.jsonl"))),
                     ("sqlite", lambda: SQLiteStore(os.path.join(root, "m.db")))):
        s = mk(); t0 = time.perf_counter()
        for i, recs in enumerate(sess):
            s.put_session(f"s{i}", recs)
        res[name] = {"ingest_s": time.perf_counter() - t0}
    readers = {"git-notes": lambda: GitNotesStore(os.path.join(root, "git"), init=False),
               "jsonl": lambda: JSONLStore(os.path.join(root, "m.jsonl")),
               "sqlite": lambda: SQLiteStore(os.path.join(root, "m.db"))}
    for name, mk in readers.items():
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); n = len(mk().records()); ts.append(time.perf_counter() - t0)
        res[name].update(read_all_ms=1000 * float(np.median(ts)), records=n)
    res["git-notes"]["bytes_loose"] = dir_bytes(os.path.join(root, "git", ".git"))
    g.git("gc", "-q", "--aggressive", "--prune=now")
    res["git-notes"]["bytes"] = dir_bytes(os.path.join(root, "git", ".git"))
    res["jsonl"]["bytes"] = dir_bytes(os.path.join(root, "m.jsonl"))
    res["sqlite"]["bytes"] = dir_bytes(os.path.join(root, "m.db"))
    return res


def append_latency(recs, root):
    """Per-record append latency (one notes commit per record)."""
    g = GitNotesStore(os.path.join(root, "app"))
    c = g.new_session("s")
    ts = []
    for r in recs:
        t0 = time.perf_counter(); g.append(c, r); ts.append(time.perf_counter() - t0)
    return 1000 * np.array(ts)


def scaling(all_recs, Ns, root, per_session=20, nq=200, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for N in Ns:
        recs = [dict(all_recs[i % len(all_recs)], id=f"r{i}") for i in range(N)]
        d = os.path.join(root, f"n{N}")
        g = GitNotesStore(d)
        t0 = time.perf_counter()
        for j in range(0, N, per_session):
            g.put_session(g.new_session(f"s{j}"), recs[j:j + per_session])
        ing = time.perf_counter() - t0
        first = g.notes_log()[-1]
        t0 = time.perf_counter(); rr = GitNotesStore(d, init=False).records(); rd = time.perf_counter() - t0
        t0 = time.perf_counter(); old = g.records(notes_commit=first, branch=None); asof = time.perf_counter() - t0
        t0 = time.perf_counter(); ix = BM25([r.text for r in rr]); build = time.perf_counter() - t0
        qs = [rr[k].text.split(":", 1)[-1] for k in rng.integers(0, N, nq)]
        lat = []
        for q in qs:
            t0 = time.perf_counter(); np.argpartition(-ix.scores(q), 10)[:10]; lat.append(time.perf_counter() - t0)
        rows.append({"N": N, "sessions": N // per_session, "ingest_s": ing, "ingest_ms_per_session": 1000 * ing / (N // per_session),
                     "read_all_ms": 1000 * rd, "asof_first_version_ms": 1000 * asof, "asof_records": len(old),
                     "bm25_build_ms": 1000 * build, "query_p50_ms": 1000 * np.median(lat), "query_p95_ms": 1000 * np.percentile(lat, 95)})
        shutil.rmtree(d)
    return pd.DataFrame(rows)


def recovery(sample, rates, root, seed=0):
    """E5: a lossy consolidation pass deletes a fraction of each session's records
    (rewriting the note). Compare evidence recall@10 when retrieving over the current
    state vs over every record version in the notes history."""
    from locomo_retrieval import CAT
    rng = np.random.default_rng(seed)
    rows = []
    all_ids = {t["dia_id"] for _, _, turns in sessions(sample["conversation"]) for t in turns}
    for p in rates:
        d = os.path.join(root, f"rec{p}")
        g = GitNotesStore(d)
        kept_sets = []
        for i, date, turns in sessions(sample["conversation"]):
            recs = [{"id": t["dia_id"], "text": turn_text(date, t), "meta": {}} for t in turns]
            c = g.new_session(f"s{i}")
            g.put_session(c, recs)
            keep = [r for r in recs if rng.random() >= p]
            g.put_session(c, keep)                      # consolidation overwrites the note
        cur = g.records()
        t0 = time.perf_counter()
        hist = {}
        for nc in g.notes_log():
            for r in g.records(nc, branch=None):
                hist.setdefault(r.id, r)
        hist_ms = 1000 * (time.perf_counter() - t0)
        for label, recs in (("current state", cur), ("current + notes history", list(hist.values()))):
            ids = [r.id for r in recs]; ix = BM25([r.text for r in recs])
            rec = []
            for q in sample["qa"]:
                ev = [e for e in q.get("evidence", []) if e in all_ids]   # same filter as E1
                if q.get("category") not in CAT or not ev:
                    continue
                top = set(ids[j] for j in np.argsort(-ix.scores(q["question"]), kind="stable")[:10])
                rec.append(np.mean([e in top for e in ev]))
            rows.append({"delete_rate": p, "retrieval_over": label, "records": len(recs),
                         "recall@10": float(np.mean(rec)), "recall_sum": float(np.sum(rec)), "n_q": len(rec),
                         "history_scan_ms": hist_ms if "history" in label else 0.0,
                         "notes_versions": len(g.notes_log())})
        shutil.rmtree(d)
    return pd.DataFrame(rows)
