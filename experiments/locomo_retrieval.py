"""E1/E2: LoCoMo evidence retrieval through the git-notes store, with backend parity.

Every LoCoMo turn becomes a memory record; each session is one commit whose note
holds that session's records. Questions in categories 1-4 (those with gold
evidence turns) are run against retrievers built from the records read back
from the store. Metrics: evidence recall@k, hit@k, MRR. Category 5
(adversarial / unanswerable) has no evidence turns and is excluded.
"""
import json, os, sys, tempfile, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from gnmem import GitNotesStore, JSONLStore, SQLiteStore, BM25, TFIDF, LSA, Hybrid

CAT = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
KS = (5, 10, 20)


def sessions(conv):
    i = 1
    while f"session_{i}" in conv:
        yield i, conv[f"session_{i}_date_time"], conv[f"session_{i}"]
        i += 1


def turn_text(date, t):
    s = f"[{date}] {t['speaker']}: {t['text']}"
    if t.get("blip_caption"):
        s += f" (shared a photo: {t['blip_caption']})"
    return s


def build(sample, root, only=None):
    stores = {"git-notes": lambda: GitNotesStore(os.path.join(root, "git")),
              "jsonl": lambda: JSONLStore(os.path.join(root, "m.jsonl")),
              "sqlite": lambda: SQLiteStore(os.path.join(root, "m.db"))}
    stores = {n: f() for n, f in stores.items() if only is None or n in only}
    for i, date, turns in sessions(sample["conversation"]):
        c = stores["git-notes"].new_session(f"session {i}")
        recs = [{"id": t["dia_id"], "text": turn_text(date, t), "meta": {"session": i}} for t in turns]
        for s in stores.values():
            s.put_session(c, recs)
    return stores


def run(data_path, out_dir, seed=0):
    D = json.load(open(data_path, encoding="utf-8"))
    rows, parity, ctx = [], [], []
    methods = {"BM25": BM25, "TF-IDF": TFIDF, "LSA-128": LSA, "Hybrid (BM25+LSA, RRF)": Hybrid}
    for sample in D:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            stores = build(sample, root)
            recs = {n: sorted(s.records(), key=lambda r: r.id) for n, s in stores.items()}
            stores["sqlite"].close()
        base = recs["git-notes"]
        for n in ("jsonl", "sqlite"):
            parity.append(int([(r.id, r.text) for r in recs[n]] == [(r.id, r.text) for r in base]))
        ids = [r.id for r in base]
        pos = {d: i for i, d in enumerate(ids)}
        docs = [r.text for r in base]
        words = np.array([len(d.split()) for d in docs])
        idx = {m: f(docs) for m, f in methods.items()}
        for q in sample["qa"]:
            cat = q.get("category")
            ev = [e for e in q.get("evidence", []) if e in pos]
            if cat not in CAT or not ev:
                continue
            for m, ix in idx.items():
                order = np.argsort(-ix.scores(q["question"]), kind="stable")
                rank = {ids[j]: r for r, j in enumerate(order)}
                rr = [rank[e] for e in ev]
                row = {"conv": sample["sample_id"], "category": CAT[cat], "method": m,
                       "n_evidence": len(ev), "mrr": 1.0 / (1 + min(rr))}
                for k in KS:
                    row[f"recall@{k}"] = np.mean([r < k for r in rr])
                    row[f"hit@{k}"] = float(min(rr) < k)
                    row[f"words@{k}"] = int(words[order[:k]].sum())
                rows.append(row)
        ctx.append({"conv": sample["sample_id"], "turns": len(docs), "words": int(words.sum())})
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "locomo_per_question.csv"), index=False)
    pd.DataFrame(ctx).to_csv(os.path.join(out_dir, "locomo_context_sizes.csv"), index=False)
    return df, parity, pd.DataFrame(ctx)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
