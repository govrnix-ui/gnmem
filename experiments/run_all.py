"""Run every experiment in the paper: python experiments/run_all.py locomo10.json results/"""
import json, os, sys, tempfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import locomo_retrieval as L
import systems as S

data, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
df, parity, ctx = L.run(data, out)
print("parity", sum(parity), "/", len(parity))
print(df.groupby("method")[["recall@5", "recall@10", "recall@20", "hit@10", "mrr", "words@10"]].mean().round(3))
D = json.load(open(data))
sess = S.locomo_sessions(D); flat = [r for s in sess for r in s]
with tempfile.TemporaryDirectory() as root:
    pd.DataFrame(S.ingest_read(sess, root)).T.to_csv(os.path.join(out, "systems_ingest_read.csv"))
    pd.DataFrame({"append_ms": S.append_latency(flat[:1000], root)}).to_csv(os.path.join(out, "systems_append_latency.csv"), index=False)
with tempfile.TemporaryDirectory() as root:
    S.scaling(flat, [1000, 5000, 20000, 50000], root).to_csv(os.path.join(out, "systems_scaling.csv"), index=False)
with tempfile.TemporaryDirectory() as root:
    pd.concat([S.recovery(s, [0.0, 0.1, 0.3, 0.5], root, seed=k) for k, s in enumerate(D)]).to_csv(
        os.path.join(out, "recovery_per_conv.csv"), index=False)
print("done")
