# gnmem — git notes as a versioned memory store for LLM agents

Reference implementation and experiments for the paper *Git Notes as a Versioned
Memory Store for LLM Agents: Retrieval Parity, Systems Cost, and Recoverability on LoCoMo*.

- `gnmem/store.py` — memory records stored as git notes (`refs/notes/memory`) attached to
  session commits; branch-scoped reads, as-of reads of any past notes version, per-record history.
- `gnmem/baselines.py` — JSONL and SQLite stores with the same interface.
- `gnmem/retrieval.py` — BM25, TF-IDF, LSA and BM25+LSA reciprocal-rank fusion (no model downloads).
- `tests/` — versioning correctness: round trip, as-of/history, branch isolation, rebase with
  `notes.rewriteRef`, push/clone, concurrent notes merge (`cat_sort_uniq`).
- `experiments/locomo_retrieval.py` — evidence recall@k / MRR on LoCoMo through each backend.
- `experiments/systems.py` — ingest/read cost, size, scaling to 50k records, recovery after lossy consolidation.

## Reproduce

```bash
pip install numpy pandas scikit-learn pytest
python -m pytest -q tests
curl -LO https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
python experiments/run_all.py locomo10.json results/
```

### End-to-end QA accuracy (needs your own LLM API key)

```bash
pip install anthropic            # or: pip install openai
export ANTHROPIC_API_KEY=...     # set in your shell; never commit it
python experiments/qa_eval.py locomo10.json results/qa --provider anthropic --model claude-haiku-5-5 --dry-run
python experiments/qa_eval.py locomo10.json results/qa --provider anthropic --model claude-haiku-5-5
```

The reader answers each of the 1,531 questions from the BM25 top-10 turns, and from the whole
conversation for the first two conversations (the full-context baseline, `--full-convs`). Answers are
scored by token F1 and by an LLM judge. Interrupted runs resume. Edit `PRICES` in the script for a cost estimate.

Requires git >= 2.30. Results in the paper were produced on a 2-vCPU Intel Xeon @ 2.30 GHz
cloud VM, Python 3.13, git 2.43.0. LoCoMo is released by its authors under its own licence and is not redistributed here.

## Licence

MIT
