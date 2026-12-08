"""E6: end-to-end QA accuracy on LoCoMo with an LLM reader.

Conditions
  retrieved : the reader sees the BM25 top-k turns read back from the git-notes store
  full      : the reader sees the whole conversation (baseline; costly, so limited
              to --full-convs conversations by default)

Scoring
  f1    : token F1 against the gold answer (SQuAD-style normalisation)
  judge : the same LLM grades the answer CORRECT/WRONG against the gold answer

Usage (your own key, set in your shell, never in the code):
  export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY for --provider openai
  python experiments/qa_eval.py locomo10.json results/qa --provider anthropic --model claude-haiku-5-5 --dry-run
  python experiments/qa_eval.py locomo10.json results/qa --provider anthropic --model claude-haiku-5-5

Results are appended to <out>/qa_raw.jsonl as they arrive, so an interrupted run resumes
where it stopped. <out>/qa_summary.csv is rewritten at the end.
"""
import argparse, collections, json, os, re, string, sys, tempfile, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gnmem import BM25
from locomo_retrieval import CAT, build

READER = ("You are answering a question about a long conversation between two people, using only the "
          "conversation excerpts below. Each line starts with the session date. Answer in a short phrase "
          "(a few words, a name, or a date). If the excerpts do not contain the answer, give your best guess.\n\n"
          "Excerpts:\n{ctx}\n\nQuestion: {q}\nShort answer:")
JUDGE = ("Question: {q}\nGold answer: {gold}\nCandidate answer: {pred}\n\n"
         "Is the candidate answer correct, i.e. does it convey the same information as the gold answer? "
         "Minor wording differences are fine; for dates, the same date in another format is correct. "
         "Reply with exactly one word: CORRECT or WRONG.")


# ---------------------------------------------------------------- scoring
def _norm(s):
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the|and)\b", " ", s)
    return s.split()


def clean(pred):
    """Strip markdown emphasis and take the first line (the short answer)."""
    s = re.sub(r"[*_`#]+", "", str(pred)).strip()
    return s.splitlines()[0].strip() if s else ""


def verdict_ok(v):
    v = str(v).upper()
    if re.search(r"\b(WRONG|INCORRECT)\b", v):
        return 0
    return int(bool(re.search(r"\bCORRECT\b", v)))


def f1(pred, gold):
    p, g = _norm(pred), _norm(gold)
    common = collections.Counter(p) & collections.Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


# ---------------------------------------------------------------- providers
PRICES = {  # USD per million tokens (input, output); edit to match your provider's current price list
    "claude-haiku-5-5": (1.0, 5.0), "claude-sonnet-5-5": (3.0, 15.0),
}


class Provider:
    def __init__(self, provider, model):
        self.provider, self.model, self.tin, self.tout = provider, model, 0, 0
        self.last_stop = None
        if provider == "anthropic":
            import anthropic
            self.c = anthropic.Anthropic()
        elif provider == "openai":
            import openai
            self.c = openai.OpenAI()
        elif provider == "mock":
            self.c = None
        else:
            raise ValueError(provider)

    def __call__(self, prompt, max_tokens=1024):
        for attempt in range(6):
            try:
                return self._call(prompt, max_tokens)
            except (TypeError, ValueError, KeyError):  # programming errors: never retry
                raise
            except Exception as e:  # rate limits, transient errors
                status = getattr(e, "status_code", None)
                if attempt == 5 or status in (400, 401, 403, 404):
                    raise
                time.sleep(2 ** attempt)

    def _call(self, prompt, max_tokens):
        if self.provider == "mock":  # pipeline test only: echoes the first excerpt line or says CORRECT
            self.tin += len(prompt.split()); self.tout += 3
            if "Reply with exactly one word" in prompt:
                return "CORRECT"
            m = re.search(r"Excerpts:\n(.*)", prompt)
            return (m.group(1).split(": ", 1)[-1] if m else "unknown")[:60]
        if self.provider == "anthropic":
            r = self.c.messages.create(model=self.model, max_tokens=max_tokens,
                                       messages=[{"role": "user", "content": prompt}])
            self.tin += r.usage.input_tokens; self.tout += r.usage.output_tokens
            self.last_stop = getattr(r, "stop_reason", None)
            return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
        r = self.c.chat.completions.create(model=self.model, max_completion_tokens=max_tokens,
                                           messages=[{"role": "user", "content": prompt}])
        self.tin += r.usage.prompt_tokens; self.tout += r.usage.completion_tokens
        self.last_stop = r.choices[0].finish_reason
        return (r.choices[0].message.content or "").strip()


# ---------------------------------------------------------------- main
def items(D, k, full_convs):
    """Yield (key, condition, question record, context string)."""
    for ci, sample in enumerate(D):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
            recs = sorted(build(sample, root, only={"git-notes"})["git-notes"].records(), key=lambda r: r.id)
        ids = [r.id for r in recs]; pos = {d: i for i, d in enumerate(ids)}; docs = [r.text for r in recs]
        order_all = sorted(range(len(recs)), key=lambda i: (int(ids[i][1:].split(":")[0]), int(ids[i].split(":")[1])))
        full_ctx = "\n".join(docs[i] for i in order_all)
        ix = BM25(docs)
        for qi, q in enumerate(sample["qa"]):
            ev = [e for e in q.get("evidence", []) if e in pos]
            if q.get("category") not in CAT or not ev:
                continue
            top = np.argsort(-ix.scores(q["question"]), kind="stable")[:k]
            top = sorted(top, key=lambda i: order_all.index(i))          # chronological order
            yield f"{sample['sample_id']}:{qi}", "retrieved", sample["sample_id"], q, "\n".join(docs[i] for i in top)
            if ci < full_convs:
                yield f"{sample['sample_id']}:{qi}", "full", sample["sample_id"], q, full_ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "mock"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--full-convs", type=int, default=2, help="conversations that also get the full-context baseline")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many calls' worth of items (0 = all)")
    ap.add_argument("--dry-run", action="store_true", help="count items and estimate tokens and cost, call nothing")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = json.load(open(a.data, encoding="utf-8"))
    raw = os.path.join(a.out, "qa_raw.jsonl")
    done = set()
    if os.path.exists(raw):
        for line in open(raw, encoding="utf-8"):
            d = json.loads(line); done.add((d["key"], d["condition"]))
    todo = [it for it in items(D, a.k, a.full_convs) if (it[0], it[1]) not in done]
    if a.limit:
        todo = todo[:a.limit]
    est_in = sum(len(READER.format(ctx=c, q=q["question"]).split()) * 1.35 + 80 for _, _, _, q, c in todo)
    pin, pout = PRICES.get(a.model, (None, None))
    by = collections.Counter(t[1] for t in todo)
    print(f"items to run: {dict(by)} (already done: {len(done)})")
    print(f"estimated input tokens ~{est_in/1e6:.2f}M" + (f", cost ~${est_in/1e6*pin + len(todo)*2*20/1e6*pout:.2f} at {pin}/{pout} USD per M" if pin else " (set PRICES for a cost estimate)"))
    if a.dry_run:
        return
    llm = Provider(a.provider, a.model)
    empty = 0
    with open(raw, "a", encoding="utf-8") as f:
        for n, (key, cond, conv, q, ctx) in enumerate(todo, 1):
            raw_pred = llm(READER.format(ctx=ctx, q=q["question"]))
            stop = llm.last_stop
            pred = clean(raw_pred)
            empty += pred == ""
            gold = str(q.get("answer", ""))
            verdict = llm(JUDGE.format(q=q["question"], gold=gold, pred=pred), max_tokens=256)
            f.write(json.dumps({"key": key, "condition": cond, "conv": conv, "category": CAT[q["category"]],
                                "question": q["question"], "gold": gold, "pred": pred, "raw_pred": raw_pred,
                                "stop_reason": stop, "verdict": verdict, "f1": f1(pred, gold),
                                "judge": verdict_ok(verdict), "ctx_words": len(ctx.split())}, ensure_ascii=False) + "\n")
            f.flush()
            if n >= 20 and empty / n > 0.05:
                sys.exit(f"Stopping: {empty} of {n} answers came back empty (last stop_reason: {stop}). "
                         "Paste this message to get the script fixed; nothing more will be charged.")
            if n % 50 == 0:
                print(f"{n}/{len(todo)}  tokens in {llm.tin:,} out {llm.tout:,}  empty answers {empty}", flush=True)
    summarize(raw, a.out, llm, a.model)


def summarize(raw, out, llm=None, model=""):
    df = pd.read_json(raw, lines=True)
    rows = []
    full_convs = set(df[df.condition == "full"].conv)
    for (scope, sub) in (("all conversations", df), ("full-context conversations", df[df.conv.isin(full_convs)])):
        if sub.empty:
            continue
        for (cond, cat), g in sub.groupby(["condition", "category"]):
            rows.append({"scope": scope, "condition": cond, "category": cat, "n": len(g),
                         "judge_acc": g.judge.mean(), "f1": g.f1.mean(), "ctx_words": g.ctx_words.mean()})
        for cond, g in sub.groupby("condition"):
            rows.append({"scope": scope, "condition": cond, "category": "overall", "n": len(g),
                         "judge_acc": g.judge.mean(), "f1": g.f1.mean(), "ctx_words": g.ctx_words.mean()})
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(out, "qa_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))
    if llm is not None:
        json.dump({"model": model, "provider": llm.provider, "input_tokens": llm.tin, "output_tokens": llm.tout},
                  open(os.path.join(out, "qa_usage.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
