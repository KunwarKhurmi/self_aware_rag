"""Evidence-sufficiency check: do the retrieved passages answer *exactly* this question?

The judge sees the question and the passages but never the agent's answer, so it cannot be anchored by it.
It must name the question's key constraint (entity, time, qualifier) and find it in a passage; SQuAD 2.0's
unanswerable questions are near-misses that change one such detail. `suff` is the fraction of samples that
say sufficient; it multiplies into the confidence score (`score_suff`, and `score_nli_suff` if NLI ran first).
"""
import argparse, json, os

from rank_bm25 import BM25Okapi

from agent import ABSTAIN, chat, load_data, norm, retrieve

SUFFICIENCY_PROMPT = """{passages}

Question: {q}

Do the passages above contain the answer to EXACTLY this question? Unanswerable questions often look answerable:
they swap one detail (a name, date, number, place, or a word like "not", "first", "never") for one the passages
do not mention. Name the question's most specific detail, then quote where the passages state it.
Reply as JSON: {{"key_detail": "...", "quote": "... or NONE", "sufficient": true or false}}"""


def sufficiency(model, q, texts, samples, done=0, done_yes=0):
    """Share of `samples` votes saying sufficient; `done` earlier votes (`done_yes` of them yes) are reused."""
    block = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
    prompt = SUFFICIENCY_PROMPT.format(passages=block, q=q)
    votes = [chat(model, prompt, 0.0 if s == 0 else 0.7).get("sufficient") is True for s in range(done, samples)]
    return (done_yes + sum(votes)) / samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_nli.jsonl")
    ap.add_argument("--out", default="results_suff.jsonl")
    ap.add_argument("--data", default="dev-v2.0.json")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--base", help="earlier suff file from the same model; its votes are reused and topped up to --samples")
    ap.add_argument("--base-samples", type=int, default=3)
    a = ap.parse_args()

    passages, _ = load_data(a.data)
    bm25 = BM25Okapi([norm(p).split() for p in passages])
    rows = [json.loads(l) for l in open(a.results, encoding="utf-8")]
    prev = {p["id"]: p["suff"] for p in map(json.loads, open(a.out, encoding="utf-8"))} if os.path.exists(a.out) else {}
    if os.path.exists(a.out + ".part"):
        prev.update((p["id"], p["suff"]) for p in map(json.loads, open(a.out + ".part", encoding="utf-8")))
    base = {p["id"]: p["suff"] for p in map(json.loads, open(a.base, encoding="utf-8"))} if a.base else {}
    part = open(a.out + ".part", "a", encoding="utf-8")  # every new check is saved as it is made, so a crash loses nothing
    for i, r in enumerate(rows):
        if r["answer"] == ABSTAIN:
            r["suff"] = 0.0
        elif r["id"] in prev:  # resume: reuse checks from an earlier run on the same questions
            r["suff"] = prev[r["id"]]
        else:
            # shortcut: runs after the agent and re-retrieves for the original question; move it into run_agent (before answer sampling) to save calls on insufficient evidence
            done = a.base_samples if r["id"] in base else 0
            yes = round(base.get(r["id"], 0.0) * done)
            r["suff"] = sufficiency(a.model, r["q"], [passages[j] for j in retrieve(bm25, r["q"], a.k)], a.samples, done, yes)
            part.write(json.dumps({"id": r["id"], "suff": r["suff"]}) + "\n")
            part.flush()
            print(f"[{i + 1}/{len(rows)}] suff={r['suff']:.2f} answerable={r['answerable']} correct={r['correct']}", flush=True)
        r["score_suff"] = r["score"] * r["suff"]
        if "score_nli" in r:
            r["score_nli_suff"] = r["score_nli"] * r["suff"]
        if "score_nli_joint" in r:
            r["score_jnli_suff"] = r["score_nli_joint"] * r["suff"]
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    part.close()
    os.remove(a.out + ".part")


if __name__ == "__main__":
    main()
