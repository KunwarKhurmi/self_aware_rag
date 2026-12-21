"""Independent NLI verifier: does a retrieved passage entail the agent's answer?

Rescores results.jsonl after agent.py, adding `nli` (max entailment probability over the retrieved passages)
and `score_nli` (sample agreement x nli). The judge is a separate DeBERTa model, not the LLM grading itself.
Runs on CPU so it can share the laptop with an Ollama run on the GPU.
"""
import argparse, json

from rank_bm25 import BM25Okapi
from transformers import pipeline

from agent import ABSTAIN, load_data, norm, retrieve

MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def entail_prob(nli, premise, hypothesis):
    out = nli({"text": premise, "text_pair": hypothesis}, top_k=None, truncation=True)
    return next(o["score"] for o in out if o["label"].lower() == "entailment")


def hypothesis(q, a):
    return f'The answer to the question "{q}" is {a}.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--out", default="results_nli.jsonl")
    ap.add_argument("--data", default="dev-v2.0.json")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--joint", action="store_true", help="one premise of all top-k passages (multi-hop); writes nli_joint, score_nli_joint")
    a = ap.parse_args()
    key = "nli_joint" if a.joint else "nli"

    passages, _ = load_data(a.data)
    bm25 = BM25Okapi([norm(p).split() for p in passages])
    nli = pipeline("text-classification", model=MODEL, device=-1)
    rows = [json.loads(l) for l in open(a.results, encoding="utf-8")]
    for i, r in enumerate(rows):
        if r["answer"] == ABSTAIN:
            r[key] = r["score_" + key] = 0.0
            continue
        # shortcut: premises are the top-k for the original question, not the extra passages a rewrite added; store cited passages in agent.py if this matters
        h = hypothesis(r["q"], r["answer"])
        texts = [passages[j] for j in retrieve(bm25, r["q"], a.k)]
        # shortcut: a joint premise over DeBERTa's 512 tokens is truncated from the end (lowest-ranked passages); use a long-context NLI model if that matters
        r[key] = entail_prob(nli, " ".join(texts), h) if a.joint else max(entail_prob(nli, t, h) for t in texts)
        r["score_" + key] = r["score"] / (1.0 if r["supported"] else 0.5) * r[key]  # agreement n/5 x entailment
        print(f"[{i + 1}/{len(rows)}] {key}={r[key]:.2f} correct={r['correct']} {r['answer'][:40]!r}")
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


if __name__ == "__main__":
    main()
