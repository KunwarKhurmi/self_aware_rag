"""Agentic RAG with abstention, run on SQuAD 2.0 dev (half its questions are unanswerable).

For each question: BM25 retrieve -> sample answers with citations -> if the majority abstains, rewrite
the query once and retrieve again -> verify the cited passage supports the answer -> confidence score.
Writes one JSON line per question; calibrate.py turns the scores into a guaranteed error rate.
"""
import argparse, collections, json, os, random, string, time, urllib.error, urllib.request

from rank_bm25 import BM25Okapi

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
OLLAMA = "http://localhost:11434/api/chat"
ABSTAIN = "UNANSWERABLE"

ANSWER_PROMPT = """Answer the question using ONLY the passages below. Copy the shortest answer span from a passage and give the number of the passage that supports it.
If the passages do not contain the answer, reply with "answer": "UNANSWERABLE" and "cite": 0.
Reply as JSON: {{"answer": "...", "cite": <passage number>}}

{passages}

Question: {q}"""

REWRITE_PROMPT = """Rewrite this question as a short keyword search query that would find a Wikipedia paragraph answering it.
Reply as JSON: {{"query": "..."}}

Question: {q}"""

VERIFY_PROMPT = """Passage: {p}

Question: {q}
Proposed answer: {a}

Does the passage explicitly state this answer to the question? Reply as JSON: {{"supported": true or false}}"""


def norm(s):
    s = "".join(c for c in str(s).lower() if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not common:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def load_squad(path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(SQUAD_URL, path)
    passages, questions = [], []
    for art in json.load(open(path, encoding="utf-8"))["data"]:
        for para in art["paragraphs"]:
            passages.append(para["context"])
            for qa in para["qas"]:
                questions.append({"id": qa["id"], "q": qa["question"], "gold": [a["text"] for a in qa["answers"]]})
    return passages, questions


def load_hotpot(folder="data"):
    """HotpotQA as prepared by src/data.py: unanswerable questions had their gold paragraphs removed from the corpus."""
    read = lambda name: [json.loads(l) for l in open(os.path.join(folder, name), encoding="utf-8")]
    passages = [f"{p['title']}: {p['text']}" for p in read("corpus.jsonl")]
    questions = [{"id": q["id"], "q": q["question"], "gold": [q["original_answer"]] if q["answerable"] else []}
                 for q in read("questions.jsonl")]
    return passages, questions


def load_data(name):
    return load_hotpot() if name == "hotpot" else load_squad(name)


def chat(model, prompt, temp=0.0):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
                       "format": "json", "options": {"temperature": temp, "num_ctx": 4096}}).encode()
    req = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
    for attempt in range(3):  # Ollama returns 500 after a CUDA OOM, then reloads the model on the next request
        try:
            out = json.loads(json.load(urllib.request.urlopen(req, timeout=300))["message"]["content"])
            return out if isinstance(out, dict) else {}
        except json.JSONDecodeError:  # malformed model output counts as no answer
            return {}
        except urllib.error.HTTPError as e:
            if b"repeat limit" in e.read():  # the model looped and Ollama aborted it: bad output, same as malformed JSON
                return {}
            if attempt == 2: raise
            time.sleep(10)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2: raise
            time.sleep(10)


def retrieve(bm25, query, k):
    scores = bm25.get_scores(norm(query).split())
    return sorted(range(len(scores)), key=lambda j: -scores[j])[:k]


def run_agent(question, bm25, passages, model, k, samples):
    query, ids = question, []
    for step in range(2):  # step 1 runs only if step 0's majority abstained
        ids = list(dict.fromkeys(ids + retrieve(bm25, query, k)))
        block = "\n\n".join(f"[{i + 1}] {passages[j]}" for i, j in enumerate(ids))
        prompt = ANSWER_PROMPT.format(passages=block, q=question)
        outs = [chat(model, prompt, 0.0 if s == 0 else 0.7) for s in range(samples)]
        votes = collections.Counter(norm(o.get("answer") or ABSTAIN) for o in outs)
        top, n = votes.most_common(1)[0]
        if top != norm(ABSTAIN) or step == 1:
            break
        query = str(chat(model, REWRITE_PROMPT.format(q=question)).get("query") or question)
    if top == norm(ABSTAIN):
        return {"answer": ABSTAIN, "score": 0.0, "rewrote": step == 1}
    best = next(o for o in outs if norm(o.get("answer") or ABSTAIN) == top)
    try:
        cited = passages[ids[int(best.get("cite")) - 1]]
    except (TypeError, ValueError, IndexError):
        cited = None
    supported = cited is not None and chat(model, VERIFY_PROMPT.format(p=cited, q=question, a=best["answer"])).get("supported") is True
    # agreement among samples, halved when the cited passage does not back the answer
    return {"answer": str(best["answer"]), "score": n / samples * (1.0 if supported else 0.5),
            "supported": supported, "rewrote": step == 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--n", type=int, default=400, help="questions to run")
    ap.add_argument("--k", type=int, default=3, help="passages per retrieval")
    ap.add_argument("--samples", type=int, default=5, help="answer samples for self-consistency")
    ap.add_argument("--data", default="dev-v2.0.json", help="SQuAD 2.0 json path, or \"hotpot\"")
    ap.add_argument("--out", default="results.jsonl")
    a = ap.parse_args()

    passages, questions = load_data(a.data)
    bm25 = BM25Okapi([norm(p).split() for p in passages])
    done = {json.loads(l)["id"] for l in open(a.out, encoding="utf-8")} if os.path.exists(a.out) else set()
    todo = [q for q in random.Random(0).sample(questions, a.n) if q["id"] not in done]  # resumable
    with open(a.out, "a", encoding="utf-8") as f:
        for i, q in enumerate(todo):
            r = run_agent(q["q"], bm25, passages, a.model, a.k, a.samples)
            r["correct"] = bool(q["gold"]) and r["answer"] != ABSTAIN and max(f1(r["answer"], g) for g in q["gold"]) >= 0.5
            f.write(json.dumps({**q, **r, "answerable": bool(q["gold"])}) + "\n")
            f.flush()
            print(f"[{len(done) + i + 1}/{a.n}] score={r['score']:.2f} correct={r['correct']} {q['q'][:60]!r} -> {r['answer'][:40]!r}")


if __name__ == "__main__":
    main()
