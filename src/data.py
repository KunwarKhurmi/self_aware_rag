"""Build the question set and the pooled passage corpus from HotpotQA.

Design
------
* Take HotpotQA (distractor setting, validation split). Each question comes with
  10 Wikipedia paragraphs: 2 gold paragraphs that contain the answer and 8 distractors.
* Pool the paragraphs of all selected questions into ONE corpus (deduplicated by
  title), so the retriever has to search across thousands of passages.
* Answerable questions: their gold paragraphs stay in the corpus.
* Unanswerable questions: their gold paragraphs are REMOVED from the corpus, so the
  correct behaviour is to abstain. They are chosen so that removing their gold
  paragraphs never removes a gold paragraph of an answerable question.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable

from .config import ABSTAIN, CORPUS_FILE, QUESTIONS_FILE, Config


def load_hotpotqa(split: str = "validation") -> list[dict]:
    """Download HotpotQA (distractor) from Hugging Face and normalise its records."""
    from datasets import load_dataset

    last_err = None
    for name in ("hotpotqa/hotpot_qa", "hotpot_qa"):
        try:
            ds = load_dataset(name, "distractor", split=split)
            break
        except Exception as err:  # try the next mirror name
            last_err = err
    else:
        raise RuntimeError(f"Could not load HotpotQA: {last_err}")

    records = []
    for ex in ds:
        titles = ex["context"]["title"]
        sentences = ex["context"]["sentences"]
        paragraphs = [
            {"title": t, "text": " ".join(s).strip()} for t, s in zip(titles, sentences)
        ]
        gold = list(dict.fromkeys(ex["supporting_facts"]["title"]))  # unique, ordered
        records.append(
            {
                "id": ex["id"],
                "question": ex["question"],
                "answer": ex["answer"],
                "type": ex["type"],
                "level": ex["level"],
                "gold_titles": gold,
                "paragraphs": paragraphs,
            }
        )
    return records


def build_dataset(records: list[dict], n_answerable: int, n_unanswerable: int, seed: int = 0):
    """Select questions and build the pooled corpus. Pure function (easy to test).

    Returns (questions, corpus) where corpus is a list of {pid, title, text}.
    """
    rng = random.Random(seed)
    pool = records[:]
    rng.shuffle(pool)

    answerable = pool[:n_answerable]
    protected = {t for r in answerable for t in r["gold_titles"]}

    unanswerable = []
    for r in pool[n_answerable:]:
        if len(unanswerable) == n_unanswerable:
            break
        if not any(t in protected for t in r["gold_titles"]):
            unanswerable.append(r)
    if len(unanswerable) < n_unanswerable:
        raise ValueError("Not enough candidate questions for the unanswerable split.")

    removed = {t for r in unanswerable for t in r["gold_titles"]}

    corpus, seen = [], set()
    for r in answerable + unanswerable:
        for p in r["paragraphs"]:
            if p["title"] in seen or p["title"] in removed:
                continue
            seen.add(p["title"])
            corpus.append({"pid": len(corpus), "title": p["title"], "text": p["text"]})

    questions = []
    for r, ok in [(r, True) for r in answerable] + [(r, False) for r in unanswerable]:
        questions.append(
            {
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"] if ok else ABSTAIN,
                "original_answer": r["answer"],
                "answerable": ok,
                "gold_titles": r["gold_titles"],
                "type": r["type"],
                "level": r["level"],
            }
        )
    rng.shuffle(questions)
    return questions, corpus


def write_jsonl(rows: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prepared():
    """Load the prepared questions and corpus (run scripts/prepare_data.py first)."""
    if not QUESTIONS_FILE.exists() or not CORPUS_FILE.exists():
        raise FileNotFoundError("Data not prepared. Run: python -m scripts.prepare_data")
    return read_jsonl(QUESTIONS_FILE), read_jsonl(CORPUS_FILE)


def prepare(cfg: Config) -> tuple[int, int]:
    records = load_hotpotqa()
    questions, corpus = build_dataset(records, cfg.n_answerable, cfg.n_unanswerable, cfg.seed)
    write_jsonl(questions, QUESTIONS_FILE)
    write_jsonl(corpus, CORPUS_FILE)
    return len(questions), len(corpus)
