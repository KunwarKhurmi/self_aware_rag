"""Step 1: download HotpotQA and build data/questions.jsonl + data/corpus.jsonl.

Usage:  python -m scripts.prepare_data --n-answerable 400 --n-unanswerable 100
"""
import argparse

from src.config import CORPUS_FILE, QUESTIONS_FILE, Config
from src.data import prepare

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-answerable", type=int, default=Config.n_answerable)
    ap.add_argument("--n-unanswerable", type=int, default=Config.n_unanswerable)
    ap.add_argument("--seed", type=int, default=Config.seed)
    a = ap.parse_args()
    cfg = Config(n_answerable=a.n_answerable, n_unanswerable=a.n_unanswerable, seed=a.seed)
    n_q, n_p = prepare(cfg)
    print(f"Wrote {n_q} questions to {QUESTIONS_FILE}")
    print(f"Wrote {n_p} passages to {CORPUS_FILE}")
