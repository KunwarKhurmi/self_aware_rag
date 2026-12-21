"""Central configuration. Edit values here or override them from the command line."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

QUESTIONS_FILE = DATA_DIR / "questions.jsonl"
CORPUS_FILE = DATA_DIR / "corpus.jsonl"

ABSTAIN = "UNANSWERABLE"


@dataclass
class Config:
    # Data
    n_answerable: int = 400        # HotpotQA questions kept answerable
    n_unanswerable: int = 100      # questions whose gold passages are removed from the corpus
    seed: int = 0
