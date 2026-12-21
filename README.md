# Self-Aware Research Agent: Agentic RAG with Guaranteed Abstention

**Author:** Kunwar Navtej Singh Khurmi (kkhurmi@uwo.ca)

A question-answering agent that retrieves and cites evidence, checks whether the evidence is sufficient, and **abstains when it cannot certify its answer**. A Learn-then-Test calibration step picks the abstention threshold so that, with probability at least 1 − δ, the error rate among the questions it answers is at most α.

Everything runs locally on a laptop with a 6 GB GPU (tested on an RTX 4050), using an open 7B model through Ollama. No cloud API is needed.

The full write-up is in `paper/main.pdf` (LaTeX source: `paper/main.tex`).

---

## Results at a glance

1,300 SQuAD 2.0 questions and 500 HotpotQA questions, δ = 0.1, 500 random calibration/test splits:

| | SQuAD 2.0 | HotpotQA |
|---|---|---|
| No calibration: answers / wrong among answers | 82.1% / 49.7% | 73.6% / 45.9% |
| Certified coverage at α = 30%, original score | 6.3% | 3.8% |
| Certified coverage at α = 30%, best evidence-checked score | **44.2%** (sufficiency) | **5.5%** (sufficiency) |
| Certified coverage at α = 20%, best score | **7.9%** (NLI + sufficiency) | **1.0%** (joint NLI + sufficiency) |
| Error among the 10% most confident answers | 29.2% → 10.0% (NLI) | 34% → 18% (sufficiency) |

---

## How it works

```
question ──► BM25 retrieval (top k) ──► 5 cited answer samples ──► plurality vote
                 ▲                                                     │
                 └──── query rewrite (once) ◄── "UNANSWERABLE" wins ───┤
                                                                       ▼
                       citation check (LLM) ──► confidence score s ──► calibrate.py
                       NLI entailment (DeBERTa)        ▲               (Learn-then-Test,
                       answer-blind sufficiency judge ─┘                Clopper–Pearson)
                                                                       │
                                              answer if s ≥ λ̂, otherwise abstain
```

1. **Retrieve** the top-k passages with BM25 (k = 3 for SQuAD, 5 for HotpotQA).
2. **Sample** 5 answers that each cite a passage (temperature 0, then 0.7), using Ollama's JSON mode.
3. **Vote:** answers are normalized and the most common one wins. If "UNANSWERABLE" wins in round 1, the model rewrites the question as a search query and the agent retrieves again. If it wins again, the agent abstains.
4. **Check the evidence**, in three ways:
   - **Citation check:** the same LLM is shown only the cited passage and asked whether it states the answer.
   - **NLI verifier:** DeBERTa-v3 (MNLI/FEVER/ANLI) gives the probability that a passage entails "The answer to Q is A". It checks each passage separately, or all passages joined together for multi-hop questions.
   - **Sufficiency judge:** the LLM sees the question and passages but **not** the answer, and votes on whether they answer exactly this question.
5. **Score**, from 0 (abstain) to 1:

| Score field | Formula |
|---|---|
| `score` | votes/5 × (1 if the citation is approved else ½) |
| `score_nli` | votes/5 × best entailment probability |
| `score_suff` | `score` × share of "sufficient" votes |
| `score_nli_suff` | `score_nli` × share of "sufficient" votes |
| `score_nli_joint` | votes/5 × joint-premise entailment |
| `score_jnli_suff` | `score_nli_joint` × share of "sufficient" votes |

6. **Calibrate** (`calibrate.py`): fixed-sequence testing over a label-free threshold grid, with a one-sided Clopper–Pearson bound. It returns the most lenient threshold whose bound stays at or below α, or abstains on everything if none certifies.

---

## Project layout

```
self-aware-rag/
├── agent.py              # the agent: retrieval, sampling, vote, rewrite, citation check
├── nli_verify.py         # adds NLI scores (CPU); --joint for one premise over all passages
├── sufficiency.py        # adds answer-blind sufficiency votes; --base reuses earlier votes
├── calibrate.py          # Learn-then-Test threshold with the guarantee, for one score
├── compare.py            # all scores side by side: AUROC, coverage, violations, risk-coverage CSV
├── test_calibrate.py     # self-check: guarantee holds on synthetic data with known risk
├── test_nli.py           # self-check: supported / unsupported / contradicted / two-hop claims
├── test_sufficiency.py   # self-check: judge and vote top-up (needs Ollama)
├── requirements.txt
├── data/                 # HotpotQA: 500 questions + 4,711-passage corpus (100 made unanswerable)
├── scripts/prepare_data.py, src/config.py, src/data.py   # how data/ was built (optional)
├── results/              # final result files used in the paper
│   ├── results_suff5.jsonl      # SQuAD 2.0, 1,300 questions, every score
│   ├── hotpot_suff5.jsonl       # HotpotQA, 500 questions, every score
│   └── *.curve.csv              # risk-coverage curves
└── paper/
    ├── main.tex          # report (LaTeX, self-contained: figures in TikZ/pgfplots)
    └── main.pdf          # compiled report
```

Each result row holds one question: `id`, `q`, `gold`, `answer`, `correct`, `answerable`, `rewrote`, `supported`, and every score listed above.

---

## Setup (Windows, macOS or Linux)

**1. Python 3.10+ and packages**

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch for the NLI verifier
```

**2. Ollama and the model** (about 4.7 GB; fits a 6 GB GPU)

Install Ollama from https://ollama.com, then:

```bash
ollama pull qwen2.5:7b
```

`--model qwen2.5:3b` runs about twice as fast, but is less accurate.

**3. Data**
- **SQuAD 2.0 dev** (`dev-v2.0.json`, 4 MB) downloads automatically on the first run of `agent.py`.
- **HotpotQA** is included in `data/`. To rebuild it, run `pip install datasets` and then `python -m scripts.prepare_data`.
- The DeBERTa NLI model (about 740 MB) downloads from Hugging Face on first use.

---

## Quick check

```bash
python test_calibrate.py      # seconds; no GPU
python test_nli.py            # downloads the NLI model on first run
python test_sufficiency.py    # needs Ollama running
```

Reproduce the paper's tables from the included results, without any GPU:

```bash
python compare.py --results results/results_suff5.jsonl --scores score,score_nli,score_suff,score_nli_suff,score_nli_joint,score_jnli_suff
python compare.py --results results/hotpot_suff5.jsonl  --scores score,score_nli,score_suff,score_nli_suff,score_nli_joint,score_jnli_suff
python calibrate.py --results results/results_suff5.jsonl --score score_nli_suff --alpha 0.2 --delta 0.1
```

---

## Full pipeline (re-running the experiments)

SQuAD 2.0, about 9 GPU-hours for 1,300 questions on an RTX 4050:

```bash
python agent.py --n 1300 --out results.jsonl
python nli_verify.py --results results.jsonl --out results_nli.jsonl
python sufficiency.py --results results_nli.jsonl --out results_suff.jsonl
python nli_verify.py --joint --results results_suff.jsonl --out results_jnli.jsonl
python sufficiency.py --results results_jnli.jsonl --base results_suff.jsonl --samples 5 --out results_suff5.jsonl
python compare.py --results results_suff5.jsonl --scores score,score_nli,score_suff,score_nli_suff,score_nli_joint,score_jnli_suff
```

HotpotQA: run the same commands with `--data hotpot --k 5` on `agent.py`, `nli_verify.py` and `sufficiency.py`, and `hotpot_` file names.

- **Resumable:** every script writes one JSON line per question and skips finished questions when restarted.
- **Same questions:** `--n` up to 1,365 keeps the earlier questions as a prefix, so a larger SQuAD run continues the smaller one.
- **Retries:** failed LLM calls are retried up to 3 times.

---

## Main options

| Script | Option | Meaning |
|---|---|---|
| `agent.py` | `--n`, `--k`, `--samples`, `--model`, `--data`, `--out` | questions, passages per retrieval, answer samples, Ollama model, `dev-v2.0.json` or `hotpot`, output file |
| `nli_verify.py` | `--joint` | one NLI premise made of all top-k passages |
| `sufficiency.py` | `--samples`, `--base`, `--base-samples` | judge votes; reuse votes from an earlier file and top up |
| `calibrate.py` | `--score`, `--alpha`, `--delta`, `--splits` | which score to threshold, error limit, failure probability, random splits |
| `compare.py` | `--scores`, `--alphas` | scores and α values in the table |
| `calibrate.py`, `compare.py` | `--separate-grid` | build the threshold grid from the test half's unlabeled scores (sensitivity check) |

---

## The guarantee and its limits

- **What's guaranteed:** with probability ≥ 1 − δ over the calibration set, the error rate among answered questions is ≤ α. This holds for every confidence score; a better score only buys more coverage. The proof assumes the candidate thresholds are fixed independently of the calibration sample. The default grid is built from the calibration scores, so the main experiments only approximate that; `--separate-grid` builds it from separate unlabeled scores and meets the assumption (the paper reports both).
- **Assumption:** calibration and test questions are i.i.d. draws from the same distribution. The guarantee does not hold under distribution shift.
- **Small test sets:** in a few cells, the error on a random test half exceeded α in 11–13% of splits (δ = 10%). This is noise around a true risk just under α. `test_calibrate.py` checks the guarantee on synthetic data where the true risk is known.
- **No 10% error limit yet:** α = 10% is not certifiable at useful coverage. The same 7B model answers and judges, and it still approves near-miss answers to unanswerable questions.
- **Simple setup:** retrieval is BM25 over a closed corpus, and correctness is token F1 ≥ 0.5 with a reference answer.

---

## Hardware used

Windows 11 laptop, NVIDIA RTX 4050 (6 GB), Python 3.12, Ollama with `qwen2.5:7b` (4-bit). The agent takes about 26 s per question. The NLI verifier runs on the CPU.
