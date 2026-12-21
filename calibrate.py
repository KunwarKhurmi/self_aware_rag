"""Pick an abstention threshold with a finite-sample guarantee (Learn-then-Test, Angelopoulos et al.).

Guarantee: with probability >= 1 - delta over the calibration set, the chosen threshold's error rate among
answered questions (selective risk) on new questions from the same distribution is <= alpha.
"""
import argparse, json

import numpy as np
from scipy.stats import beta


def cp_upper(errors, n, delta):
    """One-sided Clopper-Pearson upper bound on a binomial rate."""
    if n == 0 or errors == n:
        return 1.0
    return float(beta.ppf(1 - delta, errors + 1, n - errors))


def pick_threshold(scores, correct, alpha, delta, grid_scores=None):
    """Fixed-sequence testing: try thresholds strictest first, stop at the first whose bound exceeds alpha.
    Returns the most lenient certified threshold, or None (abstain on everything).
    The grid uses only the scores, never the labels. It starts at the fewest answers that could certify even
    with one error (a tiny first set fails on its first mistake and ends the scan), then steps down in chunks
    of 5% of the calibration set. The proof assumes thresholds fixed independently of the calibration sample;
    a grid built from the calibration scores only approximates that, so use grid_scores (--separate-grid) for
    the exact guarantee.
    grid_scores: unlabeled scores from other questions to build the grid from, so the candidate thresholds do not
    depend on the calibration sample (default: the calibration scores themselves)."""
    grid = scores if grid_scores is None else grid_scores
    best = None
    n0 = next((n for n in range(2, len(grid) + 1) if cp_upper(1, n, delta) <= alpha), len(grid) + 1)
    ranked = np.sort(grid[grid > 0])[::-1]
    for lam in ranked[n0 - 1:: max(1, len(grid) // 20)]:
        acc = scores >= lam
        if cp_upper(int((acc & ~correct).sum()), int(acc.sum()), delta) > alpha:
            break
        best = lam
    return best


def evaluate_splits(s, c, alpha, delta, splits=500, separate_grid=False):
    """Calibrate on a random half, test on the other half. Returns mean coverage, mean test error among
    answers (over splits that answered anything), the share of splits whose test error exceeds alpha, and the
    share of splits that certified a threshold. separate_grid builds the grid from the test half's scores
    (never its labels) instead of the calibration scores."""
    rng = np.random.default_rng(0)
    risk, cov, viol, cert = [], [], 0, 0
    for _ in range(splits):
        perm = rng.permutation(len(s))
        cal, test = perm[: len(s) // 2], perm[len(s) // 2:]
        lam = pick_threshold(s[cal], c[cal], alpha, delta, s[test] if separate_grid else None)
        cert += lam is not None
        acc = s[test] >= lam if lam is not None else np.zeros(len(test), bool)
        cov.append(acc.mean())
        if acc.any():
            risk.append(1 - c[test][acc].mean())
            viol += risk[-1] > alpha
    return float(np.mean(cov)), float(np.mean(risk)) if risk else 0.0, viol / splits, cert / splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--alpha", type=float, default=0.10, help="target max error rate among answers")
    ap.add_argument("--delta", type=float, default=0.10, help="allowed failure probability of the guarantee")
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--score", default="score", help="confidence field to threshold, e.g. score_nli")
    ap.add_argument("--separate-grid", action="store_true", help="build the threshold grid from the test half's unlabeled scores")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.results, encoding="utf-8")]
    s = np.array([r[a.score] for r in rows])
    c = np.array([r["correct"] for r in rows])
    llm_ans = s > 0
    print(f"{len(rows)} questions, {np.mean([r['answerable'] for r in rows]):.0%} answerable")
    print(f"LLM-only abstention: answers {llm_ans.mean():.0%}, error among answers {1 - c[llm_ans].mean():.1%}")

    cov, risk, viol, cert = evaluate_splits(s, c, a.alpha, a.delta, a.splits, a.separate_grid)
    print(f"Calibrated (alpha={a.alpha}, delta={a.delta}, {a.splits} random 50/50 splits):")
    print(f"  coverage {cov:.1%}   test error among answers {risk:.1%}")
    print(f"  splits that certified a threshold: {cert:.0%}")
    print(f"  splits with test error > alpha: {viol:.1%} (finite test sets add noise; should be near or below delta)")
    lam = pick_threshold(s, c, a.alpha, a.delta)
    print(f"Threshold from all data, for deployment: {lam}")


if __name__ == "__main__":
    main()
