"""Results table: every confidence score under the same guarantee, plus the risk-coverage curve.

For each score: AUROC (how well it ranks right above wrong), and for each alpha the calibrated coverage,
test error among answers, share of splits over alpha, and share of splits that certified. Baseline row: LLM-only abstention (answer whenever
the model does not say UNANSWERABLE, no calibration). Curve points go to <results>.curve.csv.
"""
import argparse, csv, json

import numpy as np

from calibrate import evaluate_splits, pick_threshold


def auroc(s, c):
    pos, neg = s[c], s[~c]
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def risk_at_coverage(s, c, levels):
    order = np.argsort(-s, kind="stable")
    return [float(1 - c[order[: max(1, round(f * len(s)))]].mean()) for f in levels]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_suff.jsonl")
    ap.add_argument("--scores", default="score,score_nli,score_suff,score_nli_suff")
    ap.add_argument("--alphas", default="0.1,0.2,0.3")
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--splits", type=int, default=500)
    ap.add_argument("--separate-grid", action="store_true", help="build the threshold grid from the test half's unlabeled scores")
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.results, encoding="utf-8")]
    c = np.array([r["correct"] for r in rows])
    keys = [k for k in a.scores.split(",") if k in rows[0]]
    alphas = [float(x) for x in a.alphas.split(",")]
    llm = np.array([r["answer"] != "UNANSWERABLE" for r in rows])
    print(f"{a.results}: {len(rows)} questions, {np.mean([r['answerable'] for r in rows]):.0%} answerable, delta={a.delta}")
    print(f"Baseline, LLM-only abstention: coverage {llm.mean():.1%}, error among answers {1 - c[llm].mean():.1%}")
    print(f"{'score':16}{'AUROC':>7}" + "".join(f"  | a={x:<4} cov   err  >a cert  lam(all)" for x in alphas))
    for k in keys:
        s = np.array([r[k] for r in rows], dtype=float)
        line = f"{k:16}{auroc(s, c):7.3f}"
        for x in alphas:
            cov, risk, viol, cert = evaluate_splits(s, c, x, a.delta, a.splits, a.separate_grid)
            lam = pick_threshold(s, c, x, a.delta)
            line += f"  |      {cov:5.1%} {risk:5.1%} {viol:4.0%} {cert:4.0%} {'-' if lam is None else f'{lam:.3f}':>8}"
        print(line)

    levels = [i / 20 for i in range(1, 21)]
    out = a.results.replace(".jsonl", ".curve.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coverage"] + keys)
        curves = [risk_at_coverage(np.array([r[k] for r in rows], dtype=float), c, levels) for k in keys]
        w.writerows([[lv] + [round(cv[i], 4) for cv in curves] for i, lv in enumerate(levels)])
    print(f"risk-coverage curve -> {out}")


if __name__ == "__main__":
    main()
