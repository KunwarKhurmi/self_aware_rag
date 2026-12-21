"""Self-check: on synthetic data with a known true risk curve, the guarantee holds."""
import numpy as np

from calibrate import cp_upper, pick_threshold

rng = np.random.default_rng(1)
alpha, delta, trials = 0.1, 0.1, 300

# population: score in {0.2..1.0}, P(correct) rises with score
pop_s = rng.choice([0.2, 0.4, 0.6, 0.8, 1.0], 200_000)
pop_c = rng.random(len(pop_s)) < 0.5 + 0.45 * pop_s
true_risk = {lam: 1 - pop_c[pop_s >= lam].mean() for lam in set(pop_s)}

viol = 0
for _ in range(trials):
    idx = rng.choice(len(pop_s), 400, replace=False)
    lam = pick_threshold(pop_s[idx], pop_c[idx], alpha, delta)
    viol += lam is not None and true_risk[lam] > alpha
assert viol / trials <= delta, viol / trials

# continuous scores (like NLI): the scan must still certify, and still keep the guarantee
pop_s = rng.random(200_000)
pop_c = rng.random(len(pop_s)) < 0.4 + 0.6 * pop_s
viol_c = certified = 0
for _ in range(trials):
    idx = rng.choice(len(pop_s), 400, replace=False)
    lam = pick_threshold(pop_s[idx], pop_c[idx], alpha, delta)
    certified += lam is not None
    viol_c += lam is not None and 1 - pop_c[pop_s >= lam].mean() > alpha
assert viol_c / trials <= delta and certified / trials > 0.5, (viol_c / trials, certified / trials)
# grid built from separate unlabeled questions, so thresholds are independent of the calibration sample
viol_g = certified_g = 0
for _ in range(trials):
    idx = rng.choice(len(pop_s), 800, replace=False)
    lam = pick_threshold(pop_s[idx[:400]], pop_c[idx[:400]], alpha, delta, grid_scores=pop_s[idx[400:]])
    certified_g += lam is not None
    viol_g += lam is not None and 1 - pop_c[pop_s >= lam].mean() > alpha
assert viol_g / trials <= delta and certified_g / trials > 0.5, (viol_g / trials, certified_g / trials)
assert cp_upper(0, 0, delta) == 1.0 and cp_upper(5, 5, delta) == 1.0 and 0 < cp_upper(1, 100, delta) < 0.05
print(f"ok: guarantee violated in {viol / trials:.1%} of trials (allowed {delta:.0%})")
