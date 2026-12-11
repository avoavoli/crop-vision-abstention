"""Unit tests: every from-scratch algorithm is checked against a trusted reference.

Run:  python test_algorithms.py        (prints PASS/FAIL for each test)
"""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

import algorithms as A

rng = np.random.default_rng(0)
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(("PASS" if ok else "FAIL"), name, detail)


# 1. AUROC (Mann-Whitney) vs scikit-learn, including tied scores
pos, neg = np.round(rng.normal(1, 1, 500)), np.round(rng.normal(0, 1, 700))
ref = roc_auc_score(np.r_[np.ones(500), np.zeros(700)], np.r_[pos, neg])
check("AUROC equals sklearn (with ties)", abs(A.auroc(pos, neg) - ref) < 1e-12, f"{A.auroc(pos, neg):.6f}")

# 2. Temperature scaling by golden-section search vs scipy's bounded optimiser
logits = rng.normal(0, 3, (2000, 10))
labels = (logits.argmax(1) + (rng.random(2000) < .2) * rng.integers(1, 10, 2000)) % 10
T = A.fit_temperature(logits, labels)
r = minimize_scalar(lambda t: A.nll(logits, labels, t), bounds=(0.05, 20), method="bounded")
check("Golden-section T equals scipy optimum", abs(T - r.x) < 1e-3, f"T={T:.4f} scipy={r.x:.4f}")
check("Temperature scaling lowers NLL", A.nll(logits, labels, T) <= A.nll(logits, labels, 1.0) + 1e-12)

# 3. Mahalanobis (Cholesky whitening) vs textbook formula with explicit inverse
f = rng.normal(0, 1, (600, 16)); lab = rng.integers(0, 3, 600); f += lab[:, None] * 2
m = A.MahalanobisScorer(0.0).fit(f, lab, 3)
mu = [f[lab == k].mean(0) for k in range(3)]
cov = sum((f[lab == k] - mu[k]).T @ (f[lab == k] - mu[k]) for k in range(3)) / len(f)
inv = np.linalg.inv(cov)
ref = np.array([min((x - mu[k]) @ inv @ (x - mu[k]) for k in range(3)) for x in f[:20]])
check("Mahalanobis equals textbook formula", np.allclose(-m.score(f[:20]), ref), "max err %.2e" % np.abs(-m.score(f[:20]) - ref).max())

# 4. ECE of a perfectly calibrated predictor is ~0; of an over-confident one is large
conf = np.full(20000, 0.8)
check("ECE ~ 0 when calibrated", A.expected_calibration_error(conf, rng.random(20000) < .8) < 0.01)
check("ECE large when over-confident", A.expected_calibration_error(np.full(20000, .99), rng.random(20000) < .5) > 0.4)

# 5. Risk-coverage: perfect ranking gives AURC <= random ranking; full coverage risk = error rate
ok = rng.random(5000) < 0.7
_, risk_perfect, a_perfect = A.risk_coverage_curve(ok.astype(float), ok)
_, risk_rand, a_rand = A.risk_coverage_curve(rng.random(5000), ok)
check("Risk-coverage: oracle score beats random", a_perfect < a_rand, f"{a_perfect:.3f} < {a_rand:.3f}")
check("Risk at full coverage = error rate", abs(risk_rand[-1] - (1 - ok.mean())) < 1e-12)

# 6. Threshold keeps ~95 % of familiar samples
s = rng.normal(0, 1, 10000)
check("threshold_for_tpr keeps 95 %", abs((s >= A.threshold_for_tpr(s, .95)).mean() - .95) < .002)

# 7. Energy score equals -T*logsumexp; softmax rows sum to 1
check("softmax rows sum to 1", np.allclose(A.softmax(logits).sum(1), 1))
check("energy_score = T * logsumexp(z/T)", np.allclose(A.energy_score(logits, 2.0), 2.0 * np.log(np.exp(logits / 2.0).sum(1))))

print(f"\n{sum(results)}/{len(results)} tests passed")
raise SystemExit(0 if all(results) else 1)
