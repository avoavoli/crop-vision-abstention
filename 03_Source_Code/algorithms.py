"""Core algorithms of the project, implemented from scratch with NumPy.

Everything the "abstention" system needs lives in this file:

    softmax / msp_score ........ baseline confidence (Max Softmax Probability)
    energy_score ............... free-energy score from the logits
    fit_temperature ............ temperature scaling, solved by golden-section search
    expected_calibration_error . ECE with equal-width bins
    MahalanobisScorer .......... class-conditional Gaussian distance in feature space
    zfuse ...................... fusion of several scores by z-normalisation
    threshold_for_tpr .......... pick the abstention threshold from validation data
    risk_coverage_curve ........ selective-prediction curve + AURC
    auroc / fpr_at_tpr ......... rank-based detection metrics (O(n log n))

Conventions: every *score* is "higher = more familiar / more trustworthy".
A sample is ACCEPTED when score >= threshold, otherwise the system ABSTAINS.
"""
import numpy as np
from scipy.linalg import solve_triangular

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ----------------------------------------------------------------------------
# 1. Confidence scores computed from logits                      O(n * K)
# ----------------------------------------------------------------------------

def logsumexp(z, axis=-1):
    """Numerically stable log(sum(exp(z))) - subtract the max first."""
    m = z.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def msp_score(logits, T=1.0):
    """Max-Softmax-Probability: probability of the predicted class."""
    return softmax(logits, T).max(axis=1)


def energy_score(logits, T=1.0):
    """Negative free energy  E(x) = -T * logsumexp(logits / T)  ->  score = -E(x).

    Unlike the softmax, the energy is NOT normalised, so it keeps information
    about the absolute size of the logits (small for unfamiliar images).
    """
    return T * logsumexp(logits / T, axis=1)


# ----------------------------------------------------------------------------
# 2. Calibration
# ----------------------------------------------------------------------------

def nll(logits, labels, T=1.0):
    """Mean negative log-likelihood of the true labels at temperature T."""
    z = logits / T
    return float(np.mean(logsumexp(z, axis=1) - z[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels, lo=0.05, hi=20.0, tol=1e-4):
    """Temperature scaling (Guo et al., 2017) by GOLDEN-SECTION SEARCH.

    We minimise NLL(T) over log T in [log lo, log hi].  On held-out data the
    NLL is unimodal in log T, so golden-section search converges linearly and
    needs only one new NLL evaluation per iteration.   Cost: O(n K log(1/tol)).
    """
    phi = (np.sqrt(5) - 1) / 2
    a, b = np.log(lo), np.log(hi)
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = nll(logits, labels, np.exp(c)), nll(logits, labels, np.exp(d))
    while abs(b - a) > tol:
        if fc < fd:                     # minimum lies in [a, d]
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(logits, labels, np.exp(c))
        else:                           # minimum lies in [c, b]
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(logits, labels, np.exp(d))
    return float(np.exp((a + b) / 2))


def expected_calibration_error(conf, correct, n_bins=15):
    """ECE = sum_b (|B_b| / n) * | acc(B_b) - conf(B_b) |   (equal-width bins)."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    ece, n = 0.0, len(conf)
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(conf, correct, n_bins=15):
    """Return (bin_centres, accuracy, mean_conf, count) for a reliability diagram."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    centres = (edges[:-1] + edges[1:]) / 2
    acc = np.full(n_bins, np.nan)
    mc = np.full(n_bins, np.nan)
    cnt = np.zeros(n_bins, int)
    for b in range(n_bins):
        m = idx == b
        cnt[b] = m.sum()
        if m.any():
            acc[b], mc[b] = correct[m].mean(), conf[m].mean()
    return centres, acc, mc, cnt


def brier_score(logits, labels, T=1.0):
    p = softmax(logits, T)
    y = np.zeros_like(p)
    y[np.arange(len(labels)), labels] = 1
    return float(((p - y) ** 2).sum(axis=1).mean())


# ----------------------------------------------------------------------------
# 3. Mahalanobis distance in feature space
# ----------------------------------------------------------------------------
class MahalanobisScorer:
    """Class-conditional Gaussians with ONE shared covariance (Lee et al., 2018).

    fit :  mu_k = mean of class-k features;  Sigma = shrunk pooled covariance
           Sigma_s = (1-lam) * Sigma + lam * (tr(Sigma)/d) * I     (so it is invertible)
           Cholesky Sigma_s = L L^T       cost O(N d^2 + d^3)
    score: whiten once  u = L^-1 x  (O(d^2));  dist_k = ||u - L^-1 mu_k||^2 (O(d))
           score = - min_k dist_k          cost O(n d^2 + n K d)
    """

    def __init__(self, shrinkage=0.1):
        self.lam = shrinkage

    def fit(self, feats, labels, n_classes):
        feats = feats.astype(np.float64)
        d = feats.shape[1]
        self.mu = np.stack([feats[labels == k].mean(0) for k in range(n_classes)])
        centred = feats - self.mu[labels]
        cov = centred.T @ centred / len(feats)
        cov = (1 - self.lam) * cov + self.lam * np.trace(cov) / d * np.eye(d)
        self.L = np.linalg.cholesky(cov)
        # whitened class means:  L^-1 mu_k
        self.mu_w = solve_triangular(self.L, self.mu.T, lower=True).T
        return self

    def distances(self, feats):
        u = solve_triangular(self.L, feats.astype(np.float64).T, lower=True).T   # whiten
        d2 = ((u ** 2).sum(1, keepdims=True) - 2 * u @ self.mu_w.T
              + (self.mu_w ** 2).sum(1)[None, :])
        return np.maximum(d2, 0)

    def score(self, feats):
        return -self.distances(feats).min(axis=1)


# ----------------------------------------------------------------------------
# 4. Score fusion + threshold choice
# ----------------------------------------------------------------------------
class ZFuse:
    """Fuse several scores:  s = sum_i (s_i - mean_i) / std_i, statistics from
    FAMILIAR validation data only (so nothing about unfamiliar data is used)."""

    def fit(self, *score_arrays):
        self.mu = [float(np.mean(s)) for s in score_arrays]
        self.sd = [float(np.std(s)) + 1e-12 for s in score_arrays]
        return self

    def __call__(self, *score_arrays):
        return sum((s - m) / sd for s, m, sd in zip(score_arrays, self.mu, self.sd))


def threshold_for_tpr(known_scores, tpr=0.95):
    """Largest threshold that still ACCEPTS a fraction `tpr` of familiar samples,
    i.e. the (1-tpr) quantile of the familiar scores.  Sorting: O(n log n)."""
    return float(np.quantile(known_scores, 1 - tpr))


# ----------------------------------------------------------------------------
# 5. Selective prediction (risk-coverage)
# ----------------------------------------------------------------------------

def risk_coverage_curve(score, correct):
    """Sort by score (descending); accept the top-k for k = 1..n.
    coverage_k = k/n;  risk_k = errors among accepted / k.   O(n log n).
    Returns coverage, risk and AURC (area under the curve, lower is better)."""
    order = np.argsort(-np.asarray(score), kind="stable")
    wrong = 1.0 - np.asarray(correct, float)[order]
    k = np.arange(1, len(score) + 1)
    risk = np.cumsum(wrong) / k
    cov = k / len(score)
    return cov, risk, float(_trapz(risk, cov))


def selective_accuracy_at_coverage(score, correct, coverage):
    """Accuracy of the top `coverage` fraction of samples ranked by score."""
    order = np.argsort(-np.asarray(score), kind="stable")
    k = max(1, int(round(coverage * len(score))))
    return float(np.asarray(correct, float)[order][:k].mean())


# ----------------------------------------------------------------------------
# 6. Detection metrics (rank based)
# ----------------------------------------------------------------------------

def _average_ranks(x):
    """Ranks 1..n, ties receive the average rank.  O(n log n)."""
    order = np.argsort(x, kind="mergesort")
    xs = np.asarray(x)[order]
    ranks = np.empty(len(x), float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auroc(pos_scores, neg_scores):
    """AUROC via the Mann-Whitney U statistic: P(score_pos > score_neg).
    `pos` = the class that should have HIGHER scores (familiar / correct)."""
    pos, neg = np.asarray(pos_scores, float), np.asarray(neg_scores, float)
    r = _average_ranks(np.concatenate([pos, neg]))
    u = r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def fpr_at_tpr(known_scores, ood_scores, tpr=0.95):
    """Fraction of unfamiliar samples wrongly ACCEPTED when 95 % of familiar
    samples are accepted (lower is better)."""
    thr = threshold_for_tpr(known_scores, tpr)
    return float((np.asarray(ood_scores) >= thr).mean())
