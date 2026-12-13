"""
gp.py — a Gaussian-process surrogate written directly on numpy/scipy.

Deliberately not sklearn. Three reasons:
  1. no extra dependency to install
  2. every step is visible and explainable -- for a UQ position it is better to
     be able to derive the surrogate than to have imported one
  3. we need the predictive VARIANCE and a leave-one-out diagnostic, and it is
     clearer to compute them explicitly

Model
-----
    y(x) ~ GP( 0 , k(x,x') )                      (after standardising y)
    k(x,x') = s_f^2 * Matern_5/2( r )  +  s_n^2 delta
    r       = sqrt( sum_d (x_d - x'_d)^2 / l_d^2 )
    Matern_5/2(r) = (1 + sqrt5 r + 5r^2/3) exp(-sqrt5 r)

Matern 5/2 rather than the squared exponential because the squared exponential
assumes infinitely differentiable sample paths, which is an unrealistically
strong smoothness prior for the output of a nonlinear CFD solver. Matern 5/2
assumes only two derivatives -- the standard, more honest default.

s_n^2 is a "nugget". Even though a deterministic CFD run has no measurement
noise, it absorbs discretisation jitter (adaptive timestepping means two nearby
designs are not perfectly smooth functions of the inputs) and keeps the
covariance matrix well conditioned.

Hyperparameters (l_1..l_d, s_f, s_n) are fitted by maximising the log marginal
likelihood, from several random restarts because that objective is multimodal.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

SQ5 = np.sqrt(5.0)


def _matern52(R):
    return (1.0 + SQ5 * R + 5.0 / 3.0 * R ** 2) * np.exp(-SQ5 * R)


def _dist(A, B, ls):
    """Scaled Euclidean distance matrix."""
    A = A / ls
    B = B / ls
    d2 = (np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :]
          - 2.0 * A @ B.T)
    return np.sqrt(np.maximum(d2, 0.0))


class GP:
    def __init__(self, jitter=1e-10):
        self.jitter = jitter

    # ---------------- fitting ----------------
    def _nll(self, theta, X, y):
        d = X.shape[1]
        ls = np.exp(theta[:d])
        sf2 = np.exp(2 * theta[d])
        sn2 = np.exp(2 * theta[d + 1])
        K = sf2 * _matern52(_dist(X, X, ls))
        K[np.diag_indices_from(K)] += sn2 + self.jitter
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        a = cho_solve(c, y)
        logdet = 2.0 * np.sum(np.log(np.diag(c[0])))
        return 0.5 * (y @ a) + 0.5 * logdet

    def fit(self, X, y, n_restarts=8, seed=0):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.ymu, self.ysd = y.mean(), y.std()
        self.ysd = self.ysd if self.ysd > 0 else 1.0
        yz = (y - self.ymu) / self.ysd
        d = X.shape[1]

        rng = np.random.default_rng(seed)
        best, best_theta = np.inf, None
        for i in range(n_restarts):
            t0 = np.concatenate([
                rng.normal(np.log(0.5), 0.7, d),   # length scales
                [rng.normal(0.0, 0.3)],            # log s_f
                [rng.normal(np.log(1e-3), 0.7)],   # log s_n
            ])
            r = minimize(self._nll, t0, args=(X, yz), method="L-BFGS-B",
                         bounds=[(-4, 4)] * d + [(-4, 4), (np.log(1e-6), 0)])
            if r.fun < best:
                best, best_theta = r.fun, r.x

        self.theta = best_theta
        self.ls = np.exp(best_theta[:d])
        self.sf2 = np.exp(2 * best_theta[d])
        self.sn2 = np.exp(2 * best_theta[d + 1])
        self.X, self.yz = X, yz
        K = self.sf2 * _matern52(_dist(X, X, self.ls))
        K[np.diag_indices_from(K)] += self.sn2 + self.jitter
        self.c = cho_factor(K, lower=True)
        self.alpha = cho_solve(self.c, yz)
        self.nll = best
        return self

    # ---------------- prediction ----------------
    def predict(self, Xs, return_std=False):
        Xs = np.atleast_2d(np.asarray(Xs, float))
        Ks = self.sf2 * _matern52(_dist(Xs, self.X, self.ls))
        mu = Ks @ self.alpha * self.ysd + self.ymu
        if not return_std:
            return mu
        v = cho_solve(self.c, Ks.T)
        var = self.sf2 + self.sn2 - np.sum(Ks.T * v, axis=0)
        return mu, np.sqrt(np.maximum(var, 0.0)) * self.ysd


def loo(X, y, **kw):
    """Honest leave-one-out: refit hyperparameters for every held-out point.

    The cheap analytic LOO formula reuses the hyperparameters fitted on the
    full data set, which leaks information from the held-out point into the
    prediction. Refitting is ~n times more expensive but for n = 30 that is
    seconds, and it is the defensible thing to report.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    pred = np.empty(len(y))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = GP().fit(X[m], y[m], **kw).predict(X[i:i + 1])[0]
    return pred


def sobol(f, d, n, rng, n_boot=400, alpha=0.05):
    """First-order and total Sobol indices with bootstrap confidence intervals.

    Jansen (1999) estimators. A, B are independent samples of the unit cube;
    AB_i is A with column i replaced by B's. Then
        S_i  = ( 1/n sum f(B) (f(AB_i) - f(A)) ) / Var
        ST_i = ( 1/(2n) sum (f(A) - f(AB_i))^2 ) / Var
    S_i  : variance removed by learning x_i alone.
    ST_i : variance remaining if everything BUT x_i were learned, so it
           includes interactions. ST_i >> S_i signals interaction effects.

    WHY THE BOOTSTRAP MATTERS HERE
    ------------------------------
    A Sobol index is itself a Monte Carlo ESTIMATE, with its own sampling
    error. When one input dominates the variance the estimator becomes noisy
    relative to the small indices, and it can return values outside the
    theoretically admissible [0, 1] -- the first run of this study produced
    S1 = 1.095 for the bubble radius and S1 = -0.007 for viscosity, which are
    impossible as quantities but perfectly ordinary as estimates.

    Reporting a point estimate alone would therefore be misleading. We
    resample the n evaluation rows with replacement and recompute the indices
    on each resample, which gives a confidence interval and shows directly
    whether a small index is distinguishable from zero. This is uncertainty
    quantification applied to the uncertainty quantification, and it is what
    makes the conclusion ("R0 dominates; sigma and mu are not distinguishable
    from negligible") defensible rather than merely stated.

    Returns S1, ST, S1_ci, ST_ci  where *_ci are (2, d) arrays [lo; hi].
    """
    A = rng.random((n, d))
    B = rng.random((n, d))
    fA, fB = f(A), f(B)
    fAB = np.empty((d, n))
    for i in range(d):
        AB = A.copy()
        AB[:, i] = B[:, i]
        fAB[i] = f(AB)

    def _est(idx):
        a, b = fA[idx], fB[idx]
        var = np.var(np.concatenate([a, b]))
        s1 = np.empty(d)
        st = np.empty(d)
        for i in range(d):
            ab = fAB[i][idx]
            s1[i] = np.mean(b * (ab - a)) / var
            st[i] = 0.5 * np.mean((a - ab) ** 2) / var
        return s1, st

    S1, ST = _est(np.arange(n))

    bs1 = np.empty((n_boot, d))
    bst = np.empty((n_boot, d))
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        bs1[k], bst[k] = _est(idx)

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    S1_ci = np.vstack([np.percentile(bs1, lo, axis=0),
                       np.percentile(bs1, hi, axis=0)])
    ST_ci = np.vstack([np.percentile(bst, lo, axis=0),
                       np.percentile(bst, hi, axis=0)])
    return S1, ST, S1_ci, ST_ci
