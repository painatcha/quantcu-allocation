"""Portfolio weighting methods.

Self-written from the formulas (brief task 5), no ready-made optimiser:
  1. sample_cov            - sample covariance matrix
  2. min_variance_pg       - long-only, capped minimum variance by projected gradient
  3. risk_parity_ccd       - equal-risk-contribution by cyclical coordinate descent

Library versions used only for the comparison table:
  numpy.cov, scipy.optimize.minimize (SLSQP / L-BFGS-B).

max_sharpe uses scipy (it is a third method, not one of the two self-written).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


# ------------------------------------------------------------------ covariance
def sample_cov(x: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance, rows = time, cols = assets.

    Sigma_ij = 1/(T-1) * sum_t (x_ti - mean_i)(x_tj - mean_j)
    """
    x = np.asarray(x, dtype=float)
    t = x.shape[0]
    mean = x.sum(axis=0) / t
    d = x - mean
    return (d.T @ d) / (t - 1)


def library_cov(x: np.ndarray) -> np.ndarray:
    return np.cov(np.asarray(x, dtype=float), rowvar=False)


# ------------------------------------------------------------------ helpers
def project_capped_simplex(v: np.ndarray, cap: float = 1.0, tol: float = 1e-14) -> np.ndarray:
    """Euclidean projection onto {w : 0 <= w_i <= cap, sum w = 1}.

    The solution is w_i = clip(v_i - tau, 0, cap) for the tau that makes the
    weights sum to one. sum(clip(v - tau)) is decreasing in tau, so tau is
    found by bisection.
    """
    n = len(v)
    if cap * n < 1 - 1e-12:
        raise ValueError("cap too small: weights cannot sum to 1")
    lo, hi = v.min() - cap - 1.0, v.max() + 1.0
    for _ in range(200):
        tau = 0.5 * (lo + hi)
        s = np.clip(v - tau, 0.0, cap).sum()
        if s > 1:
            lo = tau
        else:
            hi = tau
        if hi - lo < tol:
            break
    return np.clip(v - 0.5 * (lo + hi), 0.0, cap)


def risk_contribution(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance from each asset: w_i (Sigma w)_i / w'Sigma w (sums to 1)."""
    w = np.asarray(w, dtype=float)
    m = cov @ w
    return w * m / (w @ m)


# ------------------------------------------------------------------ small linear-algebra helpers (self-written)
def largest_eigenvalue(cov: np.ndarray, tol: float = 1e-14, max_iter: int = 10_000) -> float:
    """Largest eigenvalue of a symmetric PSD matrix by power iteration
    (repeat v <- Sigma v / ||Sigma v||; the Rayleigh quotient v'Sigma v converges to it)."""
    v = np.ones(cov.shape[0]) / np.sqrt(cov.shape[0])
    lam = 0.0
    for _ in range(max_iter):
        z = cov @ v
        norm = np.sqrt(z @ z)
        if norm == 0.0:
            return 0.0
        v = z / norm
        lam_new = v @ cov @ v
        if abs(lam_new - lam) <= tol * max(lam_new, 1e-300):
            return lam_new
        lam = lam_new
    return lam


def solve_linear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve a x = b by Gaussian elimination with partial pivoting + back substitution."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    for k in range(n):
        p = k + int(np.argmax(np.abs(a[k:, k])))
        if a[p, k] == 0.0:
            raise np.linalg.LinAlgError("singular matrix")
        if p != k:
            a[[k, p]] = a[[p, k]]
            b[[k, p]] = b[[p, k]]
        f = a[k + 1:, k] / a[k, k]
        a[k + 1:, k:] -= np.outer(f, a[k, k:])
        b[k + 1:] -= f * b[k]
    x = np.zeros(n)
    for k in range(n - 1, -1, -1):
        x[k] = (b[k] - a[k, k + 1:] @ x[k + 1:]) / a[k, k]
    return x


# ------------------------------------------------------------------ minimum variance
def min_variance_pg(cov: np.ndarray, cap: float = 1.0, tol: float = 1e-12,
                    max_iter: int = 20_000) -> np.ndarray:
    """min w' Sigma w  s.t. sum w = 1, 0 <= w <= cap.

    Accelerated projected gradient (FISTA). Gradient = 2 Sigma w; step = 1/L
    with L = 2 * largest eigenvalue (Lipschitz constant of the gradient),
    found by our own power iteration.
    """
    n = cov.shape[0]
    lip = 2.0 * largest_eigenvalue(cov)
    step = 1.0 / lip
    w = project_capped_simplex(np.full(n, 1.0 / n), cap)
    y, t = w.copy(), 1.0
    for _ in range(max_iter):
        w_new = project_capped_simplex(y - step * 2.0 * cov @ y, cap)
        if t > 1.0 and w_new @ cov @ w_new > w @ cov @ w:   # adaptive restart of the momentum
            y, t = w.copy(), 1.0
            continue
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        y = w_new + ((t - 1) / t_new) * (w_new - w)
        done = np.abs(w_new - w).max() < tol
        w, t = w_new, t_new
        if done:
            break
    return _polish_active_set(w, cov, cap)


def _polish_active_set(w, cov, cap, eps=1e-6):
    """Gradient steps find WHICH weights sit at 0 or at the cap; with that active
    set fixed, the free weights solve a linear KKT system exactly:
        2 Sigma_FF w_F + 2 Sigma_FU w_U - lambda 1 = 0,   sum w_F = 1 - sum w_U.
    The exact solution is kept only if it is feasible and satisfies the KKT sign
    conditions; otherwise the gradient solution is returned unchanged."""
    lo, up = w < eps, w > cap - eps
    free = ~(lo | up)
    if not free.any():
        return w
    wu = np.where(up, cap, 0.0)
    k = free.sum()
    a = np.zeros((k + 1, k + 1))
    a[:k, :k] = 2 * cov[np.ix_(free, free)]
    a[:k, k] = -1.0
    a[k, :k] = 1.0
    rhs = np.concatenate([-2 * cov[np.ix_(free, up)] @ wu[up], [1.0 - wu.sum()]])
    sol = solve_linear(a, rhs)
    cand = wu.copy()
    cand[free] = sol[:k]
    lam = sol[k]
    g = 2 * cov @ cand - lam                      # reduced gradient
    feasible = (cand >= -1e-14).all() and (cand <= cap + 1e-14).all()
    kkt = (g[lo] >= -1e-10).all() and (g[up] <= 1e-10).all()
    if feasible and kkt and cand @ cov @ cand <= w @ cov @ w + 1e-16:
        return np.clip(cand, 0.0, cap)
    return w


def min_variance_scipy(cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    n = cov.shape[0]
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1.0 / n),
                   jac=lambda w: 2 * cov @ w, method="SLSQP",
                   bounds=[(0.0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                 "jac": lambda w: np.ones_like(w)}],
                   options={"ftol": 1e-16, "maxiter": 1000})
    w = np.clip(res.x, 0, cap)
    return w / w.sum()


# ------------------------------------------------------------------ risk parity
def risk_parity_ccd(cov: np.ndarray, budget: np.ndarray | None = None,
                    tol: float = 1e-12, max_iter: int = 10_000) -> np.ndarray:
    """Equal risk contribution, long only.

    Solve min_x 0.5 x'Sigma x - sum_i b_i ln x_i (x > 0); then w = x / sum(x).
    At the optimum x_i (Sigma x)_i = b_i, so every asset's risk contribution
    is proportional to its budget b_i. Coordinate i solves the quadratic
        Sigma_ii x_i^2 + c_i x_i - b_i = 0,  c_i = sum_{j != i} Sigma_ij x_j
    whose positive root is x_i = (-c_i + sqrt(c_i^2 + 4 Sigma_ii b_i)) / (2 Sigma_ii).
    """
    n = cov.shape[0]
    b = np.full(n, 1.0 / n) if budget is None else np.asarray(budget, float)
    x = 1.0 / np.sqrt(np.diag(cov))
    x = x / x.sum()
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            c = cov[i] @ x - cov[i, i] * x[i]
            x[i] = (-c + np.sqrt(c * c + 4 * cov[i, i] * b[i])) / (2 * cov[i, i])
        if np.abs(x / x.sum() - x_old / x_old.sum()).max() < tol:
            break
    return x / x.sum()


def risk_parity_scipy(cov: np.ndarray) -> np.ndarray:
    n = cov.shape[0]
    b = np.full(n, 1.0 / n)
    f = lambda x: 0.5 * x @ cov @ x - b @ np.log(x)
    g = lambda x: cov @ x - b / x
    x0 = 1.0 / np.sqrt(np.diag(cov))
    res = minimize(f, x0, jac=g, method="L-BFGS-B", bounds=[(1e-12, None)] * n,
                   options={"ftol": 1e-20, "gtol": 1e-14, "maxiter": 10_000})
    return res.x / res.x.sum()


# ------------------------------------------------------------------ max Sharpe (library)
def max_sharpe_scipy(mu: np.ndarray, cov: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """max (mu' w) / sqrt(w' Sigma w), mu = mean EXCESS return, long only, capped."""
    n = cov.shape[0]

    def neg_sr(w):
        return -(mu @ w) / np.sqrt(w @ cov @ w)

    best = None
    # a few deterministic starts to avoid a bad local solution
    starts = [np.full(n, 1.0 / n)] + [project_capped_simplex(np.eye(n)[i], cap) for i in range(n)]
    for x0 in starts:
        res = minimize(neg_sr, x0, method="SLSQP", bounds=[(0.0, cap)] * n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                       options={"ftol": 1e-12, "maxiter": 1000})
        if best is None or res.fun < best.fun:
            best = res
    w = np.clip(best.x, 0, cap)
    return w / w.sum()


# ------------------------------------------------------------------ dispatcher
def weights(method: str, window_returns: np.ndarray, window_rf: np.ndarray, cap: float) -> np.ndarray:
    cov = sample_cov(window_returns)
    if method == "min_variance":
        return min_variance_pg(cov, cap)
    if method == "risk_parity":
        return risk_parity_ccd(cov)
    if method == "max_sharpe":
        mu = (window_returns - window_rf[:, None]).mean(axis=0)
        if (mu <= 0).all():           # no asset beat cash: fall back to min variance
            return min_variance_pg(cov, cap)
        return max_sharpe_scipy(mu, cov, cap)
    raise ValueError(method)
