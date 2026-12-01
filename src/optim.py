"""
Linear programs of Sections 2, 4 and 5: recourse problem (deterministic equivalent),
single-scenario problems (EV and WS) and EEV.

Decision variables are monetary amounts. On the feasible set F the loss is
    L(w, u, r) = c'u - r'w.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Container
# ---------------------------------------------------------------------------
@dataclass
class Solution:
    w: np.ndarray  # invested amounts
    u: np.ndarray  # exchanges
    z: float  # optimal objective value
    eta: float | None = None  # VaR threshold (RP only)


# ---------------------------------------------------------------------------
# LP building blocks
# ---------------------------------------------------------------------------
def _linprog(cost, A_ub, b_ub, A_eq, b_eq, bounds, name):
    res = linprog(
        cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
    )
    if res.status != 0:
        raise RuntimeError(f"{name}: {res.message}")
    return res


def _feasible_set(c, W0, w0):
    """Constraints defining F on the variables (w, u):
    w - u <= w0,   -w - u <= -w0   (i.e. u >= |w - w0|)
    1'w + c'u = W0,   w >= 0
    """
    n = len(c)

    I = sparse.identity(n, format="csr")
    A_ub = sparse.vstack([sparse.hstack([I, -I]), sparse.hstack([-I, -I])]).tocsr()
    b_ub = np.concatenate([w0, -w0])
    A_eq = np.concatenate([np.ones(n), c])[None, :]
    b_eq = np.array([W0])
    bounds = [(0, None)] * n + [(0, None)] * n  # u >= 0 is implied, kept for the solver

    return A_ub, b_ub, A_eq, b_eq, bounds


# ---------------------------------------------------------------------------
# Recourse problem (deterministic equivalent)
# ---------------------------------------------------------------------------
def solve_recourse(R_tilde, c, W0, w0, alpha, lam, p=None):
    """Deterministic equivalent:

        min  c~'x + sum_s p_s * lam/(1-alpha) * y_s
        s.t. y_s >= c'u - r_s'w - eta,  y_s >= 0,  (w, u) in F,  eta in R

    with x = (w, u, eta), c~ = (-(1-lam) mu, (1-lam) c, lam) and mu = sum_s p_s r_s.
    Default p_s = 1/S (sample average approximation), but can choose other probabilities.
    Requires a S x n matrix R_tilde of returns, a budget W0, a portfolio initialization w0
    alpha in (0,1) is tail risk to compute CVaR, lam in (0,1) is risk weight for CVaR
    """
    S, n = R_tilde.shape
    p = np.full(S, 1.0 / S) if p is None else np.asarray(p, dtype=float)
    mu = p @ R_tilde
    A_F, b_F, A_eq_F, b_eq, bounds_F = _feasible_set(c, W0, w0)

    # variable order: [w (n), u (n), eta (1), y (S)]
    cost = np.concatenate(
        [-(1 - lam) * mu, (1 - lam) * c, [lam], lam / (1 - alpha) * p]
    )

    A_first = sparse.hstack([A_F, sparse.csr_matrix((2 * n, 1 + S))])

    # recourse constraints:  -r_s'w + c'u - eta - y_s <= 0
    A_rec = sparse.hstack(
        [
            sparse.csr_matrix(-R_tilde),
            sparse.csr_matrix(np.tile(c, (S, 1))),
            sparse.csr_matrix(-np.ones((S, 1))),
            -sparse.identity(S),
        ]
    )

    A_ub = sparse.vstack([A_first, A_rec]).tocsc()
    b_ub = np.concatenate([b_F, np.zeros(S)])
    A_eq = np.hstack([A_eq_F, np.zeros((1, 1 + S))])
    bounds = bounds_F + [(None, None)] + [(0, None)] * S

    res = _linprog(cost, A_ub, b_ub, A_eq, b_eq, bounds, "Recourse problem")
    x = res.x

    return Solution(w=x[:n], u=x[n : 2 * n], z=res.fun, eta=x[2 * n])


# ---------------------------------------------------------------------------
# Single-scenario problems (EV and WS)
# ---------------------------------------------------------------------------
def make_single_scenario_solver(c, W0, w0):
    """After eliminating eta and y (y* = 0, eta* = L), a single-scenario problem is

        min  c'u - r'w   s.t. (w, u) in F

    EV uses r = mu_hat, WS uses r = r_s for each scenario.
    """
    n = len(c)
    A_ub, b_ub, A_eq, b_eq, bounds = _feasible_set(c, W0, w0)

    def solve(r):
        res = _linprog(
            np.concatenate([-r, c]),
            A_ub,
            b_ub,
            A_eq,
            b_eq,
            bounds,
            "Single-scenario problem",
        )
        return Solution(w=res.x[:n], u=res.x[n:], z=res.fun)

    return solve


# ---------------------------------------------------------------------------
# EEV problem
# ---------------------------------------------------------------------------
def solve_eev(w_bar, u_bar, R_tilde, c, alpha, lam):
    """
    EEV as defined in Section 5: (w_bar, u_bar) fixed, eta and y_s re-optimized.

        EEV = (1-lam)(c'u_bar - mu_hat'w_bar) + min_{eta, y >= 0} { lam*eta + lam/(S(1-alpha)) sum_s y_s }
        s.t.  y_s >= c'u_bar - r_s'w_bar - eta

    Requires weights w_bar and exchanges u_bar solutions of the EV program,
    and other arguments same as solve_recourse() without W0 and w0
    """
    S = R_tilde.shape[0]

    # computing vector of S losses
    mu_hat = R_tilde.mean(axis=0)
    losses = c @ u_bar - R_tilde @ w_bar

    # variable order: [eta, y (S)];  -eta - y_s <= -loss_s
    cost = np.concatenate([[lam], np.full(S, lam / ((1 - alpha) * S))])
    A_ub = sparse.hstack(
        [sparse.csr_matrix(-np.ones((S, 1))), -sparse.identity(S)]
    ).tocsc()
    bounds = [(None, None)] + [(0, None)] * S

    res = _linprog(cost, A_ub, -losses, None, None, bounds, "EEV")
    eev = (1 - lam) * (c @ u_bar - mu_hat @ w_bar) + res.fun

    return eev, res.x[0]
