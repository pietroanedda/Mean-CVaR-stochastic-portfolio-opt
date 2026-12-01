"""
Empirical risk measures of a fixed portfolio on a set of return scenarios.
"""

import numpy as np


def empirical_var_cvar(losses, alpha):
    """
    Rockafellar-Uryasev with equal weights:
         CVaR = min_eta  eta + mean((L - eta)_+) / (1 - alpha),
    whose minimum is attained at the ceil(alpha*S)-th smallest loss (the empirical VaR);
    requires a vector of S losses.
    """
    L = np.sort(np.asarray(losses, dtype=float))
    k = int(np.ceil(alpha * L.size - 1e-9))
    var = L[k - 1]
    cvar = var + np.maximum(L - var, 0.0).mean() / (1 - alpha)

    return var, cvar


def portfolio_metrics(w, u, R, c, alpha, lam, W0=None):
    """
    Statistics of a fixed (w, u) on the return scenarios R (rows, equally weighted).
    Works on the simulated scenarios as well as on R_test (out-of-sample evaluation).

    Loss (monetary):         L_s = c'u - r_s'w
    Portfolio return (rate): R_p,s = ((1 + r_s)'w - W0) / W0 = -L_s / W0,
    i.e. the return on the initial value W0, net of transaction costs.
    If W0 is not given it is recovered from the budget constraint 1'w + c'u = W0.

    Returns a dict with
      expected_return  mean of R_p over the scenarios
      variance         variance of R_p over the scenarios (equal weights 1/S, ddof = 0)
      mean_loss        mean of L
      VaR, CVaR        empirical VaR and CVaR of L at level alpha
      objective        (1 - lam) * mean_loss + lam * CVaR
    """

    w, u, c = (
        np.asarray(w, dtype=float),
        np.asarray(u, dtype=float),
        np.asarray(c, dtype=float),
    )
    W0 = w.sum() + c @ u if W0 is None else W0

    losses = c @ u - np.asarray(R, dtype=float) @ w
    port_returns = -losses / W0

    var, cvar = empirical_var_cvar(losses, alpha)
    mean = losses.mean()

    return {
        "expected_return": port_returns.mean(),
        "variance": port_returns.var(),
        "mean_loss": mean,
        "VaR": var,
        "CVaR": cvar,
        "objective": (1 - lam) * mean + lam * cvar,
    }
