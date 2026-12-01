"""
Empirical risk measures of a fixed portfolio on a set of return scenarios.
"""

import numpy as np


def empirical_var_cvar(losses, alpha):
    """Rockafellar-Uryasev with equal weights:
         CVaR = min_eta  eta + mean((L - eta)_+) / (1 - alpha),
    whose minimum is attained at the ceil(alpha*S)-th smallest loss (the empirical VaR);
    requires a vector of S losses.
    """
    L = np.sort(np.asarray(losses, dtype=float))
    k = int(np.ceil(alpha * L.size - 1e-9))
    var = L[k - 1]
    cvar = var + np.maximum(L - var, 0.0).mean() / (1 - alpha)

    return var, cvar


def portfolio_metrics(w, u, R, c, alpha, lam):
    """Mean loss, empirical VaR/CVaR and scalarized objective of a fixed (w, u) on returns R.
    Works on the simulated scenarios as well as on R_test (out-of-sample evaluation)."""
    losses = c @ u - np.asarray(R) @ w
    var, cvar = empirical_var_cvar(losses, alpha)
    mean = losses.mean()

    return {
        "mean_loss": mean,
        "VaR": var,
        "CVaR": cvar,
        "objective": (1 - lam) * mean + lam * cvar,
    }
