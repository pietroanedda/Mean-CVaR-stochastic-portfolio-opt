"""
Empirical risk measures of a fixed portfolio on a set of return scenarios.
"""

import numpy as np
import pandas as pd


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


def out_of_sample_metrics(w, u, R_test, c, alpha, lam, W0=None):
    """Realized out-of-sample performance of an already chosen portfolio (w, u) on R_test.

      1. realized losses   L_t = c'u - r_t'w,  t = 1, ..., T_test
         realized returns  R_p,t = -L_t / W0   (net of transaction costs)
      2. mean loss    L_bar = (1/T_test) sum_t L_t,  and mean return  (1/T_test) sum_t R_p,t
      3. VaR and CVaR at level alpha of the empirical distribution of {L_1, ..., L_T_test}

    The summary has the same keys as portfolio_metrics, so in-sample and out-of-sample
    tables can be compared side by side:
      expected_return  mean realized return
      variance         variance of the realized returns (ddof = 0)
      mean_loss        L_bar
      VaR, CVaR        realized VaR and CVaR of the test losses
      objective        (1 - lam) * L_bar + lam * CVaR

    Returns (summary dict, DataFrame with the realized loss and return of each
    observation). If R_test is a DataFrame its index (e.g. the dates) is kept.
    The columns of R_test must be in the same asset order as w.
    """
    w, u, c = (
        np.asarray(w, dtype=float),
        np.asarray(u, dtype=float),
        np.asarray(c, dtype=float),
    )
    W0 = w.sum() + c @ u if W0 is None else W0
    index = R_test.index if isinstance(R_test, pd.DataFrame) else None
    R = np.asarray(R_test, dtype=float)
    if R.ndim != 2 or R.shape[1] != w.size:
        raise ValueError(f"R_test must have {w.size} columns, one per asset")

    # 1. realized losses and returns, one per test observation
    losses = c @ u - R @ w
    returns = -losses / W0

    # 2. averages over the T_test observations
    mean_loss = losses.mean()
    mean_return = returns.mean()

    # 3. VaR and CVaR of the empirical distribution of the realized losses
    var, cvar = empirical_var_cvar(losses, alpha)

    summary = {
        "expected_return": mean_return,
        "variance": returns.var(),
        "mean_loss": mean_loss,
        "VaR": var,
        "CVaR": cvar,
        "objective": (1 - lam) * mean_loss + lam * cvar,
    }
    realized = pd.DataFrame({"loss": losses, "return": returns}, index=index)

    return summary, realized
