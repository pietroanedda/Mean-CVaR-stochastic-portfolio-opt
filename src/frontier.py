"""
Mean-CVaR efficient frontier: the recourse problem is solved for a grid of
lambda values in [0.001, 0.999] and the optimal portfolios are plotted in the
(CVaR, expected return) plane.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

from optim import solve_recourse
from measures import portfolio_metrics

# Sequential blue ramp (light -> dark) and neutral inks for a white surface
_BLUE_RAMP = [
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
]
_TEXT_PRIMARY = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e6e6e6"
_SURFACE = "#ffffff"


def efficient_frontier(R_tilde, c, W0, w0, alpha, lambdas=None, n_lambda=50):
    """Solve the recourse problem for each lambda and collect the statistics of the
    optimal portfolio (expected return, variance, VaR, CVaR, ...) and its amounts w_i.

    Default grid: n_lambda equally spaced values between 0.001 and 0.999.
    """
    R_tilde = np.asarray(R_tilde, dtype=float)
    n = R_tilde.shape[1]
    c = np.broadcast_to(np.asarray(c, dtype=float), (n,)).copy()
    w0 = np.asarray(w0, dtype=float)
    if lambdas is None:
        lambdas = np.linspace(0.001, 0.999, n_lambda)

    rows = []
    for lam in np.asarray(lambdas, dtype=float):
        sol = solve_recourse(R_tilde, c, W0, w0, alpha, lam)
        stats = portfolio_metrics(sol.w, sol.u, R_tilde, c, alpha, lam, W0=W0)
        rows.append(
            {
                "lambda": lam,
                "z": sol.z,
                "eta": sol.eta,
                **stats,
                **{f"w_{i}": v for i, v in enumerate(sol.w)},
            }
        )
    return pd.DataFrame(rows)


def plot_efficient_frontier(
    R_tilde, c, W0, w0, alpha, lambdas=None, n_lambda=50, ax=None, path=None
):
    """Compute the efficient frontier and draw it as a scatter plot (one point per
    lambda, colored by lambda) joined by the frontier line.

    x axis: CVaR_alpha of the loss as a share of W0; y axis: expected net return.
    Returns (fig, ax, frontier) where frontier is the DataFrame of efficient_frontier.
    If path is given the figure is also saved there.
    """
    frontier = efficient_frontier(R_tilde, c, W0, w0, alpha, lambdas, n_lambda)
    x = frontier["CVaR"].to_numpy() / W0
    y = frontier["expected_return"].to_numpy()
    lam = frontier["lambda"].to_numpy()

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5.5))
    else:
        fig = ax.figure

    # frontier line: distinct optimal points ordered by risk
    pts = np.unique(np.round(np.column_stack([x, y]), 12), axis=0)
    pts = pts[np.lexsort((-pts[:, 1], pts[:, 0]))]
    ax.plot(
        pts[:, 0],
        pts[:, 1],
        color=_TEXT_SECONDARY,
        linewidth=2,
        solid_joinstyle="round",
        solid_capstyle="round",
        zorder=2,
        label="Efficient frontier",
    )

    # one point per lambda, colored by lambda
    cmap = LinearSegmentedColormap.from_list("lambda_blues", _BLUE_RAMP)
    sc = ax.scatter(
        x,
        y,
        c=lam,
        cmap=cmap,
        vmin=0,
        vmax=1,
        s=64,
        edgecolors=_SURFACE,
        linewidths=1.5,
        zorder=3,
        label=r"Optimal portfolio for a given $\lambda$",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"$\lambda$ (weight of the CVaR)", color=_TEXT_PRIMARY)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=_TEXT_SECONDARY, length=0)

    # label only the two ends of the frontier
    i_ret, i_risk = int(np.argmin(lam)), int(np.argmax(lam))
    ax.annotate(
        rf"$\lambda$ = {lam[i_ret]:g}",
        (x[i_ret], y[i_ret]),
        xytext=(-10, 10),
        textcoords="offset points",
        ha="right",
        color=_TEXT_SECONDARY,
        fontsize=9,
    )
    ax.annotate(
        rf"$\lambda$ = {lam[i_risk]:g}",
        (x[i_risk], y[i_risk]),
        xytext=(10, -14),
        textcoords="offset points",
        ha="left",
        color=_TEXT_SECONDARY,
        fontsize=9,
    )

    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(
        rf"CVaR$_{{{alpha:g}}}$ of the loss (share of $W_0$)", color=_TEXT_PRIMARY
    )
    ax.set_ylabel(r"Expected net return", color=_TEXT_PRIMARY)
    ax.set_title(
        rf"Mean-CVaR efficient frontier ($\alpha$ = {alpha:g}, "
        rf"{len(lam)} values of $\lambda$)",
        color=_TEXT_PRIMARY,
        loc="left",
    )
    ax.grid(True, color=_GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_TEXT_SECONDARY, length=0)
    ax.legend(frameon=False, loc="lower right", labelcolor=_TEXT_PRIMARY)
    ax.margins(0.08)

    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig, ax, frontier
