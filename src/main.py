"""
Entry point: runs the whole procedure of "Portfolio optimization with stochastic
programming" on a training and a test set of returns.

Folder layout (data/ and results/ are siblings of the folder containing this file):

    project/
    ├── <code folder>/   main.py and the other modules
    ├── data/            R_train.csv, R_test.csv   (written by download_data.py)
    └── results/         efficient_frontier.png, tables (.csv, results.xlsx)
                         (created if missing)

    python main.py

Both CSV files must have one column per asset (the same assets in both) containing
simple returns in decimal form (0.01 = 1%). Non-numeric columns (e.g. dates) are ignored.
The parameters (alpha, lam, S, c, ...) are set in the call at the bottom of this file.

Modules:
  GMM.py      fit_gmm, sample_scenarios
  optim.py   _linprog, _feasible_set, solve_recourse,
                    _make_single_scenario_solver, solve_eev
  measures.py  empirical_var_cvar, portfolio_metrics, out_of_sample_metrics
  frontier.py       efficient_frontier, plot_efficient_frontier
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import frontier
import optim
import measures
import GMM

ROOT = Path(__file__).resolve().parent.parent  # parent of the folder containing main.py
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def main(
    train_csv,
    test_csv,
    alpha=0.95,
    lam=0.5,
    S=2000,
    c=0.001,
    W0=1.0,
    w0=None,
    K_max=8,
    covariance_type="full",
    seed=0,
    n_lambda=50,
    results_dir=RESULTS_DIR,
    save_tables=True,
    verbose=True,
):
    """Generate the scenarios from R_train, solve the problems and produce:

      1. in sample (scenarios simulated from the GMM fitted on R_train):
         comparison of the recourse (RP) and expected value (EV) problems and a
         summary of z_RP, z_EV, z_WS, EEV, VSS and EVPI;
      2. out of sample (R_test): realized return, variance, VaR and CVaR of the
         RP and EV portfolios;
      3. the efficient frontier for lambda in [0.001, 0.999], saved as
         efficient_frontier.png in results_dir (created if it does not exist).

    Returns a dict with all the tables, the solutions and the figure.
    """
    # --- Data -----------------------------------------------------------------
    train = pd.read_csv(train_csv).select_dtypes("number").dropna()
    test = pd.read_csv(test_csv).select_dtypes("number").dropna()
    assets = list(train.columns)
    missing = set(assets) - set(test.columns)

    if missing:
        raise ValueError(f"R_test is missing the assets {sorted(missing)}")

    R_train = train.to_numpy()
    R_test = test[assets].to_numpy()  # same asset order as R_train

    n = len(assets)
    c = np.broadcast_to(np.asarray(c, dtype=float), (n,)).copy()
    w0 = np.full(n, W0 / n) if w0 is None else np.asarray(w0, dtype=float)

    if not np.isclose(w0.sum(), W0):
        raise ValueError("the initial portfolio must satisfy 1'w0 = W0")
    if not (0 < alpha < 1 and 0 < lam < 1):
        raise ValueError("alpha and lam must lie in (0, 1)")
    if max(np.abs(R_train).max(), np.abs(R_test).max()) > 1:
        warnings.warn(
            "some |returns| exceed 100%: are the returns in percent instead of decimals?"
        )

    # --- Scenario generation --------------------------------------
    gmm, bic = GMM.fit_gmm(R_train, K_max, covariance_type, seed=seed)
    R_tilde = GMM.sample_scenarios(gmm, S, seed)
    n_bad = int((R_tilde <= -1).any(axis=1).sum())
    if n_bad:
        warnings.warn(
            f"{n_bad} simulated scenarios contain a return <= -100% "
            "(the Gaussian mixture has unbounded support)"
        )
    mu_hat = R_tilde.mean(axis=0)

    # estimated GMM
    gmm_table, gmm_weights = GMM.gmm_components(gmm, assets)

    # --- Recourse, expected value and wait-and-see problems (Section 4) -------
    rp = optim.solve_recourse(R_tilde, c, W0, w0, alpha, lam)
    solve_single = optim.make_single_scenario_solver(c, W0, w0)
    ev = solve_single(mu_hat)
    z_ws = float(np.mean([solve_single(r).z for r in R_tilde]))

    # --- Evaluation metrics (Section 5) ---------------------------------------
    eev, _ = optim.solve_eev(ev.w, ev.u, R_tilde, c, alpha, lam)
    vss = eev - rp.z
    evpi = rp.z - z_ws
    tol = 1e-6 * max(1.0, abs(W0))
    if not (z_ws <= ev.z + tol and ev.z <= rp.z + tol and rp.z <= eev + tol):
        warnings.warn(
            "the chain z_WS <= z_EV <= z_RP <= EEV is violated: check the inputs"
        )

    # --- 1. In-sample comparison RP vs EV and VSS / EVPI summary --------------
    cols = ["expected_return", "variance", "VaR", "CVaR", "objective"]
    portfolios = pd.DataFrame(
        {"w0": w0, "w_RP": rp.w, "u_RP": rp.u, "w_EV": ev.w, "u_EV": ev.u}, index=assets
    )
    in_sample = pd.DataFrame(
        {
            "RP": measures.portfolio_metrics(rp.w, rp.u, R_tilde, c, alpha, lam, W0=W0),
            "EV": measures.portfolio_metrics(ev.w, ev.u, R_tilde, c, alpha, lam, W0=W0),
        }
    ).T[cols]
    in_sample.insert(0, "z*", [rp.z, ev.z])  # optimal value of each problem
    summary = pd.Series(
        {
            "z_RP": rp.z,
            "z_EV": ev.z,
            "z_WS": z_ws,
            "EEV": eev,
            "VSS = EEV - z_RP": vss,
            "EVPI = z_RP - z_WS": evpi,
        }
    )

    # --- 2. Out-of-sample metrics on R_test ------------------------------------
    out_of_sample = pd.DataFrame(
        {
            "RP": measures.out_of_sample_metrics(
                rp.w, rp.u, R_test, c, alpha, lam, W0=W0
            )[0],
            "EV": measures.out_of_sample_metrics(
                ev.w, ev.u, R_test, c, alpha, lam, W0=W0
            )[0],
        }
    ).T[cols]

    # --- Efficient frontier, saved in results_dir ---------------------------
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    frontier_path = results_dir / "efficient_frontier.png"
    fig, _, frontier_table = frontier.plot_efficient_frontier(
        R_tilde, c, W0, w0, alpha, n_lambda=n_lambda, path=frontier_path
    )

    # --- Tables saved in results_dir
    parameters = pd.Series(
        {
            "alpha": alpha,
            "lambda": lam,
            "S": S,
            "c": c[0] if np.all(c == c[0]) else str(c.tolist()),
            "W0": W0,
            "K (GMM, by BIC)": gmm.n_components,
            "covariance_type": covariance_type,
            "seed": seed,
            "T_train": len(R_train),
            "T_test": len(R_test),
        }
    )

    tables = {
        "parameters": parameters.to_frame("value"),
        "gmm_weights": gmm_weights.to_frame(),
        "gmm_components": gmm_table,
        "portfolios": portfolios,
        "in_sample": in_sample,
        "summary": summary.to_frame("value"),
        "out_of_sample": out_of_sample,
        "efficient_frontier": frontier_table.set_index("lambda"),
    }

    if save_tables:
        for name, table in tables.items():
            table.to_csv(results_dir / f"{name}.csv")

    if verbose:
        with pd.option_context(
            "display.float_format", lambda v: f"{v:.6g}", "display.width", 200
        ):
            print(
                f"Assets: {assets}  (T_train = {len(R_train)}, T_test = {len(R_test)})"
            )
            print(f"GMM: K = {gmm.n_components} chosen by BIC, S = {S} scenarios")
            print(f"alpha = {alpha:g}, lambda = {lam:g}, c = {c[0]:g}, W0 = {W0:g}\n")
            print("0. Estimated GMM\n")
            print("Cluster weights")
            print(gmm_weights.to_string(), "\n")
            print("Mean and volatility of each asset within each cluster")
            print(gmm_table.to_string(), "\n")
            print("1. In sample (simulated scenarios)\n")
            print("Portfolios (monetary amounts)")
            print(portfolios.to_string(), "\n")
            print(
                "RP vs EV  (z* = optimal value of each problem; objective = value in the "
                "stochastic model, i.e. z_RP for RP and EEV for EV)"
            )
            print(in_sample.to_string(), "\n")
            print("Value of the stochastic solution and of perfect information")
            print(summary.to_string(), "\n")
            print(f"2. Out of sample (R_test, T_test = {len(R_test)})\n")
            print(out_of_sample.to_string(), "\n")
            print(f"3. Efficient frontier saved to {frontier_path}")

            if save_tables:
                print(
                    f"4. Tables saved to {results_dir} "
                    f"({', '.join(f'{k}.csv' for k in tables)} and results.xlsx)"
                )

    return {
        "gmm": gmm,
        "bic": bic,
        "R_tilde": R_tilde,
        "rp": rp,
        "ev": ev,
        "gmm_weights": gmm_weights,
        "gmm_components": gmm_table,
        "parameters": parameters,
        "portfolios": portfolios,
        "in_sample": in_sample,
        "summary": summary,
        "out_of_sample": out_of_sample,
        "frontier": frontier_table,
        "figure": fig,
        "frontier_path": frontier_path,
    }


if __name__ == "__main__":
    main(
        DATA_DIR / "R_train.csv",
        DATA_DIR / "R_test.csv",
        alpha=0.95,
        lam=0.5,
        S=2000,
        c=0.001,
        W0=1.0,
    )
