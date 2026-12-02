# Mean-CVaR Stochastic Portfolio Optimization

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This project rebalances a portfolio of 10 large-cap S&P 500 stocks by solving a **mean-CVaR stochastic program with transaction costs**. The return scenarios come from a Gaussian mixture model fitted to historical daily returns. The problem is solved as a linear program: the deterministic equivalent, written with the Rockafellar–Uryasev formulation of CVaR. The stochastic solution is then compared with the deterministic expected-value solution, both in sample and out of sample.

The full write-up, with derivations and discussion, is in [`report/Pietro_Anedda_Report.pdf`](report/Pietro_Anedda_Report.pdf).

## Project goal

The investor starts from an initial portfolio $w_0$ worth $W_0$ and chooses new holdings $w \ge 0$ (no short selling). Every traded amount $u \ge |w - w_0|$ pays a proportional transaction cost $c$. The loss over the next period is

```math
L(w, u, r) = c^\top u - r^\top w
```

and the new portfolio solves

```math
\min_{w,\,u}\; (1-\lambda)\,\mathbb{E}\big[L(w,u,r)\big] + \lambda\,\mathrm{CVaR}_\alpha\big(L(w,u,r)\big)
\quad \text{s.t.} \quad \mathbf{1}^\top w + c^\top u = W_0,\quad u \ge |w - w_0|,\quad w \ge 0
```

The weight $\lambda \in (0,1)$ balances expected loss against tail risk, and $\alpha$ is the CVaR confidence level. With $S$ equally likely scenarios, the CVaR is made linear with the Rockafellar–Uryasev variables: $\eta$, the VaR threshold, and $y_s \ge L_s - \eta$. The resulting LP is solved with HiGHS through `scipy.optimize.linprog`.

The pipeline has four steps:

1. **Data.**
   - Daily adjusted closing prices from Yahoo Finance for AAPL, MSFT, AMZN, JPM, JNJ, XOM, PG, KO, CAT and NEE, from 2016 to 2025.
   - The prices are converted to simple returns.
   - The returns are split in time order: the first 80% for training, the last 20% for testing.
2. **Scenario generation.**
   - Gaussian mixtures with $K = 1, \dots, 8$ full-covariance components are fitted to the training returns with the EM algorithm.
   - The mixture with the lowest BIC is used to sample $S$ return scenarios.
3. **Optimization.** Three problems are solved:
   - **Recourse problem (RP):** the stochastic program above.
   - **Expected value problem (EV):** the same problem with the returns replaced by their mean.
   - **Wait-and-see problem (WS):** one problem per scenario, solved with perfect information.
4. **Evaluation.**
   - In sample, RP is compared with EV. The comparison uses EEV, the expected result of the EV solution, together with the value of the stochastic solution (VSS = EEV − z_RP) and the expected value of perfect information (EVPI = z_RP − z_WS).
   - Out of sample, the test set gives the mean return, variance, VaR and CVaR of each portfolio.
   - The mean-CVaR efficient frontier is traced for 50 values of $\lambda \in [0.001, 0.999]$.

## Repository structure

```
.
├── data/
│   ├── preproc.py              # downloads prices from Yahoo Finance and builds the datasets
│   ├── R_train.csv             # daily returns, 2016-01-05 → 2023-12-28 (2,010 days)
│   └── R_test.csv              # daily returns, 2023-12-29 → 2025-12-31 (503 days)
├── src/
│   ├── main.py                 # entry point: runs the whole pipeline
│   ├── GMM.py                  # Gaussian mixture fitting (EM + BIC), sampling, cluster table
│   ├── optim.py                # LPs: recourse problem, EV / WS single-scenario problems, EEV
│   ├── measures.py             # empirical VaR / CVaR and portfolio metrics (in and out of sample)
│   └── frontier.py             # mean-CVaR efficient frontier and its plot
├── results/                    # outputs of src/main.py (see below)
├── report/
│   ├── Pietro_Anedda_Report.pdf
│   ├── main.tex                # LaTeX source of the report
│   └── efficient_frontier.png
├── requirements.txt
└── LICENSE
```

## Setup

You need **Python 3.12 or newer**, because the pinned versions of NumPy and SciPy require it.

```bash
git clone https://github.com/pietroanedda/Mean-CVaR-stochastic-portfolio-opt.git
cd Mean-CVaR-stochastic-portfolio-opt

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Main commands

**Run the full pipeline.** This uses the CSV files already in `data/`:

```bash
python src/main.py
```

The script prints the results to the terminal: the estimated mixture, the portfolios, the in-sample RP vs EV comparison, the VSS / EVPI summary and the out-of-sample metrics. The whole run takes less than a minute. It also writes these files to `results/`:

| File                     | Content                                                          |
|--------------------------|------------------------------------------------------------------|
| `efficient_frontier.png` | plot of the mean-CVaR efficient frontier                         |
| `efficient_frontier.csv` | objective, risk metrics and weights for each value of $\lambda$  |
| `parameters.csv`         | parameters of the run, number of mixture components, sample sizes |
| `gmm_weights.csv`        | weight of each mixture component (cluster)                       |
| `gmm_components.csv`     | mean and volatility of each asset within each cluster            |
| `portfolios.csv`         | initial, RP and EV portfolios, with the traded amounts           |
| `in_sample.csv`          | RP vs EV on the simulated scenarios                              |
| `summary.csv`            | z_RP, z_EV, z_WS, EEV, VSS and EVPI                              |
| `out_of_sample.csv`      | RP vs EV on the test set                                         |

**Rebuild the datasets from Yahoo Finance (optional).** This needs an internet connection and overwrites `data/R_train.csv` and `data/R_test.csv`:

```bash
python data/preproc.py
```

The tickers, the date range and the share of the test set are constants at the top of `data/preproc.py`. Yahoo Finance sometimes revises adjusted prices, so a new download can give slightly different numbers.

**Change the parameters.** Edit the `main(...)` call at the bottom of `src/main.py`, or call `main()` directly:

```bash
cd src
python -c "from main import main, DATA_DIR; main(DATA_DIR / 'R_train.csv', DATA_DIR / 'R_test.csv', alpha=0.99, lam=0.3)"
```

| Parameter         | Default       | Meaning                                                             |
|-------------------|---------------|---------------------------------------------------------------------|
| `alpha`           | `0.95`        | CVaR confidence level                                               |
| `lam`             | `0.5`         | weight of the CVaR in the objective ($\lambda$)                     |
| `S`               | `2000`        | number of simulated scenarios                                       |
| `c`               | `0.001`       | proportional transaction cost (0.1%), scalar or one value per asset |
| `W0`              | `1.0`         | initial wealth (budget)                                             |
| `w0`              | equal weights | initial portfolio in monetary amounts (must sum to `W0`)            |
| `K_max`           | `8`           | largest number of mixture components tried                          |
| `covariance_type` | `"full"`      | covariance type of the Gaussian mixture                             |
| `seed`            | `0`           | random seed for mixture fitting and scenario sampling              |
| `n_lambda`        | `50`          | number of $\lambda$ values on the efficient frontier                |
| `results_dir`     | `results/`    | folder for the plot and the tables                                  |
| `save_tables`     | `True`        | save the result tables as CSV files                                 |

You can also run the pipeline on your own data. The two CSV files need one column per asset, with the same assets in both files, and simple returns in decimal form (0.01 = 1%). Non-numeric columns such as dates are ignored.

## Results

These figures come from `python src/main.py` on the committed data with the default parameters: α = 0.95, λ = 0.5, S = 2,000, c = 0.1%, W0 = 1 and an equal-weight starting portfolio. They refer to a **one-day horizon** and are expressed as a share of W0. The full tables are in `results/`.

**Scenarios.** BIC selects a mixture with **4 components**. The components are numbered by decreasing weight:

| Cluster | Weight | Reading                                                                               |
|---------|-------:|---------------------------------------------------------------------------------------|
| 1       | 51.6%  | calm market: lowest volatility, positive mean return for every asset                  |
| 2       | 32.9%  | tech stocks (AAPL, MSFT, AMZN) fall on average, XOM and CAT rise                      |
| 3       | 10.7%  | tech stocks rise strongly on average, XOM and JNJ fall; higher average volatility than cluster 2 |
| 4       | 4.8%   | crisis: negative mean return for 8 of 10 assets, highest volatility for almost all of them |

**Portfolios.** The EV solution keeps the starting equal-weight portfolio unchanged. Over one day, the differences in expected return between assets are smaller than the 0.1% transaction cost, so no trade pays for itself. The RP solution instead reallocates about 41% of W0 toward defensive names. Its total traded volume, purchases plus sales, is about 83% of W0.

| JNJ | PG  | KO  | NEE | AMZN | CAT | XOM, AAPL, MSFT, JPM |
|-----|-----|-----|-----|------|-----|----------------------|
| 36% | 25% | 10% | 10% | 9%   | 9%  | ≈ 0%                 |

**In sample (2,000 simulated scenarios).**

|    | Expected net return | Std. dev. | VaR 95% | CVaR 95% | Objective     |
|----|--------------------:|----------:|--------:|---------:|--------------:|
| RP | −0.025%             | 0.91%     | 1.48%   | 2.21%    | 1.116% (z_RP) |
| EV | +0.061%             | 1.05%     | 1.61%   | 2.56%    | 1.250% (EEV)  |

| z_RP    | z_EV     | z_WS     | EEV     | VSS     | EVPI    |
|---------|----------|----------|---------|---------|---------|
| 0.01116 | −0.00061 | −0.01722 | 0.01250 | 0.00134 | 0.02838 |

The VSS is positive. The stochastic solution gives an expected objective about 11% lower than the EV solution, mainly because it cuts CVaR from 2.56% to 2.21% of W0. The EVPI is much larger, as expected for daily stock returns: knowing tomorrow's returns would be worth far more than modelling their distribution. The theoretical ordering z_WS ≤ z_EV ≤ z_RP ≤ EEV holds, and `main.py` checks it on every run.

**Out of sample (test set, 503 days).**

|    | Mean net return | Std. dev. | VaR 95% | CVaR 95% | Objective |
|----|----------------:|----------:|--------:|---------:|----------:|
| RP | −0.017%         | 0.75%     | 1.11%   | 1.68%    | 0.848%    |
| EV | +0.083%         | 0.79%     | 1.10%   | 1.83%    | 0.876%    |

The lower risk also holds on unseen data. Compared with the EV portfolio, the RP portfolio has about 8% lower CVaR, lower volatility and a better combined objective. The EV portfolio still has the higher mean return and a slightly lower VaR. The RP mean return is negative because the one-off rebalancing cost (≈ 0.083% of W0) is charged against a single day. Before costs, its mean daily return is about +0.066%.

**Efficient frontier.**

![Mean-CVaR efficient frontier](results/efficient_frontier.png)

As λ goes from 0.001 to 0.999:

- CVaR falls from about 2.56% to 2.20% of W0.
- Expected net return falls from about +0.061% to −0.039%.
- About 80% of the CVaR reduction is already reached at λ ≈ 0.2.
- At λ = 0.001 the optimal portfolio is the starting one, with no trades.

## License

This project is released under the [MIT License](LICENSE).
