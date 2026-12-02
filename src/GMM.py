"""
Scenario generation: Gaussian mixture fitted on R_train by EM,
number of components chosen by BIC, then used as a generative model.
Also: table with the mean and volatility of each asset within each estimated cluster.
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def fit_gmm(R_train, K_max=8, covariance_type="full", n_init=5, seed=0):
    """Fit GMMs with K = 1..K_max components (EM) and keep the one with the lowest BIC."""

    R_train = np.asarray(R_train, dtype=float)
    K_max = min(K_max, R_train.shape[0])
    best, bic = None, {}
    for K in range(1, K_max + 1):
        gmm = GaussianMixture(
            n_components=K,
            covariance_type=covariance_type,
            n_init=n_init,
            random_state=seed,
        ).fit(R_train)
        bic[K] = gmm.bic(R_train)
        if best is None or bic[K] < bic[best.n_components]:
            best = gmm
    return best, bic


def sample_scenarios(gmm, S, seed=0):
    """Draw S i.i.d. return vectors from the fitted mixture (rows of R_tilde)."""
    gmm.random_state = seed  # GaussianMixture.sample() uses this attribute
    R_tilde, _ = gmm.sample(S)
    np.random.default_rng(seed).shuffle(
        R_tilde
    )  # sklearn returns them grouped by component
    return R_tilde


def _component_variances(gmm):
    """Variance of each asset within each component, shape (K, n), for any covariance_type."""
    K, n = gmm.means_.shape
    cov = gmm.covariances_

    if gmm.covariance_type == "full":
        return np.diagonal(cov, axis1=1, axis2=2)
    if gmm.covariance_type == "tied":
        return np.tile(np.diag(cov), (K, 1))
    if gmm.covariance_type == "diag":
        return cov

    return np.repeat(cov[:, None], n, axis=1)  # spherical


def gmm_components(gmm, assets=None):
    """Mean return and volatility of each asset within each cluster of the fitted mixture.

    Clusters are renamed by decreasing weight: Cluster 1 has the largest pi_k.
    For component k and asset i: mean = mu_k,i and volatility = sqrt(Sigma_k,ii).

    Returns (table, weights):
      table    one row per asset; for each cluster the columns 'mean' and 'volatility'
      weights  Series with the weight pi_k of each cluster
    """
    mean = gmm.means_
    var = _component_variances(gmm)
    vol = np.sqrt(var)

    K, n = mean.shape
    assets = [f"asset_{i}" for i in range(n)] if assets is None else list(assets)
    order = np.argsort(-gmm.weights_)
    names = [f"Cluster {j + 1}" for j in range(K)]
    weights = pd.Series(gmm.weights_[order], index=names, name="weight")

    table = pd.concat(
        {
            name: pd.DataFrame({"mean": mean[k], "volatility": vol[k]}, index=assets)
            for name, k in zip(names, order)
        },
        axis=1,
    )

    return table, weights
