"""
Scenario generation (Section 3): Gaussian mixture fitted on R_train by EM,
number of components chosen by BIC, then used as a generative model.
"""

import numpy as np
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
