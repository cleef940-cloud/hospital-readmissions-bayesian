"""Hierarchical binomial models for hospital readmission rates."""

from __future__ import annotations

import numpy as np
import pymc as pm

from src.data import READMISSION_REPORTING_MIN, TRUNCATION_DISCHARGE_CUTOFF

# Weakly informative priors chosen before seeing hospital-level results.
# Heart-failure 30-day readmission rates in recent CMS files sit near 20%.
PRIOR_MU_MEAN_RATE = 0.20
PRIOR_MU_LOGIT_SD = 0.45
PRIOR_SIGMA_HALFNORMAL = 0.30


def logit(p: float) -> float:
    return float(np.log(p / (1.0 - p)))


def build_hierarchical_model(
    discharges: np.ndarray,
    readmissions: np.ndarray,
    hospital_ids: list[str],
    *,
    sigma_prior: float = PRIOR_SIGMA_HALFNORMAL,
    apply_reporting_truncation: bool = True,
) -> pm.Model:
    """Non-centered hierarchical logistic-normal binomial model.

    Hospitals with fewer than TRUNCATION_DISCHARGE_CUTOFF discharges use a
    binomial likelihood truncated at READMISSION_REPORTING_MIN, matching the
    CMS rule that Number of Readmissions is published only when the count is
    at least 11. Larger hospitals use an ordinary binomial likelihood because
    the chance of fewer than 11 readmissions is negligible at plausible rates.
    """
    discharges = np.asarray(discharges, dtype=int)
    readmissions = np.asarray(readmissions, dtype=int)
    hospital_ids = [str(h) for h in hospital_ids]
    small = discharges < TRUNCATION_DISCHARGE_CUTOFF

    coords = {"hospital": hospital_ids}
    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", mu=logit(PRIOR_MU_MEAN_RATE), sigma=PRIOR_MU_LOGIT_SD)
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior)
        z = pm.Normal("z", mu=0.0, sigma=1.0, dims="hospital")
        theta = pm.Deterministic("theta", mu + sigma * z, dims="hospital")
        p = pm.Deterministic("p", pm.math.invlogit(theta), dims="hospital")

        if apply_reporting_truncation and np.any(small):
            pm.Truncated(
                "y_small",
                pm.Binomial.dist(n=discharges[small], p=p[small]),
                lower=READMISSION_REPORTING_MIN,
                observed=readmissions[small],
            )
        elif np.any(small):
            pm.Binomial(
                "y_small",
                n=discharges[small],
                p=p[small],
                observed=readmissions[small],
            )

        if np.any(~small):
            pm.Binomial(
                "y_large",
                n=discharges[~small],
                p=p[~small],
                observed=readmissions[~small],
            )
    return model


def sample_model(
    model: pm.Model,
    *,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    seed: int = 20270101,
    target_accept: float = 0.9,
):
    """Sample with nutpie when available, otherwise the PyMC NUTS sampler."""
    sample_kwargs = dict(
        draws=draws,
        tune=tune,
        chains=chains,
        cores=min(chains, 4),
        random_seed=seed,
        target_accept=target_accept,
        progressbar=True,
    )
    with model:
        try:
            idata = pm.sample(nuts_sampler="nutpie", **sample_kwargs)
        except Exception:
            idata = pm.sample(**sample_kwargs)
    # Prior predictive counts are simulated directly from the stated priors.
    # PyMC's truncated-binomial forward sampler can fail when a prior draw of p
    # is extreme, so the workflow does not rely on sample_prior_predictive.
    return idata


def posterior_arrays(idata) -> dict[str, np.ndarray]:
    post = idata["posterior"].dataset
    return {
        "mu": np.asarray(post["mu"]).reshape(-1),
        "sigma": np.asarray(post["sigma"]).reshape(-1),
        "p": np.asarray(post["p"]).reshape(-1, post["p"].shape[-1]),
    }
