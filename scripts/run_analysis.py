#!/usr/bin/env python3
"""Run the heart-failure readmission analysis and write figures and tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
from scipy.stats import binom, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    TRUNCATION_DISCHARGE_CUTOFF,
    load_hrrp_csv,
    prepare_heart_failure,
    wilson_interval,
)
from src.model import (
    PRIOR_MU_LOGIT_SD,
    PRIOR_MU_MEAN_RATE,
    PRIOR_SIGMA_HALFNORMAL,
    build_hierarchical_model,
    logit,
    posterior_arrays,
    sample_model,
)
from src.plots import (
    plot_caterpillar,
    plot_funnel,
    plot_ppc,
    plot_prior_predictive,
    plot_prob_worse,
    plot_shrinkage,
    plot_traces,
)

SEED = 20270101
STATE_FOR_CATERPILLAR = "MA"


def prior_predictive_rates(n_draws: int = 4000, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mu = rng.normal(logit(PRIOR_MU_MEAN_RATE), PRIOR_MU_LOGIT_SD, size=n_draws)
    sigma = np.abs(rng.normal(0.0, PRIOR_SIGMA_HALFNORMAL, size=n_draws))
    z = rng.normal(0.0, 1.0, size=n_draws)
    theta = mu + sigma * z
    return 1.0 / (1.0 + np.exp(-theta))


def simulate_observed_rates(
    p_draws: np.ndarray,
    discharges: np.ndarray,
    *,
    n_rep: int = 250,
    seed: int = SEED,
    apply_reporting_rule: bool = True,
) -> np.ndarray:
    """Draw replicated raw rates from posterior hospital probabilities."""
    rng = np.random.default_rng(seed)
    draw_idx = rng.choice(p_draws.shape[0], size=n_rep, replace=p_draws.shape[0] < n_rep)
    small = discharges < TRUNCATION_DISCHARGE_CUTOFF
    replicated = np.empty((n_rep, len(discharges)), dtype=float)
    for i, d in enumerate(draw_idx):
        y = rng.binomial(discharges, p_draws[d])
        if apply_reporting_rule and np.any(small):
            # Observed small hospitals are published only when readmissions >= 11.
            need = small & (y < 11)
            while np.any(need):
                y[need] = rng.binomial(discharges[need], p_draws[d, need])
                need = small & (y < 11)
        replicated[i] = y / discharges
    return replicated


def diagnostics(idata) -> dict:
    summary = az.summary(idata, var_names=["mu", "sigma"], ci_prob=0.95, ci_kind="eti")
    rhat_p = az.rhat(idata, var_names=["p"])["p"].to_numpy()
    ess_bulk = az.ess(idata, var_names=["mu", "sigma", "p"], method="bulk")
    ess_tail = az.ess(idata, var_names=["mu", "sigma", "p"], method="tail")
    diverging = int(np.asarray(idata["sample_stats"].dataset["diverging"]).sum())
    return {
        "divergences": diverging,
        "mu_rhat": float(summary.loc["mu", "r_hat"]),
        "sigma_rhat": float(summary.loc["sigma", "r_hat"]),
        "mu_ess_bulk": float(summary.loc["mu", "ess_bulk"]),
        "sigma_ess_bulk": float(summary.loc["sigma", "ess_bulk"]),
        "max_rhat_p": float(np.nanmax(rhat_p)),
        "n_rhat_p_above_1_01": int(np.sum(rhat_p > 1.01)),
        "min_ess_bulk_p": float(np.nanmin(ess_bulk["p"].to_numpy())),
        "min_ess_tail_p": float(np.nanmin(ess_tail["p"].to_numpy())),
        "summary": summary,
    }


def hospital_estimates(analysis: pd.DataFrame, p_draws: np.ndarray, national_rate: float) -> pd.DataFrame:
    out = analysis.copy()
    out["post_mean"] = p_draws.mean(axis=0)
    out["post_median"] = np.median(p_draws, axis=0)
    out["eti_low"] = np.quantile(p_draws, 0.025, axis=0)
    out["eti_high"] = np.quantile(p_draws, 0.975, axis=0)
    out["prob_worse"] = (p_draws > national_rate).mean(axis=0)
    out["prob_better"] = (p_draws < national_rate).mean(axis=0)
    lo, hi = wilson_interval(out["readmissions"].to_numpy(), out["discharges"].to_numpy())
    out["wilson_low"] = lo
    out["wilson_high"] = hi
    out["shrinkage"] = out["raw_rate"] - out["post_mean"]
    out["raw_rank"] = out["raw_rate"].rank(ascending=False, method="min")
    out["posterior_rank"] = out["post_mean"].rank(ascending=False, method="min")
    return out


def fit_and_extract(analysis: pd.DataFrame, *, truncation: bool, sigma_prior: float, seed: int):
    model = build_hierarchical_model(
        analysis["discharges"].to_numpy(),
        analysis["readmissions"].to_numpy(),
        analysis["Facility ID"].tolist(),
        sigma_prior=sigma_prior,
        apply_reporting_truncation=truncation,
    )
    idata = sample_model(model, seed=seed)
    arrays = posterior_arrays(idata)
    return model, idata, arrays


def main() -> None:
    figures = ROOT / "figures"
    results = ROOT / "results"
    figures.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)

    raw = load_hrrp_csv(ROOT / "data" / "hrrp_hospital.csv")
    analysis, accounting = prepare_heart_failure(raw)
    national_rate = accounting["national_raw_rate"]

    prior_rates = prior_predictive_rates()
    plot_funnel(analysis, national_rate, figures / "raw_rate_funnel.png")
    plot_prior_predictive(prior_rates, figures / "prior_predictive.png")

    print("Fitting primary truncated hierarchical model...")
    _, idata, arrays = fit_and_extract(
        analysis, truncation=True, sigma_prior=PRIOR_SIGMA_HALFNORMAL, seed=SEED
    )
    diag = diagnostics(idata)
    print(diag["summary"])
    print({k: v for k, v in diag.items() if k != "summary"})

    estimates = hospital_estimates(analysis, arrays["p"], national_rate)
    replicated = simulate_observed_rates(arrays["p"], analysis["discharges"].to_numpy())
    plot_ppc(analysis["raw_rate"].to_numpy(), replicated, figures / "posterior_predictive.png")

    # Trace plot: smallest, median, and largest hospital by volume, labeled by name.
    order = np.argsort(analysis["discharges"].to_numpy())
    pick = {
        str(analysis.loc[order[0], "Facility ID"]): "smallest volume",
        str(analysis.loc[order[len(order) // 2], "Facility ID"]): "median volume",
        str(analysis.loc[order[-1], "Facility ID"]): "largest volume",
    }
    plot_traces(idata, figures / "mcmc_traces.png", pick)
    plot_shrinkage(estimates, national_rate, figures / "shrinkage.png")
    plot_caterpillar(estimates, national_rate, STATE_FOR_CATERPILLAR, figures / "caterpillar_ma.png")
    plot_prob_worse(estimates, figures / "prob_worse_than_national.png")

    print("Fitting untruncated comparison model...")
    _, idata_naive, arrays_naive = fit_and_extract(
        analysis, truncation=False, sigma_prior=PRIOR_SIGMA_HALFNORMAL, seed=SEED + 1
    )
    naive = hospital_estimates(analysis, arrays_naive["p"], national_rate)

    print("Fitting prior-sensitivity model...")
    _, idata_sens, arrays_sens = fit_and_extract(
        analysis, truncation=True, sigma_prior=1.0, seed=SEED + 2
    )
    sens = hospital_estimates(analysis, arrays_sens["p"], national_rate)

    small = estimates["discharges"] < 100
    large = estimates["discharges"] >= 500
    obs_sd = float(analysis["raw_rate"].std(ddof=1))
    rep_sd = replicated.std(axis=1, ddof=1)
    ppc_p_sd = float(np.mean(rep_sd >= obs_sd))

    typical = 1.0 / (1.0 + np.exp(-arrays["mu"]))
    summary = {
        "accounting": accounting,
        "national_rate": national_rate,
        "prior": {
            "mu_mean_rate": PRIOR_MU_MEAN_RATE,
            "mu_logit_sd": PRIOR_MU_LOGIT_SD,
            "sigma_halfnormal": PRIOR_SIGMA_HALFNORMAL,
            "prior_rate_median": float(np.median(prior_rates)),
            "prior_rate_p05": float(np.quantile(prior_rates, 0.05)),
            "prior_rate_p95": float(np.quantile(prior_rates, 0.95)),
            "prior_share_outside_5_50": float(np.mean((prior_rates < 0.05) | (prior_rates > 0.50))),
        },
        "diagnostics": {k: v for k, v in diag.items() if k != "summary"},
        "posterior": {
            "typical_hospital_rate_mean": float(typical.mean()),
            "typical_hospital_rate_eti95": [float(np.quantile(typical, 0.025)), float(np.quantile(typical, 0.975))],
            "sigma_mean": float(arrays["sigma"].mean()),
            "sigma_eti95": [float(np.quantile(arrays["sigma"], 0.025)), float(np.quantile(arrays["sigma"], 0.975))],
            "mu_mean": float(arrays["mu"].mean()),
        },
        "ppc": {
            "observed_rate_sd": obs_sd,
            "replicated_rate_sd_mean": float(rep_sd.mean()),
            "ppc_p_sd": ppc_p_sd,
            "observed_rate_mean": float(analysis["raw_rate"].mean()),
            "replicated_rate_mean": float(replicated.mean()),
        },
        "volume": {
            "raw_sd_n_lt_100": float(analysis.loc[analysis["discharges"] < 100, "raw_rate"].std(ddof=1)),
            "raw_sd_n_ge_500": float(analysis.loc[analysis["discharges"] >= 500, "raw_rate"].std(ddof=1)),
            "n_lt_100": int((analysis["discharges"] < 100).sum()),
            "n_ge_500": int((analysis["discharges"] >= 500).sum()),
            "share_n_lt_50_raw_above_national": float(
                (analysis.loc[analysis["discharges"] < 50, "raw_rate"] > national_rate).mean()
            ),
            "min_raw_rate_n_lt_50": float(analysis.loc[analysis["discharges"] < 50, "raw_rate"].min()),
            "median_abs_shrinkage_n_lt_100": float(np.median(np.abs(estimates.loc[small, "raw_rate"] - estimates.loc[small, "post_mean"]))),
            "median_abs_shrinkage_n_ge_500": float(np.median(np.abs(estimates.loc[large, "raw_rate"] - estimates.loc[large, "post_mean"]))),
            "median_interval_width_n_lt_100": float(np.median(estimates.loc[small, "eti_high"] - estimates.loc[small, "eti_low"])),
            "median_interval_width_n_ge_500": float(np.median(estimates.loc[large, "eti_high"] - estimates.loc[large, "eti_low"])),
        },
        "classification": {
            "n_prob_worse_ge_0_95": int((estimates["prob_worse"] >= 0.95).sum()),
            "n_prob_worse_le_0_05": int((estimates["prob_worse"] <= 0.05).sum()),
            "n_prob_worse_between": int(((estimates["prob_worse"] > 0.05) & (estimates["prob_worse"] < 0.95)).sum()),
            "n_raw_above_national": int((estimates["raw_rate"] > national_rate).sum()),
            "spearman_raw_vs_posterior": float(spearmanr(estimates["raw_rate"], estimates["post_mean"]).statistic),
            "spearman_posterior_vs_err": float(spearmanr(estimates["post_mean"], estimates["err"]).statistic),
            "spearman_raw_vs_err": float(spearmanr(estimates["raw_rate"], estimates["err"]).statistic),
        },
        "truncation_comparison": {
            "naive_diagnostics": {k: v for k, v in diagnostics(idata_naive).items() if k != "summary"},
            "median_post_mean_n_lt_80_primary": float(estimates.loc[estimates["discharges"] < 80, "post_mean"].median()),
            "median_post_mean_n_lt_80_naive": float(naive.loc[naive["discharges"] < 80, "post_mean"].median()),
            "median_raw_n_lt_80": float(estimates.loc[estimates["discharges"] < 80, "raw_rate"].median()),
            "corr_primary_naive_post_mean": float(np.corrcoef(estimates["post_mean"], naive["post_mean"])[0, 1]),
        },
        "sensitivity_sigma_prior_1": {
            "diagnostics": {k: v for k, v in diagnostics(idata_sens).items() if k != "summary"},
            "sigma_mean": float(arrays_sens["sigma"].mean()),
            "typical_hospital_rate_mean": float((1.0 / (1.0 + np.exp(-arrays_sens["mu"]))).mean()),
            "corr_post_mean_vs_primary": float(np.corrcoef(estimates["post_mean"], sens["post_mean"])[0, 1]),
            "n_prob_worse_ge_0_95": int((sens["prob_worse"] >= 0.95).sum()),
        },
        "caterpillar_state": STATE_FOR_CATERPILLAR,
        "caterpillar_n": int((estimates["State"] == STATE_FOR_CATERPILLAR).sum()),
        "truncation_tail_check": {
            "min_posterior_mean_n_ge_200": float(estimates.loc[estimates["discharges"] >= 200, "post_mean"].min()),
            "p_y_lt_11_at_n_200_p_0_12": float(binom.cdf(10, 200, 0.12)),
        },
    }

    # Flag hospitals a quality team might review: high probability and CMS ERR above 1.
    review = estimates.loc[
        (estimates["prob_worse"] >= 0.95) & (estimates["err"] > 1.0),
        ["Facility ID", "Facility Name", "State", "discharges", "readmissions", "raw_rate", "post_mean", "eti_low", "eti_high", "prob_worse", "err"],
    ].sort_values(["prob_worse", "post_mean"], ascending=False)

    estimates_out = estimates[
        [
            "Facility ID",
            "Facility Name",
            "State",
            "discharges",
            "readmissions",
            "raw_rate",
            "wilson_low",
            "wilson_high",
            "post_mean",
            "post_median",
            "eti_low",
            "eti_high",
            "prob_worse",
            "prob_better",
            "err",
            "predicted_rate",
            "expected_rate",
            "partial_period",
            "raw_rank",
            "posterior_rank",
        ]
    ].sort_values("prob_worse", ascending=False)
    estimates_out.to_csv(results / "hospital_estimates.csv", index=False)
    review.to_csv(results / "review_list.csv", index=False)
    with open(results / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    ma = estimates.loc[estimates["State"] == STATE_FOR_CATERPILLAR]
    summary["massachusetts"] = {
        "n": int(len(ma)),
        "n_prob_worse_ge_0_95": int((ma["prob_worse"] >= 0.95).sum()),
        "n_prob_worse_le_0_05": int((ma["prob_worse"] <= 0.05).sum()),
        "raw_rate_min": float(ma["raw_rate"].min()),
        "raw_rate_max": float(ma["raw_rate"].max()),
        "post_mean_min": float(ma["post_mean"].min()),
        "post_mean_max": float(ma["post_mean"].max()),
    }
    with open(results / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({k: summary[k] for k in summary if k != "accounting"}, indent=2))
    print("Wrote figures, hospital estimates, and summary.")


if __name__ == "__main__":
    main()
