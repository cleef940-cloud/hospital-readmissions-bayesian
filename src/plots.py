"""Publication-style figures for the readmission analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binom

# Colorblind-friendly palette
NAVY = "#1f4e79"
TEAL = "#0f6e6b"
RUST = "#b85c38"
GOLD = "#c4922a"
SLATE = "#4c5967"
LIGHT = "#d9e2ec"
RED = "#9b2c2c"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def funnel_limits(n: np.ndarray, p: float, z: float) -> tuple[np.ndarray, np.ndarray]:
    se = np.sqrt(p * (1.0 - p) / n)
    return p - z * se, p + z * se


def plot_funnel(df: pd.DataFrame, national_rate: float, path: Path) -> None:
    set_style()
    n = df["discharges"].to_numpy()
    rate = df["raw_rate"].to_numpy()
    order = np.argsort(n)
    n_grid = np.linspace(max(20, n.min()), n.max(), 400)

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    lo95, hi95 = funnel_limits(n_grid, national_rate, 1.96)
    lo998, hi998 = funnel_limits(n_grid, national_rate, 3.09)
    ax.fill_between(n_grid, lo998, hi998, color=LIGHT, label="99.8% binomial limits", zorder=1)
    ax.plot(n_grid, lo95, color=NAVY, lw=1.1, ls="--", label="95% binomial limits")
    ax.plot(n_grid, hi95, color=NAVY, lw=1.1, ls="--")
    ax.axhline(national_rate, color=TEAL, lw=1.4, label=f"Cohort rate {national_rate:.1%}")

    floor_n = np.linspace(25, 200, 200)
    ax.plot(
        floor_n,
        11.0 / floor_n,
        color=RUST,
        lw=1.6,
        label="CMS reporting floor: 11 / discharges",
    )

    outside = (rate < funnel_limits(n, national_rate, 1.96)[0]) | (
        rate > funnel_limits(n, national_rate, 1.96)[1]
    )
    ax.scatter(
        n[~outside],
        rate[~outside],
        s=12,
        color=NAVY,
        alpha=0.45,
        linewidths=0,
        label="Within 95% limits",
        zorder=3,
    )
    ax.scatter(
        n[outside],
        rate[outside],
        s=16,
        color=RUST,
        alpha=0.7,
        linewidths=0,
        label="Outside 95% limits",
        zorder=4,
    )
    ax.set_xscale("log")
    ax.set_xlabel("Heart-failure discharges in the measurement period")
    ax.set_ylabel("Raw 30-day readmission rate")
    ax.set_ylim(0.05, 0.50)
    ax.set_title("Raw heart-failure readmission rates are unstable at small hospitals")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.18)
    fig.text(
        0.01,
        0.02,
        "Each point is one hospital with published discharge and readmission counts. "
        "Limits assume binomial sampling around the cohort rate and are not risk-adjusted.",
        fontsize=8,
        color=SLATE,
    )
    save(fig, path)


def plot_prior_predictive(prior_rates: np.ndarray, path: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    ax.hist(prior_rates, bins=40, color=NAVY, alpha=0.85, density=True)
    ax.axvline(0.20, color=TEAL, lw=1.5, label="Prior center, 20%")
    ax.axvspan(0.10, 0.35, color=TEAL, alpha=0.08, label="Plausible hospital range, 10–35%")
    ax.set_xlabel("Hospital readmission rate drawn from the prior")
    ax.set_ylabel("Density")
    ax.set_title("Prior predictive check: hospital rates before seeing the data")
    ax.set_xlim(0, 0.55)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, path)


def plot_traces(idata, path: Path, hospital_labels: dict[str, str]) -> None:
    set_style()
    post = idata["posterior"].dataset
    fig, axes = plt.subplots(3, 2, figsize=(9.2, 7.4))
    hospitals = list(map(str, post["hospital"].values))
    chosen = list(hospital_labels.keys())

    def draw_trace(ax, values, title, ylabel):
        for chain in range(values.shape[0]):
            ax.plot(values[chain], lw=0.7, alpha=0.85)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel(ylabel)

    def draw_density(ax, values, title, xlabel):
        flat = values.reshape(-1)
        ax.hist(flat, bins=30, color=NAVY, alpha=0.85, density=True)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")

    mu = np.asarray(post["mu"])
    sigma = np.asarray(post["sigma"])
    draw_trace(axes[0, 0], mu, "Trace: mu", "mu")
    draw_density(axes[0, 1], mu, "Posterior: mu", "mu")
    draw_trace(axes[1, 0], sigma, "Trace: sigma", "sigma")
    draw_density(axes[1, 1], sigma, "Posterior: sigma", "sigma")

    hid = chosen[0]
    idx = hospitals.index(hid)
    p = np.asarray(post["p"])[:, :, idx]
    draw_trace(axes[2, 0], p, f"Trace: rate, {hospital_labels[hid]}", "Rate")
    draw_density(axes[2, 1], p, f"Posterior: rate, {hospital_labels[hid]}", "Readmission rate")
    axes[2, 0].set_xlabel("Draw")
    axes[0, 0].set_xlabel("Draw")
    axes[1, 0].set_xlabel("Draw")
    fig.suptitle("MCMC trace and posterior plots", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


def plot_ppc(observed_rates: np.ndarray, replicated_rates: np.ndarray, path: Path) -> None:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    bins = np.linspace(0.08, 0.42, 28)
    axes[0].hist(observed_rates, bins=bins, density=True, color=NAVY, alpha=0.75, label="Observed raw rates")
    # mean replicated density
    dens = []
    for row in replicated_rates:
        hist, edges = np.histogram(row, bins=bins, density=True)
        dens.append(hist)
    dens = np.asarray(dens)
    centers = 0.5 * (edges[:-1] + edges[1:])
    axes[0].plot(centers, dens.mean(axis=0), color=RUST, lw=1.8, label="Posterior predictive mean")
    axes[0].fill_between(
        centers,
        np.quantile(dens, 0.05, axis=0),
        np.quantile(dens, 0.95, axis=0),
        color=RUST,
        alpha=0.2,
        label="90% predictive band",
    )
    axes[0].set_xlabel("Hospital raw readmission rate")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Rate distribution")
    axes[0].legend(frameon=False, fontsize=8)

    obs_sd = observed_rates.std(ddof=1)
    rep_sd = replicated_rates.std(axis=1, ddof=1)
    axes[1].hist(rep_sd, bins=24, color=TEAL, alpha=0.85)
    axes[1].axvline(obs_sd, color=RUST, lw=1.8, label=f"Observed SD {obs_sd:.3f}")
    axes[1].set_xlabel("SD of hospital raw rates")
    axes[1].set_ylabel("Posterior predictive draws")
    axes[1].set_title("Spread of hospital rates")
    axes[1].legend(frameon=False)
    fig.suptitle("Posterior predictive checks", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


def plot_shrinkage(df: pd.DataFrame, national_rate: float, path: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    n = df["discharges"].to_numpy()
    raw = df["raw_rate"].to_numpy()
    post = df["post_mean"].to_numpy()
    sc = ax.scatter(raw, post, c=np.log10(n), cmap="viridis", s=18, alpha=0.75, linewidths=0)
    lims = [0.10, 0.40]
    ax.plot(lims, lims, color=SLATE, lw=1, ls="--", label="No shrinkage")
    ax.axhline(national_rate, color=TEAL, lw=1.1, label="Cohort rate")
    ax.axvline(national_rate, color=TEAL, lw=1.1)
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("log10 discharges")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Raw readmission rate")
    ax.set_ylabel("Posterior mean readmission rate")
    ax.set_title("Partial pooling pulls noisy hospital rates toward the center")
    ax.legend(frameon=False, loc="upper left")
    save(fig, path)


def plot_caterpillar(df: pd.DataFrame, national_rate: float, state: str, path: Path) -> None:
    set_style()
    sub = df.loc[df["State"] == state].sort_values("post_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.0, 10.2))
    y = np.arange(len(sub))
    ax.hlines(y, sub["eti_low"], sub["eti_high"], color=NAVY, lw=1.2)
    colors = np.where(sub["prob_worse"] >= 0.95, RUST, np.where(sub["prob_worse"] <= 0.05, TEAL, NAVY))
    ax.scatter(sub["post_mean"], y, c=colors, s=22, zorder=3)
    ax.axvline(national_rate, color=SLATE, lw=1.2, ls="--", label=f"Cohort rate {national_rate:.1%}")
    labels = []
    for name in sub["Facility Name"]:
        pretty = str(name).title()
        labels.append(pretty if len(pretty) <= 38 else pretty[:36] + "...")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel("Posterior mean readmission rate")
    state_name = {"MA": "Massachusetts"}.get(state, state)
    ax.set_title(f"Heart-failure readmission rates in {state_name}, with 95% credible intervals")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.10, left=0.34)
    fig.text(
        0.34,
        0.02,
        "Rust: at least 95% posterior probability above the cohort rate. "
        "Teal: at least 95% probability below it. Rates are not risk-adjusted.",
        fontsize=8,
        color=SLATE,
    )
    save(fig, path)


def plot_prob_worse(df: pd.DataFrame, path: Path) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.hist(df["prob_worse"], bins=20, color=NAVY, alpha=0.88)
    ax.axvline(0.95, color=RUST, lw=1.4, ls="--", label="95% probability")
    ax.axvline(0.05, color=TEAL, lw=1.4, ls="--", label="5% probability")
    ax.set_xlabel("Posterior probability that the hospital rate exceeds the cohort rate")
    ax.set_ylabel("Hospitals")
    ax.set_title("Most hospitals cannot be classified confidently from unadjusted rates alone")
    ax.legend(frameon=False)
    save(fig, path)


def binomial_tail_prob(n: int, p: float, k: int = 10) -> float:
    return float(binom.cdf(k, n, p))
