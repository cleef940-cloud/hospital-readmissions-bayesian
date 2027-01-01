#!/usr/bin/env python3
"""Create the self-contained analysis notebook."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "analysis.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


cells = []

cells.append(md("""
# Heart-failure readmissions: why small-hospital rankings need partial pooling

A health-system quality team often sees a league table of raw 30-day readmission rates and is asked which hospitals are "worse than national." For heart failure, that table is a poor decision tool. A hospital with 40 discharges can move several percentage points if two or three patients are readmitted, and the public CMS file does not even publish a readmission count below 11. This notebook estimates each hospital's unadjusted heart-failure readmission rate with a Bayesian hierarchical binomial model, reports uncertainty, and shows how those estimates differ from raw rates and from the CMS excess readmission ratio.

The audience is a quality team, not a methods seminar. The statistical checks are included because a ranking without diagnostics is not usable.
"""))

cells.append(md("""
## Setup

The notebook installs PyMC 6, ArviZ 1, and nutpie if they are missing or too old. It then downloads the current CMS Hospital Readmissions Reduction Program file. Internet access is required on Kaggle.
"""))

cells.append(code("""
import importlib
import subprocess
import sys

def _version_major(dist_name):
    try:
        module = importlib.import_module(dist_name)
    except ImportError:
        return None
    version = getattr(module, "__version__", "0")
    try:
        return int(str(version).split(".")[0])
    except ValueError:
        return 0

needed = []
if (_version_major("pymc") or 0) < 6:
    needed.append("pymc==6.5.1")
if (_version_major("arviz") or 0) < 1:
    needed.append("arviz==1.4.0")
if _version_major("nutpie") is None:
    needed.append("nutpie==0.16.11")
for pkg in ["pandas", "numpy", "matplotlib", "scipy"]:
    if _version_major(pkg) is None:
        needed.append(pkg)

if needed:
    print("Installing:", ", ".join(needed))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *needed])
else:
    print("Required packages are already available.")
"""))

cells.append(code("""
import json
import urllib.request
import warnings
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from scipy.stats import binom, spearmanr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

print("pymc", pm.__version__)
print("arviz", az.__version__)
print("pandas", pd.__version__)

SEED = 20270101
rng = np.random.default_rng(SEED)

NAVY = "#1f4e79"
TEAL = "#0f6e6b"
RUST = "#b85c38"
SLATE = "#4c5967"
LIGHT = "#d9e2ec"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "font.family": "DejaVu Sans",
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
})

def find_root():
    here = Path.cwd()
    for candidate in [here, here.parent, Path("/kaggle/working")]:
        if (candidate / "notebooks").exists() or (candidate / "data").exists() or candidate == Path("/kaggle/working"):
            return candidate
    return here

ROOT = find_root()
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)
print("Working root:", ROOT)
"""))

cells.append(md("""
## Data

CMS publishes hospital-level results for the Hospital Readmissions Reduction Program. This analysis uses the heart-failure measure, `READM-30-HF-HRRP`. The FY 2026 file covers discharges from July 1, 2021 through June 30, 2024.

Citation: Centers for Medicare & Medicaid Services. Hospital Readmissions Reduction Program, Provider Data Catalog dataset `9n3s-kdb3`. https://data.cms.gov/provider-data/dataset/9n3s-kdb3

The public file reports:

- number of discharges and number of readmissions, when CMS disclosure rules allow
- a predicted readmission rate, an expected readmission rate, and their ratio, the excess readmission ratio (ERR)

The ERR is CMS's risk-adjusted performance measure. The counts support an unadjusted rate. Those are different questions. A hospital can have a high raw rate because it treats sicker patients. This notebook is about sampling noise and partial pooling in the unadjusted counts. It is not a substitute for the CMS risk-adjusted measure.

CMS publishes `Number of Readmissions` only when the count is at least 11. Hospitals below that threshold appear as `Too Few to Report`, and the discharge count is also withheld. Any analysis of the published counts is therefore conditional on that reporting rule.
"""))

cells.append(code("""
DATASET_ID = "9n3s-kdb3"
METASTORE_URL = (
    "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items/"
    f"{DATASET_ID}?show-reference-ids=false"
)
FALLBACK_CSV_URL = (
    "https://data.cms.gov/provider-data/sites/default/files/resources/"
    "a171bc36c488d3e0dc33ec63abb469a6_1770163617/"
    "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv"
)
LOCAL_CSV = ROOT / "data" / "hrrp_hospital.csv"
DOWNLOAD_CSV = ROOT / "data" / "hrrp_hospital_downloaded.csv"

def resolve_download_url():
    with urllib.request.urlopen(METASTORE_URL, timeout=60) as response:
        meta = json.loads(response.read().decode("utf-8"))
    for dist in meta.get("distribution", []):
        url = dist.get("downloadURL") or (dist.get("data") or {}).get("downloadURL")
        if url:
            return url
    return FALLBACK_CSV_URL

csv_path = None
try:
    url = resolve_download_url()
    print("Downloading", url)
    DOWNLOAD_CSV.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, DOWNLOAD_CSV)
    csv_path = DOWNLOAD_CSV
except Exception as exc:
    print("Download failed:", exc)
    if LOCAL_CSV.exists():
        print("Using local snapshot", LOCAL_CSV)
        csv_path = LOCAL_CSV
    else:
        raise

raw = pd.read_csv(csv_path, dtype={"Facility ID": str, "Footnote": str}, keep_default_na=False)
raw["Facility ID"] = raw["Facility ID"].str.zfill(6)
print(raw.shape)
print(raw["Measure Name"].value_counts())
raw.head(3)
"""))

cells.append(code("""
HF_MEASURE = "READM-30-HF-HRRP"
SUPPRESSED = {"", "N/A", "Too Few to Report", "Not Available", "Not Applicable"}
READMISSION_MIN = 11
TRUNCATION_CUTOFF = 200  # discharges; below this, the reporting rule is not ignorable

def to_numeric(series):
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.mask(cleaned.isin(SUPPRESSED))
    return pd.to_numeric(cleaned, errors="coerce")

hf = raw.loc[raw["Measure Name"] == HF_MEASURE].copy()
hf["discharges"] = to_numeric(hf["Number of Discharges"])
hf["readmissions"] = to_numeric(hf["Number of Readmissions"])
hf["err"] = to_numeric(hf["Excess Readmission Ratio"])
hf["predicted_rate"] = to_numeric(hf["Predicted Readmission Rate"]) / 100.0
hf["expected_rate"] = to_numeric(hf["Expected Readmission Rate"]) / 100.0
hf["footnote"] = hf["Footnote"].astype(str).str.replace(r"\\.0$", "", regex=True).str.strip()

analysis = hf.dropna(subset=["discharges", "readmissions"]).copy()
analysis["discharges"] = analysis["discharges"].astype(int)
analysis["readmissions"] = analysis["readmissions"].astype(int)
analysis["raw_rate"] = analysis["readmissions"] / analysis["discharges"]
analysis["partial_period"] = analysis["footnote"].eq("29")
analysis = analysis.sort_values(["State", "Facility ID"]).reset_index(drop=True)

national_rate = analysis["readmissions"].sum() / analysis["discharges"].sum()
print(f"Heart-failure rows: {len(hf):,}")
print(f"Hospitals with published counts: {len(analysis):,}")
print(f"Readmission count too few to report: {(hf['Number of Readmissions'] == 'Too Few to Report').sum():,}")
print(f"Readmission count not available: {(hf['Number of Readmissions'] == 'N/A').sum():,}")
print(f"Partial performance period (footnote 29): {int(analysis['partial_period'].sum()):,}")
print(f"Measurement period: {hf['Start Date'].iloc[0]} to {hf['End Date'].iloc[0]}")
print(f"Discharges: {analysis['discharges'].sum():,}")
print(f"Readmissions: {analysis['readmissions'].sum():,}")
print(f"Cohort raw rate: {national_rate:.3%}")
print(f"Discharge range: {analysis['discharges'].min()} to {analysis['discharges'].max()}, median {analysis['discharges'].median():.0f}")
analysis[["Facility ID", "Facility Name", "State", "discharges", "readmissions", "raw_rate", "err"]].head()
"""))

cells.append(md("""
## Why raw rates mislead for small hospitals

A raw rate is the maximum-likelihood binomial estimate. Its sampling standard error is about `sqrt(p(1-p)/n)`. At a 20% readmission rate:

- 50 discharges: standard error about 5.7 percentage points
- 400 discharges: standard error about 2.0 percentage points
- 1,600 discharges: standard error about 1.0 percentage point

Small hospitals therefore occupy both ends of a raw-rate ranking more often than large hospitals, even when their underlying rates are ordinary. A funnel plot shows this directly: binomial control limits are wide on the left and narrow on the right.

The public file adds a second distortion. Because counts below 11 readmissions are suppressed, every published hospital with fewer than 50 heart-failure discharges in this extract has a raw rate of at least 22%. That floor is a reporting rule, not evidence that small hospitals all perform worse.
"""))

cells.append(code("""
def wilson_interval(y, n, z=1.959963984540054):
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    phat = y / n
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1.0 - phat) / n + z**2 / (4.0 * n**2))
    return center - half, center + half

small = analysis["discharges"] < 50
print("Hospitals with fewer than 50 discharges:", int(small.sum()))
print("Share of those hospitals with raw rate above the cohort rate:",
      float((analysis.loc[small, "raw_rate"] > national_rate).mean()))
print("Lowest raw rate among those hospitals:", float(analysis.loc[small, "raw_rate"].min()))
print("SD of raw rates, discharges < 100:",
      float(analysis.loc[analysis["discharges"] < 100, "raw_rate"].std(ddof=1)))
print("SD of raw rates, discharges >= 500:",
      float(analysis.loc[analysis["discharges"] >= 500, "raw_rate"].std(ddof=1)))

n = analysis["discharges"].to_numpy()
rate = analysis["raw_rate"].to_numpy()
n_grid = np.linspace(max(20, n.min()), n.max(), 400)
se = np.sqrt(national_rate * (1 - national_rate) / n_grid)

fig, ax = plt.subplots(figsize=(8.6, 5.6))
ax.fill_between(n_grid, national_rate - 3.09 * se, national_rate + 3.09 * se,
                color=LIGHT, label="99.8% binomial limits")
ax.plot(n_grid, national_rate - 1.96 * se, color=NAVY, lw=1.1, ls="--", label="95% binomial limits")
ax.plot(n_grid, national_rate + 1.96 * se, color=NAVY, lw=1.1, ls="--")
ax.axhline(national_rate, color=TEAL, lw=1.4, label=f"Cohort rate {national_rate:.1%}")
floor_n = np.linspace(25, 200, 200)
ax.plot(floor_n, 11 / floor_n, color=RUST, lw=1.6, label="CMS reporting floor: 11 / discharges")
outside = (rate < national_rate - 1.96 * np.sqrt(national_rate * (1 - national_rate) / n)) | (
    rate > national_rate + 1.96 * np.sqrt(national_rate * (1 - national_rate) / n)
)
ax.scatter(n[~outside], rate[~outside], s=12, color=NAVY, alpha=0.45, linewidths=0, label="Within 95% limits")
ax.scatter(n[outside], rate[outside], s=16, color=RUST, alpha=0.7, linewidths=0, label="Outside 95% limits")
ax.set_xscale("log")
ax.set_ylim(0.05, 0.50)
ax.set_xlabel("Heart-failure discharges in the measurement period")
ax.set_ylabel("Raw 30-day readmission rate")
ax.set_title("Raw heart-failure readmission rates are unstable at small hospitals")
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
fig.savefig(FIG / "raw_rate_funnel.png")
plt.show()
"""))

cells.append(md(r"""
## Model

For hospital \(i\) with \(n_i\) discharges and \(y_i\) readmissions:

\\[
y_i \\mid p_i \\sim \\mathrm{Binomial}(n_i, p_i)
\\]

\\[
\\mathrm{logit}(p_i) = \\mu + \\sigma z_i, \\qquad z_i \\sim \\mathrm{Normal}(0, 1)
\\]

This is partial pooling. Each hospital has its own rate, and those rates share a common distribution. A hospital with few discharges is pulled toward the center. A hospital with many discharges stays close to its raw rate. The same idea sits behind a beta-binomial model; the logistic-normal form is the version fit here, with a non-centered parameterization for sampling.

For hospitals with fewer than 200 discharges, the likelihood is a binomial truncated at 11 readmissions, because those are the only hospitals whose counts CMS publishes. For larger hospitals, the chance of fewer than 11 readmissions is negligible at plausible rates, so the ordinary binomial likelihood is used.

Priors, chosen before looking at hospital-level results:

- \(\\mu \\sim \\mathrm{Normal}(\\mathrm{logit}(0.20), 0.45)\). Recent national heart-failure readmission rates are near 20%. The prior standard deviation keeps most of the mass on typical hospital rates between about 9% and 38%.
- \(\\sigma \\sim \\mathrm{HalfNormal}(0.30)\). On the logit scale, this expects modest but real differences among hospitals.

The cohort benchmark used below is the discharge-weighted raw rate in the analysis sample, 169,065 / 858,817. With that many discharges, the benchmark is precise. "Worse than national" here means a higher unadjusted rate than that cohort rate. It does not mean a higher risk-adjusted ERR.
"""))

cells.append(md("""
## Prior predictive check

A prior predictive check asks what hospital rates the model considers plausible before the data are seen. The check below draws hospital rates from the priors. The distribution is centered near 20% and still allows rates outside the 10% to 35% band, which is appropriate for a weakly informative prior. Almost no draws fall below 5% or above 50%.
"""))

cells.append(code("""
PRIOR_MU_RATE = 0.20
PRIOR_MU_SD = 0.45
PRIOR_SIGMA = 0.30

def logit(p):
    return np.log(p / (1 - p))

prior_mu = rng.normal(logit(PRIOR_MU_RATE), PRIOR_MU_SD, size=4000)
prior_sigma = np.abs(rng.normal(0.0, PRIOR_SIGMA, size=4000))
prior_z = rng.normal(0.0, 1.0, size=4000)
prior_rates = 1 / (1 + np.exp(-(prior_mu + prior_sigma * prior_z)))

print(f"Prior predictive median rate: {np.median(prior_rates):.1%}")
print(f"Prior predictive 5th to 95th percentile: {np.quantile(prior_rates, 0.05):.1%} to {np.quantile(prior_rates, 0.95):.1%}")
print(f"Share of prior draws below 5% or above 50%: {np.mean((prior_rates < 0.05) | (prior_rates > 0.50)):.1%}")

fig, ax = plt.subplots(figsize=(8.2, 5.2))
ax.hist(prior_rates, bins=40, color=NAVY, alpha=0.85, density=True)
ax.axvline(0.20, color=TEAL, lw=1.5, label="Prior center, 20%")
ax.axvspan(0.10, 0.35, color=TEAL, alpha=0.08, label="Plausible hospital range, 10-35%")
ax.set_xlim(0, 0.55)
ax.set_xlabel("Hospital readmission rate drawn from the prior")
ax.set_ylabel("Density")
ax.set_title("Prior predictive check: hospital rates before seeing the data")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "prior_predictive.png")
plt.show()
"""))

cells.append(md("""
## Fit the hierarchical model

Sampling uses the No-U-Turn Sampler through nutpie, with 4 chains, 1,000 tuning draws, and 1,000 retained draws. If nutpie is unavailable, the notebook falls back to the PyMC sampler.
"""))

cells.append(code("""
def build_model(frame, sigma_prior=PRIOR_SIGMA, truncation=True):
    discharges = frame["discharges"].to_numpy(dtype=int)
    readmissions = frame["readmissions"].to_numpy(dtype=int)
    hospital_ids = frame["Facility ID"].astype(str).tolist()
    small = discharges < TRUNCATION_CUTOFF
    coords = {"hospital": hospital_ids}
    with pm.Model(coords=coords) as model:
        mu = pm.Normal("mu", mu=float(logit(PRIOR_MU_RATE)), sigma=PRIOR_MU_SD)
        sigma = pm.HalfNormal("sigma", sigma=sigma_prior)
        z = pm.Normal("z", 0.0, 1.0, dims="hospital")
        theta = pm.Deterministic("theta", mu + sigma * z, dims="hospital")
        p = pm.Deterministic("p", pm.math.invlogit(theta), dims="hospital")
        if truncation and np.any(small):
            pm.Truncated(
                "y_small",
                pm.Binomial.dist(n=discharges[small], p=p[small]),
                lower=READMISSION_MIN,
                observed=readmissions[small],
            )
        elif np.any(small):
            pm.Binomial("y_small", n=discharges[small], p=p[small], observed=readmissions[small])
        if np.any(~small):
            pm.Binomial("y_large", n=discharges[~small], p=p[~small], observed=readmissions[~small])
    return model

def sample(model, seed):
    kwargs = dict(draws=1000, tune=1000, chains=4, cores=4, random_seed=seed,
                  target_accept=0.9, progressbar=True)
    with model:
        try:
            idata = pm.sample(nuts_sampler="nutpie", **kwargs)
        except Exception as exc:
            print("nutpie unavailable, using PyMC NUTS:", exc)
            idata = pm.sample(**kwargs)
    return idata

primary_model = build_model(analysis, sigma_prior=PRIOR_SIGMA, truncation=True)
idata = sample(primary_model, SEED)
posterior = idata["posterior"].dataset
p_draws = np.asarray(posterior["p"]).reshape(-1, len(analysis))
mu_draws = np.asarray(posterior["mu"]).reshape(-1)
sigma_draws = np.asarray(posterior["sigma"]).reshape(-1)
print(idata)
"""))

cells.append(md("""
## MCMC diagnostics

A usable posterior needs mixed chains, no divergences, R-hat near 1, and enough effective samples. The summaries below cover the national log-odds, the between-hospital standard deviation, and every hospital rate.
"""))

cells.append(code("""
summary = az.summary(idata, var_names=["mu", "sigma"], ci_prob=0.95, ci_kind="eti")
display(summary)

rhat_p = az.rhat(idata, var_names=["p"])["p"].to_numpy()
ess_bulk_p = az.ess(idata, var_names=["p"], method="bulk")["p"].to_numpy()
ess_tail_p = az.ess(idata, var_names=["p"], method="tail")["p"].to_numpy()
divergences = int(np.asarray(idata["sample_stats"].dataset["diverging"]).sum())

print(f"Divergences: {divergences}")
print(f"Max R-hat among hospital rates: {np.nanmax(rhat_p):.4f}")
print(f"Hospital rates with R-hat > 1.01: {int(np.sum(rhat_p > 1.01))}")
print(f"Minimum bulk ESS among hospital rates: {np.nanmin(ess_bulk_p):.0f}")
print(f"Minimum tail ESS among hospital rates: {np.nanmin(ess_tail_p):.0f}")

# Trace plots for mu, sigma, and the smallest hospital by volume.
order = np.argsort(analysis["discharges"].to_numpy())
small_idx = int(order[0])
fig, axes = plt.subplots(3, 2, figsize=(9.2, 7.4))
series = [
    (np.asarray(posterior["mu"]), "mu", "mu"),
    (np.asarray(posterior["sigma"]), "sigma", "sigma"),
    (np.asarray(posterior["p"])[:, :, small_idx], "rate, smallest volume", "Rate"),
]
for row, (values, title, ylabel) in enumerate(series):
    for chain in range(values.shape[0]):
        axes[row, 0].plot(values[chain], lw=0.7, alpha=0.85)
    axes[row, 0].set_title(f"Trace: {title}", loc="left")
    axes[row, 0].set_ylabel(ylabel)
    axes[row, 0].set_xlabel("Draw")
    axes[row, 1].hist(values.reshape(-1), bins=30, color=NAVY, alpha=0.85, density=True)
    axes[row, 1].set_title(f"Posterior: {title}", loc="left")
    axes[row, 1].set_xlabel(ylabel)
    axes[row, 1].set_ylabel("Density")
fig.suptitle("MCMC trace and posterior plots", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "mcmc_traces.png")
plt.show()

typical_rate = 1 / (1 + np.exp(-mu_draws))
print(f"Typical hospital rate: {typical_rate.mean():.3%} "
      f"(95% interval {np.quantile(typical_rate, 0.025):.3%} to {np.quantile(typical_rate, 0.975):.3%})")
print(f"Between-hospital SD on the logit scale: {sigma_draws.mean():.3f} "
      f"(95% interval {np.quantile(sigma_draws, 0.025):.3f} to {np.quantile(sigma_draws, 0.975):.3f})")
"""))

cells.append(md("""
## Posterior predictive checks

If the model is adequate, replicated datasets should look like the observed hospital rates. For each replicate, hospital rates are drawn from the posterior and readmission counts are drawn from the same observation rule used in the likelihood: hospitals with fewer than 200 discharges are retained only when the simulated count is at least 11.

The check compares the distribution of raw rates and the standard deviation of those rates. A model can match the average rate and still miss the spread.
"""))

cells.append(code("""
def simulate_rates(p_draws, discharges, n_rep=250, seed=SEED):
    local_rng = np.random.default_rng(seed)
    draw_idx = local_rng.choice(p_draws.shape[0], size=n_rep, replace=False)
    small = discharges < TRUNCATION_CUTOFF
    replicated = np.empty((n_rep, len(discharges)))
    for i, d in enumerate(draw_idx):
        y = local_rng.binomial(discharges, p_draws[d])
        need = small & (y < READMISSION_MIN)
        while np.any(need):
            y[need] = local_rng.binomial(discharges[need], p_draws[d, need])
            need = small & (y < READMISSION_MIN)
        replicated[i] = y / discharges
    return replicated

discharges = analysis["discharges"].to_numpy()
observed_rates = analysis["raw_rate"].to_numpy()
replicated = simulate_rates(p_draws, discharges)
obs_sd = observed_rates.std(ddof=1)
rep_sd = replicated.std(axis=1, ddof=1)
print(f"Observed mean of hospital raw rates: {observed_rates.mean():.3%}")
print(f"Mean replicated mean rate: {replicated.mean():.3%}")
print(f"Observed SD of hospital raw rates: {obs_sd:.4f}")
print(f"Mean replicated SD: {rep_sd.mean():.4f}")
print(f"Posterior predictive p-value for the SD: {np.mean(rep_sd >= obs_sd):.3f}")

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
bins = np.linspace(0.08, 0.42, 28)
axes[0].hist(observed_rates, bins=bins, density=True, color=NAVY, alpha=0.75, label="Observed raw rates")
dens = []
for row in replicated:
    hist, edges = np.histogram(row, bins=bins, density=True)
    dens.append(hist)
dens = np.asarray(dens)
centers = 0.5 * (edges[:-1] + edges[1:])
axes[0].plot(centers, dens.mean(axis=0), color=RUST, lw=1.8, label="Posterior predictive mean")
axes[0].fill_between(centers, np.quantile(dens, 0.05, axis=0), np.quantile(dens, 0.95, axis=0),
                     color=RUST, alpha=0.2, label="90% predictive band")
axes[0].set_xlabel("Hospital raw readmission rate")
axes[0].set_ylabel("Density")
axes[0].set_title("Rate distribution")
axes[0].legend(frameon=False, fontsize=8)
axes[1].hist(rep_sd, bins=24, color=TEAL, alpha=0.85)
axes[1].axvline(obs_sd, color=RUST, lw=1.8, label=f"Observed SD {obs_sd:.3f}")
axes[1].set_xlabel("SD of hospital raw rates")
axes[1].set_ylabel("Posterior predictive draws")
axes[1].set_title("Spread of hospital rates")
axes[1].legend(frameon=False)
fig.suptitle("Posterior predictive checks", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(FIG / "posterior_predictive.png")
plt.show()
"""))

cells.append(md("""
## Shrinkage

Partial pooling moves extreme raw rates toward the center. The movement is large when the discharge count is small and small when the discharge count is large. That is the intended behavior: a 45% raw rate based on 31 discharges is not treated as a stable estimate of a 45% underlying rate.
"""))

cells.append(code("""
estimates = analysis.copy()
estimates["post_mean"] = p_draws.mean(axis=0)
estimates["post_median"] = np.median(p_draws, axis=0)
estimates["eti_low"] = np.quantile(p_draws, 0.025, axis=0)
estimates["eti_high"] = np.quantile(p_draws, 0.975, axis=0)
estimates["prob_worse"] = (p_draws > national_rate).mean(axis=0)
estimates["prob_better"] = (p_draws < national_rate).mean(axis=0)
lo, hi = wilson_interval(estimates["readmissions"], estimates["discharges"])
estimates["wilson_low"] = lo
estimates["wilson_high"] = hi
estimates["raw_rank"] = estimates["raw_rate"].rank(ascending=False, method="min")
estimates["posterior_rank"] = estimates["post_mean"].rank(ascending=False, method="min")

low_volume = estimates["discharges"] < 100
high_volume = estimates["discharges"] >= 500
print("Median absolute shrinkage, discharges < 100:",
      float(np.median(np.abs(estimates.loc[low_volume, "raw_rate"] - estimates.loc[low_volume, "post_mean"]))))
print("Median absolute shrinkage, discharges >= 500:",
      float(np.median(np.abs(estimates.loc[high_volume, "raw_rate"] - estimates.loc[high_volume, "post_mean"]))))
print("Median 95% interval width, discharges < 100:",
      float(np.median(estimates.loc[low_volume, "eti_high"] - estimates.loc[low_volume, "eti_low"])))
print("Median 95% interval width, discharges >= 500:",
      float(np.median(estimates.loc[high_volume, "eti_high"] - estimates.loc[high_volume, "eti_low"])))

example = estimates.loc[estimates["discharges"] < 50].sort_values("raw_rate", ascending=False).head(5)
display(example[["Facility Name", "State", "discharges", "readmissions", "raw_rate", "post_mean", "eti_low", "eti_high", "prob_worse", "err"]])

fig, ax = plt.subplots(figsize=(8.4, 5.6))
sc = ax.scatter(estimates["raw_rate"], estimates["post_mean"],
                c=np.log10(estimates["discharges"]), cmap="viridis", s=18, alpha=0.75, linewidths=0)
ax.plot([0.10, 0.40], [0.10, 0.40], color=SLATE, lw=1, ls="--", label="No shrinkage")
ax.axhline(national_rate, color=TEAL, lw=1.1, label="Cohort rate")
ax.axvline(national_rate, color=TEAL, lw=1.1)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("log10 discharges")
ax.set_xlim(0.10, 0.40)
ax.set_ylim(0.10, 0.40)
ax.set_xlabel("Raw readmission rate")
ax.set_ylabel("Posterior mean readmission rate")
ax.set_title("Partial pooling pulls noisy hospital rates toward the center")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(FIG / "shrinkage.png")
plt.show()
"""))

cells.append(md("""
## Ranking with uncertainty

A point ranking hides the fact that many hospital intervals overlap. The caterpillar plot below ranks Massachusetts hospitals by posterior mean and shows a 95% equal-tailed credible interval for each hospital. Massachusetts is used because 50 hospitals can be read on one page. The same estimates for every hospital are written to `results/hospital_estimates.csv`.

Hospitals are colored only when the posterior probability of being above or below the cohort rate is at least 95%. Most intervals cross the cohort rate. For those hospitals, the data do not support a confident unadjusted classification.
"""))

cells.append(code("""
state = "MA"
sub = estimates.loc[estimates["State"] == state].sort_values("post_mean").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9.0, 10.2))
ypos = np.arange(len(sub))
ax.hlines(ypos, sub["eti_low"], sub["eti_high"], color=NAVY, lw=1.2)
colors = np.where(sub["prob_worse"] >= 0.95, RUST, np.where(sub["prob_worse"] <= 0.05, TEAL, NAVY))
ax.scatter(sub["post_mean"], ypos, c=colors, s=22, zorder=3)
ax.axvline(national_rate, color=SLATE, lw=1.2, ls="--", label=f"Cohort rate {national_rate:.1%}")
labels = []
for name in sub["Facility Name"]:
    pretty = str(name).title()
    labels.append(pretty if len(pretty) <= 38 else pretty[:36] + "...")
ax.set_yticks(ypos)
ax.set_yticklabels(labels, fontsize=7.5)
ax.set_xlabel("Posterior mean readmission rate")
ax.set_title("Heart-failure readmission rates in Massachusetts, with 95% credible intervals")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "caterpillar_ma.png")
plt.show()

print("Massachusetts hospitals:", len(sub))
print("P(rate > cohort rate) >= 0.95:", int((sub["prob_worse"] >= 0.95).sum()))
print("P(rate > cohort rate) <= 0.05:", int((sub["prob_worse"] <= 0.05).sum()))
display(sub.loc[sub["prob_worse"] >= 0.95, ["Facility Name", "discharges", "raw_rate", "post_mean", "eti_low", "eti_high", "prob_worse", "err"]])
"""))

cells.append(md("""
## Probability that each hospital is worse than the cohort rate

For a quality team, the useful hospital-level statement is a probability, not a rank. The histogram shows the posterior probability that each hospital's unadjusted rate exceeds the cohort rate. Hospitals piled up near 0.5 cannot be separated from the national experience with these counts alone.

A raw rate above the cohort rate is common. A posterior probability of at least 95% is much less common, because the probability accounts for volume and for the reporting rule.
"""))

cells.append(code("""
fig, ax = plt.subplots(figsize=(8.2, 5.0))
ax.hist(estimates["prob_worse"], bins=20, color=NAVY, alpha=0.88)
ax.axvline(0.95, color=RUST, lw=1.4, ls="--", label="95% probability")
ax.axvline(0.05, color=TEAL, lw=1.4, ls="--", label="5% probability")
ax.set_xlabel("Posterior probability that the hospital rate exceeds the cohort rate")
ax.set_ylabel("Hospitals")
ax.set_title("Most hospitals cannot be classified confidently from unadjusted rates alone")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "prob_worse_than_national.png")
plt.show()

n_worse = int((estimates["prob_worse"] >= 0.95).sum())
n_better = int((estimates["prob_worse"] <= 0.05).sum())
n_uncertain = int(((estimates["prob_worse"] > 0.05) & (estimates["prob_worse"] < 0.95)).sum())
print(f"Hospitals with raw rate above the cohort rate: {int((estimates['raw_rate'] > national_rate).sum())}")
print(f"P(worse than cohort) >= 0.95: {n_worse}")
print(f"P(worse than cohort) <= 0.05: {n_better}")
print(f"Neither threshold met: {n_uncertain}")
print(f"Spearman correlation, raw rate vs posterior mean: {spearmanr(estimates['raw_rate'], estimates['post_mean']).statistic:.3f}")
print(f"Spearman correlation, posterior mean vs CMS ERR: {spearmanr(estimates['post_mean'], estimates['err']).statistic:.3f}")
print(f"Spearman correlation, raw rate vs CMS ERR: {spearmanr(estimates['raw_rate'], estimates['err']).statistic:.3f}")

review = estimates.loc[estimates["prob_worse"] >= 0.95].sort_values(["prob_worse", "post_mean"], ascending=False)
print("Among hospitals with P(worse) >= 0.95, share with CMS ERR > 1:",
      float((review["err"] > 1).mean()))
display(review[["Facility Name", "State", "discharges", "raw_rate", "post_mean", "eti_low", "eti_high", "prob_worse", "err"]].head(10))

estimates_out = estimates[[
    "Facility ID", "Facility Name", "State", "discharges", "readmissions", "raw_rate",
    "wilson_low", "wilson_high", "post_mean", "post_median", "eti_low", "eti_high",
    "prob_worse", "prob_better", "err", "predicted_rate", "expected_rate", "partial_period",
    "raw_rank", "posterior_rank",
]].sort_values("prob_worse", ascending=False)
estimates_out.to_csv(RES / "hospital_estimates.csv", index=False)
print("Wrote", RES / "hospital_estimates.csv")
"""))

cells.append(md("""
## Checks on the reporting rule and the prior

Two comparisons matter for the quality team.

1. If the CMS reporting rule is ignored, small hospitals look worse than they should, because the published file has already dropped small hospitals with fewer than 11 readmissions.
2. If the prior on between-hospital variation is loosened, the hospital estimates should barely move if the data, rather than the prior, are driving the result.
"""))

cells.append(code("""
print("Fitting the untruncated comparison model...")
naive_idata = sample(build_model(analysis, truncation=False), SEED + 1)
naive_p = np.asarray(naive_idata["posterior"].dataset["p"]).reshape(-1, len(analysis)).mean(axis=0)

print("Fitting the prior-sensitivity model...")
sens_idata = sample(build_model(analysis, sigma_prior=1.0, truncation=True), SEED + 2)
sens_p = np.asarray(sens_idata["posterior"].dataset["p"]).reshape(-1, len(analysis))
sens_sigma = np.asarray(sens_idata["posterior"].dataset["sigma"]).reshape(-1)

small80 = estimates["discharges"] < 80
print(f"Median raw rate, discharges < 80: {estimates.loc[small80, 'raw_rate'].median():.3%}")
print(f"Median posterior mean with the reporting rule, discharges < 80: {estimates.loc[small80, 'post_mean'].median():.3%}")
print(f"Median posterior mean ignoring the reporting rule, discharges < 80: {np.median(naive_p[small80.to_numpy()]):.3%}")
print(f"Correlation of hospital posterior means, primary vs untruncated: {np.corrcoef(estimates['post_mean'], naive_p)[0, 1]:.3f}")
print(f"Sensitivity sigma mean: {sens_sigma.mean():.3f}")
print(f"Correlation of hospital posterior means, primary vs wider sigma prior: {np.corrcoef(estimates['post_mean'], sens_p.mean(axis=0))[0, 1]:.3f}")
print(f"Sensitivity count with P(worse) >= 0.95: {int(((sens_p > national_rate).mean(axis=0) >= 0.95).sum())}")
print(f"Primary divergences: {divergences}")
print(f"Untruncated divergences: {int(np.asarray(naive_idata['sample_stats'].dataset['diverging']).sum())}")
print(f"Sensitivity divergences: {int(np.asarray(sens_idata['sample_stats'].dataset['diverging']).sum())}")
"""))

cells.append(md("""
## What a quality team should take from this

Raw heart-failure readmission rates are a noisy screen, and for small hospitals they are also distorted by CMS suppression of counts below 11. In this extract, every published hospital with fewer than 50 discharges has a raw rate above the cohort rate. That pattern is what the reporting floor produces.

The hierarchical model shrinks those extreme raw rates and returns a probability for each hospital. Most hospitals cannot be classified as clearly above or below the cohort rate. A short review list is still possible: hospitals with a high posterior probability of an elevated unadjusted rate, especially when the CMS excess readmission ratio is also above 1.

These unadjusted probabilities are not payment determinations and not risk-adjusted quality scores. Case mix, transfer patterns, and the CMS hierarchical risk model can move a hospital's ERR away from its raw rate. The right operational use is triage: do not open a review solely because a small hospital sits at the top of a raw-rate list, and do not ignore a large hospital whose interval sits entirely above the cohort rate.

## Limitations

- The model uses unadjusted counts. It does not replace the CMS excess readmission ratio.
- Counts are Medicare fee-for-service heart-failure discharges in the published FY 2026 file.
- Hospitals with suppressed readmission counts are excluded from the count model. CMS still publishes an ERR for many of those hospitals.
- The binomial likelihood treats discharges as independent. The posterior predictive check of the rate distribution is close, and the observed spread of raw rates is slightly wider than the model predicts.
- Seventy hospitals have footnote 29, a partial performance period.
- Footnote and suppression rules mean the analysis sample is not every hospital that treated heart-failure patients.
- One condition and one measurement window cannot support a claim about overall hospital quality.

## Reproduction

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_analysis.py
```

Or execute this notebook from top to bottom. On Kaggle, enable internet and run all cells. No Kaggle dataset is required. An older community extract, `jvstinjtvy/cms-hrrp`, covers an earlier measurement period and should not be mixed with these results.
"""))

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"Wrote {OUT}")


if __name__ == "__main__":
    # The write happens at import/run time above.
    pass
