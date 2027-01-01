# Bayesian hierarchical model of hospital readmissions

A health-system quality team is often handed a league table of raw 30-day readmission rates and asked which hospitals are worse than the national rate. For heart failure, that table is a weak decision tool. Small hospitals swing several percentage points when a handful of patients are readmitted, and the public CMS file does not publish a readmission count below 11. This project estimates each hospital's unadjusted heart-failure readmission rate with a Bayesian hierarchical binomial model, reports uncertainty, and separates a noisy raw ranking from hospitals whose rates are credibly above the cohort rate.

## Dataset

Centers for Medicare & Medicaid Services, Hospital Readmissions Reduction Program, Provider Data Catalog dataset [`9n3s-kdb3`](https://data.cms.gov/provider-data/dataset/9n3s-kdb3). The FY 2026 hospital file covers discharges from July 1, 2021 through June 30, 2024. The analysis uses the heart-failure measure `READM-30-HF-HRRP`.

The file contains 3,055 heart-failure rows. CMS publishes both discharge and readmission counts for 2,316 hospitals. Another 305 hospitals have a readmission count marked "Too Few to Report," and 434 rows have no measure result. The count model uses the 2,316 hospitals with published counts: 858,817 discharges and 169,065 readmissions. The cohort raw rate is 19.7%.

CMS data are a U.S. government public-domain work. A snapshot is stored in `data/hrrp_hospital.csv`. The notebook downloads the current file from the CMS metastore API.

## Methods

The raw rate is treated as a binomial proportion. A funnel plot compares each hospital with binomial control limits around the cohort rate and marks the CMS reporting floor of 11 readmissions.

The estimation model is a hierarchical logistic-normal binomial model, the partial-pooling counterpart of a beta-binomial model:

- each hospital has its own readmission probability
- hospital log-odds are drawn from a common normal distribution
- hospitals with fewer than 200 discharges use a binomial likelihood truncated at 11 readmissions, matching the CMS publication rule
- larger hospitals use an ordinary binomial likelihood, because the chance of fewer than 11 readmissions is negligible at plausible rates

Priors were set before inspecting hospital-level results: the typical hospital log-odds are centered at a 20% rate, and the between-hospital standard deviation has a HalfNormal(0.30) prior. The prior predictive 5th to 95th percentile of hospital rates is 9.3% to 38.2%.

Sampling used NUTS with 4 chains, 1,000 tuning draws, and 1,000 retained draws. Checks include prior predictive simulation, R-hat, effective sample size, trace plots, posterior predictive checks, a comparison that ignores the reporting rule, and a wider prior on between-hospital variation.

These estimates are unadjusted. The CMS excess readmission ratio remains the risk-adjusted measure.

## Results

Raw rates are much more dispersed at small hospitals. The standard deviation of raw rates is 0.055 among 319 hospitals with fewer than 100 discharges and 0.026 among 560 hospitals with at least 500 discharges. All 40 hospitals with fewer than 50 published discharges have a raw rate above the 19.7% cohort rate; the lowest of those rates is 22.4%. That floor is what the suppression rule produces.

![Funnel plot of raw heart-failure readmission rates](figures/raw_rate_funnel.png)

The fitted model has 0 divergent transitions. The largest R-hat among hospital rates is 1.009, and the minimum bulk effective sample size is 7,095. The typical hospital rate is 19.5% (95% interval 19.4% to 19.7%). The between-hospital standard deviation on the logit scale is 0.153 (95% interval 0.144 to 0.162).

Partial pooling moves small-hospital rates much more than large-hospital rates. Median absolute shrinkage is 3.0 percentage points for hospitals with fewer than 100 discharges and 0.4 percentage points for hospitals with at least 500 discharges. Claiborne Medical Center, with 14 readmissions among 31 discharges, has a raw rate of 45.2% and a posterior mean of 20.5% (95% interval 16.0% to 25.7%).

![Shrinkage of raw rates toward the posterior mean](figures/shrinkage.png)

A raw rate above the cohort rate is common: 1,152 of 2,316 hospitals. After accounting for volume and the reporting rule, 139 hospitals have at least a 95% posterior probability of an unadjusted rate above the cohort rate, 160 have at most a 5% probability, and 2,017 meet neither threshold. Every hospital in the 95% group also has a CMS excess readmission ratio above 1. The Spearman correlation between the posterior mean and the CMS ratio is 0.917.

![Posterior probability that each hospital exceeds the cohort rate](figures/prob_worse_than_national.png)

In Massachusetts, 3 of 50 hospitals have at least a 95% probability of an unadjusted rate above the cohort rate: Winchester Hospital, Milford Regional Medical Center, and Good Samaritan Medical Center. Newton-Wellesley Hospital is the only Massachusetts hospital with at most a 5% probability. Most Massachusetts intervals cross the cohort rate.

![Massachusetts caterpillar plot with 95% credible intervals](figures/caterpillar_ma.png)

Ignoring the reporting rule raises the median posterior mean for hospitals with fewer than 80 discharges from 19.5% to 20.4%, against a median raw rate of 23.1%. Widening the prior on between-hospital variation leaves hospital posterior means essentially unchanged (correlation 1.000) and changes the 95% review count from 139 to 142.

The posterior predictive check matches the center of the raw-rate distribution. The observed standard deviation of hospital raw rates is 0.0398, compared with a mean replicated standard deviation of 0.0379. The model slightly understates the spread of raw rates.

## Limitations

- The model uses unadjusted counts. Case mix can make a high raw rate different from a high CMS excess readmission ratio.
- Hospitals with suppressed readmission counts are outside the count model. CMS still publishes a risk-adjusted ratio for many of those hospitals.
- The counts are Medicare fee-for-service heart-failure discharges in one measurement window.
- The binomial likelihood treats discharges as independent.
- Seventy hospitals have footnote 29, a partial performance period.
- One condition cannot support a claim about overall hospital quality.
- A probability above 95% is a triage flag for review, not a payment determination.

## Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_analysis.py
```

The executed notebook is `notebooks/analysis.ipynb`. It installs missing packages, downloads the CMS file, and runs from top to bottom. On Kaggle, enable internet and run all cells. No Kaggle dataset is required. The community dataset `jvstinjtvy/cms-hrrp` is an older extract and should not be mixed with these results. Kernel metadata is in `kaggle/kernel-metadata.json`; replace `KAGGLE_USERNAME` before uploading.

Hospital-level posterior estimates are in `results/hospital_estimates.csv`.

## Skills demonstrated

- Hierarchical Bayesian modeling of hospital rates with partial pooling
- Prior specification and prior predictive checks
- MCMC diagnostics: R-hat, effective sample size, trace plots, divergences
- Posterior predictive checks and sensitivity analysis
- Handling CMS small-cell suppression in a binomial likelihood
- Communicating uncertainty to a quality team with funnel, shrinkage, and caterpillar plots
- Reproducible analysis on a public CMS file, in a notebook that can run on Kaggle
