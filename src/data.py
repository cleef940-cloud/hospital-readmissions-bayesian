"""Download and prepare CMS Hospital Readmissions Reduction Program data."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_ID = "9n3s-kdb3"
METASTORE_URL = (
    "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items/"
    f"{DATASET_ID}?show-reference-ids=false"
)
# Snapshot URL used for the committed FY 2026 file. The metastore lookup is preferred
# because CMS replaces the hashed path when the file is refreshed.
FALLBACK_CSV_URL = (
    "https://data.cms.gov/provider-data/sites/default/files/resources/"
    "a171bc36c488d3e0dc33ec63abb469a6_1770163617/"
    "FY_2026_Hospital_Readmissions_Reduction_Program_Hospital.csv"
)
DATASET_PAGE = f"https://data.cms.gov/provider-data/dataset/{DATASET_ID}"
HF_MEASURE = "READM-30-HF-HRRP"
SUPPRESSED_TOKENS = {"", "N/A", "Too Few to Report", "Not Available", "Not Applicable"}

# CMS publishes Number of Readmissions only when the count is at least 11.
READMISSION_REPORTING_MIN = 11
# Below this discharge count, P(readmissions < 11) is not negligible for plausible
# heart-failure rates, so the likelihood must condition on the reporting rule.
TRUNCATION_DISCHARGE_CUTOFF = 200


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_download_url(timeout: int = 60) -> str:
    """Return the current HRRP CSV URL from the CMS Provider Data metastore."""
    with urllib.request.urlopen(METASTORE_URL, timeout=timeout) as response:
        meta = json.loads(response.read().decode("utf-8"))
    for dist in meta.get("distribution", []):
        url = dist.get("downloadURL") or (dist.get("data") or {}).get("downloadURL")
        if url:
            return url
    return FALLBACK_CSV_URL


def download_hrrp_csv(dest: Path | None = None, timeout: int = 120) -> Path:
    """Download the current HRRP hospital file and return the local path."""
    dest = Path(dest) if dest is not None else project_root() / "data" / "hrrp_hospital.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        url = resolve_download_url(timeout=timeout)
    except Exception:
        url = FALLBACK_CSV_URL
    urllib.request.urlretrieve(url, dest)
    return dest


def load_hrrp_csv(path: Path | str) -> pd.DataFrame:
    # keep_default_na=False preserves the CMS token "N/A" instead of turning it into NaN.
    df = pd.read_csv(path, dtype={"Facility ID": str, "Footnote": str}, keep_default_na=False)
    df["Facility ID"] = df["Facility ID"].str.zfill(6)
    return df


def _to_numeric(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    cleaned = cleaned.mask(cleaned.isin(SUPPRESSED_TOKENS))
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_heart_failure(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Filter to heart failure and return analysis rows plus a cohort accounting."""
    hf = df.loc[df["Measure Name"] == HF_MEASURE].copy()
    hf["discharges"] = _to_numeric(hf["Number of Discharges"])
    hf["readmissions"] = _to_numeric(hf["Number of Readmissions"])
    hf["err"] = _to_numeric(hf["Excess Readmission Ratio"])
    hf["predicted_rate"] = _to_numeric(hf["Predicted Readmission Rate"]) / 100.0
    hf["expected_rate"] = _to_numeric(hf["Expected Readmission Rate"]) / 100.0
    hf["footnote"] = (
        hf["Footnote"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    )
    hf.loc[hf["footnote"].isin({"", "nan", "None"}), "footnote"] = ""

    n_measure_rows = len(hf)
    n_too_few_readmissions = int((hf["Number of Readmissions"] == "Too Few to Report").sum())
    n_not_available = int((hf["Number of Readmissions"] == "N/A").sum())

    analysis = hf.dropna(subset=["discharges", "readmissions"]).copy()
    analysis["discharges"] = analysis["discharges"].astype(int)
    analysis["readmissions"] = analysis["readmissions"].astype(int)
    if (analysis["readmissions"] > analysis["discharges"]).any():
        raise ValueError("Readmissions exceed discharges for at least one hospital.")
    if (analysis["readmissions"] < READMISSION_REPORTING_MIN).any():
        raise ValueError("Found a published readmission count below the CMS reporting minimum.")

    analysis["raw_rate"] = analysis["readmissions"] / analysis["discharges"]
    analysis["partial_period"] = analysis["footnote"].eq("29")
    analysis = analysis.sort_values(["State", "Facility ID"]).reset_index(drop=True)

    accounting = {
        "hf_rows": n_measure_rows,
        "analysis_hospitals": int(len(analysis)),
        "suppressed_readmissions_too_few": n_too_few_readmissions,
        "readmissions_not_available": n_not_available,
        "partial_period_hospitals": int(analysis["partial_period"].sum()),
        "start_date": str(hf["Start Date"].dropna().iloc[0]),
        "end_date": str(hf["End Date"].dropna().iloc[0]),
        "states": int(analysis["State"].nunique()),
        "total_discharges": int(analysis["discharges"].sum()),
        "total_readmissions": int(analysis["readmissions"].sum()),
        "national_raw_rate": float(analysis["readmissions"].sum() / analysis["discharges"].sum()),
        "min_discharges": int(analysis["discharges"].min()),
        "median_discharges": float(analysis["discharges"].median()),
        "max_discharges": int(analysis["discharges"].max()),
        "hospitals_below_truncation_cutoff": int(
            (analysis["discharges"] < TRUNCATION_DISCHARGE_CUTOFF).sum()
        ),
    }
    return analysis, accounting


def wilson_interval(y: np.ndarray, n: np.ndarray, z: float = 1.959963984540054) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion."""
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    phat = y / n
    denom = 1.0 + z**2 / n
    center = (phat + z**2 / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1.0 - phat) / n + z**2 / (4.0 * n**2))
    return center - half, center + half
