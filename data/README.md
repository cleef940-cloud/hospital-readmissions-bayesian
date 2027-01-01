# Data

This folder holds a snapshot of the CMS Hospital Readmissions Reduction Program hospital file used in the analysis.

- Source: Centers for Medicare & Medicaid Services, Provider Data Catalog
- Dataset: Hospital Readmissions Reduction Program
- Identifier: `9n3s-kdb3`
- Page: https://data.cms.gov/provider-data/dataset/9n3s-kdb3
- File in this snapshot: FY 2026 hospital file
- Measurement period: July 1, 2021 through June 30, 2024
- License: U.S. government work, public domain. Attribute CMS as the source. Do not imply CMS endorsement.

The analysis notebook downloads the current file from the CMS metastore API. If that download fails, it falls back to `data/hrrp_hospital.csv`.

Refresh the snapshot with:

```bash
python scripts/download_data.py
```
