# Project 1 — Customer Segmentation Based on Online Retail Transaction Data

## Research question

Can customers be grouped into interpretable segments based on their purchasing behaviour, and what business actions could be associated with these segments?

## Dataset

- **Source:** UCI Machine Learning Repository, Online Retail, Dataset 352
- **Official page:** https://archive.ics.uci.edu/dataset/352/online+retail
- **DOI:** https://doi.org/10.24432/C5BW33
- **Original file:** `Online Retail.xlsx`
- **Original size:** approximately 22.6 MB
- **Coverage:** 1 December 2010 – 9 December 2011
- **Original records:** 541,909
- **License:** CC BY 4.0 (attribute the source and indicate changes)

Dataset citation:
Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

## Project workflow

1. Data acquisition and provenance
2. Initial data-quality audit
3. Exploratory data analysis
4. Transaction cleaning with documented rules
5. Customer-level RFM feature engineering
6. Feature transformation and scaling
7. Clustering with K-Means and selected comparison methods
8. Cluster validation (including Silhouette and Calinski–Harabasz where appropriate)
9. Cluster profiling and business interpretation
10. Limitations and reproducibility

## Important analytical decisions

The original workbook must remain unchanged in `data/raw/`. The project creates separate derived datasets.

- Invoice numbers beginning with `C` indicate cancellations according to UCI.
- Missing `CustomerID` values cannot be assigned to an individual customer and will be excluded from customer-level segmentation, but counted and reported in the audit.
- Returns/negative quantities and non-positive prices will be investigated and flagged before defining the main analytical sample.
- Duplicate rows will be measured before deciding whether to remove exact duplicates.
- No outlier rule will be applied silently. Skewed RFM variables will be inspected and transformations justified.
- RFM definitions, observation date, and treatment of cancelled invoices will be stated explicitly.

## Setup (Windows PowerShell)

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r Project_1_Clustering/requirements.txt
python Project_1_Clustering/src/download_data.py
jupyter lab
```

Open `Project_1_Clustering/notebooks/01_data_exploration.ipynb`.

If PowerShell blocks activation, run the commands below instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r Project_1_Clustering/requirements.txt
.\.venv\Scripts\python.exe Project_1_Clustering/src/download_data.py
```

## Directory structure

```text
Project_1_Clustering/
├── data/
│   ├── raw/                 # original workbook; not committed
│   └── processed/           # derived data; not committed
├── notebooks/
│   └── 01_data_exploration.ipynb
├── reports/
│   └── figures/
├── src/
│   ├── download_data.py
│   └── data_audit.py
├── requirements.txt
└── README.md
```

## Current status

Stage 1 scaffold is prepared. No dataset-derived statistics are claimed until the original workbook is downloaded and the notebook is run.
