# Data Monitoring with Evidently AI

This lab uses [Evidently](https://www.evidentlyai.com/) to monitor a deployed model.
Every month, the new data is compared with the data the model was built on: has the
data drifted, and is the model still good enough? Each month ends in a decision
(**ok**, **drift warning** or **retrain**), and a second run shows what happens when
the model is retrained every time the monitor says so.

The model predicts whether the electricity price in New South Wales (Australia) will
go **up** compared with its average over the last 24 hours.

> **Lab Assignment 5 submission.** Adapted from
> [Data_Labs/Data_Monitoring/Evidently_AI](https://github.com/raminmohammadi/MLOps/tree/main/Labs/Data_Labs/Data_Monitoring/Evidently_AI)
> in the [raminmohammadi/MLOps](https://github.com/raminmohammadi/MLOps) course
> repository. The steps are the same (load data, split it into reference and current
> data, define a `DataDefinition`, wrap both parts in Evidently `Dataset`s, run a
> `Report` with `DataDriftPreset`, look at the result), and the dataset, the way the
> data is split, the model and what is done with the results are new. See
> [My Modifications](#my-modifications).

---

## Dataset

The **Elec2** electricity market dataset ([OpenML 151](https://www.openml.org/d/151)),
collected from the Australian New South Wales Electricity Market. It is not used in any
of the course labs.

- 45,312 rows, one every 30 minutes, from 7 May 1996 to 6 December 1998.
- 7 inputs, all numeric and scaled to 0 to 1 by the dataset's authors:
  - `day`: day of the week (1 = Monday)
  - `period`: time of day (48 half-hour slots)
  - `nswprice`, `nswdemand`: electricity price and demand in New South Wales
  - `vicprice`, `vicdemand`: price and demand in the neighbouring state of Victoria
  - `transfer`: electricity transferred between the two states
- Target `up`: 1 if the NSW price is above its average over the last 24 hours (42.5% of
  rows), 0 if below.
- The file stores the date as a number between 0 and 1. The rows are in time order, so
  `src/prepare_data.py` rebuilds the real date and time from the row number (row 0 is
  7 May 1996, 00:00, a Tuesday; the `day` column agrees).
- **Victoria's columns were not recorded before 5 May 1997**; the dataset fills them
  with a constant. The lab only uses data from that date on, and a test checks it.

The data, with the rebuilt timestamps, is in `data/electricity.csv`.

| Part | Dates | Rows | Used for |
|---|---|---|---|
| Training | 5 May 1997 to 13 Nov 1997 | 9,254 | trains the model |
| Reference | 13 Nov 1997 to 31 Dec 1997 | 2,314 | what "normal" looks like: every month is compared with it |
| Current | each month of 1998 | 288 to 1,488 per month | the data that "arrives" after deployment |

Source: Harries, M. (1999). Splice-2 comparative evaluation: Electricity pricing.
Technical report, University of New South Wales. Distributed on OpenML (dataset 151).

---

## My Modifications

The original notebook loads the Adult census data, creates a "production" set by
taking three education levels out of it, runs `DataDriftPreset`, and displays the
report. In this version:

- **Real drift over time instead of a filter:** the original split by education
  level, which makes the education column drift on purpose. Here the split is by
  time, like a real deployment: the model is built on 1997 and checked on each month
  of 1998.
- **A model to monitor:** a `HistGradientBoostingClassifier` is trained on the
  training part (ROC-AUC 0.80 on the reference data), and its predictions are added
  to the data so Evidently can also check model quality.
- **Schema with the target and prediction:** `BinaryClassification(target='up',
  prediction_probas='prediction')` instead of listing the target as an ordinary
  column, as the original did with `class`.
- **More than data drift:** the report also has `RocAuc` with a test (must stay at or
  above 0.75), `Accuracy`, `F1Score`, and `DataSummaryPreset` (imported but never
  used in the original).
- **Monthly decisions:** `src/monitor.py` runs the report for every month and turns
  it into **retrain** (ROC-AUC below 0.75), **drift warning** (model fine but at least
  half the columns drifted) or **ok**.
- **Acting on the alerts:** a second run retrains the model whenever a month says
  **retrain**, and compares it with the model that is never retrained.
- **Correct reading of Evidently's drift scores:** Evidently uses the Wasserstein
  distance for columns with more than 1,000 rows (drift when the distance is at least
  0.1) and the K-S test for smaller samples (drift when the p-value is below 0.05). The
  per-column results are read with the right direction for each, and a test checks
  that they add up to Evidently's own share of drifted columns.
- **Reports saved instead of shown inline:** each month can be saved as an HTML
  report (`reports/1998-01_example.html` is included), and the results go to CSV and
  JSON files.
- **No cloud account or token:** the original notebook creates an Evidently Cloud
  workspace with an access token written in the code but never uses it. This version
  runs entirely locally.
- **Scripts, tests and automation:** `src/` scripts for preparing the data, training
  and monitoring, pytest tests, a Dockerfile, and a GitHub Actions workflow that runs
  the tests, runs the monitoring every month (and on every push), keeps the HTML
  reports as a downloadable artifact, and builds the Docker image.
- **Pinned versions:** `evidently==0.7.23` with `pandas==2.3.3`. Evidently 0.7 does
  not work with pandas 3 yet (it imports a function pandas 3 removed).

---

## How It Works

### The notebook, step by step

`Lab1_drift_monitoring.ipynb` follows the same order as the original notebook:

| Step | Original | This version |
|---|---|---|
| 1. Install | `pip install evidently==0.7.0` | `pip install -r requirements.txt` (`evidently==0.7.23`, pandas 2) |
| 2. Load data | `fetch_openml('adult')` | `data/electricity.csv`, from 5 May 1997 |
| 3. Reference and current data | Drop three education levels / keep only them | Reference = end of 1997, current = each month of 1998 |
| 4. Model | none | Gradient boosting trained on May to Nov 1997, predictions added |
| 5. Schema | `DataDefinition` with numeric and categorical columns, target listed as a column | `DataDefinition` with 7 numeric columns plus `BinaryClassification` for the target and prediction |
| 6. Datasets | `Dataset.from_pandas` for both parts | same |
| 7. Report | `Report([DataDriftPreset()])` | `DataDriftPreset`, `RocAuc` with a test, `Accuracy`, `F1Score`, `DataSummaryPreset` |
| 8. Result | Snapshot shown in the notebook | Per-column drift and test results printed, HTML report saved |
| 9. Every month | none | `monitor.run()` table for all 12 months of 1998 |
| 10. Act on it | none | Retraining when a month says **retrain**, compared with never retraining |

### The monthly check (`src/monitor.py`)

For each month of 1998, `check_month` runs one Evidently report comparing that month
with the reference data and returns one row:

| Field | Meaning |
|---|---|
| `drifted_columns`, `drift_share`, `drifted` | How many of the 7 inputs drifted, as a share, and which ones |
| `roc_auc`, `accuracy`, `f1` | Model quality on that month, using the true answers |
| `up_rate` | Share of half-hours where the price went up |
| `decision` | `retrain` if ROC-AUC < 0.75, else `drift warning` if drift share ≥ 0.5, else `ok` |

Model quality is checked first, because drift alone does not mean the model got worse
(see the results).

With `retrain=True`, a **retrain** month triggers a new model trained on all data
from 5 May 1997 to the end of that month. The newest 10% of that data becomes the new
reference, and the new model is used from the next month on.

### GitHub Actions (`.github/workflows/monitoring.yml`)

| Job | What it does |
|---|---|
| `tests` | Installs `requirements-dev.txt` and runs pytest |
| `monitor` | Runs `python src/monitor.py --html`, shows both monthly tables on the run page, and uploads `reports/` (12 HTML reports, CSV and JSON) as the `evidently-reports` artifact |
| `docker` | Builds the image and runs the monitoring inside it |

It runs on every push and pull request, on the 1st of every month (`cron: '0 6 1 * *'`),
and from **Run workflow** in the Actions tab.

---

## Results

The model scores **ROC-AUC 0.801** on the reference data (end of 1997).

### Model built on 1997, never retrained

| Month (1998) | Drifted columns (of 7) | Which | ROC-AUC | Decision |
|---|---|---|---|---|
| Jan | 2 | nswprice, transfer | **0.675** | retrain |
| Feb | 4 | nswdemand, nswprice, transfer, vicdemand | **0.732** | retrain |
| Mar | 4 | same | 0.773 | drift warning |
| Apr | 4 | same | **0.734** | retrain |
| May | 4 | same | **0.714** | retrain |
| Jun | 4 | same | **0.746** | retrain |
| Jul | 5 | + vicprice | 0.867 | drift warning |
| Aug | 5 | same | 0.901 | drift warning |
| Sep | 5 | same | 0.935 | drift warning |
| Oct | 4 | nswdemand, nswprice, transfer, vicdemand | 0.919 | drift warning |
| Nov | 4 | same | 0.870 | drift warning |
| Dec (1st to 6th) | 6 | + day, vicprice | 0.944 | drift warning |

### Retraining whenever a month says retrain

| Month (1998) | Model | ROC-AUC never retrained | ROC-AUC with retraining |
|---|---|---|---|
| Jan | v1 | 0.675 | 0.675 (retrain) |
| Feb | v2 | 0.732 | **0.796** |
| Mar | v2 | 0.773 | **0.816** |
| Apr | v2 | 0.734 | 0.723 (retrain) |
| May | v3 | 0.714 | 0.742 (retrain) |
| Jun | v4 | 0.746 | **0.778** |
| Jul | v4 | 0.867 | 0.828 |
| Aug | v4 | 0.901 | 0.882 |
| Sep | v4 | 0.935 | 0.940 |
| Oct | v4 | 0.919 | 0.915 |
| Nov | v4 | 0.870 | 0.880 |
| Dec | v4 | 0.944 | 0.917 |
| **Months below 0.75** | | **5** | **3** |
| **Mean ROC-AUC** | | 0.817 | 0.824 |

What this shows:

- **The monitor caught the drop straight away.** In January the price and the power
  transfer between the states drifted, and ROC-AUC fell from 0.80 to 0.675.
- **Retraining on the alerts fixed most of the first half of 1998:** Feb, Mar and Jun
  went from below or near 0.75 to 0.78 to 0.82, and months below 0.75 went from 5 to 3.
  April and May stayed low even after retraining; that autumn (in Australia) was
  unusual, with the price going up in only 32% of May's half-hours, the lowest of the year.
- **Drift is not the same as a worse model.** From July, four to six of the seven
  columns drift every month, yet the model scores 0.87 to 0.94, better than on the
  reference data. A monitor that retrained on every drift alert would retrain every
  month for nothing. That is why the decision looks at model quality first and treats
  drift alone as a warning.
- **Retraining is not free.** In the second half of the year the retrained model is a
  little worse in some months (Jul 0.867 to 0.828): it learned from April and May data
  that no longer applied.
- **December's drift in `day`** comes from the month having only 6 days of data
  (288 rows), so its days of the week look different from a full month. With under
  1,000 rows Evidently also switches from the Wasserstein distance to the K-S test.

The full January report, opened in a browser: `reports/1998-01_example.html`. The
reports for every month are in the `evidently-reports` artifact of each GitHub Actions
run.

---

## Project Structure

```
.
├── Lab1_drift_monitoring.ipynb   # the lab, step by step, with outputs
├── data/electricity.csv          # Elec2 with rebuilt timestamps
├── model/
│   ├── model.joblib              # model trained on May to Nov 1997
│   └── model_info.json           # periods, row counts, reference ROC-AUC
├── reports/
│   ├── 1998-01_example.html      # Evidently report for January 1998
│   ├── monitoring_static_model.csv
│   ├── monitoring_with_retraining.csv
│   └── summary.json
├── src/
│   ├── data.py                   # columns, loading, reference split, monthly batches
│   ├── prepare_data.py           # download from OpenML and rebuild timestamps
│   ├── train.py                  # train and save the model
│   └── monitor.py                # monthly Evidently reports, decisions, retraining
├── tests/
│   ├── test_data.py              # timestamps, Victoria data, splits, months
│   └── test_monitor.py           # drift reading, decisions, monthly runs
├── Dockerfile
├── requirements.txt              # pinned packages
├── requirements-dev.txt          # + pytest, nbconvert, ipykernel
├── pytest.ini
└── .github/workflows/monitoring.yml
```

---

## How to Run

### Prerequisites

- Python 3.11 and Git
- Docker (optional)

### Step 1: Get the code and install

```sh
git clone https://github.com/PavanchytanyaD/mlops-evidently-drift-monitoring-lab.git
cd mlops-evidently-drift-monitoring-lab
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Step 2: Run the notebook

```sh
jupyter notebook Lab1_drift_monitoring.ipynb
```

Run all cells. Step 6 saves `reports/1998-01_example.html`; open it in a browser to see
Evidently's interactive report (drift per column with distributions, ROC curve, data
summary).

### Step 3: Or run the scripts

```sh
python src/train.py              # trains the model, writes model/model.joblib and model_info.json
python src/monitor.py            # checks every month of 1998, both runs, prints the tables
python src/monitor.py --html     # same, plus one HTML report per month in reports/html/
```

`src/monitor.py` writes `reports/monitoring_static_model.csv`,
`reports/monitoring_with_retraining.csv` and `reports/summary.json`. A run takes about
20 seconds.

### Step 4: Run the tests

```sh
pytest
```

The 13 tests check the rebuilt timestamps, that Victoria's columns are filler before
5 May 1997, the time-ordered split, that drift is read correctly for both the
Wasserstein and K-S tests, the decision rules, and the full monthly run.

### Step 5: Docker

```sh
docker build -t drift-monitoring .
docker run --rm drift-monitoring
```

### Step 6: GitHub Actions

Push to your copy of the repository, or open **Actions > Drift Monitoring > Run
workflow**. When the run finishes, the run page shows both monthly tables, and the
**evidently-reports** artifact at the bottom has all the HTML reports.

### Rebuilding the data (optional)

```sh
cd src && python prepare_data.py
```

---

## Troubleshooting

- **`ImportError: cannot import name 'infer_dtype_from_object'`:** pandas 3 is
  installed. Evidently 0.7 needs pandas 2: `pip install -r requirements.txt`.
- **`RuntimeWarning: invalid value encountered in divide`:** printed while Evidently's
  data summary computes correlations; it does not affect the drift or model results.
- **The notebook shows no interactive report:** the report is saved as HTML instead of
  being embedded (that would add several MB to the notebook). Open
  `reports/1998-01_example.html`.
