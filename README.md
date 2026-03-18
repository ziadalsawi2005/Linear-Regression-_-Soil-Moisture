# Soil Moisture (Linear Regression) — Full ML Pipeline + Batch Dashboard

This project contains a complete, Kaggle-style **machine learning pipeline in Python** using:

- `numpy`, `pandas`
- `matplotlib`, `seaborn`
- `scikit-learn`

The script is designed to:

- Load datasets from the `data/` folder
- Run a full pipeline (EDA → preprocessing → train/test split → scaling → Linear Regression → evaluation)
- Run in **batch mode** on **all files** in `data/` (CSV/Excel)
- Produce a **dashboard summary** and **per-file metrics** inside `outputs/`

> Note: Your current `data/` folder contains `ExioML_*.csv` files. These are not necessarily “soil moisture” datasets. You must set the **target column** to a real numeric column that exists in your datasets.

---

## Folder Structure

```text
linear regresion/
  soil_moisture_lr_pipeline.py
  data/
    (your datasets: .csv / .xlsx / .xls)
  outputs/
    batch_results_summary.csv
    dashboard_summary.png
    <dataset_name>__metrics.csv
```

---

## Requirements

- Python 3.x
- Libraries:
  - numpy
  - pandas
  - matplotlib
  - seaborn
  - scikit-learn

If you don’t have them installed, install using:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## How to Run

From the project folder:

```powershell
python soil_moisture_lr_pipeline.py
```

The script will:

1. Detect all supported files inside `data/`
2. Run the ML pipeline **separately for each file**
3. Save metrics and a dashboard

---

## Configuration (Important)

Open `soil_moisture_lr_pipeline.py` and look inside the `main()` function.

### 1) Run large files too

```python
INCLUDE_LARGE_FILES = True
MAX_FILE_SIZE_MB = 500
```

- If `INCLUDE_LARGE_FILES = True`, the script runs **all files**, including very large ones.
- If `INCLUDE_LARGE_FILES = False`, it will skip files bigger than `MAX_FILE_SIZE_MB`.

### 2) Choose the target column (Fixes the error you saw)

Batch mode **does not prompt** for a target column. If the script cannot auto-detect a soil-moisture column name, it will mark the file as error.

Set this variable to the correct target column name:

```python
TARGET_COL_NAME: str | None = None
```

Example:

```python
TARGET_COL_NAME = "Soil Moisture"
```

If you don’t know the exact name:

- Open one CSV/Excel file
- Copy the exact header of the column you want to predict
- Paste it into `TARGET_COL_NAME`

---

## What the Pipeline Does

For each dataset file:

1. **Load** the dataset
2. Print:
   - `head()`
   - `info()`
   - `describe()`
   - missing values (`isnull().sum()`)
3. **EDA** (plots shown only for the first file by default)
   - Histograms
   - Boxplots
   - Correlation heatmap
4. **Preprocessing**
   - Drop ID-like columns (e.g. `id`, `index`, `*_id`)
   - Fill missing values:
     - numeric → mean
     - categorical → mode
   - Drop duplicates
   - Outlier handling (IQR capping)
   - One-hot encoding for categorical columns (`pd.get_dummies(drop_first=True)`)
5. **Split** into train/test (80/20)
6. **Scale** features with `StandardScaler`
7. Train **Linear Regression**
8. Evaluate with:
   - MSE (Mean Squared Error)
   - R² (R-squared)
9. Visualizations:
   - Actual vs Predicted (scatter + line)
   - Residual plot
10. Feature importance:
   - Coefficients table + bar plot

---

## Outputs

All outputs are saved in the `outputs/` folder.

### 1) Per-file metrics
For each dataset, the script saves:

- `outputs/<dataset_stem>__metrics.csv`

Example:

- `outputs/ExioML_factor_accounting_IxI__metrics.csv`

### 2) Batch summary

- `outputs/batch_results_summary.csv`

Contains columns like:

- `dataset`, `rows`, `cols`, `target`, `mse`, `r2`, `status`, `reason`

### 3) Dashboard summary

- `outputs/dashboard_summary.png`

A 2x2 dashboard showing:

- R² by dataset
- MSE by dataset
- Rows by dataset
- Columns by dataset

---

## Troubleshooting

### A) Script stops or asks for input
- In batch mode, prompting is disabled by design.
- If you see a missing target error, set `TARGET_COL_NAME`.

### B) Very large file takes too long / crashes
- Keep `INCLUDE_LARGE_FILES = True` only if you have enough RAM.
- If it crashes, you can either:
  - temporarily set `INCLUDE_LARGE_FILES = False`, or
  - ask to upgrade the script to **chunked reading + sampling** for big CSVs.

### C) You are not actually working on a soil moisture dataset
If your `data/` files are not soil moisture datasets, Linear Regression is still possible, but you must pick a valid numeric target column.

---

## Main Script

- `soil_moisture_lr_pipeline.py`

This is the only script required to run the full workflow.
