# ============================================================
# Soil Moisture Prediction - Linear Regression (Full Pipeline)
# ============================================================

# -----------------------------
# Step 1 — Import Libraries
# -----------------------------
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error, r2_score


# Make plots look nicer (Kaggle-like)
sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def load_dataset() -> pd.DataFrame:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "data"

    preferred_paths = [
        script_dir / "data.xlsx",
        data_dir / "data.xlsx",
        script_dir / "data.xls",
        data_dir / "data.xls",
    ]

    for p in preferred_paths:
        if p.exists() and p.is_file():
            print(f"Loading dataset from: {p}")
            return pd.read_excel(p)

    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            "Could not find a 'data' folder next to the script, and no 'data.xlsx' in the script folder. "
            "Create a 'data' folder and place your dataset there."
        )

    candidates = sorted(
        [
            p
            for p in data_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
        ],
        key=lambda x: x.name.lower(),
    )

    if len(candidates) == 0:
        raise FileNotFoundError(
            "No supported dataset files found in the 'data' folder. "
            "Supported extensions: .csv, .xlsx, .xls"
        )

    print("\nNo 'data.xlsx' found. Please choose a dataset file from the 'data' folder:")
    for i, p in enumerate(candidates, start=1):
        print(f"{i}. {p.name}")

    while True:
        choice = input("\nEnter file number: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(candidates):
            selected = candidates[int(choice) - 1]
            break
        print("Invalid choice. Please enter a valid number from the list.")

    print(f"Loading dataset from: {selected}")
    if selected.suffix.lower() == ".csv":
        return pd.read_csv(selected)
    return pd.read_excel(selected)


def load_dataset_from_path(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    return pd.read_excel(path)


def find_data_files(data_dir: Path) -> list[Path]:
    if not data_dir.exists() or not data_dir.is_dir():
        return []
    return sorted(
        [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls"}],
        key=lambda p: p.name.lower(),
    )


def run_pipeline(
    df: pd.DataFrame,
    *,
    show_plots: bool = True,
    dataset_name: str = "dataset",
    target_override: str | None = None,
    allow_target_prompt: bool = True,
) -> dict:
    print(f"\n\n==================== {dataset_name} ====================")

    # -----------------------------
    # Step 2 — Load the Dataset (already loaded here)
    # -----------------------------
    print("===== HEAD =====")
    print(df.head())

    print("\n===== INFO =====")
    print(df.info())

    print("\n===== DESCRIBE =====")
    print(df.describe(include="all"))

    print("\n===== MISSING VALUES PER COLUMN =====")
    print(df.isnull().sum())

    # -----------------------------
    # Step 3 — Exploratory Data Analysis (EDA)
    # -----------------------------
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if show_plots:
        print("\n===== EDA: Histograms for numeric columns =====")
        for col in numeric_cols:
            plt.figure()
            sns.histplot(df[col].dropna(), kde=True, bins=30)
            plt.title(f"Distribution of {col}")
            plt.xlabel(col)
            plt.ylabel("Count")
            plt.show()

        print("\n===== EDA: Boxplots for numeric columns =====")
        for col in numeric_cols:
            plt.figure()
            sns.boxplot(x=df[col])
            plt.title(f"Boxplot of {col}")
            plt.xlabel(col)
            plt.show()

        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            plt.figure(figsize=(12, 8))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
            plt.title("Correlation Heatmap (Numeric Features)")
            plt.show()
        else:
            print("\nNot enough numeric columns to compute a correlation heatmap.")

    # -----------------------------
    # Step 4 — Data Preprocessing
    # -----------------------------
    id_like = []
    for c in df.columns:
        cname = str(c).strip().lower()
        if cname in ["id", "index", "sample_id", "record_id"] or cname.endswith("_id"):
            id_like.append(c)

    if len(id_like) > 0:
        print(f"\nDropping ID-like columns: {id_like}")
        df = df.drop(columns=id_like)

    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(exclude=[np.number]).columns

    for col in num_cols:
        df[col] = df[col].fillna(df[col].mean())

    for col in cat_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode(dropna=True)[0])

    before = df.shape[0]
    df = df.drop_duplicates()
    after = df.shape[0]
    print(f"\nRemoved duplicates: {before - after}")

    def iqr_cap(series: pd.Series) -> pd.Series:
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return series.clip(lower=lower, upper=upper)

    for col in num_cols:
        df[col] = iqr_cap(df[col])

    df = pd.get_dummies(df, drop_first=True)

    # -----------------------------
    # Step 5 — Define Features and Target
    # -----------------------------
    possible_targets = [
        "soil_moisture",
        "soil moisture",
        "moisture",
        "sm",
        "vwc",
        "volumetric_water_content",
    ]

    col_map = {str(c).strip().lower(): c for c in df.columns}

    target_col = None
    if target_override is not None and str(target_override).strip() != "":
        override_key = str(target_override).strip().lower()
        if override_key in col_map:
            target_col = col_map[override_key]
        else:
            raise ValueError(
                f"Target override '{target_override}' not found in columns for {dataset_name}."
            )
    else:
        for name in possible_targets:
            if name in col_map:
                target_col = col_map[name]
                break

    if target_col is None:
        if not allow_target_prompt:
            raise ValueError(
                "Could not auto-detect the target column, and prompting is disabled in batch mode."
            )
        print("\nCould not auto-detect the target column.")
        print("Available columns are:")
        print(list(df.columns))
        target_col = input("\nType the EXACT target column name for soil moisture: ").strip()

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataframe columns.")

    print(f"\nUsing target column: {target_col}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # -----------------------------
    # Step 6 — Train/Test Split
    # -----------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    print("\nTrain shape:", X_train.shape, " Test shape:", X_test.shape)

    # -----------------------------
    # Step 7 — Feature Scaling
    # -----------------------------
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # -----------------------------
    # Step 8 — Train the Model
    # -----------------------------
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # -----------------------------
    # Step 9 — Make Predictions
    # -----------------------------
    y_pred = model.predict(X_test_scaled)

    # -----------------------------
    # Step 10 — Model Evaluation
    # -----------------------------
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n===== MODEL EVALUATION =====")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"R² Score: {r2:.4f}")

    # -----------------------------
    # Step 11 — Visualization
    # -----------------------------
    if show_plots:
        plt.figure()
        sns.scatterplot(x=y_test, y=y_pred)
        plt.title("Actual vs Predicted (Scatter)")
        plt.xlabel("Actual Soil Moisture")
        plt.ylabel("Predicted Soil Moisture")
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
        plt.show()

        comparison = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred})
        comparison_sorted = comparison.sort_values(by="Actual").reset_index(drop=True)

        plt.figure()
        plt.plot(comparison_sorted["Actual"], label="Actual", linewidth=2)
        plt.plot(comparison_sorted["Predicted"], label="Predicted", linewidth=2)
        plt.title("Actual vs Predicted (Line Plot)")
        plt.xlabel("Samples (sorted by Actual)")
        plt.ylabel("Soil Moisture")
        plt.legend()
        plt.show()

        residuals = y_test - y_pred
        plt.figure()
        sns.scatterplot(x=y_pred, y=residuals)
        plt.axhline(0, color="red", linestyle="--")
        plt.title("Residual Plot")
        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals (Actual - Predicted)")
        plt.show()

    # -----------------------------
    # Step 12 — Feature Importance
    # -----------------------------
    coef_df = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
    coef_df = coef_df.sort_values(by="Coefficient", key=lambda s: s.abs(), ascending=False)

    print("\n===== TOP COEFFICIENTS (by absolute value) =====")
    print(coef_df.head(20))

    if show_plots:
        plt.figure(figsize=(12, 6))
        sns.barplot(data=coef_df.head(20), x="Coefficient", y="Feature")
        plt.title("Top 20 Feature Importances (Linear Regression Coefficients)")
        plt.xlabel("Coefficient (Impact on Target)")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()

    print("\n===== FINAL SUMMARY =====")
    print(f"Target: {target_col}")
    print(f"Features used: {X.shape[1]}")
    print(f"MSE: {mse:.4f}")
    print(f"R²: {r2:.4f}")

    return {
        "dataset": dataset_name,
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "target": str(target_col),
        "mse": float(mse),
        "r2": float(r2),
        "status": "ok",
        "reason": "",
    }


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "data"
    outputs_dir = script_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)

    # Batch mode: run all files in data/ but skip very large files.
    # You can change these values if you want.
    INCLUDE_LARGE_FILES = True
    MAX_FILE_SIZE_MB = 500
    PLOT_ALL_FILES = False
    SAVE_DASHBOARD = True
    # If you know the exact target column name, put it here.
    # Example: TARGET_COL_NAME = "SoilMoisture"
    # If left as None, the script tries to auto-detect common names.
    TARGET_COL_NAME: str | None = None

    data_files = find_data_files(data_dir)
    if len(data_files) == 0:
        df = load_dataset()
        run_pipeline(df, show_plots=True, dataset_name="dataset")
        return

    results: list[dict] = []
    shown_plots_once = False

    for p in data_files:
        size_mb = p.stat().st_size / (1024 * 1024)
        if (not INCLUDE_LARGE_FILES) and (size_mb > MAX_FILE_SIZE_MB):
            print(f"Skipping large file ({size_mb:.1f} MB): {p.name}")
            continue

        try:
            df = load_dataset_from_path(p)
            show_plots = PLOT_ALL_FILES or (not shown_plots_once)
            result = run_pipeline(
                df,
                show_plots=show_plots,
                dataset_name=p.name,
                target_override=TARGET_COL_NAME,
                allow_target_prompt=False,
            )
            per_file_metrics_path = outputs_dir / f"{p.stem}__metrics.csv"
            pd.DataFrame([result]).to_csv(per_file_metrics_path, index=False)
            print(f"Saved per-file metrics to: {per_file_metrics_path}")
            results.append(result)
            if show_plots:
                shown_plots_once = True
        except Exception as e:
            msg = str(e)
            print(f"\nERROR while processing {p.name}: {msg}")
            results.append(
                {
                    "dataset": p.name,
                    "rows": np.nan,
                    "cols": np.nan,
                    "target": "",
                    "mse": np.nan,
                    "r2": np.nan,
                    "status": "error",
                    "reason": msg,
                }
            )

    if len(results) > 0:
        results_df = pd.DataFrame(results)
        print("\n\n===== BATCH RESULTS SUMMARY =====")
        print(results_df)

        out_path = outputs_dir / "batch_results_summary.csv"
        results_df.to_csv(out_path, index=False)
        print(f"\nSaved batch summary to: {out_path}")

        # -----------------------------
        # Dashboard Summary (All Files)
        # -----------------------------
        if SAVE_DASHBOARD:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            sns.barplot(data=results_df, x="dataset", y="r2", ax=axes[0, 0])
            axes[0, 0].set_title("R² Score by Dataset")
            axes[0, 0].set_xlabel("Dataset")
            axes[0, 0].set_ylabel("R²")
            axes[0, 0].tick_params(axis="x", rotation=45)

            sns.barplot(data=results_df, x="dataset", y="mse", ax=axes[0, 1])
            axes[0, 1].set_title("MSE by Dataset")
            axes[0, 1].set_xlabel("Dataset")
            axes[0, 1].set_ylabel("MSE")
            axes[0, 1].tick_params(axis="x", rotation=45)

            sns.barplot(data=results_df, x="dataset", y="rows", ax=axes[1, 0])
            axes[1, 0].set_title("Number of Rows by Dataset")
            axes[1, 0].set_xlabel("Dataset")
            axes[1, 0].set_ylabel("Rows")
            axes[1, 0].tick_params(axis="x", rotation=45)

            sns.barplot(data=results_df, x="dataset", y="cols", ax=axes[1, 1])
            axes[1, 1].set_title("Number of Columns (After Preprocessing) by Dataset")
            axes[1, 1].set_xlabel("Dataset")
            axes[1, 1].set_ylabel("Columns")
            axes[1, 1].tick_params(axis="x", rotation=45)

            plt.tight_layout()
            dashboard_path = outputs_dir / "dashboard_summary.png"
            fig.savefig(dashboard_path, dpi=200)
            print(f"Saved dashboard image to: {dashboard_path}")
            plt.show()


if __name__ == "__main__":
    main()
