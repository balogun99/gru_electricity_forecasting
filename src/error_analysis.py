# error analysis
# import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PREDICTIONS_PATH = (
    ARTIFACTS_DIR / "gru_test_predictions.csv"
)
ERROR_DATA_PATH = (
    ARTIFACTS_DIR / "gru_error_analysis.csv"
)
RESIDUAL_PLOT_PATH = (
    ARTIFACTS_DIR / "residual_distribution.png"
)
TIME_ERROR_PLOT_PATH = (
    ARTIFACTS_DIR / "prediction_errors_over_time.png"
)
SCATTER_PLOT_PATH = (
    ARTIFACTS_DIR / "residuals_vs_actual.png"
)
GROUP_PLOT_PATH = (
    ARTIFACTS_DIR / "error_by_consumption_level.png"
)

# load existing predictions
print("=" * 65)
print("GRU PREDICTION ERROR ANALYSIS")
print("=" * 65)

if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"Prediction File NOT FOUND: {PREDICTIONS_PATH}"
    )

df = pd.read_csv(PREDICTIONS_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

required_columns = [
    "timestamp",
    "actual_kw",
    "gru_prediction_kw",
    "baseline_prediction_kw",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df.empty:
    raise ValueError("The prediction file is empty.")

if df[required_columns].isnull().any().any():
    raise ValueError("Missing values found in prediction data.")

print("\nPrediction data loaded successfully.")
print("Total Observations:", len(df))
print("First Timestamp:", df["timestamp"].min())
print("Last Timestamp:", df["timestamp"].max())

# calculate residuals and absolute errors
df["gru_residual"] = (
    df["actual_kw"] - df["gru_prediction_kw"]
)

df["baseline_residual"] = (
    df["actual_kw"] - df["baseline_prediction_kw"]
)

df["gru_absolute_error"] = (
    df["gru_residual"].abs()
)

df["baseline_absolute_error"] = (
    df["baseline_residual"].abs()
)

print("\nResidual Calculated Successfully.")
print("GRU Residual Statistics:")
print(
    df["gru_residual"].describe().round(4)
)

# overall error analysis
def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    error = actual - predicted

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))
    total_actual = np.sum(np.abs(actual))

    if total_actual == 0:
        wape = np.nan
    else:
        wape = (
        np.sum(np.abs(error))
        / max(total_actual, 1e-8)
    ) * 100

    denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape = np.mean(
        2 * np.abs(error)
        / np.maximum(denominator, 1e-8)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
        "sMAPE": smape
    }

gru_metrics = calculate_metrics(
    df["actual_kw"],
    df["gru_prediction_kw"],
)

baseline_metrics = calculate_metrics(
    df["actual_kw"],
    df["baseline_prediction_kw"],
)

print("\n" + "=" * 65)
print("OVERALL MODEL PERFORMANCE")
print("=" * 65)

comparison = pd.DataFrame(
    {
        "GRU": gru_metrics,
        "Persistence Baseline": baseline_metrics,
    }
)

print(comparison.round(4))

# zero consumption analysis
zero_data = df[df["actual_kw"] == 0]
nonzero_data = df[df["actual_kw"] > 0]

print("\n" + "=" * 65)
print("ZERO-CONSUMPTION ANALYSIS")
print("=" * 65)

print("Zero-Consumption Observations:", len(zero_data))

print(
    "Percentage of Test Observations:",
    round(len(zero_data) / len(df) * 100, 2),
    "%",
)

if not zero_data.empty:

    print("\GRU Performance During Zero Consumption:")

    print(
        calculate_metrics(
            zero_data["actual_kw"],
            zero_data["gru_prediction_kw"],
        )
    )

    print("\nBaseline Performance During Zero Consumption:")

    print(
        calculate_metrics(
            zero_data["actual_kw"],
            zero_data["baseline_prediction_kw"],
        )
    )

# High-Consumption Analysis
high_threshold = df["actual_kw"].quantile(0.90)
high_data = df[
    df["actual_kw"] >= high_threshold
]

print("\n" + "=" * 65)
print("HIGH-CONSUMPTION ANALYSIS")
print("=" * 65)

print(
    "90th Percentile Consumption Threshold:",
    round(high_threshold, 4),
    "KW",
)

print("High-Consumption Observations:", len(high_data))
print("\nGRU Performance During High Consumption:")

print(
    calculate_metrics(
        high_data["actual_kw"],
        high_data["gru_prediction_kw"],
    )
)

print("\nBaseline Performance During High Consumption:")

print(
    calculate_metrics(
        high_data["actual_kw"],
        high_data["baseline_prediction_kw"],
    )
)

# error by consumption level
df["consumption_level"] = pd.cut(
    df["actual_kw"],
    bins=[
        -0.001,
        0,
        2.538071,
        10.0,
        np.inf,
    ],
    labels=[
        "Zero",
        "Low",
        "Medium",
        "High",
    ],
    include_lowest=True,
)

group_results = []

for level, group in df.groupby(
    "consumption_level",
    observed=False,
):

    if group.empty:
        continue

    gru_mae = np.mean(
        group["gru_absolute_error"]
    )

    baseline_mae = np.mean(
        group["baseline_absolute_error"]
    )

    group_results.append(
        {
            "Consumption Level": str(level),
            "Observations": len(group),
            "GRU MAE": gru_mae,
            "Baseline MAE": baseline_mae,
        }
    )

group_results = pd.DataFrame(group_results)

print("\n" + "=" * 65)
print("ERROR BY CONSUMPTION LEVEL")
print("=" * 65)

print(group_results.round(4).to_string(index=False))


# residual distribution
plt.figure(figsize=(12, 6))

plt.hist(
    df["gru_residual"],
    bins=50,
    edgecolor="black",
    alpha=0.75,
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
    label="Zero error",
)

plt.title("GRU Pediction Residual Distribution")
plt.xlabel("Residual (KW)")
plt.ylabel("Frequency")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESIDUAL_PLOT_PATH,
    dpi=300,
)

plt.close()

# prediction error over time
plt.figure(figsize=(15, 6))

plt.plot(
    df["timestamp"],
    df["gru_residual"],
    label="GRU Residual",
    alpha=0.8,
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1.5,
)

plt.title("GRU Prediction Errors Over Time")

plt.xlabel("Timestamp")
plt.ylabel("Residual (KW)")
plt.legend()
plt.tight_layout()

plt.savefig(
    TIME_ERROR_PLOT_PATH,
    dpi=300,
)

plt.close()

# residuals vs actual consumption
plt.figure(figsize=(12,6))

plt.scatter(
    df["actual_kw"],
    df["gru_residual"],
    alpha=0.35,
    s=12,
)

plt.axhline(
    0,
    linestyle="--",
    linewidth=1.5,
)

plt.title("GRU Residuals Vs Actual Consumption")

plt.xlabel("Actual Consumption (KW)")
plt.ylabel("Residual (KW)")
plt.tight_layout()

plt.savefig(
    SCATTER_PLOT_PATH,
    dpi=300,
)

plt.close()

# error by consumption level plot
if not group_results.empty:

    x = np.arange(len(group_results))

    width = 0.35

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - width / 2,
        group_results["GRU MAE"],
        width,
        label="GRU",
    )

    plt.bar(
        x + width / 2,
        group_results["Baseline MAE"],
        width,
        label="Persistence Baseline",
    )

    plt.xticks(
        x,
        group_results["Consumption Level"],
    )

    plt.title("Prediction Error By Consumption Level")

    plt.xlabel("Consumption Level")
    plt.ylabel("Mean Absolute Error (KW)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        GROUP_PLOT_PATH,
        dpi=300,
    )

    plt.close()

# save error analysis data
df.to_csv(
    ERROR_DATA_PATH,
    index=False,
)

# final output
print("\n" + "=" * 65)
print("ERROR ANALYSIS COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nGenerated Files:")

print("1.", ERROR_DATA_PATH)
print("2.", RESIDUAL_PLOT_PATH)
print("3.", TIME_ERROR_PLOT_PATH)
print("4.", SCATTER_PLOT_PATH)
print("5.", GROUP_PLOT_PATH)