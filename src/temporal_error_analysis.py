# STAGE 9.2: temporal error analysis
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

HOURLY_PLOT = (
    ARTIFACTS_DIR / "hourly_prediction_error.png"
)

WEEKLY_PLOT = (
    ARTIFACTS_DIR / "weekly_prediction_error.png"
)

MONTHLY_PLOT = (
    ARTIFACTS_DIR / "monthly_prediction_error.png"
)

WORST_ERRORS_PATH = (
    ARTIFACTS_DIR / "worst_20_predictions.csv"
)

# load predictions

print("=" * 65)
print("TEMPORAL ERROR ANALYSIS")
print("=" * 65)

df = pd.read_csv(PREDICTIONS_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

# Calculate prediction errors.
df["residual"] = (
    df["actual_kw"] - df["gru_prediction_kw"]
)

df["absolute_error"] = df["residual"].abs()

# Extract temporal features.
df["hour"] = df["timestamp"].dt.hour

df["day_of_week"] = (
    df["timestamp"].dt.day_name()
)

df["month"] = (
    df["timestamp"].dt.strftime("%B")
)

df["month_number"] = (
    df["timestamp"].dt.month
)

print("\nDataset loaded:", len(df), "observations")

# hourly error analysis

hourly_results = (
    df.groupby("hour")
    .agg(
        mean_residual=("residual", "mean"),
        mae=("absolute_error", "mean"),
        observations=("residual", "size"),
    )
)

print("\n" + "=" * 65)
print("ERROR BY HOUR")
print("=" * 65)

print(hourly_results.round(4))

print(
    "\nHour with highest MAE:",
    hourly_results["mae"].idxmax(),
)

print(
    "Hour with lowest MAE:",
    hourly_results["mae"].idxmin(),
)

# Plot hourly MAE.
plt.figure(figsize=(12, 6))

plt.bar(
    hourly_results.index,
    hourly_results["mae"],
)

plt.title("GRU Mean Absolute Error by Hour")

plt.xlabel("Hour of Day")

plt.ylabel("MAE (kW)")

plt.xticks(range(24))

plt.tight_layout()

plt.savefig(HOURLY_PLOT, dpi=300)

plt.close()

# 4. day-of-week error analysis

day_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

weekly_results = (
    df.groupby("day_of_week")
    .agg(
        mean_residual=("residual", "mean"),
        mae=("absolute_error", "mean"),
        observations=("residual", "size"),
    )
    .reindex(day_order)
)

print("\n" + "=" * 65)
print("ERROR BY DAY OF WEEK")
print("=" * 65)

print(weekly_results.round(4))

# Plot weekly MAE.
plt.figure(figsize=(12, 6))

plt.bar(
    weekly_results.index,
    weekly_results["mae"],
)

plt.title("GRU Mean Absolute Error by Day of Week")

plt.xlabel("Day of Week")

plt.ylabel("MAE (kW)")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(WEEKLY_PLOT, dpi=300)

plt.close()

# monthly error analysis
monthly_results = (
    df.groupby(["month_number", "month"])
    .agg(
        mean_residual=("residual", "mean"),
        mae=("absolute_error", "mean"),
        observations=("residual", "size"),
    )
    .reset_index()
    .sort_values("month_number")
)

print("\n" + "=" * 65)
print("ERROR BY MONTH")
print("=" * 65)

print(
    monthly_results[
        ["month", "mean_residual", "mae", "observations"]
    ].round(4).to_string(index=False)
)

# Plot monthly MAE.
plt.figure(figsize=(12, 6))

plt.bar(
    monthly_results["month"],
    monthly_results["mae"],
)

plt.title("GRU Mean Absolute Error by Month")

plt.xlabel("Month")

plt.ylabel("MAE (kW)")

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(MONTHLY_PLOT, dpi=300)

plt.close()

# worst 20 predictions

worst_predictions = (
    df.sort_values(
        "absolute_error",
        ascending=False,
    )
    .head(20)
    [
        [
            "timestamp",
            "actual_kw",
            "gru_prediction_kw",
            "residual",
            "absolute_error",
        ]
    ]
)

print("\n" + "=" * 65)
print("TOP 20 LARGEST PREDICTION ERRORS")
print("=" * 65)

print(
    worst_predictions.to_string(index=False)
)

worst_predictions.to_csv(
    WORST_ERRORS_PATH,
    index=False,
)

# save analysis

hourly_results.to_csv(
    ARTIFACTS_DIR / "hourly_error_metrics.csv"
)

weekly_results.to_csv(
    ARTIFACTS_DIR / "weekly_error_metrics.csv"
)

monthly_results.to_csv(
    ARTIFACTS_DIR / "monthly_error_metrics.csv",
    index=False,
)

print("\n" + "=" * 65)
print("TEMPORAL ERROR ANALYSIS COMPLETED!")
print("=" * 65)

print("\nGenerated plots:")

print(HOURLY_PLOT)

print(WEEKLY_PLOT)

print(MONTHLY_PLOT)

print("\nGenerated CSV files:")

print(WORST_ERRORS_PATH)

print("\nAnalysis completed successfully!")
