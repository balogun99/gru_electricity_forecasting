# import libraries
from re import I

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mt001_clean.csv"
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

ARTIFACTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CONSUMER = "MT_001"

# load data
print("=" * 65)
print("MONTHLY AND DISTRIBUTION ANALYSIS")
print("=" * 65)

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["timestamp"],
    index_col="timestamp"
)

df.sort_index(inplace=True)

series = df[CONSUMER]

print("\nDataset loaded successfully")

print("Observations:", len(df))
print("Start Date:", df.index.min())
print("End Date:", df.index.max())

# monthly average consumption

print("\n1. MONTHLY CONSUMPTION VARIABILITY")

monthly_std = series.resample("ME").std()

print(monthly_std.describe())

plt.figure(figsize=(14, 5))

plt.plot(
    monthly_std.index,
    monthly_std.values,
    marker="o"
)

plt.title("Monthly Electricity Consumption Variability")

plt.xlabel("Month")

plt.ylabel("Standard Deviation (kW)")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ARTIFACTS_DIR / "monthly_consumption_variability.png",
    dpi=150
)

plt.close()

# consumption distribution
print("\n3. CONSUMPTION DISTRIBUTION")

print(
    series.describe(
        percentiles=[
            0.1,
            0.05,
            0.25,
            0.50,
            0.75,
            0.90,
            0.95,
            0.99
        ]
    )
)

plt.figure(figsize=(10, 5))

plt.hist(
    series,
    bins=50,
    edgecolor="black"
)

plt.title("Electricity Consumption Distribution")

plt.xlabel("Electricity Reading (kW)")

plt.ylabel("Frequency")

plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    ARTIFACTS_DIR / "consumption_distribution.png",
    dpi=150
)

plt.close()

# box plot
print("\n4. OUTLIER INVESTIGATION")

q1 = series.quantile(0.25)
q3 = series.quantile(0.75)

iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = series[
    (series < lower_bound)
    | (series > upper_bound)
]

print("Q1:", q1)
print("Q3:", q3)
print("IQR:", iqr)

print("Lower outlier boundary:", lower_bound)
print("Upper outlier:", upper_bound)

print("Potential outlier readings:", len(outliers))

print(
    "Potential outlier percentage:",
    round(len(outliers) / len(series) * 100, 2),
    "%"
)

plt.figure(figsize=(10, 5))

plt.boxplot(series, orientation="horizontal")

plt.title("Electricity Consumption Box Plot")

plt.xlabel("Electricity Reading (kW)")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ARTIFACTS_DIR / "consumption_boxplot.png",
    dpi=150
)

plt.close()

# final summary
print("\n5. GENERATED VISUALIZATIONS")

print("1. monthly_average_consumption.png")
print("2. monthly_consumption_variability.png")
print("3. consumption_distribution.png")
print("4. consumption_boxplot.png")

print("\nMONTHLY AND DISTRIBUTION ANALYSIS COMPLETED!")