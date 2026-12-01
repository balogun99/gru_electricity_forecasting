# import libraries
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

# load cleaned data
print("=")
print("TIME-SERES EXPLORATORY DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["timestamp"],
    index_col="timestamp"
)

df.sort_index(inplace=True)

print("\nCleaned dataset loaded successfully.")

print("Observations:", len(df))

print("Start Date:", df.index.min())

print("End Date:", df.index.max())

# dialy average consumption
print("\n1. DIALY AVERAGE CONSUMPTION")

dialy_average = df[CONSUMER].resample("D").mean()

print(dialy_average.describe())

plt.figure(figsize=(14, 5))

plt.plot(
    dialy_average.index,
    dialy_average.values,
    linewidth=0.8
)

plt.title("Dialy Average Electricity - MT_001")

plt.xlabel("Date")

plt.ylabel("Average Reading (kW)")

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ARTIFACTS_DIR / "dialy_average_consumption.png",
    dpi=150
)

plt.close()

# hourly consumption pattern
print("\n2. HOURLY CONSUMPTION PATTERN")

df["hour"] = df.index.hour

hourly_average = df.groupby("hour")[CONSUMER].mean()

print(hourly_average)

plt.figure(figsize=(12, 5))

plt.plot(
    hourly_average.index,
    hourly_average.values,
    marker="o"
)

plt.title("Average Electricity Consumption by Hour")

plt.xlabel("Hpur of the Day")

plt.ylabel("Average Reading (kW)")

plt.xticks(range(24))

plt.grid(True)

plt.tight_layout()

plt.savefig(
    ARTIFACTS_DIR / "hourly_consumption_pattern.png",
)

plt.close()

# weekly consumption pattern
print("\n3. WEEKLY CONSUMPTION PATTERN")

df["day_of_week"] = df.index.dayofweek

weekday_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}

weekly_average = df.groupby(
    "day_of_week"
)[CONSUMER].mean()

weekly_average.index = [
    weekday_names[day]
    for day in weekly_average.index
]

print(weekly_average)

plt.figure(figsize=(10, 5))

plt.bar(
    weekly_average.index,
    weekly_average.values
)

plt.title("Average Electricity Consumption by Day of Week")

plt.xlabel("Day of Week")

plt.ylabel("Average Reading (kW)")

plt.savefig(
    ARTIFACTS_DIR / "weekly_consumption_pattern.png",
    dpi=150
)

plt.close()

# final summary
print("\n4. GENERATED VISUALIZATIONS")

print("1. daily_average_consumption.png")

print("2. hourly_consumption_pattern.png")

print("3. weekly_consumption_pattern.png")

print("\nTIME-SERIES ANALYSIS COMPLETED")