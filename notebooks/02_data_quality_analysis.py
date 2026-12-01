# import libraries
import pandas as pd

# configuration
DATA_PATH = "data/raw/LD2011_2014.txt"
CONSUMER = "MT_001"

print("=" * 65)
print("ELECTRICITY DATA QUALITY INVESTIGATION")
print("=" * 65)

# load data
df = pd.read_csv(
    DATA_PATH,
    sep=";",
    usecols=["Unnamed: 0", CONSUMER],
    decimal=",",
    low_memory=False
)

df.rename(
    columns={"Unnamed: 0": "timestamp"},
    inplace=True
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df.set_index("timestamp", inplace=True)

df.sort_index(inplace=True)

print("\nDATA LOADED")

print("Observations:", len(df))

# first non-zero reading
print("\n1. FIRST NON-ZERO READING")

active_data = df[df[CONSUMER] > 0]

if not active_data.empty:
    print("First active timestamp:", active_data.index.min())
    print("Last active timestamp:", active_data.index.max())
else:
    print("No non-zero readings found")

# zero readings by year
print("\n2. ZERO READINGS BY YEAR")

zero_mask = df[CONSUMER] == 0

zero_by_year = zero_mask.groupby(
    df.index.year
).sum()

total_by_year = df.groupby(
    df.index.year
).size()

yearly_summary = pd.DataFrame({
    "Total Readings": total_by_year,
    "Zero Readings": zero_by_year
})

yearly_summary["Zero Percentage"] = (
    yearly_summary["Zero Readings"]
    / yearly_summary["Total Readings"]
) * 100

print(yearly_summary.round(2))

# consecutive zero periods
print("\n3. CONSECUTIVE ZERO PERIODS")

# create groups whenever the value changes
groups = (zero_mask != zero_mask.shift()).cumsum()

# count consercutive readings
zero_runs = (
    zero_mask[zero_mask]
    .groupby(groups[zero_mask])
    .size()
)

if not zero_runs.empty:

    longest_run = zero_runs.max()

    print("Longest consecutive zero readings: ", longest_run)

    print(
        "Approximate duration in hours:",
        round(longest_run * 0.25, 2)
    )

else:
    print("No zero readings found.")

print("\n4. TIMESTAMP INTERNAL VALIDATION")

time_differences = df.index.to_series().diff()

print("\nMost common timestamp intervals:")
print(time_differences.value_counts().head(5))

print(
    "\nExpected interval: 0 days 00:15:00"
)

print(
    "Number of non-15-minute intervals",
    (time_differences.dropna() != pd.Timedelta(minutes=15)).sum()
)

# consumption distribution
print("\n 5.CONSUMPTION DISTRIBUTION")

print(
    df[CONSUMER].describe(
        percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    )
)

print("\nDATA QUALITY INVESTIGATION COMPLETED")