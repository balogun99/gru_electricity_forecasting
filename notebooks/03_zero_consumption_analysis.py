# import libraries
import pandas as pd

# configuration
DATA_PATH = "data/raw/LD2011_2014.txt"
CONSUMER = "MT_001"

print("=" * 65)
print("POST-ACTIVATION ZERO CONSUMPTION ANALYSIS")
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

# remove initial inactive period
first_active = df.index[df[CONSUMER] > 0].min()

df_active = df.loc[first_active:].copy()

print("\n1. ACTIVE PERIOD")

print("First active timestamp:", first_active)
print("Last timestamp:", df_active.index.max())
print("Observations:", len(df_active))

# identify consecutive zero periods
print("\n2. CONSECUTIVE ZERO PERIODS")

zero_mask = df_active[CONSUMER] == 0

# assign a new group whenever zero/non-zero status changes
groups = (zero_mask != zero_mask.shift()).cumsum()

# extract consecutive zero periods
zero_runs = (
    df_active.loc[zero_mask]
    .groupby(groups[zero_mask])
    .agg(
        start=("MT_001", lambda x: x.index.min()),
        end=("MT_001", lambda x: x.index.max()),
        readings=("MT_001", "size")
    )
)

if not zero_runs.empty:

    zero_runs["duration_hours"] = (
        zero_runs["readings"] * 15 / 60
    )

    zero_runs = zero_runs.sort_values(
        "readings",
        ascending=False
    )

    print("\nLongest 10 zero-consumption periods:")

    print(zero_runs.head(10).to_string(index=False))

else:
    print("No zero-consumption periods found")


# zero reading summary
print("\n3. ZERO READING SUMMARY")

print("Total active-period observations:", len(df_active))

print(
    "Total zero readings",
    zero_mask.sum()
)

print(
    "Zero percentage:",
    round(zero_mask.mean() * 100, 2),
    "%"
)

print(
    "Number of separate zero periods:",
    len(zero_runs)
    if not zero_mask.sum() == 0
    else 0
)

# monthly zero reading analysis
print("\n4. MONTHLY ZERO READING ANALYSIS")

monthly_zeros = zero_mask.resample("ME").sum()

monthly_total = df_active[CONSUMER].resample("ME").count()

monthly_summary = pd.DataFrame({
    "Total Readings": monthly_total,
    "Zero Readings": monthly_zeros
})

monthly_summary["Zero Percentage"] = (
    monthly_summary["Zero Readings"]
    / monthly_summary["Total Readings"]
) * 100

print("\nFirst 12 months:")
print(monthly_summary.head(12).round(2))

print("\nLast 12 months:")
print(monthly_summary.tail(12).round(2))

print("\nZERO-CONSUMPTION ANALYSIS COMPLETED")