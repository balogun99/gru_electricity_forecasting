# import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# configuration
DATA_PATH = "data/raw/LD2011_2014.txt"

CONSUMER = "MT_001"

print("=" * 60)
print("ELECTRICITY CONSUMPTION - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# load selected consumer
print("\nLoading selected consumer")

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    usecols=["Unnamed: 0", CONSUMER],
    decimal=",",
    low_memory=False
)

# rename timestap column
df.rename(
    columns={"Unnamed: 0": "timestamp"},
    inplace=True
)

# convert timestamp to datetime
df["timestamp"] = pd.to_datetime(
    df["timestamp"]
)

# sort chronologically
df.sort_values(
    "timestamp",
    inplace=True
)

# set timestamp as index
df.set_index(
    "timestamp",
    inplace=True
)

# convert readings to numeric
df[CONSUMER] = pd.to_numeric(
    df[CONSUMER],
    errors="coerce"
)

print("Data Loaded Successfully")

# basic dataset information
print("\n1. DATASET INFORMATION")

print("Consumer:", CONSUMER)
print("Number of observations:", len(df))
print("Start date:", df.index.min())
print("End date:", df. index.max())

print("\nData types:")
print(df.dtypes)

# missing values
print("\n2. MISSING VALUES")
print(df.isnull().sum())

# zero consumption
print("\nZERO CONSUMPTION")

zero_count = (df[CONSUMER] == 0).sum()

zero_percentage = (
    zero_count / len(df)
)  * 100

print("Zero Readings: ", zero_count)
print("Zero percentage: ", round(zero_percentage, 2), "%")

# descriptive statistics
print("\n4. DESCRIPTIVE STATISTICS")
print(df[CONSUMER].describe())

print("\5. ADDITIONAL DATA QUALITY CHECKS")

print(
    "Non-Zero readings:",
    (df[CONSUMER] > 0).sum()
)

print(
    "Unique consumption values:",
    df[CONSUMER].nunique()
    )

print(
    "Total Electricity Readings:",
    df[CONSUMER].count()
)

print(
    "Percentage of Missing Values:",
    round(df[CONSUMER].isna().mean() * 100, 2),
    "%"
)

# plot electricity consumption
print("\nGENERATING CONSUMPTION GRAPH..")

plt.figure(figsize=(14, 5))

plt.plot(
    df.index,
    df[CONSUMER],
    linewidth=0.5
)

plt.title(
    f"Electricity Reading (KW)"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "artifacts/mt001_consumption.png",
    dpi=150
)

plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")