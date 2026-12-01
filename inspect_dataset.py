# import libraries
import pandas as pd

# dataset location
# DATA_PATH = "/Users/macbookpro/Desktop/pytorch_bootcamp/gru_electricity_forecasting/data/raw/LD2011_2014.txt"
DATA_PATH = "data/raw/LD2011_2014.txt"

print("=" * 60)
print("ELECTRICITY DATASET INSPECTION")
print("=" * 60)

sample = pd.read_csv(
    DATA_PATH,
    sep=";",
    nrows=5
)

print("\n1. FIRST FIVE ROWS")
print(sample)

print("\n2. DATASET COLUMNS")
print(sample.columns.tolist())

print("\n3. NUMBER OF COLUMNS")
print(len(sample.columns))

print("\n4. DATA TYPES")
print(sample.dtypes)

print("\n5. FIRST COLUMN NAME")
print(sample.columns[0])

print("\n6. NUMBER OF CONSUMERS")
print(len(sample.columns) - 1)

print("\nINSPECTION COMPLETED")