# import libraries
from pathlib import Path
import pandas as pd

# configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "LD2011_2014.txt"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA_PATH = (
    PROCESSED_DIR / "mt001_clean.csv"
)

CONSUMER = "MT_001"

START_DATE = "2012-01-01"

# load raw data
def load_raw_data():

    print("\nLoading raw electricity data....")

    df = pd.read_csv(
        RAW_DATA_PATH,
        sep=";",
        usecols={"Unnamed: 0", CONSUMER},
        decimal=",",
        low_memory=False
    )

    df.rename(
        columns={"Unnamed: 0" : "timestamp"},
        inplace=True
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df[CONSUMER] = pd.to_numeric(
        df[CONSUMER],
        errors="coerce"
    )

    df.dropna(subset=["timestamp"], inplace=True)

    df.set_index("timestamp", inplace=True)

    df.sort_index(inplace=True)

    print("Raw data loaded successfully")

    return df

# clean data
def clean_data(df):

    print("\nCleaning Electricity Data....")

    original_count = len(df)

    # exclude the initial inactive period
    df = df.loc[START_DATE:].copy()

    # check duplicate timestamps
    duplicate_count = df.index.duplicated().sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate timestamps."
        )

    # check missing electricity readings
    missing_count = df[CONSUMER].isna().sum()

    if missing_count > 0:
        raise ValueError(
            f"Found {missing_count} missing readings."
            "Investigate before training"
        )

    # validate timestamps interval
    time_differences = df.index.to_series().diff()

    invalid_intervals = (
        time_differences.dropna()
        != pd.Timedelta(minutes=15)
    ).sum()

    if invalid_intervals > 0:
        raise ValueError(
            f"Found {invalid_intervals} invalid timestamp intervals."
        )

    # preserve zero readings
    zero_count = (df[CONSUMER] == 0).sum()
    print("Cleaning completed.")

    print("\nDATA CLEANING SUMMARY")
    print("--------------------------------")
    print("Original observations:", original_count)
    print("Cleaned observations:", len(df))
    print("Removed Observations:", original_count - len(df))
    print("Missed Readings:", df[CONSUMER].isna().sum())
    print("Duplicate timestamps:", duplicate_count)
    print("Zero readings retained:", zero_count)
    print("First Timestamp:", df.index.min())
    print("Last timestamps:", df.index.max())

    return df

# save save processed data
def save_processed_data(df):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_DATA_PATH)

    print("\nProcessed dataset saved successfully.")

    print("Location:", PROCESSED_DATA_PATH)

# main execution
def main():

    df = load_raw_data()

    df = clean_data(df)

    save_processed_data(df)

    print("\nPREPROCESSING PIPELINE COMPLETED!.")

if __name__ == "__main__":
    main()