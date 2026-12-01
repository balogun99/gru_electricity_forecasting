# Chronological Data Splitting.

# import libraries
from pathlib import Path
import pandas as pd

# configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mt001_clean.csv"
)

CONSUMER = "MT_001"

# load processed data
def load_data():

    df = pd.read_csv(
        DATA_PATH,
        parse_dates=["timestamp"],
        index_col="timestamp"
    )

    df.sort_index(inplace=True)

    series = df[CONSUMER].astype("float32")

    return series

# chronological data splitting
def chronological_split(series):

    total_observations = len(series)

    train_end = int(total_observations * 0.70)

    validation_end = int(total_observations * 0.85)

    train = series.iloc[:train_end]

    validation = series.iloc[train_end:validation_end]

    test = series.iloc[validation_end:]

    return train, validation, test

# execution
if __name__ == "__main__":

    series = load_data()

    train, validation, test = chronological_split(series)

    print("=" * 65)
    print("CHRONOLOGICAL DATA SPLITTING")
    print("=" * 65)

    print("\nTotal Observations:", len(series))

    print("\nTRAINING DATA")
    print("Observations:", len(train))
    print("Start Date:", train.index.min())
    print("End Date:", train.index.max())

    print("\nVALIDATION DATA")
    print("Observations:", len(validation))
    print("Start Date:", validation.index.min())
    print("End Date:", validation.index.max())

    print("\nTEST DATA")
    print("Observations:", len(test))
    print("Start Date:", test.index.min())
    print("End Date:", test.index.max())

    print("\nDATA SPLITTING COMPLETED SUCCESSFULLY!.")