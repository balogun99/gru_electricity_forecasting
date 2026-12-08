# Chronological Data Splitting and Data Scaling and Leakage Prevention..
# this loads, splits, scales and sequences the data
# import libraries
from pathlib import Path
import pandas as pd
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

# configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mt001_clean.csv"
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

SCALER_PATH = ARTIFACTS_DIR / "standard_scaler.joblib"

LOOKBACK = 96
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

# training-only data scaling
def scale_data(train, validation, test):

    # create scaler
    scaler = StandardScaler()

    # fit only on training data
    train_values = train.to_numpy().reshape(-1, 1)

    scaler.fit(train_values)

    # transform all three partitions using training statistics
    train_scaled_values = scaler.transform(train_values)

    validation_scaled_values = scaler.transform(
        validation.to_numpy().reshape(-1, 1)
    )

    test_scaled_values = scaler.transform(
        test.to_numpy().reshape(-1, 1)
    )

    # convert transformed arrays back to pandas series
    train_scaled = pd.Series(
        train_scaled_values.flatten(),
        index=train.index,
        name=CONSUMER
    )

    validation_scaled = pd.Series(
        validation_scaled_values.flatten(),
        index=validation.index,
        name=CONSUMER
    )

    test_scaled = pd.Series(
        test_scaled_values.flatten(),
        index=test.index,
        name=CONSUMER
    )

    # save the fitted scaler for future inference
    joblib.dump(scaler, SCALER_PATH)


    # --------------------------------------------------------
    # CREATE GRU SEQUENCES
    # --------------------------------------------------------

    # Training sequences use only training observations
    X_train, y_train = create_sequences(
        history=train_scaled.iloc[:LOOKBACK],
        targets=train_scaled.iloc[LOOKBACK:],
    )

    # Validation sequences can use the final training
    # observations as historical context
    X_val, y_val = create_sequences(
        history=train_scaled.tail(LOOKBACK),
        targets=validation_scaled,
    )

    # Test sequences can use the final validation
    # observations as historical context
    X_test, y_test = create_sequences(
        history=validation_scaled.tail(LOOKBACK),
        targets=test_scaled,
    )

    print("\n" + "=" * 60)
    print("GRU TIME-SERIES SEQUENCES")
    print("=" * 60)

    print("\nTraining:")
    print("X_train shape:", X_train.shape)
    print("y_train shape:", y_train.shape)

    print("\nValidation:")
    print("X_val shape:", X_val.shape)
    print("y_val shape:", y_val.shape)

    print("\nTesting:")
    print("X_test shape:", X_test.shape)
    print("y_test shape:", y_test.shape)


    return train_scaled, validation_scaled, test_scaled, scaler

# ============================================================
# 5. CREATE TIME-SERIES SEQUENCES
# ============================================================

def create_sequences(history, targets, lookback=LOOKBACK):

    """
    Create input windows and next-step prediction targets.

    history:
        Previous observations available for input context.

    targets:
        Observations that belong to the partition
        we want to predict.

    lookback:
        Number of previous time steps used for prediction.
    """

    # Combine historical context with the target partition
    combined = pd.concat([history, targets])

    # Convert to NumPy arrays
    values = combined.to_numpy(dtype="float32")

    X = []
    y = []

    # The first target occurs immediately after the history
    target_start = len(history)

    for i in range(target_start, len(values)):

        # Previous 96 observations
        X.append(values[i - lookback:i])

        # Next observation
        y.append(values[i])

    # Convert lists to NumPy arrays
    X = np.array(X, dtype="float32").reshape(-1, lookback, 1)

    y = np.array(y, dtype="float32").reshape(-1, 1)

    return X, y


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

    # scale the data
    train_scaled, validation_scaled, test_scaled, scaler = (
        scale_data(train, validation, test)
    )

    print("=" * 65)
    print("TRAINING-ONLY DATA SCALING")
    print("=" * 65)

    print("\nScaler mean:", scaler.mean_[0])
    print("Scaler standard deviation:", scaler.scale_[0])

    print("\nSCALED TRAINING DATA")
    print("Mean:", train_scaled.mean())
    print("Standard Deviation:", train_scaled.std(ddof=0))
    print("Minimum:", train_scaled.min())
    print("Maximum:", train_scaled.max())

    print("\nSCALED VALIDATION DATA")
    print("Mean:", validation_scaled.mean())
    print("Standard deviation:", validation_scaled.std(ddof=0))

    print("\nSaved scaler:", SCALER_PATH)

    print("\nDATA SPLITTING COMPLETED SUCCESSFULLY!.")