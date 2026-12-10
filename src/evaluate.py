# import libraries
from sympy import rotations
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from data_preparation import (
    LOOKBACK,
    load_data,
    chronological_split,
    scale_data,
    create_sequences,
)
from dataset import create_dataloaders
from model import GRUForecaster

# configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "checkpoints"
    / "ELECTRICITY_FORECASTING_best_gru_model.pth"
)
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
PREDICTIONS_PATH = ARTIFACTS_DIR / "gru_test_predictions.csv"
PLOT_PATH = ARTIFACTS_DIR / "gru_test_predictions.png"
BATCH_SIZE = 64
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# recreate the test dataset
print("=" * 65)
print("GRU MODEL EVALUATION")
print("=" * 65)

series = load_data()
train, validation, test = chronological_split(series)
train_scaled, validation_scaled, test_scaled, scaler = scale_data(
    train, validation, test
)

X_train, y_train = create_sequences(
    history=train_scaled.iloc[:LOOKBACK],
    targets=train_scaled.iloc[LOOKBACK:],
)

X_val, y_val = create_sequences(
    history=train_scaled.tail(LOOKBACK),
    targets=validation_scaled,
)

X_test, y_test = create_sequences(
    history=validation_scaled.tail(LOOKBACK),
    targets=test_scaled,
)

_, _, test_loader = create_dataloaders(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
)

print("\nTest Samples:", len(test_loader.dataset))

# load the best model checkpoint
if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
)

model = GRUForecaster(
    input_size=1,
    hidden_size=checkpoint["hidden_size"],
    num_layers=checkpoint["num_layers"],
    output_size=1,
    dropout=checkpoint["dropout"],
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE)
model.eval()

print("\nBest checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint validation loss:", checkpoint["validation_loss"])

# generate test predictions
predictions_scaled = []
actuals_scaled = []
baseline_scaled = []

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(DEVICE)

        predictions = model(X_batch)

        predictions_scaled.extend(
            predictions.cpu().numpy().flatten()
        )

        actuals_scaled.extend(
            y_batch.numpy().flatten()
        )

        # persistence baseline
        # predict the next value using the last input value
        baseline_scaled.extend(
            X_batch[:, -1, 0].cpu().numpy()
        )

# convert back to original KW scale
predictions_kw = scaler.inverse_transform(
    np.array(predictions_scaled).reshape(-1, 1)
).flatten()

actuals_kw = scaler.inverse_transform(
    np.array(actuals_scaled).reshape(-1, 1)
).flatten()

baseline_kw = scaler.inverse_transform(
    np.array(baseline_scaled).reshape(-1, 1)
).flatten()

# calculate performance metrics
def calculate_metrics(actual, predicted):

    mae = np.mean(np.abs(actual - predicted))

    rmse = np.sqrt(
        np.mean((actual - predicted) ** 2)
    )

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(actual - predicted))
        / max(total_actual, 1e-8)
    ) * 100

    smape_denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape = np.mean(
        2 * np.abs(actual - predicted)
        / np.maximum(smape_denominator, 1e-8)
    ) * 100

    return {
        "Mean Absolute Error (MAE)": mae,
        "Root Mean Squared Error (RMSE)": rmse,
        "WAPE": wape,
        "sMAPE": smape,
    }

gru_metrics = calculate_metrics(
    actuals_kw,
    predictions_kw,
)

baseline_metrics = calculate_metrics(
    actuals_kw,
    baseline_kw,
)

# display results
print("\n" + "=" * 65)
print("TEST PERFORMANCE - ORIGINAL KW SCALE")
print("=" * 65)

print("\nGRU MODEL")

for metric, value in gru_metrics.items():
    print(f"{metric} : {value:.4f}")

print("\nPERSISTENCE BASELINE")

for metric, value in baseline_metrics.items():
    print(f"{metric} : {value:.4f}")

# save predictions
test_timestamps = test.index

results = pd.DataFrame(
    {
        "timestamp": test_timestamps,
        "actual_kw": actuals_kw,
        "gru_prediction_kw": predictions_kw,
        "baseline_prediction_kw": baseline_kw,
    }
)

results.to_csv(PREDICTIONS_PATH, index=False)

print("\nPredictions saved to:", PREDICTIONS_PATH)

# plot the first 7 days
intervals_per_day = 96
number_of_points = min(
    7 * intervals_per_day,
    len(results),
)

plot_data = results.iloc[:number_of_points]

plt.figure(figsize=(15, 6))

plt.plot(
    plot_data["timestamp"],
    plot_data["actual_kw"],
    label="Actual Consumption",
)

plt.plot(
    plot_data["timestamp"],
    plot_data["gru_prediction_kw"],
    label="GRU prediction",
)

plt.plot(
    plot_data["timestamp"],
    plot_data["baseline_prediction_kw"],
    label="Persistence baseline",
    alpha=0.7,
)

plt.title("GRU Electricity Forecasting - First 7 Test Days")
plt.xlabel("Timestamp")
plt.ylabel("Electricity Consumption (KW)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(PLOT_PATH, dpi=300)
plt.close()

print("Predictions Plot Saved to:", PLOT_PATH)
print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")