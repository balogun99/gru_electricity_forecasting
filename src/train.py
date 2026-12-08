# import libraries
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from data_preparation import (
    LOOKBACK,
    load_data,
    chronological_split,
    scale_data,
    create_sequences
)
from dataset import create_dataloaders
from model import GRUForecaster
from engine import train_one_epoch, evaluate_model, EarlyStopping

# configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = CHECKPOINT_DIR / "ELECTRICITY_FORECASTING_best_gru_model.pth"

BATCH_SIZE = 64
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5
EPOCHS = 10
PATIENCE = 3

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# load and prepare data
print("=" * 65)
print("LOADING ELECTRICITY CONSUMPTION DATA")
print("=" * 65)

series = load_data()

train, validation, test = chronological_split(series)

train_scaled, validation_scaled, test_scaled, scaler = scale_data(
    train, validation, test
)

# create time-series sequences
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

# create dataloaders
train_loader, val_loader, test_loader = create_dataloaders(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
)

print("\nDATASET INFORMATION")
print("Training Samples:", len(train_loader.dataset))
print("Validation Samples:", len(val_loader.dataset))
print("Testing Samples:", len(test_loader.dataset))

# initialize the GRU model
model = GRUForecaster(
    input_size=1,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    output_size=1,
    dropout=DROPOUT,
)

model = model.to(DEVICE)
print("\nMODEL DEVICE:", DEVICE)

# loss function and optimizer
criterion = nn.MSELoss()

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)

# learning rate scheduler
scheduler = ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=2,
    min_lr=1e-5,
)

# early stopping
early_stopping = EarlyStopping(
    patience=PATIENCE,
    min_delta=0.0001,
)

# training loop
history = {
    "train_loss": [],
    "validation_loss": [],
}

print("\n" + "=" * 65)
print("STARTING GRU MODEL TRAINING")
print("=" * 65)

for epoch in range(EPOCHS):

    train_loss = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        DEVICE,
    )

    validation_loss = evaluate_model(
        model,
        val_loader,
        criterion,
        DEVICE,
    )

    scheduler.step(validation_loss)

    history["train_loss"].append(train_loss)
    history["validation_loss"].append(validation_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}]"
        f"| Train Loss: {train_loss:.6f}"
        f"| Validation Loss: {validation_loss:.6f} "
        f"| Learning Rate: {current_lr:.7f}"
    )

    # save the model
    if validation_loss < early_stopping.best_loss - early_stopping.min_delta:

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_loss": validation_loss,
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "lookback": LOOKBACK,
            },
            CHECKPOINT_PATH,
        )

        print("Best model checkpoint saved")

    # check early stopping condition
    early_stopping(validation_loss)

    if early_stopping.early_stop:

        print("Early stopping activated")

        break

# training summary
print("\n" + "=" * 65)
print("GRU TRAINING COMPLETED")
print("=" * 65)

print("Epochs completed:", len(history["train_loss"]))
print("Best validation loss:", early_stopping.best_loss)
print("Best model path:", CHECKPOINT_PATH)

print("\nTraining and Validation Losses:")
for epoch, (train_loss, val_loss) in enumerate(
    zip(history["train_loss"], history["validation_loss"]),
    start=1,
):

    print(
        f"Epoch {epoch}: "
        f"Train= {train_loss:.6f} |"
        f"Validation= {val_loss:.6f}"
    )

print("\nTRAINING PIPELINE FINISHED SUCCESSFULLY!")