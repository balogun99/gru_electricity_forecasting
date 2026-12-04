# import libraries
import torch

from data_preparation import(
    LOOKBACK,
    load_data,
    chronological_split,
    scale_data,
    create_sequences
)

from dataset import create_dataloaders

# project configuration
BATCH_SIZE = 64

# load and prepare data
series = load_data()

train, validation, test = chronological_split(series)

train_scaled, validation_scaled, test_scaled, scaler = (
    scale_data(train, validation, test)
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

# create pytorch dataloaders
train_loader, val_loader, test_loader = create_dataloaders(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
)

# inspect a training batch
X_batch, y_batch = next(iter(train_loader))

print("=" * 65)
print("PYTORCH DATALOADER VERIFICATION")
print("=" * 65)

print("\nDATASET SIZES")
print("Training Samples:", len(train_loader.dataset))
print("Validation Samples:", len(val_loader.dataset))
print("Testing Samples:", len(test_loader.dataset))

print("\nNUMBER OF BATCHES")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

print("\nTRAINING BATCH SHAPES")
print("X_batch shape:", X_batch.shape)
print("y_batch shape:", y_batch.shape)

print("\nTENSOR DATA TYPES INFORMATION")
print("Input tensor type:", X_batch.dtype)
print("Target tensor type:", y_batch.dtype)
print("Input tensor device:", X_batch.device)
print("Target tensor device:", y_batch.device)

print("\nSAMPLES VALUES")
print("First input sequence:", X_batch[0, :5, 0])
print("First target value:", y_batch[0])

print("\DATA PREPARATION VERIFICATION")
print("Training mean:", train_scaled.mean())
print("Training standard deviation:", train_scaled.std(ddof=0))
print("Scaler mean:", scaler.mean_[0])
print("Scaler standard deviation:", scaler.scale_[0])

# Three important PyTorch concepts:
# - Tensor: PyTorch's numerical data structure, used for neural-network computations.
# - Dataset: Defines how individual training examples are stored and retrieved.
# - DataLoader: Groups examples into batches and supplies them to the model.