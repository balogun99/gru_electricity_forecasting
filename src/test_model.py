# import libraries
import torch
from model import GRUForecaster
from dataset import create_dataloaders

# model configuration
INPUT_SIZE = 1
HIDDEN_SIZE = 64
NUM_LAYERS = 2
OUTPUT_SIZE = 1
DROPOUT = 0.2

# create the model
model = GRUForecaster(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS,
    output_size=OUTPUT_SIZE,
    dropout=DROPOUT
)

# create a simple input batch
dummy_input = torch.randn(64, 96, 1)

# generate predictions
model.eval()

with torch.no_grad():
    predictions = model(dummy_input)

# display verification results
print("=" * 60)
print("GRU MODEL ARCHITECTURE VERIFICATION")
print("=" * 60)

print("\nMODEL ARCHITECTURE:")
print(model)

print("\nINPUT INFORMATION")
print("Input Shape:", dummy_input.shape)
print("Input Data Shape:", dummy_input.dtype)

print("\nOUTPUT INFORMATION")
print("Prediction Shape:", predictions.shape)
print("Prediction Data Type:", predictions.dtype)

print("MODEL PARAMETERS")
total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)

# verify expeceted output
assert predictions.shape == (64, 1)

print("\nGRU MODEL CREATED SUCCESSFULLY!")