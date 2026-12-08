# import libraries
from engine import train_one_epoch, evaluate_model, EarlyStopping

print("=" * 60)
print("TRAINING ENGINE VERIFICATION")
print("=" * 60)

# verify functions
print("\nTraining Function:", callable(train_one_epoch))
print("Evaluate Function:", callable(evaluate_model))

# verify early stopping
early_stopping = EarlyStopping(patience=3)

early_stopping(1.0)
early_stopping(0.9)
early_stopping(0.91)
early_stopping(0.92)
early_stopping(0.93)

print("\nEARLY STOPPING TEST")
print("Best validation loss:", early_stopping.best_loss)
print("Counter:", early_stopping.counter)
print("Early Stopping activated:", early_stopping.early_stop)

assert callable(train_one_epoch)
assert callable(evaluate_model)
assert early_stopping.early_stop is True

print("\nTRAINING ENGINE VERIFIED SUCCESSFULLY!")