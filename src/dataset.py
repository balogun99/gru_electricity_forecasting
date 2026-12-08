# import libraries
# this creates PyTorch DataLoaders
import torch
from torch.utils.data import Dataset, DataLoader

# electricity time-series dataset class
class ElectricityDataset(Dataset):

    def __init__(self, X, y):

        # convert numpy arrays into pytorch tensors
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):

        # return the total number of sequences
        return len(self.X)

    def __getitem__(self, index):

        # return one input sequence and its target
        return self.X[index], self.y[index]

# create dataloaders for training, validation, and testing
def create_dataloaders(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    batch_size=64
):

    train_dataset = ElectricityDataset(X_train, y_train)

    val_dataset = ElectricityDataset(X_val, y_val)

    test_dataset = ElectricityDataset(X_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True, # helps the model learn without relying on a fixed sequence order between batches.
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, # this preserves order
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False, # this preserves order for evaluation and timestamp alignment
        num_workers=0
    )

    return train_loader, val_loader, test_loader