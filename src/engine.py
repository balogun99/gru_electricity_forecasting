# import libraries
# this handles training, validation and early stopping
import torch
import torch.nn as nn

# function to train the model
def train_one_epoch(model, train_loader, criterion, optimizer, device):

    """
    Train the model for one complete epoch
    """

    model.train()
    total_loss = 0.0

    for X_batch, y_batch in train_loader:

        # move data to the selected device
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        # clear gradients
        optimizer.zero_grad()

        # generate predictions
        predictions = model(X_batch)

        # calculate prediction error
        loss = criterion(predictions, y_batch)

        # backpropagate the error
        loss.backward()

        # update model parameters
        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)

    average_loss = total_loss / len(train_loader.dataset)

    return average_loss

# function to evaluate the model
def evaluate_model(model, data_loader, criterion, device):

    """"
    Evaluate the model without updating its parameters
    """

    # These switch the model into evaluation mode and prevent unnecessary gradient calculations during validation.
    model.eval()
    total_loss = 0.0

    with torch.no_grad():

        for X_batch, y_batch in data_loader:

            # move data to the selected device
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            # generate predictions
            predictions = model(X_batch)

            # calculate prediction error
            loss = criterion(predictions, y_batch)

            total_loss += loss.item() * X_batch.size(0)

        average_loss = total_loss / len(data_loader.dataset)

        return average_loss

# function to make early stopping decisions
class EarlyStopping:

    def __init__(self, patience=7, min_delta=0.0001):

        """"
        Initialize the early stopping mechanism
        """

        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, validation_loss):

        """
        check if the early stopping condition is met
        """

        if validation_loss < self.best_loss - self.min_delta:

            self.best_loss = validation_loss
            self.counter = 0

        else:

            self.counter += 1

            if self.counter >= self.patience:
                self.early_stop = True