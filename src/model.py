# import libraries
# this defines the GRU Architecture
import torch
import torch.nn as nn

# GRU class
class GRUForecaster(nn.Module):

    def __init__(
        self,
        input_size=1,
        hidden_size=64,
        num_layers=2,
        output_size=1,
        dropout=0.2
    ):

        super().__init__()

        # GRU neural network
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # fully connected output layer
        self.fc = nn.Linear(
            hidden_size,
            output_size
        )

    def forward(self, x):

        # pass input sequences through the GRU
        gru_output, hidden_state = self.gru(x)

        # extract the final time-step output
        last_output = gru_output[:, -1, :]

        # generate the forecast
        prediction = self.fc(last_output)

        return prediction