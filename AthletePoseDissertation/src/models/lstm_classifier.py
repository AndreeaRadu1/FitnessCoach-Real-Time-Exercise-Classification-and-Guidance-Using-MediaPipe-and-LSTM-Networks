import torch
import torch.nn as nn

class LSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim,          
        hidden_dim=128,
        num_layers=2,
        num_classes=3,
        bidirectional=True,
        dropout=0.3,
        use_batchnorm=False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_directions = 2 if bidirectional else 1
        self.bidirectional = bidirectional


        self.lstm = nn.LSTM(
            input_size=input_dim,      
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )


        if use_batchnorm:
            self.bn = nn.BatchNorm1d(input_dim)
        else:
            self.bn = None

    
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * self.num_directions, hidden_dim//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, num_classes),
        )


    def forward(self, x):
        if self.bn is not None:
            x = x.permute(0, 2, 1)
            x = self.bn(x)
            x = x.permute(0, 2, 1)


        out, (h_n, c_n) = self.lstm(x) 

        h_last = h_n[-self.num_directions:]
        h_last = h_last.transpose(0, 1).reshape(x.size(0), -1)
        logits = self.fc(h_last)
        return logits