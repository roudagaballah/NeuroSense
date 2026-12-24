"""Hybrid CNN-LSTM for NeuroSense, written from scratch.

The CNN front-end turns the raw 1024-sample window into a shorter sequence of
learned feature vectors; the LSTM then models how those features evolve over time.

    input : (batch, 1, 1024)
    output: (batch, num_classes) raw logits
"""
import torch
import torch.nn as nn

from src.models.base import BaseBearingModel
from src.models.cnn import ConvBlock


class CNNLSTM(BaseBearingModel):
    def __init__(self, num_classes=4, in_channels=1,
                 channels=(16, 32, 64), kernel_sizes=(15, 9, 5),
                 lstm_hidden=64, lstm_layers=1, bidirectional=False,
                 fc_hidden=64, dropout=0.5, lstm_dropout=0.2):
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        self._config = {
            "num_classes": num_classes,
            "in_channels": in_channels,
            "channels": tuple(channels),
            "kernel_sizes": tuple(kernel_sizes),
            "lstm_hidden": lstm_hidden,
            "lstm_layers": lstm_layers,
            "bidirectional": bidirectional,
            "fc_hidden": fc_hidden,
            "dropout": dropout,
            "lstm_dropout": lstm_dropout,
        }
        layers, prev = [], in_channels
        for ch, k in zip(channels, kernel_sizes):
            layers.append(ConvBlock(prev, ch, k, pool=2))
            prev = ch
        self.features = nn.Sequential(*layers)          # (B, C, T)

        self.bidirectional = bidirectional
        self.lstm = nn.LSTM(
            input_size=prev, hidden_size=lstm_hidden, num_layers=lstm_layers,
            batch_first=True, bidirectional=bidirectional,
            dropout=lstm_dropout if lstm_layers > 1 else 0.0,
        )
        out_dim = lstm_hidden * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x):
        x = self.features(x)            # (B, C, T)
        x = x.transpose(1, 2)           # (B, T, C): time steps for the LSTM
        _, (h_n, _) = self.lstm(x)      # h_n: (layers * directions, B, hidden)
        if self.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)   # last layer, both directions
        else:
            h = h_n[-1]
        return self.classifier(h)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(8, 1, 1024)
    for kw in [dict(), dict(bidirectional=True), dict(lstm_layers=2, lstm_hidden=32)]:
        m = CNNLSTM(**kw).eval()
        y = m(x)
        assert y.shape == (8, 4)
        print(kw, tuple(y.shape), f"{count_parameters(m):,} params")
