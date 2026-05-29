# models/CNN.py
from __future__ import annotations

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """
    1D CNN for Thomson scattering spectra regression.

    Input:
      x shape = (batch, input_dim), for example (batch, 512)

    Output:
      shape = (batch, 2), corresponding to normalized targets:
      [scaled log10(ne), scaled Te]
    """
    def __init__(self, input_dim: int = 512, output_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.features = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )

        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(p=0.10),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # DataLoader gives spectra as (batch, input_dim). Conv1d needs (batch, channels, length).
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.regressor(self.features(x))


def freeze_first_two_conv_layers(model: CNN1D) -> None:
    """
    Freeze the first two Conv1d layers for transfer learning.
    This is the CNN analogue of freezing early MLP layers.
    """
    conv_layers = [m for m in model.features if isinstance(m, nn.Conv1d)]
    for layer in conv_layers[:2]:
        for p in layer.parameters():
            p.requires_grad = False
