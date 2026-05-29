# models/mlp.py
from __future__ import annotations
import torch
import torch.nn as nn


class MLP512(nn.Module):
    """
    Paper-style baseline MLP:
      Input: 512
      Hidden: 512, 256, 200, 200, 128, 64 (ReLU)
      Output: 2 (normalized targets: log10(ne) scaled, Te scaled)
    """
    def __init__(self, input_dim: int = 512, output_dim: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 200),
            nn.ReLU(),
            nn.Linear(200, 200),
            nn.ReLU(),
            nn.Linear(200, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def freeze_first_two_linear_layers(model: MLP512) -> None:
    """
    Freeze first two Linear layers adjacent to input.
    Matches paper's TL procedure for MLP: freeze early layers, fine-tune later ones.
    """
    linear_layers = [m for m in model.net if isinstance(m, nn.Linear)]
    for layer in linear_layers[:2]:
        for p in layer.parameters():
            p.requires_grad = False