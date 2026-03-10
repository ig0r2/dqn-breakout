import torch
from torch import nn


class DQN(nn.Module):
    def __init__(self, in_dim: tuple, out_dim: int):
        super().__init__()
        num_frames, _, _ = in_dim

        self.net = nn.Sequential(
            nn.Conv2d(in_channels=num_frames, out_channels=16, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Flatten(),
            nn.LazyLinear(out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=out_dim)
        )

        # forward pass to initialize lazylinear
        self(torch.zeros(1, *in_dim))

    def forward(self, x):
        return self.net(x)
