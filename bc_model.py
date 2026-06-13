import torch
from torch.utils.data import Dataset
import torch.nn as nn
from torch.utils.data import DataLoader


class BCPolicy(nn.Module):

    def __init__(self, obs_dim, action_dim):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(obs_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, action_dim),
            #nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)
