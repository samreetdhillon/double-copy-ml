# KLT kernel prediction model
import torch
import torch.nn as nn

class KLTRegressor(nn.Module):
    def __init__(self, input_dim=5):
        super(KLTRegressor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.LeakyReLU(), # Better for regression than standard ReLU
            nn.Linear(64, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1) # Single scalar output: M4
        )
        
    def forward(self, x):
        return self.net(x)