import torch
import torch.nn as nn


class GKLoss(nn.Module):
    def __init__(self, alpha=0.2, sigma=5):
        super().__init__()
        self.sigma = sigma
        self.alpha = alpha

    def forward(self, x):
        out_1 = torch.sqrt(torch.sum(torch.square(x)))
        loss = -(torch.exp(-out_1 / (2 * (self.sigma ** 2)))) - self.alpha

        return loss
