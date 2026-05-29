import torch.nn as nn
import torch.nn.functional as F


class Encoder_Net(nn.Module):
    def __init__(self, layers, dims):
        super().__init__()
        self.layers1 = nn.Linear(dims[0], dims[1])
        self.layers2 = nn.Linear(dims[0], dims[1])

    def forward(self, x):
        out1 = F.normalize(self.layers1(x), dim=1, p=2)
        out2 = F.normalize(self.layers2(x), dim=1, p=2)
        return out1, out2
