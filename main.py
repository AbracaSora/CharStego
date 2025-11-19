import numpy
import torch
import torch.nn as nn

x = torch.randn(1, 1, 64, 64)

print(x[0, :, 1, :].shape)