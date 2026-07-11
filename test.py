import os

import torch
x = torch.randn(3,1,1,1)

torch.save(x, 'test_tensor.pt')
