import sys

import numpy as np
import torch


print("Language Model Lab")
print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("CUDA available:", torch.cuda.is_available())

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

tensor = torch.tensor([1, 2, 3, 4], device=device)

print("Tensor:", tensor)
print("Shape:", tensor.shape)
print("Dimensions:", tensor.ndim)
print("Data type:", tensor.dtype)
print("Tensor device:", tensor.device)