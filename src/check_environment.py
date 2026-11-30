import sys

import numpy as np
import torch


def main() -> None:
    print("Language Model Lab")
    print("Python:", sys.version)
    print("PyTorch:", torch.__version__)
    print("NumPy:", np.__version__)

    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")

    print("\n--- Device Information ---")
    print("CUDA available:", cuda_available)
    print("CUDA version:", torch.version.cuda)
    print("Device:", device)

    if cuda_available:
        print("GPU:", torch.cuda.get_device_name(0))

        properties = torch.cuda.get_device_properties(0)

        print("VRAM:", round(properties.total_memory / 1024**3, 2), "GiB")

    print("\n--- Tensor Diagnostics ---")

    tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)

    print("Tensor:", tensor)
    print("Shape:", tensor.shape)
    print("Dimensions:", tensor.ndim)
    print("Data type:", tensor.dtype)
    print("Tensor device:", tensor.device)

    print("\n--- Computation Test ---")

    matrix_a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)

    matrix_b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=device)

    result = matrix_a @ matrix_b

    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], device=device)

    print("Matrix multiplication:\n", result)

    torch.testing.assert_close(result, expected)

    print("Computation test: PASSED")


if __name__ == "__main__":
    main()
