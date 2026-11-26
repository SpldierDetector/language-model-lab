import torch

def describe_tensor(name: str, tensor: torch.Tensor) -> None:
  print(f"\n--- {name} ---")
  print("Tensor:", tensor)
  print("Shape:", tensor.shape)
  print("Dimensions:", tensor.ndim)
  print("Data type:", tensor.dtype)
  print("Device:", tensor.device)
  print("Elements:", tensor.numel())
  print("Memory:", tensor.numel() * tensor.element_size(), "bytes")

def main() -> None:
  scalar = torch.tensor(42)
  vector = torch.tensor([1, 2, 3, 4, 5])
  matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
  ])

  tensor_3d = torch.tensor([
    [
      [1, 2, 3],
      [4, 5, 6]
    ],
    [
      [7, 8, 9],
      [10, 11, 12]
    ]
  ])

  vector_float32 = torch.tensor(
    [1.0, 2.0, 3.0],
    dtype=torch.float32
  )

  vector_float64 = torch.tensor(
    [1.0, 2.0, 3.0],
    dtype=torch.float64
  )

  token_embeddings = torch.tensor([
    [0.2, 0.7, -0.3, 0.1],
    [0.8, -0.2, 0.5, 0.4],
    [-0.1, 0.9, 0.3, 0.6]
  ], dtype=torch.float32)

  describe_tensor("Token Embeddings", token_embeddings)
  describe_tensor("Scalar", scalar)
  describe_tensor("Vector", vector)
  describe_tensor("Matrix", matrix)
  describe_tensor("3D Tensor", tensor_3d)
  describe_tensor("Float32 Vector", vector_float32)
  describe_tensor("Float64 Vector", vector_float64)

if __name__ == "__main__":
  main()
