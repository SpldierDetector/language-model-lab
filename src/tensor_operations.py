import torch


def main() -> None:
    # Input vectors
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])

    print("--- Input Vector ---")
    print("A:", a)
    print("B:", b)

    # Element-wise operations
    print("\n--- Element-wise Operations ---")
    print("Addition:", a + b)
    print("Subtraction:", a - b)
    print("Multiplication:", a * b)
    print("Division:", a / b)

    # Scalar multiplication
    print("\n--- Scalar Multiplication ---")
    print("A * 2:", a * 2)

    # Dot product
    print("\n--- Dot Product ---")
    print("Dot product:", torch.dot(a, b))

    # Matrices
    matrix_a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    matrix_b = torch.tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])

    print("\n --- Matrices ---")
    print("Matrix A:\n", matrix_a)
    print("Matrix B:\n", matrix_b)

    # Matrix multiplication
    result = matrix_a @ matrix_b

    print("\n --- Matrix Multiplication ---")
    print("Result:\n", result)
    print("Shape:", result.shape)

    # Transposition
    print("\n--- Transposition ---")
    print("Original shape:", matrix_a.shape)
    print("Transposed matrix:\n", matrix_a.T)
    print("Transposed shape:", matrix_a.T.shape)

    # Reduction operations
    print("\n--- Reduction Operations ---")
    print("Sum:", a.sum())
    print("Mean:", a.mean())
    print("Max:", a.max())
    print("Min:", a.min())


if __name__ == "__main__":
    main()
