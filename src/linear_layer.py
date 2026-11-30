import torch
from torch import nn


class LinearLayer(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features

        self.weights = nn.Parameter(
            torch.randn(out_features, in_features) * (in_features**-0.5)
        )

        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs @ self.weights.T + self.bias


def main() -> None:
    torch.manual_seed(42)

    layer = LinearLayer(in_features=3, out_features=4)

    inputs = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    outputs = layer(inputs)

    print("--- Linear Layer ---")
    print("Inputs:\n", inputs)
    print("Input shape:", inputs.shape)

    print("\nWeights:\n", layer.weights)
    print("Weights shape:", layer.weights.shape)

    print("\nBias:", layer.bias)
    print("Bias shape:", layer.bias.shape)

    print("\nOutputs:\n", outputs)
    print("Output shape:", outputs.shape)

    parameters = sum(p.numel() for p in layer.parameters())

    print("\nTotal parameters:", parameters)

    expected_shape = (2, 4)

    assert outputs.shape == expected_shape

    reference = torch.nn.functional.linear(inputs, layer.weights, layer.bias)

    torch.testing.assert_close(outputs, reference)

    print("Shape test: PASSED")
    print("Computation test: PASSED")


if __name__ == "__main__":
    main()
