import torch


class Neuron:
    def __init__(self, weights: torch.Tensor, bias: float) -> None:
        self.weights = weights
        self.bias = bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weighted_sum = torch.dot(inputs, self.weights)
        z = weighted_sum + self.bias

        return torch.relu(z)


def main() -> None:
    weights = torch.tensor([0.5, -1.0, 2.0], dtype=torch.float32)

    bias = -1.0
    neuron = Neuron(weights, bias)
    inputs = torch.tensor([1.0, 2.0, 3.0])
    output = neuron.forward(inputs)

    print("--- Artificial Neuron ---")
    print("Inputs:", inputs)
    print("Weights:", neuron.weights)
    print("Bias:", neuron.bias)
    print("Weighted sum:", torch.dot(inputs, weights))
    print("Output:", output)

    negative_inputs = torch.tensor([3.0, 2.0, 0.0])
    negative_output = neuron.forward(negative_inputs)

    print("\n--- Second Experiment ---")
    print("Inputs:", negative_inputs)
    print("Output:", negative_output)


if __name__ == "__main__":
    main()
