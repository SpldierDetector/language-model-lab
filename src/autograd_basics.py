import torch

from linear_layer import LinearLayer


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Training device:", device)

    layer = LinearLayer(
        in_features=1,
        out_features=1,
    ).to(device)

    # Initialize parameters
    with torch.no_grad():
        layer.weights.zero_()
        layer.bias.zero_()

    inputs = torch.tensor([[2.0]], device=device)
    targets = torch.tensor([[5.0]], device=device)

    learning_rate = 0.05

    print("--- Initial Parameters ---")
    print("Weights:", layer.weights)
    print("Bias:", layer.bias)

    # Forward pass
    predictions = layer(inputs)

    # Calculate loss
    loss = ((predictions - targets) ** 2).mean()

    print("\n--- Forward Pass ---")
    print("Prediction:", predictions.item())
    print("Target:", targets.item())
    print("Loss:", loss.item())

    # Backward pass
    layer.zero_grad(set_to_none=True)
    loss.backward()

    print("\n--- Gradients ---")
    print("Weight gradient:", layer.weights.grad)
    print("Bias gradient:", layer.bias.grad)

    # Gradient descent
    with torch.no_grad():
        for parameter in layer.parameters():
            if parameter.grad is not None:
                parameter -= learning_rate * parameter.grad

    print("\n--- Updated Parameters ---")
    print("Weights:", layer.weights)
    print("Bias:", layer.bias)

    # Evaluate updated model
    with torch.no_grad():
        new_predictions = layer(inputs)
        new_loss = ((new_predictions - targets) ** 2).mean()

    print("\n--- Updated Prediction ---")
    print("Prediction:", new_predictions.item())
    print("Loss:", new_loss.item())

    assert new_loss.item() < loss.item()

    print("Learning test: PASSED")


if __name__ == "__main__":
    main()
