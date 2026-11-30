# Language Model Lab

An independent engineering and research project focused on building language models from first principles.

## Project Overview

The goal of this project is to explore, implement, train, and evaluate language models, progressing from basic statistical approaches to transformer-based architectures.

The project emphasizes understanding the fundamental mechanisms of neural networks, language modeling, and modern AI systems.

## Objectives

- Understand the mathematical foundations of neural networks.
- Implement language models from scratch using Python and PyTorch.
- Explore tokenization, embeddings, and attention mechanisms.
- Build a GPT-style transformer architecture.
- Train and evaluate models using local GPU resources.
- Conduct reproducible experiments and document their results.
- Develop an inference API for model integration.

## Technology Stack (Planned)

- Python
- PyTorch
- NVIDIA CUDA
- FastAPI
- Docker
- Git and GitHub

## Development Hardware

| Component | Specification |
|---|---|
| CPU | AMD Ryzen 5 3600 |
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB |
| RAM | 32 GB |

## Roadmap

- [ ] Development environment setup
- [ ] Neural network fundamentals
- [ ] Tokenization and data preparation
- [ ] Statistical language model
- [ ] Neural language model
- [ ] Self-attention mechanism
- [ ] Transformer architecture
- [ ] GPU training pipeline
- [ ] Model evaluation and experiments
- [ ] Inference API
- [ ] Documentation and first release

## Project Status

Active development — neural network fundamentals.

## Author

Developed as an independent learning, research, and software engineering project.

## Development Setup

### Requirements

- Python 3.14.10
- Git

### Installation (Windows / Git Bash)

Create and activate a virtual environment:

```bash
py -3.14 -m venv .venv
source .venv/Scripts/activate
```

Install dependencies for CPU-based development:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-cpu.txt
```

Verify the installation:

```bash
python -m pip check
```

### GPU Installation (NVIDIA CUDA)

A compatible NVIDIA driver is required.

Install dependencies for GPU-based development:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-cuda.txt
```

Verify the installation:

```bash
python -m pip check
python src/check_environment.py
```

## Implemented Modules

| Module | Description |
|---|---|
| `check_environment.py` | Development environment and device diagnostics |
| `tensor_basics.py` | Tensor dimensions, data types, and memory usage |
| `tensor_operations.py` | Vector and matrix operations |
| `neuron.py` | Basic artificial neuron with ReLU activation |
| `linear_layer.py` | Trainable fully connected layer implemented from scratch |
| `autograd_basics.py` | Automatic differentiation and manual gradient descent on CPU or GPU |

## Running Experiments

```bash
python src/check_environment.py
python src/tensor_basics.py
python src/tensor_operations.py
python src/neuron.py
python src/linear_layer.py
python src/autograd_basics.py
```