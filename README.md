# TorchMinds

Run PyTorch code on MindSpore backend seamlessly, with zero code changes.

## Features

- **Zero Code Modification**: Just add `torchminds.enable_globally()`
- **Transparent Conversion**: Automatically intercepts PyTorch operations
- **Full Compatibility**: Supports PyTorch's Tensor API, nn.Module, autograd, etc.

## Installation

```bash
pip install torchminds
```

Or install from source:

```bash
git clone https://github.com/yourusername/torchminds.git
cd torchminds
pip install -e .
```

## Quick Start

```python
import torch
import torchminds

# Enable TorchMinds globally
torchminds.enable_globally()

# Your PyTorch code runs on MindSpore automatically!
x = torch.randn(3, 3, device='mindspore')
y = torch.randn(3, 3, device='mindspore')
z = x + y

print(z)  # Computed using MindSpore backend
```

## Examples

### Simple Neural Network

```python
import torch
import torch.nn as nn
import torchminds

torchminds.enable_globally()

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleNet()
x = torch.randn(32, 784, device='mindspore')
output = model(x)  # Runs on MindSpore!
```

## Documentation

Full documentation available at: https://torchminds.readthedocs.io

## Development Status

TorchMinds is currently in **alpha** stage. See [Implementation Checklist](TorchMinds_Implementation_Checklist.md) for progress.

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

Apache License 2.0

## Acknowledgments

Inspired by [TorchAx](https://github.com/pytorch/xla/tree/master/experimental/torch_xla2) (PyTorch on JAX).
