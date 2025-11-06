#!/bin/bash

# TorchMinds 项目初始化脚本
# 用法: bash bootstrap_torchminds.sh [项目路径]

set -e  # 遇到错误立即退出

PROJECT_NAME="torchminds"
# 设置当前目录为工作目录
PROJECT_DIR=$(pwd)
echo "========================================="
echo "TorchMinds 项目初始化"
echo "========================================="
echo "项目路径: $PROJECT_DIR"
echo ""

# 1. 创建项目目录
echo "[1/10] 创建项目目录结构..."
mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"

mkdir -p torchminds/{ops,nn,utils,tests}
mkdir -p examples
mkdir -p docs

# 2. 创建核心文件
echo "[2/10] 创建核心 Python 文件..."

# __init__.py
touch torchminds/__init__.py
touch torchminds/ops/__init__.py
touch torchminds/nn/__init__.py
touch torchminds/utils/__init__.py

# 核心模块
touch torchminds/tensor.py
touch torchminds/environment.py
touch torchminds/config.py
touch torchminds/device_module.py
touch torchminds/view.py
touch torchminds/decompositions.py
touch torchminds/interop.py

# 操作模块
touch torchminds/ops/ops_registry.py
touch torchminds/ops/mappings.py
touch torchminds/ops/maten.py
touch torchminds/ops/mtorch.py
touch torchminds/ops/op_base.py

# 工具模块
touch torchminds/utils/pytree.py

# 测试
touch torchminds/tests/__init__.py
touch torchminds/tests/test_basic_ops.py
touch torchminds/tests/test_models.py
touch torchminds/tests/test_accuracy.py

# 3. 创建 setup.py
echo "[3/10] 创建 setup.py..."
cat > setup.py << 'EOF'
from setuptools import setup, find_packages

setup(
    name="torchminds",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Run PyTorch code on MindSpore backend seamlessly",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/torchminds",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "mindspore>=2.0.0",
        "numpy>=1.20.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=3.0.0",
            "black>=22.0.0",
            "isort>=5.10.0",
            "mypy>=0.950",
            "flake8>=4.0.0",
        ],
        "docs": [
            "sphinx>=4.0.0",
            "sphinx-rtd-theme>=1.0.0",
        ],
    },
)
EOF

# 4. 创建 README
echo "[4/10] 创建 README.md..."
cat > README.md << 'EOF'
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
EOF

# 5. 创建 .gitignore
echo "[5/10] 创建 .gitignore..."
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# Testing
.pytest_cache/
.coverage
htmlcov/

# MyPy
.mypy_cache/
.dmypy.json
dmypy.json

# Jupyter
.ipynb_checkpoints

# OS
.DS_Store
Thumbs.db
EOF

# 6. 创建示例文件
echo "[6/10] 创建示例文件..."

cat > examples/hello_world.py << 'EOF'
"""
Hello World 示例
"""
import torch
import torchminds

# 启用 TorchMinds
torchminds.enable_globally()

# 创建张量
x = torch.randn(3, 3, device='mindspore')
y = torch.randn(3, 3, device='mindspore')

# 执行操作
z = x + y

print("Result:")
print(z)
print(f"\nDevice: {z.device}")
print(f"Backend: MindSpore")
EOF

cat > examples/simple_mlp.py << 'EOF'
"""
简单 MLP 示例
"""
import torch
import torch.nn as nn
import torchminds

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 启用 TorchMinds
torchminds.enable_globally()

# 创建模型
model = SimpleMLP()
print(f"Model: {model}")

# 创建输入
x = torch.randn(32, 784, device='mindspore')

# 前向传播
output = model(x)

print(f"\nInput shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Running on MindSpore backend!")
EOF

# 7. 创建测试文件
echo "[7/10] 创建基础测试..."

cat > torchminds/tests/test_basic_ops.py << 'EOF'
"""
基础操作测试
"""
import pytest
import torch
import torchminds


def test_import():
    """测试导入"""
    assert torchminds is not None


def test_environment_creation():
    """测试环境创建"""
    env = torchminds.default_env()
    assert env is not None


# TODO: 添加更多测试
# def test_add():
#     """测试加法"""
#     pass
EOF

# 8. 创建配置文件
echo "[8/10] 创建配置文件..."

cat > pyproject.toml << 'EOF'
[build-system]
requires = ["setuptools>=45", "wheel", "setuptools_scm>=6.2"]
build-backend = "setuptools.build_meta"

[tool.black]
line-length = 88
target-version = ['py38', 'py39', 'py310']

[tool.isort]
profile = "black"
line_length = 88

[tool.pytest.ini_options]
testpaths = ["torchminds/tests"]
python_files = "test_*.py"
python_functions = "test_*"

[tool.mypy]
python_version = "3.8"
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = false
EOF

cat > .flake8 << 'EOF'
[flake8]
max-line-length = 88
extend-ignore = E203, E266, E501, W503
exclude = .git,__pycache__,build,dist
EOF

# 9. 初始化 Git
echo "[9/10] 初始化 Git 仓库..."
git init
git add .
git commit -m "Initial commit: TorchMinds project structure"
