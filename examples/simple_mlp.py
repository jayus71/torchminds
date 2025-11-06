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
