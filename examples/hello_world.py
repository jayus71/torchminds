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
