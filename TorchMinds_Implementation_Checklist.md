# TorchMinds 实现检查清单

快速参考指南,用于跟踪实现进度

---

## Phase 1: 核心基础设施 ✓

### 1.1 项目骨架
- [ ] 创建项目目录结构
- [ ] 设置 `setup.py` / `pyproject.toml`
- [ ] 初始化 Git 仓库
- [ ] 创建 README.md

### 1.2 核心文件
- [ ] `config.py` - 配置类
- [ ] `ops/mappings.py` - dtype 映射
- [ ] `utils/pytree.py` - 树遍历工具
- [ ] `ops/ops_registry.py` - 操作注册系统
- [ ] `tensor.py` - MindSporeTensor 类
- [ ] `environment.py` - Environment 类 + 拦截模式
- [ ] `device_module.py` - 设备接口
- [ ] `__init__.py` - 主入口

### 1.3 测试验证
- [ ] 测试 dtype 映射正确性
- [ ] 测试 MindSporeTensor 创建
- [ ] 测试 Environment 启用/禁用
- [ ] 测试设备注册

---

## Phase 2: 基础操作 (MVP)

### 2.1 张量创建 (10 ops)
- [ ] `aten.zeros`
- [ ] `aten.ones`
- [ ] `aten.empty`
- [ ] `aten.full`
- [ ] `aten.arange`
- [ ] `aten.linspace`
- [ ] `aten.randn` (需要随机数支持)
- [ ] `aten.rand`
- [ ] `aten.randint`
- [ ] `torch.tensor`

### 2.2 算术操作 (15 ops)
- [ ] `aten.add`
- [ ] `aten.sub`
- [ ] `aten.mul`
- [ ] `aten.div`
- [ ] `aten.pow`
- [ ] `aten.neg`
- [ ] `aten.abs`
- [ ] `aten.sqrt`
- [ ] `aten.exp`
- [ ] `aten.log`
- [ ] `aten.sin`
- [ ] `aten.cos`
- [ ] `aten.clamp`
- [ ] `aten.maximum`
- [ ] `aten.minimum`

### 2.3 线性代数 (8 ops)
- [ ] `aten.matmul`
- [ ] `aten.mm`
- [ ] `aten.bmm`
- [ ] `aten.addmm`
- [ ] `aten.t` (2D 转置)
- [ ] `aten.transpose`
- [ ] `aten.permute`
- [ ] `aten.dot`

### 2.4 形状操作 (12 ops)
- [ ] `aten.reshape`
- [ ] `aten.view`
- [ ] `aten.squeeze`
- [ ] `aten.unsqueeze`
- [ ] `aten.flatten`
- [ ] `aten.expand`
- [ ] `aten.repeat`
- [ ] `aten.tile`
- [ ] `aten.cat`
- [ ] `aten.stack`
- [ ] `aten.split`
- [ ] `aten.chunk`

### 2.5 索引与切片 (10 ops)
- [ ] `aten.slice`
- [ ] `aten.select`
- [ ] `aten.index_select`
- [ ] `aten.gather`
- [ ] `aten.scatter`
- [ ] `aten.masked_fill`
- [ ] `aten.where`
- [ ] `aten.nonzero`
- [ ] `aten.index`
- [ ] `aten.index_put`

### 2.6 归约操作 (10 ops)
- [ ] `aten.sum`
- [ ] `aten.mean`
- [ ] `aten.max`
- [ ] `aten.min`
- [ ] `aten.argmax`
- [ ] `aten.argmin`
- [ ] `aten.prod`
- [ ] `aten.std`
- [ ] `aten.var`
- [ ] `aten.norm`

### 2.7 比较操作 (8 ops)
- [ ] `aten.eq` (==)
- [ ] `aten.ne` (!=)
- [ ] `aten.lt` (<)
- [ ] `aten.le` (<=)
- [ ] `aten.gt` (>)
- [ ] `aten.ge` (>=)
- [ ] `aten.isnan`
- [ ] `aten.isinf`

### 2.8 类型转换 (5 ops)
- [ ] `aten.to`
- [ ] `aten._to_copy`
- [ ] `aten.type_as`
- [ ] `aten.contiguous`
- [ ] `aten.clone`

**Phase 2 总计: ~78 ops**

---

## Phase 3: 神经网络基础

### 3.1 激活函数 (10 ops)
- [ ] `aten.relu`
- [ ] `aten.gelu`
- [ ] `aten.sigmoid`
- [ ] `aten.tanh`
- [ ] `aten.softmax`
- [ ] `aten.log_softmax`
- [ ] `aten.leaky_relu`
- [ ] `aten.silu` (swish)
- [ ] `aten.elu`
- [ ] `aten.hardtanh`

### 3.2 线性层 (5 ops)
- [ ] `aten.linear`
- [ ] `aten.addmv`
- [ ] `aten.addr`
- [ ] `aten.baddbmm`
- [ ] `aten.addbmm`

### 3.3 卷积 (8 ops)
- [ ] `aten.convolution`
- [ ] `aten.conv1d`
- [ ] `aten.conv2d`
- [ ] `aten.conv3d`
- [ ] `aten.conv_transpose1d`
- [ ] `aten.conv_transpose2d`
- [ ] `aten.conv_transpose3d`
- [ ] `aten._convolution`

### 3.4 池化 (8 ops)
- [ ] `aten.max_pool1d`
- [ ] `aten.max_pool2d`
- [ ] `aten.max_pool3d`
- [ ] `aten.avg_pool1d`
- [ ] `aten.avg_pool2d`
- [ ] `aten.avg_pool3d`
- [ ] `aten.adaptive_avg_pool2d`
- [ ] `aten.adaptive_max_pool2d`

### 3.5 归一化 (6 ops)
- [ ] `aten.batch_norm`
- [ ] `aten.layer_norm`
- [ ] `aten.group_norm`
- [ ] `aten.instance_norm`
- [ ] `aten.native_batch_norm`
- [ ] `aten.native_layer_norm`

### 3.6 Dropout (3 ops)
- [ ] `aten.dropout`
- [ ] `aten.native_dropout`
- [ ] `aten.feature_dropout`

### 3.7 损失函数 (8 ops)
- [ ] `aten.nll_loss`
- [ ] `aten.cross_entropy_loss`
- [ ] `aten.mse_loss`
- [ ] `aten.l1_loss`
- [ ] `aten.smooth_l1_loss`
- [ ] `aten.binary_cross_entropy`
- [ ] `aten.binary_cross_entropy_with_logits`
- [ ] `aten.kl_div`

**Phase 3 总计: ~48 ops**

---

## Phase 4: Transformer 支持

### 4.1 注意力机制 (5 ops)
- [ ] `aten.scaled_dot_product_attention`
- [ ] `aten._scaled_dot_product_flash_attention`
- [ ] `aten._scaled_dot_product_efficient_attention`
- [ ] `aten.multi_head_attention_forward`
- [ ] `aten.baddbmm` (如果未实现)

### 4.2 Embedding (5 ops)
- [ ] `aten.embedding`
- [ ] `aten.embedding_bag`
- [ ] `aten.embedding_renorm_`
- [ ] `aten._embedding_bag`
- [ ] `aten.one_hot`

### 4.3 位置编码 (3 ops)
- [ ] `aten.arange` (如果未实现)
- [ ] `aten.meshgrid`
- [ ] `aten.grid_sampler`

### 4.4 高级归一化 (3 ops)
- [ ] `aten.native_group_norm`
- [ ] `aten.rms_norm` (如果存在)
- [ ] `aten.layer_norm` (确保完整支持)

**Phase 4 总计: ~16 ops**

---

## Phase 5: 高级特性

### 5.1 自动求导
- [ ] 实现 GradientTape
- [ ] 支持 `requires_grad`
- [ ] 实现 `backward()`
- [ ] 实现 `torch.autograd.Function`
- [ ] 梯度累积
- [ ] 梯度裁剪

### 5.2 就地操作处理
- [ ] 检测就地操作 (函数名以 `_` 结尾)
- [ ] 更新原始张量引用
- [ ] 测试所有就地操作变体
  - [ ] `add_`, `sub_`, `mul_`, `div_`
  - [ ] `relu_`, `sigmoid_`
  - [ ] `zero_`, `fill_`
  - [ ] `copy_`

### 5.3 视图系统
- [ ] 实现 `View` 类
- [ ] 实现 `ViewInfo` 子类:
  - [ ] `ReshapeViewInfo`
  - [ ] `TransposeViewInfo`
  - [ ] `SliceViewInfo`
  - [ ] `SelectViewInfo`
- [ ] 视图链追踪
- [ ] 视图更新传播

### 5.4 JIT 编译
- [ ] 集成 MindSpore GRAPH_MODE
- [ ] 实现 `jit.trace()`
- [ ] 实现 `jit.script()` (可选)
- [ ] 性能基准测试

### 5.5 混合精度 (AMP)
- [ ] 实现 `autocast` 上下文
- [ ] 操作策略映射
- [ ] `GradScaler` 支持
- [ ] 测试 fp16/bf16

### 5.6 分布式训练
- [ ] `DistributedDataParallel` 支持
- [ ] 集合通信操作:
  - [ ] `all_reduce`
  - [ ] `all_gather`
  - [ ] `reduce_scatter`
  - [ ] `broadcast`
- [ ] 进程组管理

### 5.7 模型保存/加载
- [ ] `torch.save()` 拦截
- [ ] `torch.load()` 拦截
- [ ] 状态字典转换
- [ ] Checkpoint 支持

---

## 测试检查清单

### 单元测试
- [ ] 每个操作的精度测试
- [ ] dtype 映射测试
- [ ] 形状推断测试
- [ ] 边界条件测试
- [ ] 异常处理测试

### 集成测试
- [ ] 简单 MLP
- [ ] CNN (ResNet-18)
- [ ] RNN/LSTM
- [ ] Transformer (BERT/GPT)
- [ ] GAN
- [ ] 自定义模型

### 性能测试
- [ ] 操作级基准测试
- [ ] 模型级基准测试
- [ ] 内存使用分析
- [ ] 与原生 PyTorch 对比

### 兼容性测试
- [ ] PyTorch 2.0+
- [ ] MindSpore 2.0+
- [ ] Python 3.8+
- [ ] 多设备 (CPU, GPU, Ascend)

---

## 文档检查清单

### 用户文档
- [ ] 安装指南
- [ ] 快速开始
- [ ] API 参考
- [ ] 示例代码
- [ ] 常见问题 (FAQ)
- [ ] 迁移指南

### 开发者文档
- [ ] 架构设计
- [ ] 贡献指南
- [ ] 代码规范
- [ ] 测试指南
- [ ] 发布流程

### 教程
- [ ] 基础操作教程
- [ ] 模型转换教程
- [ ] 性能优化教程
- [ ] 高级特性教程

---

## 发布检查清单

### Pre-release
- [ ] 所有测试通过
- [ ] 代码覆盖率 >80%
- [ ] 文档完整
- [ ] Changelog 更新
- [ ] 版本号更新

### Release
- [ ] 创建 GitHub release
- [ ] 发布到 PyPI
- [ ] 更新文档网站
- [ ] 发布公告
- [ ] 社交媒体宣传

### Post-release
- [ ] 监控 issue
- [ ] 收集用户反馈
- [ ] 规划下一版本
- [ ] 性能优化迭代

---

## 优先级标记

- **P0 (必须)**: MVP 运行所需
- **P1 (重要)**: 基础神经网络支持
- **P2 (有用)**: 高级模型支持
- **P3 (优化)**: 性能和便利性

### P0 操作 (MVP - 约50个)
张量创建 (10) + 算术 (10) + 线性代数 (5) + 形状 (8) + 索引 (5) + 归约 (5) + 类型转换 (3) + 比较 (4)

### P1 操作 (基础 NN - 约100个)
P0 + 激活 (10) + 线性层 (5) + 简单卷积 (3) + 简单池化 (2) + BN (1) + Dropout (1)

### P2 操作 (高级模型 - 约200个)
P1 + 完整卷积 (8) + 完整池化 (8) + 所有归一化 (6) + Transformer (16) + 损失 (8)

### P3 操作 (全功能 - 约500+个)
P2 + 所有变体 + 优化 + 分布式 + JIT

---

## 进度追踪

### 当前状态
- [ ] Phase 1: 核心基础设施 (0/8 文件)
- [ ] Phase 2: MVP (0/78 ops)
- [ ] Phase 3: NN 基础 (0/48 ops)
- [ ] Phase 4: Transformer (0/16 ops)
- [ ] Phase 5: 高级特性 (0/7 模块)

### 里程碑
- [ ] M1: Hello World (基础张量操作)
- [ ] M2: 简单 MLP 运行
- [ ] M3: ResNet 运行
- [ ] M4: BERT 运行
- [ ] M5: 生产就绪 (包括 autograd)

### 预计时间线
- Week 1-4: M1 完成
- Week 5-8: M2 完成
- Week 9-12: M3 完成
- Week 13-16: M4 完成
- Week 17+: M5 完成

---

## 快速命令参考

```bash
# 创建项目结构
mkdir -p torchminds/{ops,nn,utils}
touch torchminds/{__init__,tensor,environment,config,device_module}.py
touch torchminds/ops/{__init__,ops_registry,mappings,maten,mtorch}.py

# 运行测试
pytest tests/ -v

# 运行特定测试
pytest tests/test_basic_ops.py::test_add -v

# 代码覆盖率
pytest --cov=torchminds tests/

# 类型检查
mypy torchminds/

# 代码格式化
black torchminds/
isort torchminds/

# 构建文档
cd docs && make html

# 安装开发模式
pip install -e .

# 运行示例
python examples/hello_world.py
python examples/simple_mlp.py
```

---

**使用说明**:
- 复制此清单到项目中
- 随着实现进度勾选复选框
- 定期回顾确保不遗漏关键功能
- 使用 Git 跟踪清单变化
