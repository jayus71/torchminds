# TorchMinds 实现指导文档

基于 TorchAx (PyTorch → JAX) 实现 TorchMinds (PyTorch → MindSpore) 的完整指南

---

## 目录
1. [项目概述](#项目概述)
2. [核心架构设计](#核心架构设计)
3. [关键技术原理](#关键技术原理)
4. [详细实现步骤](#详细实现步骤)
5. [PyTorch 与 MindSpore API 差异](#pytorch-与-mindspore-api-差异)
6. [实现优先级](#实现优先级)
7. [测试策略](#测试策略)
8. [性能优化建议](#性能优化建议)

---

## 项目概述

### 1.1 目标
实现一个与 TorchAx 类似的库,允许 PyTorch 代码无缝运行在 MindSpore 后端,无需修改用户代码。

### 1.2 核心价值
- **零代码修改**: 用户只需 `import torchminds; torchminds.enable_globally()`
- **透明转换**: 自动拦截 PyTorch 操作并转换为 MindSpore 实现
- **完整兼容**: 支持 PyTorch 的 Tensor API、nn.Module、autograd 等

### 1.3 技术栈
- **PyTorch**: ≥2.0 (需要 `__torch_dispatch__` 和 `_make_wrapper_subclass` API)
- **MindSpore**: ≥2.0 (推荐使用最新稳定版)
- **Python**: ≥3.8

---

## 核心架构设计

### 2.1 整体架构图

```
┌─────────────────────────────────────────────────────────────┐
│                    用户 PyTorch 代码                          │
│  model = MyModel()                                          │
│  x = torch.randn(3, 3, device='mindspore')                 │
│  output = model(x)                                          │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              拦截层 (Interception Layer)                      │
│  ┌─────────────────────┐  ┌──────────────────────┐         │
│  │ TorchDispatchMode   │  │ TorchFunctionMode    │         │
│  │ (ATen 操作)         │  │ (torch.* 函数)        │         │
│  └──────────┬──────────┘  └──────────┬───────────┘         │
└─────────────┼────────────────────────┼─────────────────────┘
              │                        │
              └────────────┬───────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   Environment (环境管理器)                    │
│  • 操作注册表 (_ops, _decomps)                               │
│  • 张量转换 (t2ms_iso, ms2t_iso)                            │
│  • 配置管理 (config)                                         │
│  • 设备管理                                                  │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│              操作注册表 (Operator Registry)                   │
│  ┌──────────────────┐  ┌──────────────────┐                │
│  │  maten.py        │  │  mtorch.py       │                │
│  │  (ATen → MS ops) │  │  (torch → MS)    │                │
│  │  ~1000+ ops      │  │  ~300+ funcs     │                │
│  └──────────────────┘  └──────────────────┘                │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                 MindSpore 后端                               │
│  mindspore.ops, mindspore.nn, mindspore.Tensor              │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 核心组件

#### 2.2.1 MindSporeTensor (自定义张量子类)
```python
class MindSporeTensor(torch.Tensor):
    """
    包装 MindSpore Tensor 的 PyTorch Tensor 子类

    关键特性:
    - 使用 'meta' 设备避免 PyTorch 分配内存
    - 内部存储真实的 MindSpore Tensor (_elem)
    - 实现 Liskov 替换原则,表现如同标准 torch.Tensor
    """

    def __new__(cls, elem: mindspore.Tensor, env: "Environment",
                requires_grad: bool = False):
        # 使用 PyTorch 内部 API 创建包装器
        # 设备设为 'meta' 表示不分配实际内存,仅跟踪形状/dtype
        shape = elem.shape
        dtype = map_ms_to_torch_dtype(elem.dtype)

        return torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            dtype=dtype,
            device='meta',  # 关键: 不分配 PyTorch 内存
            requires_grad=requires_grad
        )

    def __init__(self, elem: mindspore.Tensor, env: "Environment",
                 requires_grad: bool = False):
        self._elem = elem  # 真实的 MindSpore tensor
        self._env = env    # 环境引用(用于访问配置和注册表)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        # 所有操作都必须在 torchminds 环境内执行
        raise AssertionError(
            'MindSporeTensor operations must be within torchminds environment. '
            'Use `with torchminds.default_env():` or `torchminds.enable_globally()`'
        )

    def mindspore(self) -> mindspore.Tensor:
        """获取底层 MindSpore tensor"""
        return self._elem
```

#### 2.2.2 拦截模式 (Dispatch Modes)

**为什么需要两个拦截模式?**
- `__torch_dispatch__`: 拦截低级 ATen 操作 (如 `aten::add`)
- `__torch_function__`: 拦截高级 torch 函数 (如 `torch.matmul`)
- 两者结合提供完整覆盖

```python
class MindSporeDispatchMode(torch_dispatch.TorchDispatchMode):
    """
    拦截 ATen 级别的操作

    示例: torch.ops.aten.add.Tensor, torch.ops.aten.matmul.default
    """

    def __init__(self, env: "Environment"):
        super().__init__()
        self.env = env

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        # 仅拦截特定命名空间
        if func.namespace not in ("aten",):
            # 其他操作直接执行(如 _c10d_functional 用于分布式)
            return func(*args, **kwargs)

        # 委托给环境的 dispatch 方法
        return self.env.dispatch(func, types, args, kwargs)


class MindSporeFunctionMode(torch.overrides.TorchFunctionMode):
    """
    拦截高级 torch 函数

    示例: torch.matmul, torch.nn.functional.relu
    """

    def __init__(self, env: "Environment"):
        super().__init__()
        self.env = env

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        try:
            return self.env.dispatch(func, types, args, kwargs)
        except OperatorNotFound:
            # 如果未注册,回退到原生 PyTorch 实现
            return func(*args, **kwargs)
```

#### 2.2.3 Environment (环境管理器)

```python
import contextlib
import threading
from typing import Dict, Any

class Environment(contextlib.ContextDecorator):
    """
    核心控制中心,管理所有转换逻辑

    职责:
    1. 操作注册表管理
    2. 张量转换 (torch ↔ MindSpore)
    3. 拦截模式管理
    4. 配置存储
    5. 设备管理
    """

    def __init__(self, configuration=None):
        # 拦截模式
        self._dispatch_mode = MindSporeDispatchMode(self)
        self._function_mode = MindSporeFunctionMode(self)

        # 操作注册表
        self._ops: Dict[Any, Operator] = {}
        self._decomps: Dict[Any, Any] = {}

        # 配置
        self.config = configuration or Configuration()

        # 状态
        self.enabled = False

        # 线程安全的运行时属性
        self._runtime_property = threading.local()

        # 加载所有注册的操作
        self.load_ops()

    def load_ops(self):
        """从注册表加载操作"""
        from .ops import ops_registry
        self._ops = ops_registry.all_aten_ops.copy()

        from . import decompositions
        self._decomps = decompositions.all_decompositions.copy()

    def enable(self):
        """在当前线程启用拦截"""
        if not self.enabled:
            self._dispatch_mode.__enter__()
            self._function_mode.__enter__()
            self.enabled = True

    def disable(self):
        """在当前线程禁用拦截"""
        if self.enabled:
            self._function_mode.__exit__(None, None, None)
            self._dispatch_mode.__exit__(None, None, None)
            self.enabled = False

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()
        return False

    def dispatch(self, func, types, args, kwargs):
        """
        核心调度逻辑

        流程:
        1. 处理张量构造函数
        2. 查找操作实现
        3. 转换参数 (torch → MindSpore)
        4. 执行 MindSpore 操作
        5. 转换结果 (MindSpore → torch)
        """
        # 1. 特殊处理张量构造函数
        if func in TENSOR_CONSTRUCTORS:
            return self._handle_tensor_constructor(func, args, kwargs)

        # 2. 查找操作实现 (优先直接实现,其次分解)
        op = self._ops.get(func)
        if op is None:
            decomp = self._decomps.get(func)
            if decomp is None:
                raise OperatorNotFound(f"No implementation for {func}")
            # 使用分解实现
            return decomp(*args, **kwargs)

        # 3. 转换参数: torch → MindSpore
        args, kwargs = self.t2ms_iso((args, kwargs))

        # 4. 执行 MindSpore 实现
        if op.needs_env:
            # 某些操作需要环境访问(如设备信息)
            res = op.func(*args, env=self, **kwargs)
        else:
            res = op.func(*args, **kwargs)

        # 5. 转换结果: MindSpore → torch
        res = self.ms2t_iso(res)

        return res

    def t2ms_iso(self, tensors):
        """
        同构转换: MindSporeTensor → mindspore.Tensor

        '同构' (isomorphic): 无数据拷贝,仅解包装器
        """
        def unwrap(x):
            if isinstance(x, MindSporeTensor):
                return x._elem  # 提取 MindSpore tensor
            return x

        # 递归处理嵌套结构 (list, tuple, dict)
        return pytree.tree_map_only(torch.Tensor, unwrap, tensors)

    def ms2t_iso(self, tensors):
        """
        同构转换: mindspore.Tensor → MindSporeTensor

        '同构': 无数据拷贝,仅包装
        """
        def wrap(x):
            if isinstance(x, mindspore.Tensor):
                return MindSporeTensor(x, self)
            return x

        return pytree.tree_map_only(mindspore.Tensor, wrap, tensors)

    def t2ms_copy(self, tensor: torch.Tensor) -> mindspore.Tensor:
        """
        拷贝转换: torch.Tensor → mindspore.Tensor

        用于与原生 PyTorch 互操作
        """
        np_array = tensor.cpu().detach().numpy()
        return mindspore.Tensor(np_array, dtype=map_torch_to_ms_dtype(tensor.dtype))

    def ms2t_copy(self, tensor: mindspore.Tensor) -> torch.Tensor:
        """
        拷贝转换: mindspore.Tensor → torch.Tensor

        用于结果返回给 PyTorch
        """
        np_array = tensor.asnumpy()
        return torch.from_numpy(np_array)


# 全局默认环境
_DEFAULT_ENV = None

def default_env() -> Environment:
    """获取全局默认环境"""
    global _DEFAULT_ENV
    if _DEFAULT_ENV is None:
        _DEFAULT_ENV = Environment()
    return _DEFAULT_ENV


def enable_globally():
    """全局启用 TorchMinds (在所有线程)"""
    default_env().enable()
```

#### 2.2.4 操作注册系统

```python
# ops/ops_registry.py

from dataclasses import dataclass
from typing import Callable, Any, Dict

@dataclass
class Operator:
    """
    操作元数据

    属性:
    - torch_op: PyTorch 操作 (如 torch.ops.aten.add.Tensor)
    - ms_impl: MindSpore 实现函数
    - is_ms_function: 是否直接映射到 MindSpore 函数
    - needs_env: 是否需要环境参数
    - is_view_op: 是否为视图操作
    - is_user_defined: 是否为用户自定义
    """
    torch_op: Any
    ms_impl: Callable
    is_ms_function: bool = True
    is_user_defined: bool = False
    needs_env: bool = False
    is_view_op: bool = False

    @property
    def func(self):
        return self.ms_impl


# 全局注册表
all_aten_ops: Dict[Any, Operator] = {}


def register_mindspore_op(torch_op, ms_impl, **kwargs):
    """
    注册操作映射

    参数:
    - torch_op: PyTorch 操作
    - ms_impl: MindSpore 实现
    - is_ms_function: 是否直接 MindSpore 函数
    - needs_env: 是否需要环境
    - is_view_op: 是否视图操作
    """
    op = Operator(torch_op, ms_impl, **kwargs)
    all_aten_ops[torch_op] = op
    return ms_impl


def op(*torch_ops, **kwargs):
    """
    装饰器: 注册多个 PyTorch 操作到同一实现

    用法:
    @op(torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
    def _aten_add(x, y, alpha=1):
        return x + y * alpha
    """
    def decorator(func):
        for torch_op in torch_ops:
            register_mindspore_op(torch_op, func, **kwargs)
        return func
    return decorator
```

---

## 关键技术原理

### 3.1 PyTorch 的 Tensor 子类机制

**核心 API: `torch.Tensor._make_wrapper_subclass`**

```python
# PyTorch 内部 API,允许创建自定义 Tensor 子类
wrapped_tensor = torch.Tensor._make_wrapper_subclass(
    cls,               # 子类类型
    shape,             # 张量形状
    dtype=torch.float32,
    device='meta',     # 'meta' 设备: 不分配内存
    requires_grad=False
)
```

**为什么使用 'meta' 设备?**
- 不分配实际 PyTorch 内存
- 仅跟踪形状、dtype 等元数据
- 实际数据存储在 `self._elem` (MindSpore Tensor)

### 3.2 双重拦截机制

**拦截层次:**

```
用户代码: y = torch.matmul(x, w)
           ↓
TorchFunctionMode: 拦截 torch.matmul
           ↓
TorchDispatchMode: 拦截 aten::matmul
           ↓
Environment.dispatch
           ↓
MindSpore 实现
```

**为什么需要两层?**
- 某些操作仅在一层可见
- 提供回退机制 (未注册操作可降级)
- 完整覆盖所有 PyTorch API

### 3.3 操作转换策略

**三种转换模式:**

1. **直接映射** (60% 操作)
   ```python
   # PyTorch: torch.add(x, y)
   # MindSpore: mindspore.ops.add(x, y)

   @op(torch.ops.aten.add.Tensor)
   def _aten_add(x, y, alpha=1):
       import mindspore.ops as ops
       if alpha != 1:
           y = ops.mul(y, alpha)
       return ops.add(x, y)
   ```

2. **参数调整** (30% 操作)
   ```python
   # PyTorch 使用 'dim', MindSpore 使用 'axis'

   @op(torch.ops.aten.sum.dim_IntList)
   def _aten_sum_dim(input, dim, keepdim=False):
       import mindspore.ops as ops
       return ops.reduce_sum(input, axis=dim, keep_dims=keepdim)
   ```

3. **操作分解** (10% 操作)
   ```python
   # PyTorch 操作无直接对应,需分解为基础操作

   def channel_shuffle(self, groups):
       b, c, h, w = self.shape
       c_per_group = c // groups
       # 分解为 reshape + transpose + reshape
       x = self.reshape(b, groups, c_per_group, h, w)
       x = x.transpose(1, 2)
       x = x.reshape(b, c, h, w)
       return x
   ```

### 3.4 数据类型映射

```python
# ops/mappings.py

import torch
import mindspore

# PyTorch → MindSpore dtype 映射
TORCH_TO_MINDSPORE_DTYPE = {
    torch.float32: mindspore.float32,
    torch.float64: mindspore.float64,
    torch.float16: mindspore.float16,
    torch.bfloat16: mindspore.bfloat16,

    torch.int8: mindspore.int8,
    torch.int16: mindspore.int16,
    torch.int32: mindspore.int32,
    torch.int64: mindspore.int64,

    torch.uint8: mindspore.uint8,
    torch.uint16: mindspore.uint16,
    torch.uint32: mindspore.uint32,
    torch.uint64: mindspore.uint64,

    torch.bool: mindspore.bool_,

    torch.complex64: mindspore.complex64,
    torch.complex128: mindspore.complex128,
}

MINDSPORE_TO_TORCH_DTYPE = {
    v: k for k, v in TORCH_TO_MINDSPORE_DTYPE.items()
}


def map_torch_to_ms_dtype(torch_dtype):
    """将 PyTorch dtype 转换为 MindSpore dtype"""
    ms_dtype = TORCH_TO_MINDSPORE_DTYPE.get(torch_dtype)
    if ms_dtype is None:
        raise ValueError(f"Unsupported dtype: {torch_dtype}")
    return ms_dtype


def map_ms_to_torch_dtype(ms_dtype):
    """将 MindSpore dtype 转换为 PyTorch dtype"""
    torch_dtype = MINDSPORE_TO_TORCH_DTYPE.get(ms_dtype)
    if torch_dtype is None:
        raise ValueError(f"Unsupported MindSpore dtype: {ms_dtype}")
    return torch_dtype
```

---

## 详细实现步骤

### 4.1 项目结构

```
torchminds/
├── __init__.py                 # 入口,全局启用
├── tensor.py                   # MindSporeTensor 类
├── environment.py              # Environment 类
├── config.py                   # Configuration 配置
├── device_module.py            # 设备接口
├── view.py                     # 视图处理 (可选,高级功能)
├── decompositions.py           # 操作分解
├── interop.py                  # PyTorch ↔ MindSpore 互操作
│
├── ops/
│   ├── __init__.py
│   ├── ops_registry.py         # 注册系统
│   ├── mappings.py             # dtype/数据映射
│   ├── maten.py                # ATen → MindSpore (核心!)
│   ├── mtorch.py               # torch.* → MindSpore
│   └── op_base.py              # 操作工具函数
│
├── nn/
│   ├── __init__.py
│   └── functional.py           # torch.nn.functional 映射
│
└── utils/
    ├── __init__.py
    └── pytree.py               # 树结构遍历工具
```

### 4.2 Phase 1: 核心基础设施 (Week 1-2)

#### Step 1.1: 创建项目骨架

```bash
mkdir torchminds
cd torchminds

# 创建目录结构
mkdir -p torchminds/ops torchminds/nn torchminds/utils
touch torchminds/__init__.py
touch torchminds/{tensor,environment,config,device_module}.py
touch torchminds/ops/{__init__,ops_registry,mappings,maten,mtorch,op_base}.py
touch torchminds/utils/{__init__,pytree}.py
```

#### Step 1.2: 实现 Configuration

```python
# config.py

import dataclasses

@dataclasses.dataclass
class Configuration:
    """
    全局配置

    调试选项:
    - debug_print_each_op: 打印每个操作
    - debug_accuracy_for_each_op: 验证每个操作的精度

    行为选项:
    - use_int32_for_index: 使用 int32 而非 int64 作为索引
    - allow_mixed_dtype: 允许混合 dtype 计算
    """
    # 调试
    debug_print_each_op: bool = False
    debug_accuracy_for_each_op: bool = False

    # 索引类型 (MindSpore 某些操作可能需要 int32)
    use_int32_for_index: bool = False

    # 数据类型
    allow_mixed_dtype: bool = True

    # 设备
    default_device: str = "Ascend"  # Ascend, GPU, CPU
```

#### Step 1.3: 实现 dtype 映射

```python
# ops/mappings.py

import torch
import mindspore
import numpy as np

# dtype 映射
TORCH_TO_MINDSPORE_DTYPE = {
    torch.float32: mindspore.float32,
    torch.float64: mindspore.float64,
    torch.float16: mindspore.float16,
    torch.bfloat16: mindspore.bfloat16,
    torch.int8: mindspore.int8,
    torch.int16: mindspore.int16,
    torch.int32: mindspore.int32,
    torch.int64: mindspore.int64,
    torch.uint8: mindspore.uint8,
    torch.bool: mindspore.bool_,
    torch.complex64: mindspore.complex64,
    torch.complex128: mindspore.complex128,
}

MINDSPORE_TO_TORCH_DTYPE = {v: k for k, v in TORCH_TO_MINDSPORE_DTYPE.items()}


def map_torch_to_ms_dtype(torch_dtype):
    if torch_dtype is None:
        return None
    return TORCH_TO_MINDSPORE_DTYPE.get(torch_dtype, torch_dtype)


def map_ms_to_torch_dtype(ms_dtype):
    if ms_dtype is None:
        return None
    return MINDSPORE_TO_TORCH_DTYPE.get(ms_dtype, ms_dtype)


def torch_to_mindspore(tensor: torch.Tensor) -> mindspore.Tensor:
    """
    转换 torch.Tensor → mindspore.Tensor (带数据拷贝)
    """
    if isinstance(tensor, torch.Tensor):
        np_array = tensor.cpu().detach().numpy()
        ms_dtype = map_torch_to_ms_dtype(tensor.dtype)
        return mindspore.Tensor(np_array, dtype=ms_dtype)
    return tensor


def mindspore_to_torch(tensor: mindspore.Tensor) -> torch.Tensor:
    """
    转换 mindspore.Tensor → torch.Tensor (带数据拷贝)
    """
    if isinstance(tensor, mindspore.Tensor):
        np_array = tensor.asnumpy()
        return torch.from_numpy(np_array)
    return tensor
```

#### Step 1.4: 实现 pytree 工具

```python
# utils/pytree.py

import torch
import mindspore
from typing import Any, Callable, Type

def tree_map_only(typ: Type, func: Callable, tree: Any) -> Any:
    """
    递归遍历树结构,仅对指定类型应用函数

    支持: list, tuple, dict, 自定义类型

    示例:
    tree_map_only(torch.Tensor, lambda x: x + 1, [t1, [t2, t3]])
    # 返回: [t1+1, [t2+1, t3+1]]
    """
    if isinstance(tree, typ):
        return func(tree)
    elif isinstance(tree, list):
        return [tree_map_only(typ, func, item) for item in tree]
    elif isinstance(tree, tuple):
        return tuple(tree_map_only(typ, func, item) for item in tree)
    elif isinstance(tree, dict):
        return {k: tree_map_only(typ, func, v) for k, v in tree.items()}
    else:
        return tree
```

#### Step 1.5: 实现操作注册表

```python
# ops/ops_registry.py

from dataclasses import dataclass
from typing import Callable, Any, Dict

@dataclass
class Operator:
    torch_op: Any
    ms_impl: Callable
    is_ms_function: bool = True
    is_user_defined: bool = False
    needs_env: bool = False
    is_view_op: bool = False

    @property
    def func(self):
        return self.ms_impl


all_aten_ops: Dict[Any, Operator] = {}


def register_mindspore_op(torch_op, ms_impl,
                          is_ms_function=True,
                          is_user_defined=False,
                          needs_env=False,
                          is_view_op=False):
    """注册操作映射"""
    op = Operator(
        torch_op, ms_impl,
        is_ms_function, is_user_defined,
        needs_env, is_view_op
    )
    all_aten_ops[torch_op] = op
    return ms_impl


def op(*torch_ops, **kwargs):
    """
    装饰器: 批量注册操作

    用法:
    @op(torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
    def _aten_add(x, y, alpha=1):
        ...
    """
    def decorator(func):
        for torch_op in torch_ops:
            register_mindspore_op(torch_op, func, **kwargs)
        return func
    return decorator


# 操作异常
class OperatorNotFound(Exception):
    """操作未找到"""
    pass
```

#### Step 1.6: 实现 MindSporeTensor

```python
# tensor.py

import torch
import mindspore
from .ops.mappings import map_ms_to_torch_dtype
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .environment import Environment


class MindSporeTensor(torch.Tensor):
    """
    包装 MindSpore Tensor 的 PyTorch Tensor 子类
    """

    @staticmethod
    def __new__(cls, elem: mindspore.Tensor, env: "Environment",
                requires_grad: bool = False):
        # 提取形状和 dtype
        shape = elem.shape
        torch_dtype = map_ms_to_torch_dtype(elem.dtype)

        # 创建包装器 (使用 'meta' 设备)
        wrapper = torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            dtype=torch_dtype,
            device='meta',
            requires_grad=requires_grad
        )

        return wrapper

    def __init__(self, elem: mindspore.Tensor, env: "Environment",
                 requires_grad: bool = False):
        self._elem = elem  # 真实的 MindSpore tensor
        self._env = env    # 环境引用

    def __repr__(self):
        return f"MindSporeTensor({self._elem}, device='mindspore')"

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise AssertionError(
            'MindSporeTensor operations must be within torchminds environment. '
            'Use `with torchminds.default_env():` or `torchminds.enable_globally()`'
        )

    def mindspore(self) -> mindspore.Tensor:
        """获取底层 MindSpore tensor"""
        return self._elem

    # 必须实现的属性
    @property
    def device(self):
        return torch.device('mindspore')

    @property
    def dtype(self):
        return map_ms_to_torch_dtype(self._elem.dtype)

    @property
    def shape(self):
        return self._elem.shape

    def size(self, dim=None):
        if dim is None:
            return self._elem.shape
        return self._elem.shape[dim]

    def dim(self):
        return len(self._elem.shape)
```

#### Step 1.7: 实现拦截模式

```python
# environment.py (Part 1: Dispatch Modes)

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.overrides import TorchFunctionMode
import contextlib
import threading

from .tensor import MindSporeTensor
from .config import Configuration
from .ops.ops_registry import OperatorNotFound


class MindSporeDispatchMode(TorchDispatchMode):
    """拦截 ATen 操作"""

    def __init__(self, env):
        super().__init__()
        self.env = env

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        # 仅拦截 aten 命名空间
        if func.namespace not in ("aten",):
            return func(*args, **kwargs)

        # 委托给环境
        return self.env.dispatch(func, types, args, kwargs)


class MindSporeFunctionMode(TorchFunctionMode):
    """拦截 torch 函数"""

    def __init__(self, env):
        super().__init__()
        self.env = env

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        try:
            return self.env.dispatch(func, types, args, kwargs)
        except OperatorNotFound:
            # 回退到原生 PyTorch
            return func(*args, **kwargs)
```

#### Step 1.8: 实现 Environment

```python
# environment.py (Part 2: Environment)

class Environment(contextlib.ContextDecorator):
    """
    环境管理器: 操作调度、张量转换、配置管理
    """

    def __init__(self, configuration=None):
        # 拦截模式
        self._dispatch_mode = MindSporeDispatchMode(self)
        self._function_mode = MindSporeFunctionMode(self)

        # 操作注册表
        self._ops = {}
        self._decomps = {}

        # 配置
        self.config = configuration or Configuration()

        # 状态
        self.enabled = False

        # 线程安全属性
        self._runtime_property = threading.local()

        # 加载操作
        self.load_ops()

    def load_ops(self):
        """从注册表加载操作"""
        from .ops import ops_registry
        self._ops = ops_registry.all_aten_ops.copy()

        # 加载分解 (后续实现)
        # from . import decompositions
        # self._decomps = decompositions.all_decompositions.copy()

    def enable(self):
        """启用拦截"""
        if not self.enabled:
            self._dispatch_mode.__enter__()
            self._function_mode.__enter__()
            self.enabled = True

    def disable(self):
        """禁用拦截"""
        if self.enabled:
            self._function_mode.__exit__(None, None, None)
            self._dispatch_mode.__exit__(None, None, None)
            self.enabled = False

    def __enter__(self):
        self.enable()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.disable()
        return False

    def dispatch(self, func, types, args, kwargs):
        """
        核心调度逻辑
        """
        # 1. 查找操作
        op = self._ops.get(func)
        if op is None:
            # 尝试分解
            decomp = self._decomps.get(func)
            if decomp is None:
                raise OperatorNotFound(f"No implementation for {func}")
            return decomp(*args, **kwargs)

        # 2. 转换参数
        args, kwargs = self.t2ms_iso((args, kwargs))

        # 3. 执行操作
        if op.needs_env:
            res = op.func(*args, env=self, **kwargs)
        else:
            res = op.func(*args, **kwargs)

        # 4. 转换结果
        res = self.ms2t_iso(res)

        if self.config.debug_print_each_op:
            print(f"[TorchMinds] {func} -> {type(res)}")

        return res

    def t2ms_iso(self, tensors):
        """MindSporeTensor → mindspore.Tensor (无拷贝)"""
        def unwrap(x):
            if isinstance(x, MindSporeTensor):
                return x._elem
            return x
        return pytree.tree_map_only(torch.Tensor, unwrap, tensors)

    def ms2t_iso(self, tensors):
        """mindspore.Tensor → MindSporeTensor (无拷贝)"""
        import mindspore
        def wrap(x):
            if isinstance(x, mindspore.Tensor):
                return MindSporeTensor(x, self)
            return x
        return pytree.tree_map_only(mindspore.Tensor, wrap, tensors)


# 全局环境
_DEFAULT_ENV = None

def default_env():
    global _DEFAULT_ENV
    if _DEFAULT_ENV is None:
        _DEFAULT_ENV = Environment()
    return _DEFAULT_ENV


def enable_globally():
    """全局启用 TorchMinds"""
    default_env().enable()


def disable_globally():
    """全局禁用 TorchMinds"""
    default_env().disable()
```

#### Step 1.9: 实现设备注册

```python
# device_module.py

import torch

def is_available() -> bool:
    """MindSpore 是否可用"""
    try:
        import mindspore
        return True
    except ImportError:
        return False


def device_count() -> int:
    """设备数量"""
    # 简化: 始终返回 1
    # 实际可查询 MindSpore 的设备数
    return 1


def current_device() -> int:
    """当前设备索引"""
    return 0


def get_device_name(device_id: int = 0) -> str:
    """设备名称"""
    return "MindSpore Device"


def synchronize(device_id: int = None):
    """同步设备 (MindSpore 可能不需要)"""
    pass


# 自动混合精度支持的 dtype
def get_amp_supported_dtype():
    return [torch.float16, torch.bfloat16]
```

#### Step 1.10: 实现主入口

```python
# __init__.py

import torch

# 注册自定义设备
torch.utils.rename_privateuse1_backend("mindspore")
torch._register_device_module("mindspore", __name__ + ".device_module")

# 导出核心 API
from .environment import (
    Environment,
    default_env,
    enable_globally,
    disable_globally
)
from .tensor import MindSporeTensor
from .config import Configuration

__all__ = [
    'Environment',
    'default_env',
    'enable_globally',
    'disable_globally',
    'MindSporeTensor',
    'Configuration',
]

__version__ = '0.1.0'
```

### 4.3 Phase 2: 核心操作实现 (Week 3-6)

#### Step 2.1: 张量创建操作

```python
# ops/maten.py (Part 1: Tensor Creation)

import torch
import mindspore
import mindspore.ops as ops
from .ops_registry import op

# ============== 张量创建 ==============

@op(torch.ops.aten.empty.memory_format, needs_env=True)
def _aten_empty(size, dtype=None, layout=None, device=None,
                pin_memory=None, memory_format=None, env=None):
    """创建未初始化张量"""
    from ..ops.mappings import map_torch_to_ms_dtype

    ms_dtype = map_torch_to_ms_dtype(dtype) if dtype else mindspore.float32
    # MindSpore 没有 empty,使用 zeros (性能影响较小)
    return ops.zeros(size, ms_dtype)


@op(torch.ops.aten.zeros.default, needs_env=True)
def _aten_zeros(size, dtype=None, layout=None, device=None,
                pin_memory=None, env=None):
    """创建全零张量"""
    from ..ops.mappings import map_torch_to_ms_dtype

    ms_dtype = map_torch_to_ms_dtype(dtype) if dtype else mindspore.float32
    return ops.zeros(size, ms_dtype)


@op(torch.ops.aten.ones.default, needs_env=True)
def _aten_ones(size, dtype=None, layout=None, device=None,
               pin_memory=None, env=None):
    """创建全一张量"""
    from ..ops.mappings import map_torch_to_ms_dtype

    ms_dtype = map_torch_to_ms_dtype(dtype) if dtype else mindspore.float32
    return ops.ones(size, ms_dtype)


@op(torch.ops.aten.full.default, needs_env=True)
def _aten_full(size, fill_value, dtype=None, layout=None,
               device=None, pin_memory=None, env=None):
    """创建常量张量"""
    from ..ops.mappings import map_torch_to_ms_dtype

    ms_dtype = map_torch_to_ms_dtype(dtype) if dtype else mindspore.float32
    return ops.full(size, fill_value, ms_dtype)


@op(torch.ops.aten.arange.default, torch.ops.aten.arange.start, needs_env=True)
def _aten_arange(start, end=None, step=1, dtype=None, layout=None,
                 device=None, pin_memory=None, env=None):
    """创建序列张量"""
    from ..ops.mappings import map_torch_to_ms_dtype

    if end is None:
        end = start
        start = 0

    ms_dtype = map_torch_to_ms_dtype(dtype) if dtype else mindspore.int64
    # MindSpore 的 arange 签名: arange(start, end, step, dtype)
    return mindspore.numpy.arange(start, end, step, dtype=ms_dtype)


@op(torch.ops.aten.linspace.default, needs_env=True)
def _aten_linspace(start, end, steps, dtype=None, layout=None,
                   device=None, pin_memory=None, env=None):
    """创建等间距张量"""
    from ..ops.mappings import map_torch_to_ms_dtype

    ms_dtype = map_torch_to_ms_dtype(dtype) if dtype else mindspore.float32
    return mindspore.numpy.linspace(start, end, steps, dtype=ms_dtype)
```

#### Step 2.2: 基础算术操作

```python
# ops/maten.py (Part 2: Arithmetic)

# ============== 算术操作 ==============

@op(torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
def _aten_add(x, y, alpha=1):
    """加法: x + alpha * y"""
    if alpha != 1:
        y = ops.mul(y, alpha)
    return ops.add(x, y)


@op(torch.ops.aten.add_.Tensor)
def _aten_add_inplace(x, y, alpha=1):
    """就地加法 (MindSpore 不支持真正的 inplace)"""
    # 返回新值,Environment 负责更新原张量
    if alpha != 1:
        y = ops.mul(y, alpha)
    return ops.add(x, y)


@op(torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar)
def _aten_sub(x, y, alpha=1):
    """减法: x - alpha * y"""
    if alpha != 1:
        y = ops.mul(y, alpha)
    return ops.sub(x, y)


@op(torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
def _aten_mul(x, y):
    """乘法"""
    return ops.mul(x, y)


@op(torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
def _aten_div(x, y):
    """除法"""
    return ops.div(x, y)


@op(torch.ops.aten.pow.Tensor_Scalar)
def _aten_pow(x, exponent):
    """幂运算"""
    return ops.pow(x, exponent)


@op(torch.ops.aten.neg.default)
def _aten_neg(x):
    """取负"""
    return ops.neg(x)


@op(torch.ops.aten.abs.default)
def _aten_abs(x):
    """绝对值"""
    return ops.abs(x)


@op(torch.ops.aten.sqrt.default)
def _aten_sqrt(x):
    """平方根"""
    return ops.sqrt(x)


@op(torch.ops.aten.exp.default)
def _aten_exp(x):
    """指数"""
    return ops.exp(x)


@op(torch.ops.aten.log.default)
def _aten_log(x):
    """对数"""
    return ops.log(x)
```

#### Step 2.3: 线性代数操作

```python
# ops/maten.py (Part 3: Linear Algebra)

# ============== 线性代数 ==============

@op(torch.ops.aten.matmul.default)
def _aten_matmul(x, y):
    """矩阵乘法"""
    return ops.matmul(x, y)


@op(torch.ops.aten.mm.default)
def _aten_mm(x, y):
    """2D 矩阵乘法"""
    return ops.matmul(x, y)


@op(torch.ops.aten.bmm.default)
def _aten_bmm(x, y):
    """批量矩阵乘法"""
    return ops.batch_matmul(x, y)


@op(torch.ops.aten.addmm.default)
def _aten_addmm(bias, x, y, beta=1, alpha=1):
    """矩阵乘加: beta * bias + alpha * (x @ y)"""
    result = ops.matmul(x, y)
    if alpha != 1:
        result = ops.mul(result, alpha)
    if beta != 1:
        bias = ops.mul(bias, beta)
    return ops.add(bias, result)


@op(torch.ops.aten.t.default)
def _aten_t(x):
    """2D 转置"""
    return ops.transpose(x, (1, 0))


@op(torch.ops.aten.transpose.int)
def _aten_transpose(x, dim0, dim1):
    """交换两个维度"""
    # 构造置换索引
    ndim = len(x.shape)
    perm = list(range(ndim))
    perm[dim0], perm[dim1] = perm[dim1], perm[dim0]
    return ops.transpose(x, tuple(perm))
```

#### Step 2.4: 形状操作

```python
# ops/maten.py (Part 4: Shape Operations)

# ============== 形状操作 ==============

@op(torch.ops.aten.reshape.default)
def _aten_reshape(x, shape):
    """改变形状"""
    return ops.reshape(x, shape)


@op(torch.ops.aten.view.default, is_view_op=True)
def _aten_view(x, shape):
    """视图 (MindSpore 中作为 reshape)"""
    return ops.reshape(x, shape)


@op(torch.ops.aten.squeeze.default, torch.ops.aten.squeeze.dim)
def _aten_squeeze(x, dim=None):
    """压缩维度"""
    if dim is None:
        return ops.squeeze(x)
    else:
        return ops.squeeze(x, axis=dim)


@op(torch.ops.aten.unsqueeze.default)
def _aten_unsqueeze(x, dim):
    """增加维度"""
    return ops.expand_dims(x, axis=dim)


@op(torch.ops.aten.permute.default)
def _aten_permute(x, dims):
    """维度置换"""
    return ops.transpose(x, dims)


@op(torch.ops.aten.flatten.using_ints)
def _aten_flatten(x, start_dim=0, end_dim=-1):
    """展平"""
    shape = list(x.shape)
    ndim = len(shape)

    # 处理负索引
    if start_dim < 0:
        start_dim += ndim
    if end_dim < 0:
        end_dim += ndim

    # 计算新形状
    new_shape = (
        shape[:start_dim] +
        [-1] +
        shape[end_dim+1:]
    )
    return ops.reshape(x, new_shape)


@op(torch.ops.aten.expand.default)
def _aten_expand(x, size):
    """扩展张量"""
    return ops.broadcast_to(x, size)


@op(torch.ops.aten.repeat.default)
def _aten_repeat(x, repeats):
    """重复张量"""
    return ops.tile(x, repeats)
```

#### Step 2.5: 索引和切片

```python
# ops/maten.py (Part 5: Indexing & Slicing)

# ============== 索引与切片 ==============

@op(torch.ops.aten.slice.Tensor)
def _aten_slice(x, dim=0, start=None, end=None, step=1):
    """切片操作"""
    # MindSpore 使用 StridedSlice
    # 简化实现: 使用 numpy-style slicing
    ndim = len(x.shape)

    # 构造切片元组
    slices = [slice(None)] * ndim
    slices[dim] = slice(start, end, step)

    return x[tuple(slices)]


@op(torch.ops.aten.select.int)
def _aten_select(x, dim, index):
    """选择特定索引"""
    # 构造索引元组
    ndim = len(x.shape)
    indices = [slice(None)] * ndim
    indices[dim] = index

    return x[tuple(indices)]


@op(torch.ops.aten.index_select.default)
def _aten_index_select(x, dim, index):
    """按索引选择"""
    return ops.gather(x, index, axis=dim)


@op(torch.ops.aten.gather.default)
def _aten_gather(x, dim, index):
    """聚集操作"""
    return ops.gather_elements(x, dim, index)


@op(torch.ops.aten.scatter.value)
def _aten_scatter_value(x, dim, index, value):
    """散射常量"""
    # MindSpore: scatter_update
    # 需要处理形状广播
    import mindspore
    value_tensor = mindspore.Tensor(value, dtype=x.dtype)
    value_broadcast = ops.broadcast_to(value_tensor, index.shape)
    return ops.scatter_update(x, index, value_broadcast, axis=dim)


@op(torch.ops.aten.cat.default)
def _aten_cat(tensors, dim=0):
    """拼接张量"""
    return ops.concat(tensors, axis=dim)


@op(torch.ops.aten.stack.default)
def _aten_stack(tensors, dim=0):
    """堆叠张量"""
    return ops.stack(tensors, axis=dim)


@op(torch.ops.aten.split.Tensor)
def _aten_split(x, split_size, dim=0):
    """分割张量"""
    # MindSpore: split
    size = x.shape[dim]
    num_splits = (size + split_size - 1) // split_size
    return ops.split(x, axis=dim, output_num=num_splits)
```

#### Step 2.6: 归约操作

```python
# ops/maten.py (Part 6: Reduction)

# ============== 归约操作 ==============

@op(torch.ops.aten.sum.default, torch.ops.aten.sum.dim_IntList)
def _aten_sum(x, dim=None, keepdim=False, dtype=None):
    """求和"""
    if dim is None:
        return ops.reduce_sum(x, keep_dims=keepdim)
    else:
        return ops.reduce_sum(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.mean.default, torch.ops.aten.mean.dim)
def _aten_mean(x, dim=None, keepdim=False, dtype=None):
    """均值"""
    if dim is None:
        return ops.reduce_mean(x, keep_dims=keepdim)
    else:
        return ops.reduce_mean(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.max.default, torch.ops.aten.max.dim)
def _aten_max(x, dim=None, keepdim=False):
    """最大值"""
    if dim is None:
        return ops.reduce_max(x, keep_dims=keepdim)
    else:
        # PyTorch 返回 (values, indices)
        values = ops.reduce_max(x, axis=dim, keep_dims=keepdim)
        indices = ops.argmax(x, axis=dim, keep_dims=keepdim)
        return values, indices


@op(torch.ops.aten.min.default, torch.ops.aten.min.dim)
def _aten_min(x, dim=None, keepdim=False):
    """最小值"""
    if dim is None:
        return ops.reduce_min(x, keep_dims=keepdim)
    else:
        values = ops.reduce_min(x, axis=dim, keep_dims=keepdim)
        indices = ops.argmin(x, axis=dim, keep_dims=keepdim)
        return values, indices


@op(torch.ops.aten.argmax.default)
def _aten_argmax(x, dim=None, keepdim=False):
    """最大值索引"""
    return ops.argmax(x, axis=dim, keep_dims=keepdim)


@op(torch.ops.aten.argmin.default)
def _aten_argmin(x, dim=None, keepdim=False):
    """最小值索引"""
    return ops.argmin(x, axis=dim, keep_dims=keepdim)
```

#### Step 2.7: 激活函数

```python
# ops/maten.py (Part 7: Activation Functions)

# ============== 激活函数 ==============

@op(torch.ops.aten.relu.default)
def _aten_relu(x):
    """ReLU"""
    return ops.relu(x)


@op(torch.ops.aten.gelu.default)
def _aten_gelu(x, approximate='none'):
    """GELU"""
    if approximate == 'tanh':
        # 使用 tanh 近似
        import mindspore.nn as nn
        return nn.GELU(approximate=True)(x)
    else:
        return nn.GELU(approximate=False)(x)


@op(torch.ops.aten.sigmoid.default)
def _aten_sigmoid(x):
    """Sigmoid"""
    return ops.sigmoid(x)


@op(torch.ops.aten.tanh.default)
def _aten_tanh(x):
    """Tanh"""
    return ops.tanh(x)


@op(torch.ops.aten.softmax.int)
def _aten_softmax(x, dim, dtype=None):
    """Softmax"""
    result = ops.softmax(x, axis=dim)
    if dtype is not None:
        from ..ops.mappings import map_torch_to_ms_dtype
        result = ops.cast(result, map_torch_to_ms_dtype(dtype))
    return result


@op(torch.ops.aten.log_softmax.int)
def _aten_log_softmax(x, dim, dtype=None):
    """LogSoftmax"""
    result = ops.log_softmax(x, axis=dim)
    if dtype is not None:
        from ..ops.mappings import map_torch_to_ms_dtype
        result = ops.cast(result, map_torch_to_ms_dtype(dtype))
    return result


@op(torch.ops.aten.leaky_relu.default)
def _aten_leaky_relu(x, negative_slope=0.01):
    """LeakyReLU"""
    import mindspore.nn as nn
    return nn.LeakyReLU(alpha=negative_slope)(x)


@op(torch.ops.aten.silu.default)
def _aten_silu(x):
    """SiLU (Swish)"""
    import mindspore.nn as nn
    return nn.SiLU()(x)
```

### 4.4 Phase 3: 神经网络支持 (Week 7-10)

#### Step 3.1: 卷积操作

```python
# ops/maten.py (Part 8: Convolution)

# ============== 卷积操作 ==============

@op(torch.ops.aten.convolution.default)
def _aten_convolution(input, weight, bias, stride, padding, dilation,
                      transposed, output_padding, groups):
    """通用卷积 (PyTorch 内部统一接口)"""
    if transposed:
        # 转置卷积
        raise NotImplementedError("Transposed convolution not yet implemented")

    # 标准卷积
    import mindspore.nn as nn

    # 处理 padding
    if isinstance(padding, int):
        padding = (padding,) * (len(weight.shape) - 2)

    # 处理 stride
    if isinstance(stride, int):
        stride = (stride,) * (len(weight.shape) - 2)

    # 处理 dilation
    if isinstance(dilation, int):
        dilation = (dilation,) * (len(weight.shape) - 2)

    # 根据维度选择卷积类型
    ndim = len(input.shape)
    if ndim == 4:  # Conv2D
        conv = nn.Conv2d(
            in_channels=weight.shape[1] * groups,
            out_channels=weight.shape[0],
            kernel_size=weight.shape[2:],
            stride=stride,
            pad_mode='pad',
            padding=padding,
            dilation=dilation,
            group=groups,
            has_bias=(bias is not None)
        )
        # 设置权重
        conv.weight.set_data(weight)
        if bias is not None:
            conv.bias.set_data(bias)

        return conv(input)
    elif ndim == 3:  # Conv1D
        # 类似处理
        raise NotImplementedError("Conv1D not yet implemented")
    elif ndim == 5:  # Conv3D
        # 类似处理
        raise NotImplementedError("Conv3D not yet implemented")
    else:
        raise ValueError(f"Unsupported input dimension: {ndim}")


@op(torch.ops.aten.conv2d.default)
def _aten_conv2d(input, weight, bias=None, stride=1, padding=0,
                 dilation=1, groups=1):
    """2D 卷积"""
    return _aten_convolution(
        input, weight, bias, stride, padding, dilation,
        transposed=False, output_padding=0, groups=groups
    )
```

#### Step 3.2: 池化操作

```python
# ops/maten.py (Part 9: Pooling)

# ============== 池化操作 ==============

@op(torch.ops.aten.max_pool2d.default)
def _aten_max_pool2d(input, kernel_size, stride=None, padding=0,
                     dilation=1, ceil_mode=False):
    """2D 最大池化"""
    import mindspore.nn as nn

    if stride is None:
        stride = kernel_size

    pool = nn.MaxPool2d(
        kernel_size=kernel_size,
        stride=stride,
        pad_mode='same' if padding else 'valid',
        # MindSpore ceil_mode 参数可能不同,需调整
    )
    return pool(input)


@op(torch.ops.aten.avg_pool2d.default)
def _aten_avg_pool2d(input, kernel_size, stride=None, padding=0,
                     ceil_mode=False, count_include_pad=True):
    """2D 平均池化"""
    import mindspore.nn as nn

    if stride is None:
        stride = kernel_size

    pool = nn.AvgPool2d(
        kernel_size=kernel_size,
        stride=stride,
        pad_mode='same' if padding else 'valid',
    )
    return pool(input)


@op(torch.ops.aten.adaptive_avg_pool2d.default)
def _aten_adaptive_avg_pool2d(input, output_size):
    """自适应平均池化"""
    import mindspore.nn as nn

    pool = nn.AdaptiveAvgPool2d(output_size)
    return pool(input)
```

#### Step 3.3: 归一化操作

```python
# ops/maten.py (Part 10: Normalization)

# ============== 归一化 ==============

@op(torch.ops.aten.batch_norm.default)
def _aten_batch_norm(input, weight, bias, running_mean, running_var,
                     training, momentum, eps, cudnn_enabled):
    """批归一化"""
    import mindspore.nn as nn

    num_features = input.shape[1]  # C dimension

    bn = nn.BatchNorm2d(
        num_features=num_features,
        eps=eps,
        momentum=1-momentum,  # MindSpore 使用 (1-momentum)
        affine=True
    )

    # 设置参数
    if weight is not None:
        bn.gamma.set_data(weight)
    if bias is not None:
        bn.beta.set_data(bias)
    if running_mean is not None:
        bn.moving_mean.set_data(running_mean)
    if running_var is not None:
        bn.moving_variance.set_data(running_var)

    bn.set_train(training)

    return bn(input)


@op(torch.ops.aten.layer_norm.default)
def _aten_layer_norm(input, normalized_shape, weight=None, bias=None,
                     eps=1e-5, cudnn_enable=True):
    """层归一化"""
    import mindspore.nn as nn

    ln = nn.LayerNorm(
        normalized_shape=normalized_shape,
        epsilon=eps,
        elementwise_affine=(weight is not None)
    )

    if weight is not None:
        ln.gamma.set_data(weight)
    if bias is not None:
        ln.beta.set_data(bias)

    return ln(input)
```

#### Step 3.4: Dropout

```python
# ops/maten.py (Part 11: Dropout)

# ============== Dropout ==============

@op(torch.ops.aten.dropout.default)
def _aten_dropout(input, p=0.5, train=True):
    """Dropout"""
    if not train or p == 0:
        return input

    import mindspore.nn as nn
    dropout = nn.Dropout(keep_prob=1-p)
    return dropout(input)
```

### 4.5 Phase 4: 高级特性 (Week 11-14)

#### Step 4.1: 就地操作处理

由于 MindSpore 不支持真正的就地操作,需要特殊处理:

```python
# environment.py (添加到 Environment 类)

class Environment:
    # ... 前面的代码 ...

    def dispatch(self, func, types, args, kwargs):
        """扩展的调度逻辑,处理就地操作"""

        # 检测就地操作 (函数名以 _ 结尾)
        is_inplace = func.__name__.endswith('_')

        # 执行操作
        op = self._ops.get(func)
        if op is None:
            raise OperatorNotFound(f"No implementation for {func}")

        # 转换参数
        args_ms, kwargs_ms = self.t2ms_iso((args, kwargs))

        # 执行
        res_ms = op.func(*args_ms, **kwargs_ms)

        # 如果是就地操作,更新原始张量
        if is_inplace and len(args) > 0:
            original = args[0]
            if isinstance(original, MindSporeTensor):
                # 更新底层 MindSpore tensor
                original._elem = res_ms
                return original

        # 转换结果
        return self.ms2t_iso(res_ms)
```

#### Step 4.2: 视图处理 (可选但推荐)

```python
# view.py

import mindspore
from typing import Tuple

class ViewInfo:
    """视图变换信息基类"""

    def transform_tensor(self, tensor: mindspore.Tensor) -> mindspore.Tensor:
        """应用变换"""
        raise NotImplementedError


class ReshapeViewInfo(ViewInfo):
    """Reshape 视图"""

    def __init__(self, new_shape: Tuple[int, ...]):
        self.new_shape = new_shape

    def transform_tensor(self, tensor):
        import mindspore.ops as ops
        return ops.reshape(tensor, self.new_shape)


class TransposeViewInfo(ViewInfo):
    """Transpose 视图"""

    def __init__(self, dim0: int, dim1: int):
        self.dim0 = dim0
        self.dim1 = dim1

    def transform_tensor(self, tensor):
        import mindspore.ops as ops
        ndim = len(tensor.shape)
        perm = list(range(ndim))
        perm[self.dim0], perm[self.dim1] = perm[self.dim1], perm[self.dim0]
        return ops.transpose(tensor, tuple(perm))


class View(MindSporeTensor):
    """
    视图张量: 延迟计算的变换链

    优势:
    - 避免不必要的中间张量
    - 支持复杂变换链
    """

    def __init__(self, parent, view_info: ViewInfo, env):
        self.parent = parent
        self.view_info = view_info
        self._env = env
        self._cached_elem = None

    @property
    def _elem(self):
        """延迟计算: 仅在需要时应用变换"""
        if self._cached_elem is None:
            parent_elem = self.parent._elem
            self._cached_elem = self.view_info.transform_tensor(parent_elem)
        return self._cached_elem

    def update(self, new_values):
        """更新视图 (传播到父张量)"""
        # 实现反向传播更新
        raise NotImplementedError("View update not yet implemented")
```

#### Step 4.3: 自动求导支持

```python
# autograd.py

import torch
import mindspore
from mindspore import grad

class GradientTape:
    """
    包装 MindSpore 的梯度计算

    策略:
    - 使用 MindSpore 的 grad 函数
    - 维护 PyTorch 兼容的 backward() 接口
    """

    def __init__(self):
        self.tensors = []
        self.grads = {}

    def register(self, tensor):
        """注册需要梯度的张量"""
        if tensor.requires_grad:
            self.tensors.append(tensor)

    def backward(self, loss, retain_graph=False):
        """
        反向传播

        将 PyTorch 的 backward 映射到 MindSpore grad
        """
        # 定义前向函数
        def forward_fn(*params):
            # 重新执行计算图
            # 这需要记录计算历史
            pass

        # 计算梯度
        grad_fn = grad(forward_fn)
        grads = grad_fn(*self.tensors)

        # 存储梯度
        for tensor, grad_value in zip(self.tensors, grads):
            tensor.grad = grad_value
```

**注意**: 完整的自动求导支持非常复杂,可能需要:
1. 记录计算图
2. 实现 Function 类
3. 与 MindSpore 的 Cell 机制集成

建议初期使用 MindSpore 原生 autograd,不完全模拟 PyTorch 的 backward()。

---

## PyTorch 与 MindSpore API 差异

### 5.1 关键差异总结

| 特性 | PyTorch | MindSpore | 处理策略 |
|-----|---------|-----------|----------|
| **参数命名** | `dim` | `axis` | 在包装函数中映射 |
| **就地操作** | 支持 (`add_`) | 不支持 | 返回新张量,更新引用 |
| **数据对象** | Tensor, Parameter, Buffer | Tensor, Parameter | 统一为 Tensor |
| **网络基类** | `nn.Module` | `nn.Cell` | 透明转换 (高级功能) |
| **设备** | `cuda`, `cpu` | `Ascend`, `GPU`, `CPU` | 虚拟 'mindspore' 设备 |
| **动态图** | 默认 eager | 默认 graph | 使用 PYNATIVE_MODE |
| **随机数** | `torch.Generator` | `seed` | 管理全局种子 |
| **norm** | 支持多种 p | 仅整数 p | 限制或模拟 |
| **ToTensor** | → Tensor | → NumPy | 额外转换步骤 |

### 5.2 具体映射示例

#### 参数名映射
```python
# PyTorch: dim
# MindSpore: axis

@op(torch.ops.aten.sum.dim_IntList)
def _aten_sum(x, dim=None, keepdim=False):
    import mindspore.ops as ops
    # dim → axis
    if dim is None:
        return ops.reduce_sum(x, keep_dims=keepdim)
    else:
        return ops.reduce_sum(x, axis=dim, keep_dims=keepdim)
```

#### 模块转换
```python
# PyTorch: nn.Module
# MindSpore: nn.Cell

# 策略: 使用 PyTorch nn.Module,张量自动转换

class MyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(10, 5)

    def forward(self, x):
        return self.linear(x)

# 使用:
with torchminds.default_env():
    model = MyModel()
    x = torch.randn(3, 10, device='mindspore')
    y = model(x)  # 自动转换 Linear 操作
```

#### 设备映射
```python
# ops/maten.py

DEVICE_MAPPING = {
    'mindspore': 'Ascend',  # 默认
    'cuda': 'GPU',
    'cpu': 'CPU',
}

def map_device(torch_device):
    device_type = torch_device.type
    return DEVICE_MAPPING.get(device_type, 'Ascend')
```

---

## 实现优先级

### 6.1 Phase 1: MVP (Minimum Viable Product) - Week 1-4

**目标**: 运行最简单的示例

```python
import torchminds
torchminds.enable_globally()

x = torch.randn(3, 3, device='mindspore')
y = torch.randn(3, 3, device='mindspore')
z = x + y
print(z)
```

**必须实现的操作** (~50 ops):
- 张量创建: `zeros`, `ones`, `randn`, `tensor`
- 算术: `add`, `sub`, `mul`, `div`, `matmul`
- 形状: `reshape`, `transpose`, `view`
- 索引: `slice`, `select`
- 归约: `sum`, `mean`

### 6.2 Phase 2: 基础神经网络 - Week 5-8

**目标**: 运行简单 MLP

```python
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleMLP()
x = torch.randn(32, 784, device='mindspore')
output = model(x)
```

**新增操作** (~100 ops):
- 激活: `relu`, `sigmoid`, `tanh`, `softmax`
- 线性代数: `mm`, `addmm`, `bmm`
- 更多形状操作: `squeeze`, `unsqueeze`, `expand`
- 类型转换: `to`, `type`, `cast`

### 6.3 Phase 3: CNN 支持 - Week 9-12

**目标**: 运行 ResNet 等 CNN 模型

**新增操作** (~150 ops):
- 卷积: `conv2d`, `conv1d`, `conv3d`
- 池化: `max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d`
- 归一化: `batch_norm`, `layer_norm`
- Dropout: `dropout`

### 6.4 Phase 4: Transformer 支持 - Week 13-16

**目标**: 运行 BERT, GPT 等 Transformer 模型

**新增操作** (~200 ops):
- 注意力: `scaled_dot_product_attention`
- Embedding: `embedding`, `embedding_bag`
- 位置编码相关
- 更多归一化: `group_norm`, `instance_norm`

### 6.5 Phase 5: 高级特性 - Week 17+

**新增功能**:
- 自动求导完整支持
- JIT 编译集成
- 分布式训练
- 混合精度 (AMP)
- 模型保存/加载

---

## 测试策略

### 7.1 单元测试

```python
# tests/test_basic_ops.py

import torch
import mindspore
import torchminds

def test_add():
    """测试加法操作"""
    # PyTorch 参考
    x_torch = torch.randn(3, 3)
    y_torch = torch.randn(3, 3)
    z_torch = x_torch + y_torch

    # TorchMinds
    with torchminds.default_env():
        x_ms = torchminds.environment.default_env().t2ms_copy(x_torch)
        y_ms = torchminds.environment.default_env().t2ms_copy(y_torch)

        x_wrapped = torchminds.MindSporeTensor(x_ms, torchminds.default_env())
        y_wrapped = torchminds.MindSporeTensor(y_ms, torchminds.default_env())

        z_wrapped = x_wrapped + y_wrapped
        z_ms = z_wrapped.mindspore()

    # 转回 PyTorch 比较
    z_result = torch.from_numpy(z_ms.asnumpy())

    # 断言
    assert torch.allclose(z_torch, z_result, atol=1e-5)


def test_matmul():
    """测试矩阵乘法"""
    x_torch = torch.randn(10, 20)
    y_torch = torch.randn(20, 30)
    z_torch = torch.matmul(x_torch, y_torch)

    with torchminds.default_env():
        x_ms = torchminds.MindSporeTensor(
            mindspore.Tensor(x_torch.numpy()),
            torchminds.default_env()
        )
        y_ms = torchminds.MindSporeTensor(
            mindspore.Tensor(y_torch.numpy()),
            torchminds.default_env()
        )
        z_ms = torch.matmul(x_ms, y_ms)

    z_result = torch.from_numpy(z_ms.mindspore().asnumpy())
    assert torch.allclose(z_torch, z_result, atol=1e-5)
```

### 7.2 集成测试

```python
# tests/test_models.py

def test_simple_mlp():
    """测试简单 MLP"""
    import torchminds
    torchminds.enable_globally()

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(10, 5)
            self.fc2 = torch.nn.Linear(5, 2)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            return self.fc2(x)

    model = MLP()
    x = torch.randn(32, 10, device='mindspore')
    output = model(x)

    assert output.shape == (32, 2)
    assert output.device.type == 'mindspore'
```

### 7.3 精度测试

```python
# tests/test_accuracy.py

def compare_with_pytorch(op_name, torch_fn, *args, **kwargs):
    """
    比较 PyTorch 和 TorchMinds 的结果
    """
    # PyTorch 执行
    torch_result = torch_fn(*args, **kwargs)

    # TorchMinds 执行
    with torchminds.default_env():
        # 转换参数
        args_ms = [convert_to_mindspore(a) for a in args]
        kwargs_ms = {k: convert_to_mindspore(v) for k, v in kwargs.items()}

        mindspore_result = torch_fn(*args_ms, **kwargs_ms)
        mindspore_result = convert_to_torch(mindspore_result)

    # 比较
    if isinstance(torch_result, torch.Tensor):
        assert torch.allclose(torch_result, mindspore_result, rtol=1e-4, atol=1e-5), \
            f"{op_name} accuracy mismatch"

    print(f"✓ {op_name} accuracy test passed")


# 批量测试
OPS_TO_TEST = [
    ('add', torch.add, torch.randn(3, 3), torch.randn(3, 3)),
    ('matmul', torch.matmul, torch.randn(10, 20), torch.randn(20, 30)),
    ('relu', torch.relu, torch.randn(5, 5)),
    # ... 更多操作
]

for op_name, torch_fn, *args in OPS_TO_TEST:
    compare_with_pytorch(op_name, torch_fn, *args)
```

### 7.4 性能测试

```python
# tests/benchmark.py

import time

def benchmark_op(name, fn, *args, num_runs=100):
    """基准测试操作性能"""
    # Warmup
    for _ in range(10):
        fn(*args)

    # 测试
    start = time.time()
    for _ in range(num_runs):
        result = fn(*args)
    end = time.time()

    avg_time = (end - start) / num_runs * 1000  # ms
    print(f"{name}: {avg_time:.3f} ms")
    return avg_time


# 比较 PyTorch vs TorchMinds
x_torch = torch.randn(1000, 1000)
y_torch = torch.randn(1000, 1000)

torch_time = benchmark_op("PyTorch matmul", torch.matmul, x_torch, y_torch)

with torchminds.default_env():
    x_ms = convert_to_mindspore_tensor(x_torch)
    y_ms = convert_to_mindspore_tensor(y_torch)

    mindspore_time = benchmark_op("TorchMinds matmul", torch.matmul, x_ms, y_ms)

print(f"Speedup: {torch_time / mindspore_time:.2f}x")
```

---

## 性能优化建议

### 8.1 减少数据拷贝

**问题**: 频繁的 PyTorch ↔ MindSpore 转换

**解决**:
1. 使用同构转换 (`t2ms_iso`, `ms2t_iso`)
2. 尽量在 MindSpore 域内保持计算
3. 仅在必要时转换 (如与 NumPy 互操作)

### 8.2 算子融合

**问题**: 多个小操作导致频繁调度

**解决**:
```python
# 不好: 多次调用
def slow_gelu(x):
    y = x * 0.5
    z = torch.tanh(x * 0.7978845608 * (1 + 0.044715 * x * x))
    return y * (1 + z)

# 好: 融合为单个 MindSpore 操作
@op(torch.ops.aten.gelu.default)
def fast_gelu(x):
    # 使用 MindSpore 原生 GELU (已优化)
    import mindspore.nn as nn
    return nn.GELU()(x)
```

### 8.3 批处理优化

**策略**:
- 优先实现批量操作版本
- 使用 MindSpore 的向量化操作
- 避免 Python 循环

### 8.4 内存管理

```python
# config.py

@dataclasses.dataclass
class Configuration:
    # ... 前面的配置 ...

    # 内存优化
    enable_memory_efficient_attention: bool = True
    use_gradient_checkpointing: bool = False
    max_cached_tensors: int = 1000
```

### 8.5 JIT 编译

```python
# jit.py

def jit_compile(model, example_inputs):
    """
    JIT 编译 PyTorch 模型为 MindSpore 图模式

    策略:
    1. 追踪模型执行
    2. 转换为 MindSpore Cell
    3. 编译为静态图
    """
    import mindspore as ms
    ms.set_context(mode=ms.GRAPH_MODE)

    # 转换模型
    # ... 实现细节

    return compiled_model
```

---

## 完整最小示例

### 9.1 安装与设置

```bash
# 安装依赖
pip install torch>=2.0
pip install mindspore>=2.0

# 克隆 torchminds
git clone https://github.com/yourname/torchminds.git
cd torchminds
pip install -e .
```

### 9.2 Hello World

```python
# example_hello.py

import torch
import torchminds

# 启用 TorchMinds
torchminds.enable_globally()

# 创建张量
x = torch.randn(3, 3, device='mindspore')
y = torch.randn(3, 3, device='mindspore')

# 执行操作 (自动使用 MindSpore 后端)
z = x + y
print("Result:", z)
print("Device:", z.device)  # mindspore
print("Backend tensor:", z.mindspore())  # MindSpore Tensor
```

### 9.3 简单神经网络

```python
# example_mlp.py

import torch
import torch.nn as nn
import torchminds

class SimpleMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# 启用 TorchMinds
torchminds.enable_globally()

# 创建模型
model = SimpleMLP(784, 128, 10)

# 创建输入
x = torch.randn(32, 784, device='mindspore')

# 前向传播 (自动使用 MindSpore)
output = model(x)

print("Output shape:", output.shape)  # (32, 10)
print("Running on MindSpore backend!")
```

---

## 总结与下一步

### 关键要点

1. **核心机制**: 自定义 Tensor 子类 + 双重拦截模式
2. **操作映射**: 1000+ PyTorch 操作 → MindSpore 实现
3. **透明转换**: 用户无需修改代码
4. **渐进实现**: 从基础操作到复杂模型

### 实现路线图

| 阶段 | 时间 | 目标 | 操作数量 |
|-----|------|------|---------|
| Phase 1 | Week 1-4 | 基础张量操作 | ~50 |
| Phase 2 | Week 5-8 | 简单神经网络 | ~150 |
| Phase 3 | Week 9-12 | CNN 模型 | ~300 |
| Phase 4 | Week 13-16 | Transformer | ~500 |
| Phase 5 | Week 17+ | 高级特性 | ~1000+ |

### 建议

1. **从小做起**: 先实现 MVP,确保核心机制可行
2. **测试驱动**: 每个操作都编写测试
3. **参考 TorchAx**: 遇到问题参考 TorchAx 实现
4. **社区参与**: 开源项目,吸引贡献者
5. **文档优先**: 良好的文档是成功关键

### 资源

- **TorchAx**: https://github.com/pytorch/xla/tree/master/experimental/torch_xla2
- **MindSpore 文档**: https://www.mindspore.cn/docs
- **PyTorch 内部**: https://github.com/pytorch/pytorch
- **API 映射**: https://www.mindspore.cn/docs/migration_guide

---

**祝实现顺利!** 🚀
