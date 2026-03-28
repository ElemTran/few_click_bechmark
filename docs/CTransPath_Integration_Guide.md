# CTransPath & XCellFormer 跨版本集成指南

本文档记录了将 2022 年官方 CTransPath 权重集成到基于 `timm 0.9.x` 和 `Python 3.11` 的现代环境中的技术细节。

## 1. 核心挑战
CTransPath 官方权重是在 `timm 0.5.4` 环境下生成的。在升级到 `timm 0.9.x` 时，Swin Transformer 的架构发生了非对齐变更。

### 主要差异：
- **层级命名偏移**：在旧版 `timm` 中，`downsample`（下采样层）位于每个 Stage 的末尾（例如 `layers.0.downsample` 衔接 Stage 0 和 Stage 1）。在新版 `timm` 中，逻辑被重构为：Stage 0 不含下采样，Stage 1-3 的下采样层被移动到了该层的开头（作为进入块之前的处理）。
- **架构维度确认**：权重文件中的 `embed_dim` 为 **96** (标准 Swin-Tiny)，但由于层级偏移，直接加载会导致维度不匹配（例如 768 维的权重试图加载进 384 维的空壳）。

## 2. 权重适配器 (`weight_adapter.py`)
我们提供了一个一键适配模块，其主要功能包括：
1.  **Key 映射实现**：针对 CTransPath 权重执行层级映射转换。
2.  **分类头剥离 (Head Strip)**：自动将 `model.head` 设为 `nn.Identity()`，避免输出 ImageNet 1000 类概率。
3.  **缓冲区容错**：自动处理 `relative_position_index` 的版本差异。

### 🚀 标准用法 (Usage)

要在现代环境下加载并使用 CTransPath，请遵循以下模式：

```python
from extractor.third_party.xcell_lib.module.TransPath.ctran import ctranspath
from extractor.weight_adapter import adaptive_load_ctranspath

# 1. 实例化原生 Swin-Tiny (不带 0.5.4 依赖)
model = ctranspath()

# 2. 一键适配并加载权重
adaptive_load_ctranspath(model, weight_path="/path/to/ctranspath.pth", device="cuda")

# 3. 处理输出
# 由于 adaptive_load_ctranspath 加载时已为您动态注入了 GlobalPool 适配头
# model(input_tensor) 会自动返回对齐后的 [B, 768] 特征向量，无需手动池化
with torch.no_grad():
    feat_vector = model(input_tensor) # [B, 768]
```

## 3. 环境与依赖
为适配旧版 NVIDIA 驱动 (CUDA 12.0/12040)，建议使用以下组合：
- `torch == 2.3.1+cu121`
- `timm == 0.9.12`

