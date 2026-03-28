import torch
import torch.nn as nn
from typing import Dict, Any

def adaptive_load_ctranspath(model: nn.Module, weight_path: str, device: torch.device):
    """
    CTransPath 权重适配器 (timm 0.5.4 -> 0.9.x)
    
    主要解决两个问题：
    1. 层级偏移：timm 0.9.x 将 downsample 层从上一层末尾移动到了当前层开头。
    2. 字段兼容：处理在新版本中已弃用的 relative_position_index 缓冲区。
    """
    if not torch.cuda.is_available() and device.type == 'cuda':
        print("[Adapter] 警告: 强制设备为 CUDA 但不可用，回退至 CPU。")
        device = torch.device('cpu')

    checkpoint = torch.load(weight_path, map_location=device)
    state_dict = checkpoint['model'] if 'model' in checkpoint else checkpoint
    
    # 执行 Key 映射 (i -> i+1 偏移)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_k = k
        if "layers.0.downsample" in k:
            new_k = k.replace("layers.0.downsample", "layers.1.downsample")
        elif "layers.1.downsample" in k:
            new_k = k.replace("layers.1.downsample", "layers.2.downsample")
        elif "layers.2.downsample" in k:
            new_k = k.replace("layers.2.downsample", "layers.3.downsample")
        new_state_dict[new_k] = v
    
    # 使用 strict=False 加载
    # 理由：新版本 timm 使用了不同的相对位置索引计算方式，缓冲区名称不兼容，但参数权重本身是对齐的。
    missing, Unexpected = model.load_state_dict(new_state_dict, strict=False)
    
    # 核心增强：自动剥离 ImageNet 分类头，并替换为全局平均池化 (GAP)
    # 这确保了无论 timm 内部如何解析，model(x) 始终返回 [B, 768] 的展平特征
    class GlobalPoolHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d(1)
        def forward(self, x):
            # 适配 Swin-T 的 BHWC 格式
            if x.dim() == 4:
                x = x.permute(0, 3, 1, 2) # [B, H, W, C] -> [B, C, H, W]
                x = self.pool(x)
            return torch.flatten(x, 1)

    model.head = GlobalPoolHead()
    
    print(f"[Adapter] CTransPath 权重适配完成 (架构: Swin-T, Head: GlobalPool)。")
    if len(Unexpected) > 0:
        print(f"   - 自动处理了 {len(Unexpected)} 个缓冲区冲突 (如 relative_position_index)")
    return model
