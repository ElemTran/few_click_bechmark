import os
from dotenv import load_dotenv
import sys
import numpy as np
import cv2 as cv
import torch
from torchvision import transforms
from PIL import Image
from typing import List

from parsers.base import TileFeature

# 将当前的第三包目录加入 sys.path 以便导入旧逻辑
current_dir = os.path.dirname(os.path.abspath(__file__))
third_party_dir = os.path.join(current_dir, "third_party")
if third_party_dir not in sys.path:
    sys.path.append(third_party_dir)

from xcell_lib.models import XCellFormer
from xcell_lib.module.ctran import ctranspath
from xcell_lib.stain_normalization import initialize_normalizer, normalize_tile
from extractor.weight_adapter import adaptive_load_ctranspath

class FeatureExtractor:
    """
    预训练特征提取器，集成了 CTransPath (视觉) 和 XCellFormer (交互与分类)。
    """
    def __init__(self, model_name: str = "XCellFormer", use_stain_norm: bool = False, stain_norm_type: str = "Lung"):
        load_dotenv()
        self.model_name = model_name
        self.dim = 7 # 最终分类输出特征维度
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[FeatureExtractor] 初始化级联模型 (维数: {self.dim}) 于 {self.device} ...")
        
        # 0. 初始化可选的染色归一化器
        self.normalizer = initialize_normalizer(stain_norm_type) if use_stain_norm else None
        if self.normalizer:
            print(f"✅ 染色归一化已启用 (方案: {stain_norm_type})。")
        
        # 1. 初始化 CTransPath (细胞形态理解骨干)
        try:
            from xcell_lib.module.ctran import ctranspath
            self.ctran = ctranspath()
            ctranspath_checkpoint = os.getenv("CTRAN_WEIGHT_PATH")
            if ctranspath_checkpoint and os.path.exists(ctranspath_checkpoint):
                # 完全重现原版中因未取 'model' 键值导致全盘随机的加载方式
                checkpoint = torch.load(ctranspath_checkpoint, map_location=self.device)
                if 'state_dict' in checkpoint:
                    self.ctran.load_state_dict(checkpoint['state_dict'], strict=False)
                else:
                    self.ctran.load_state_dict(checkpoint, strict=False)
            
            self.ctran.to(self.device)
            # 移除分类头，只保留特征提取
            if hasattr(self.ctran, 'head'):
                self.ctran.head = torch.nn.Identity()
            self.ctran.eval()
        except Exception as e:
            raise RuntimeError(f"Failed to load CTransPath: {e}")
            
        print("⚠️ 警告: CTransPath 已使用对齐版的异常加载代码，这可能导致了完全的随机初始化。")
        
        # 2. 初始化 XCellFormer (跨细胞注意力交互模块)
        self.xcellformer = XCellFormer(
            input_dim=768,       # CTransPath 输出维度
            hidden_dim=512,
            n_heads=8,
            num_layers=4,
            output_dim=20,
            use_large_vit=False  # 根据之前结论已废除大 ViT
        )
        xcell_weight_path = os.getenv("XCELL_WEIGHT_PATH")
        if os.path.exists(xcell_weight_path):
            self._load_weights(self.xcellformer, xcell_weight_path)
            print("✅ XCellFormer 实装权重已加载。")
        else:
            print("⚠️ 未找到 XCellFormer 权重，将使用随机初始化权重视作占位测试。")
        self.xcellformer.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_weights(self, model: torch.nn.Module, weight_path: str):
        """
        通用加载函数，处理可能包装在 'model' 或 'state_dict' 键下的权重。
        """
        checkpoint = torch.load(weight_path, map_location=self.device)
        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
            
        model_dict = model.state_dict()
        filtered_dict = {}
        for k, v in state_dict.items():
            if k in model_dict:
                if v.shape == model_dict[k].shape:
                    filtered_dict[k] = v
                else:
                    print(f"⚠️ [load_weights] Shape mismatch: {k} (ckpt: {v.shape}, model: {model_dict[k].shape})")
            else:
                filtered_dict[k] = v

        model.load_state_dict(filtered_dict, strict=False)

    def extract_tile(self, tile: TileFeature) -> np.ndarray:
        N = len(tile.cell_ids)
        if N == 0:
            return np.empty((0, self.dim), dtype=np.float32)
            
        # 预备提取用的图像 (可选染色归一化)
        img_to_extract = tile.image_array
        if self.normalizer is not None:
            img_to_extract = normalize_tile(tile.image_array, self.normalizer)

        tensors = []
        for pid in tile.cell_ids:
            binary_mask = (tile.inst_map == pid).astype(np.uint8)
            masked_img = cv.bitwise_and(img_to_extract, img_to_extract, mask=binary_mask)
            pil_img = Image.fromarray(masked_img).convert('RGB')
            tensor = self.transform(pil_img)
            tensors.append(tensor)
            
        # 形状转为 (N, 3, 224, 224) 送入 GPU
        batch_tensors = torch.stack(tensors, dim=0).to(self.device)
        
        with torch.no_grad():
            # 阶段一：用 CTransPath 提取局部的独立细胞特征
            cell_feats = self.ctran(batch_tensors)
            
            # 兼容老版本的 4D 输出处理
            if cell_feats.dim() == 4:
                import torch.nn.functional as F
                cell_feats_permuted = cell_feats.permute(0, 3, 1, 2) # BHWC -> BCHW
                feat_pooled = F.adaptive_avg_pool2d(cell_feats_permuted, (1, 1))
                cell_feats = feat_pooled.squeeze(-1).squeeze(-1) # -> [N, 768]
                
            # XCellFormer 需要加入 Batch 维度 -> 形状: [1, N, 768]
            cell_feats = cell_feats.unsqueeze(0)
            
            # 构造虚拟的 raw_images (因为我们去掉了大 ViT 所以传入零矩阵不影响)
            dummy_raw_images = torch.zeros(1, 3, 224, 224, device=self.device)
            # 全体元素有效 Mask -> 形状: [1, N]
            valid_mask = torch.ones(1, N, device=self.device)
            
            # 阶段二：用 XCellFormer 综合交互 -> x_out 形状: [1, N, 7]
            _, x_out, _, _ = self.xcellformer(
                raw_images=dummy_raw_images,
                x=cell_feats,
                mask=valid_mask
            )
            
            # 剥开 batch 并回传
            vectors = x_out.squeeze(0).cpu().numpy()
            
        return vectors

