import numpy as np
from typing import List

class FeatureExtractor:
    """
    加载并隔离预训练模型 (如 ResNet / UNI / Phikon)。
    只负责将图像切块 (ROI) 变换成高维特征向量。
    """
    def __init__(self, model_name: str = "resnet50"):
        self.model_name = model_name
        self.dim = 512
        print(f"[FeatureExtractor] 初始化模型 {model_name} (维数: {self.dim}) 载入GPU...")
        
        # self.model = torchvision.models.resnet50(pretrained=True).cuda()
        # self.model.eval()

    def extract_batch(self, roi_images: List[str]) -> np.ndarray:
        """
        接受一批细胞裁剪图，送入模型并返回 NumPy 形式的特征矩阵 (Batch_Size, Dims)
        """
        batch_size = len(roi_images)
        # 模拟模型推理抽取向量，真实情况请跑前向计算
        vectors = np.random.randn(batch_size, self.dim).astype(np.float32)
        return vectors
