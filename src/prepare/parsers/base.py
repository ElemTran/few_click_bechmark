import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Iterator, List

@dataclass
class TileFeature:
    """以整图(Tile)为单位编组的特征载体，满足局部组织交互或Transformer长程特征融合的需要。"""
    dataset_name: str
    image_id: str
    image_array: np.ndarray # 原图数组 (H, W, 3)
    inst_map: np.ndarray    # 实例掩码数组 (H, W)
    type_map: np.ndarray    # 类别掩码数组 (H, W)
    cell_ids: List[int]     # 细胞全局ID列表
    xs: List[int]           # 所有细胞中心 x 列表
    ys: List[int]           # 所有细胞中心 y 列表
    gt_labels: List[int]    # 细胞 GT 标签列表

class BaseParser(ABC):
    """
    所有数据集解析器的基类。
    无论上游是 COCO JSON, 细胞质 Mask, 还是 WSI, 都需实现为该规范接口。
    """
    def __init__(self, data_root: str):
        self.data_root = data_root

    @abstractmethod
    def parse_image(self, image_id: str) -> Iterator[TileFeature]:
        """
        处理特征，一次性返回整合了整张图片和遮罩信息的图块级数据(TileFeature)。
        """
        pass
