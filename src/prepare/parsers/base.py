from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Iterator

@dataclass
class CellFeature:
    """标准化的细胞特征数据模型，统一了各种不同数据集的输入格式"""
    dataset_name: str
    image_id: str
    cell_id: int
    x: int
    y: int
    gt_label: int  # Ground Truth标签
    roi_image: str # 这里可以存局部裁剪图的路径或者直接放图的numpy数组，实际中需要权衡内存

class BaseParser(ABC):
    """
    所有数据集解析器的基类。
    无论上游是 COCO JSON, 细胞质 Mask, 还是 WSI, 都需实现为该规范接口。
    """
    def __init__(self, data_root: str):
        self.data_root = data_root

    @abstractmethod
    def parse_image(self, image_id: str) -> Iterator[CellFeature]:
        """
        处理一张图像或Patch，并不断以生成器(Iterator)产出标准化后的细胞模型，防OOM。
        """
        pass
