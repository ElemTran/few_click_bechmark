"""距离度量抽象基类。

DistanceMetric 是所有距离策略的基类，只负责计算
候选向量到原型的距离，不负责置信度/概率转换。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from algorithms.label_context import LabelContext


@dataclass(frozen=True)
class MetricResult:
    """距离度量计算结果。"""

    distances: NDArray[np.floating]       # (N,) 候选到最近原型的距离
    centers: list[NDArray[np.floating]]   # 各原型质心 [(D,), ...]
    weight_matrices: list[NDArray[np.floating]]  # 各原型的 W [(D,D) 或 (D,), ...]


class DistanceMetric(ABC):
    """距离度量抽象基类。

    每个子类实现一种距离计算方式（余弦、加权欧氏、马氏距离等）。
    上层 PredictionModel 调用 DistanceMetric 获取原始距离，
    再自行转换为概率/置信度。
    """

    @abstractmethod
    def compute(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> MetricResult:
        """计算候选向量到标注原型的距离。

        Parameters
        ----------
        label_vectors : (n, D) 当前 label 的标注向量
        candidate_vectors : (N, D) 候选向量
        context : 标签上下文，按需提供负样本（惰性计算）

        Returns
        -------
        MetricResult，包含距离和原型信息。
        """

    @staticmethod
    @abstractmethod
    def min_samples() -> int:
        """此度量要求的最小样本数。"""

    @staticmethod
    @abstractmethod
    def name() -> str:
        """度量名称（用于日志）。"""
