"""预测模型抽象基类。

PredictionModel 是所有预测模型的基类，统一输出概率。
底层可调用 DistanceMetric（原型网络）或直接训练分类器（SVM/LR）。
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
class PredictionResult:
    """单个 label 的预测结果。"""

    probabilities: NDArray[np.floating]   # (N,) 候选属于该 label 的概率 [0, 1]
    metadata: dict[str, object]           # 策略相关的元信息（原型、权重等）


class PredictionModel(ABC):
    """预测模型抽象基类。

    所有模型（原型网络、SVM、LR 等）实现此接口，
    统一输出 probabilities，供 Engine 排序和主动学习使用。
    """

    @abstractmethod
    def predict_label(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> PredictionResult:
        """对单个 label 执行预测。

        Parameters
        ----------
        label_vectors : (n, D) 当前 label 的标注向量
        candidate_vectors : (N, D) 候选向量
        context : 标签上下文，按需提供负样本（惰性计算）

        Returns
        -------
        PredictionResult，包含概率和元信息。
        """

    def predict_for_calibration(
        self,
        label_vectors: NDArray[np.floating],
        calibration_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> PredictionResult:
        """对阈值校准样本预测。

        默认实现复用 predict_label；模型可按需重写以复用首次预测工件。
        """
        return self.predict_label(
            label_vectors=label_vectors,
            candidate_vectors=calibration_vectors,
            context=context,
        )

    @staticmethod
    @abstractmethod
    def min_samples() -> int:
        """此模型要求的最小样本数（单个 label）。"""

    @staticmethod
    @abstractmethod
    def name() -> str:
        """模型名称（用于日志）。"""
