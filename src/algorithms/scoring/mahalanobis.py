"""正则化马氏距离度量（n≥10）。

当样本量足够时（D=8 下 n≥10），使用 Ledoit-Wolf 收缩
估计协方差矩阵，计算马氏距离。

聚类拆分由上层 PrototypeModel 负责，本层只处理单簇。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

from algorithms.scoring.base import DistanceMetric, MetricResult
from algorithms.utils import compute_centroid, weighted_distances

if TYPE_CHECKING:
    from algorithms.label_context import LabelContext


class MahalanobisMetric(DistanceMetric):
    """正则化马氏距离度量。

    W = Σ⁻¹（Ledoit-Wolf 收缩估计的精度矩阵）。
    """

    @staticmethod
    def min_samples() -> int:
        return 10

    @staticmethod
    def name() -> str:
        return 'mahalanobis'

    def compute(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,  # noqa: ARG002
    ) -> MetricResult:
        """计算马氏距离（单簇）。不使用 context（马氏距离无需负样本）。

        1. 计算质心
        2. Ledoit-Wolf 估计协方差 → 精度矩阵（Σ⁻¹）
        3. 计算候选到质心的马氏距离
        """
        centroid = compute_centroid(label_vectors)

        lw = LedoitWolf()
        lw.fit(label_vectors)
        precision = lw.precision_.astype(candidate_vectors.dtype)

        distances = weighted_distances(candidate_vectors, centroid, precision)

        return MetricResult(
            distances=distances,
            centers=[centroid],
            weight_matrices=[precision],
        )
