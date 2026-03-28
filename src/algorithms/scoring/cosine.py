"""余弦距离度量（n=1~5）。

冷启动阶段最稳定：无参数估计，基于归一化空间的余弦距离。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from algorithms.scoring.base import DistanceMetric, MetricResult
from algorithms.utils import compute_centroid, safe_normalize

if TYPE_CHECKING:
    from algorithms.label_context import LabelContext


class CosineMetric(DistanceMetric):
    """余弦距离度量。

    W = I（单位矩阵），归一化空间中余弦距离 = 1 - cos(θ)。
    """

    @staticmethod
    def min_samples() -> int:
        return 1

    @staticmethod
    def name() -> str:
        return 'cosine'

    def compute(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,  # noqa: ARG002
    ) -> MetricResult:
        """计算余弦距离。不使用 context（余弦度量无需负样本）。

        1. L2 归一化
        2. 计算归一化质心
        3. 余弦距离 = 1 - 内积
        """
        d = label_vectors.shape[1]

        label_norm = safe_normalize(label_vectors)
        cand_norm = safe_normalize(candidate_vectors)

        centroid = compute_centroid(label_norm)
        centroid = safe_normalize(centroid.reshape(1, -1)).ravel()

        # 余弦距离 = 1 - cos(θ)，范围 [0, 2]
        similarities = cand_norm @ centroid  # (N,)
        distances = 1.0 - similarities

        return MetricResult(
            distances=distances,
            centers=[centroid],
            weight_matrices=[np.eye(d, dtype=label_vectors.dtype)],
        )
