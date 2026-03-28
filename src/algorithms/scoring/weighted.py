"""Fisher 加权欧氏距离度量（n=6~9）。

利用 Fisher Score 学习各维度的区分权重，
使得区分能力强的维度获得更高权重。
负样本通过 LabelContext 按需惰性获取。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from algorithms.scoring.base import DistanceMetric, MetricResult
from algorithms.utils import (
    compute_centroid,
    fisher_score,
    weighted_distances,
)

if TYPE_CHECKING:
    from algorithms.label_context import LabelContext


class WeightedEuclideanMetric(DistanceMetric):
    """Fisher 加权欧氏距离度量。

    W = diag(w_1, ..., w_D)，w_i 为 Fisher Score。
    负样本通过 context 按需获取，支持：
    - context.other_labels()：其他标签（单原型场景）
    - context.other_labels_with_excluded_clusters()：其他标签+其他簇（多原型场景，由 PrototypeModel 传入）
    """

    @staticmethod
    def min_samples() -> int:
        return 6

    @staticmethod
    def name() -> str:
        return 'weighted_euclidean'

    def compute(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> MetricResult:
        """计算 Fisher 加权欧氏距离。

        通过 context 惰性获取负样本（其他标签向量），
        无 context 时退化为方差倒数权重。
        """
        centroid = compute_centroid(label_vectors)
        other = context.other_labels() if context is not None else None
        weights = fisher_score(label_vectors, other)
        distances = weighted_distances(candidate_vectors, centroid, weights)

        return MetricResult(
            distances=distances,
            centers=[centroid],
            weight_matrices=[weights],
        )
