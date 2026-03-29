"""原型网络预测模型。

基于距离度量的原型网络：
1. 前置聚类决策（maybe_split_clusters）：判断正样本是否多峰
2. 对每个子簇独立选择最优距离度量（按子簇大小分层递进）
3. 多簇时 WeightedEuclideanMetric 可获得精确负样本（其他标签+其他簇）
4. 多簇时取最小距离，统一转换为概率
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from algorithms.label_context import LabelContext
from algorithms.models.base import PredictionModel, PredictionResult
from algorithms.scoring.base import DistanceMetric
from algorithms.scoring.cosine import CosineMetric
from algorithms.scoring.mahalanobis import MahalanobisMetric
from algorithms.scoring.weighted import WeightedEuclideanMetric
from algorithms.utils import distances_to_scores, maybe_split_clusters

# 距离度量注册表，按 min_samples 降序（匹配时取第一个满足条件的）
_METRIC_REGISTRY: list[type[DistanceMetric]] = sorted(
    [MahalanobisMetric, WeightedEuclideanMetric, CosineMetric],
    key=lambda cls: cls.min_samples(),
    reverse=True,
)


def select_metric(n: int) -> DistanceMetric | None:
    """根据样本数选择最优距离度量。

    Parameters
    ----------
    n : 当前簇的样本数

    Returns
    -------
    DistanceMetric 实例，或 None（样本不足）。
    """
    for cls in _METRIC_REGISTRY:
        if n >= cls.min_samples():
            return cls()
    return None


class PrototypeModel(PredictionModel):
    """原型网络预测模型。

    分层递进策略（按簇大小）：
      n=1~5:  CosineMetric
      n=6~9:  WeightedEuclideanMetric
      n≥10:   MahalanobisMetric

    多原型支持：
      当 n≥10 时，maybe_split_clusters 检测多峰分布，
      将正样本拆分为多个子簇，每个子簇独立选择度量。
      WeightedEuclideanMetric 在多簇时会获得精确负样本
      （其他标签 + 同 label 的其他子簇），提升 Fisher Score 精度。

    距离 → 概率转换使用高斯核：score = exp(-d² / (2σ²))。
    """

    @staticmethod
    def min_samples() -> int:
        return 1

    @staticmethod
    def name() -> str:
        return 'prototype'

    def __init__(
        self,
        cluster_max_k: int = 3,
        cluster_min_silhouette: float = 0.3,
        cluster_min_size: int = 5,
        metric_class_name: str | None = None,
    ) -> None:
        self.cluster_max_k = cluster_max_k
        self.cluster_min_silhouette = cluster_min_silhouette
        self.cluster_min_size = cluster_min_size
        self.metric_class_name = metric_class_name

    def predict_label(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> PredictionResult:
        """对单个 label 执行原型网络预测。

        1. 前置聚类：maybe_split_clusters 判断是否多峰
        2. 对每个子簇：按簇大小选择距离度量
           - WeightedEuclidean 时传入精确 context（含其他簇作为负样本）
           - Cosine/Mahalanobis 时 context 不被使用（noqa: ARG002）
        3. 多簇时取最小距离
        4. 距离 → 概率
        """
        clusters = maybe_split_clusters(
            label_vectors,
            max_k=self.cluster_max_k,
            min_silhouette=self.cluster_min_silhouette,
            min_cluster_size=self.cluster_min_size,
        )
        n_clusters = len(clusters)

        cluster_distances: list[NDArray[np.floating]] = []
        metrics_used: list[str] = []

        for i, cluster_vecs in enumerate(clusters):
            n_cluster = len(cluster_vecs)
            
            # Metric 选择：强制指定 vs 自动路由
            metric: DistanceMetric | None = None
            if self.metric_class_name:
                for cls in _METRIC_REGISTRY:
                    if cls.name() == self.metric_class_name:
                        metric = cls()
                        break
            
            if metric is None:
                metric = select_metric(n_cluster)

            if metric is None:
                continue

            # 多簇时为 WeightedEuclidean 构造精确负样本 context：
            # 负样本 = 其他标签 + 同 label 的其他子簇
            cluster_context: LabelContext | None = context
            if (
                n_clusters > 1
                and context is not None
                and isinstance(metric, WeightedEuclideanMetric)
            ):
                # 创建包装 context，覆盖 other_labels 为精确负样本
                cluster_context = _ClusterAwareLabelContext(
                    base=context,
                    clusters=clusters,
                    excluded_indices=[j for j in range(n_clusters) if j != i],
                )

            result = metric.compute(
                label_vectors=cluster_vecs,
                candidate_vectors=candidate_vectors,
                context=cluster_context,
            )
            cluster_distances.append(result.distances)
            metrics_used.append(metric.name())

        if not cluster_distances:
            empty_probs = np.zeros(len(candidate_vectors), dtype=np.float64)
            return PredictionResult(
                probabilities=empty_probs,
                metadata={'metric': 'none', 'reason': '样本不足'},
            )

        # 多原型：取候选到最近原型的距离
        if len(cluster_distances) == 1:
            distances = cluster_distances[0]
        else:
            stacked = np.stack(cluster_distances, axis=0)  # (C, N)
            distances = np.min(stacked, axis=0)             # (N,)

        probabilities = distances_to_scores(distances)

        return PredictionResult(
            probabilities=probabilities,
            metadata={
                'n_clusters': len(cluster_distances),
                'metrics': metrics_used,
            },
        )


class _ClusterAwareLabelContext(LabelContext):
    """多簇场景下的 context 包装器。

    覆盖 other_labels() 为"其他标签 + 指定排除簇"，
    使 WeightedEuclideanMetric 的 Fisher Score 更精确。
    """

    def __init__(
        self,
        base: LabelContext,
        clusters: list[NDArray[np.floating]],
        excluded_indices: list[int],
    ) -> None:
        # 复用父类初始化，共享同一份数据引用
        super().__init__(
            label_id=base.label_id,
            all_label_matrices=base.all_label_matrices,
        )
        self._clusters = clusters
        self._excluded_indices = excluded_indices
        # 共享父类的惰性缓存
        self._cache_other_labels = base._cache_other_labels
        self._cache_other_with_excluded = base._cache_other_with_excluded

    def other_labels(self) -> NDArray[np.floating] | None:
        """返回其他标签 + 其他子簇作为负样本。"""
        return self.other_labels_with_excluded_clusters(
            self._clusters,
            self._excluded_indices,
        )
