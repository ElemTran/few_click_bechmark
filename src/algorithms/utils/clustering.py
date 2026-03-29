"""多原型聚类工具。

当正样本在特征空间中呈多峰分布时，单原型不足以准确描述。
本模块提供自适应聚类拆分：基于轮廓系数判定是否需要多原型。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def maybe_split_clusters(
    vectors: NDArray[np.floating],
    max_k: int = 3,
    min_silhouette: float = 0.3,
    min_cluster_size: int = 5,
) -> list[NDArray[np.floating]]:
    """自适应判定是否将样本拆分为多个簇。

    策略：
    1. 若 n < 2 * min_cluster_size，直接返回单簇
    2. 尝试 k=2, 3, ...，计算轮廓系数
    3. 取轮廓系数最高且 > min_silhouette 的 k
    4. 若所有 k 的轮廓系数都 <= min_silhouette，返回单簇

    Parameters
    ----------
    vectors : (n, D) 样本向量
    max_k : 最大簇数
    min_silhouette : 最低轮廓系数阈值
    min_cluster_size : 每个簇的最小样本数

    Returns
    -------
    list[ndarray]，每个元素是一个簇的向量矩阵 (n_c, D)。
    """
    n = len(vectors)

    # 样本太少，不值得拆分
    if n < 2 * min_cluster_size:
        return [vectors]

    # 限制 max_k：每个簇至少 min_cluster_size 个样本
    feasible_max_k = min(max_k, n // min_cluster_size)
    if feasible_max_k < 2:
        return [vectors]

    best_k = 1
    best_score = -1.0
    best_labels: NDArray[np.intp] | None = None

    for k in range(2, feasible_max_k + 1):
        km = KMeans(n_clusters=k, n_init='auto', random_state=42)
        labels = km.fit_predict(vectors)

        # 检查是否所有簇都有足够样本，且至少有两个簇
        u_labels, counts = np.unique(labels, return_counts=True)
        if len(u_labels) < 2 or np.min(counts) < min_cluster_size:
            continue
            
        score = float(silhouette_score(vectors, labels))
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    # 轮廓系数不够高，保持单簇
    if best_k == 1 or best_score < min_silhouette or best_labels is None:
        return [vectors]

    # 按簇拆分
    clusters: list[NDArray[np.floating]] = []
    for c in range(best_k):
        mask = best_labels == c
        clusters.append(vectors[mask])

    return clusters
