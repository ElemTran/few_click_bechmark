"""主动学习采样模块。

结合不确定性采样和 k-center 多样性选择，
在有限标注预算下推荐最有价值的样本。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from algorithms.utils.assignment import assign_labels, compute_strengths

__all__ = ['assign_labels', 'compute_strengths']


def uncertainty_sampling(
    confidences_per_label: dict[int, NDArray[np.floating]],
    thresholds_per_label: dict[int, float] | None = None,
) -> NDArray[np.floating]:
    """计算每个候选的不确定性分数。

    当提供 per-label 阈值且 K >= 2 时：
    - 计算阈值归一化强度 → softmax → 归一化熵
    - 熵越高，多个 label 竞争越激烈，越不确定

    K == 1 时：
    - 回退到 1 - |strength|（clamp 到 [0, 1]）

    未提供阈值时回退到原有逻辑（以 0.5 为决策边界）。

    Parameters
    ----------
    confidences_per_label : label_id -> (N,) 置信度
    thresholds_per_label : label_id -> 最优阈值 τ*，可选

    Returns
    -------
    (N,) 不确定性数组，范围 [0, 1]。
    """
    if not confidences_per_label:
        return np.array([], dtype=np.float64)

    # 无阈值时回退到原有逻辑
    if thresholds_per_label is None:
        all_confs = np.stack(list(confidences_per_label.values()), axis=0)
        max_conf = np.max(all_confs, axis=0)  # (N,)
        uncertainty = 1.0 - np.abs(2.0 * max_conf - 1.0)
        return uncertainty  # type: ignore[return-value]

    label_ids, strengths = compute_strengths(
        confidences_per_label, thresholds_per_label,
    )
    k, n = strengths.shape

    if k == 1:
        # 单 label：1 - |strength|，clamp 到 [0, 1]
        return np.clip(1.0 - np.abs(strengths[0]), 0.0, 1.0)

    # K >= 2：softmax → 归一化熵
    max_s = np.max(strengths, axis=0, keepdims=True)
    exp_s = np.exp(strengths - max_s)
    sum_exp = np.sum(exp_s, axis=0, keepdims=True)
    probs = exp_s / sum_exp  # (K, N)

    log_probs = np.log(probs + 1e-15)
    entropy = -np.sum(probs * log_probs, axis=0)  # (N,)
    max_entropy = np.log(k)
    return entropy / max_entropy  # type: ignore[return-value]


def k_center_greedy(
    vectors: NDArray[np.floating],
    budget: int,
) -> NDArray[np.intp]:
    """k-center 贪心选择多样性样本。

    迭代选择离已选集合最远的点，保证空间覆盖多样性。

    Parameters
    ----------
    vectors : (M, D) 候选子集向量
    budget : 选择数量

    Returns
    -------
    (budget,) 选中样本的局部索引。
    """
    m = len(vectors)
    budget = min(budget, m)
    if budget <= 0:
        return np.array([], dtype=np.intp)

    selected: list[int] = [0]  # 从第一个开始
    # 初始化距离：到第一个选中点的距离
    min_dists = np.sum((vectors - vectors[0]) ** 2, axis=1)

    for _ in range(budget - 1):
        # 选择离已选集合最远的点
        next_idx = int(np.argmax(min_dists))
        selected.append(next_idx)

        # 更新最小距离
        new_dists = np.sum((vectors - vectors[next_idx]) ** 2, axis=1)
        np.minimum(min_dists, new_dists, out=min_dists)

    return np.array(selected, dtype=np.intp)


def select_recommendations(
    candidate_vectors: NDArray[np.floating],
    candidate_shape_ids: NDArray[np.integer],
    confidences_per_label: dict[int, NDArray[np.floating]],
    budget: int = 20,
    thresholds_per_label: dict[int, float] | None = None,
    pool_factor: int = 2,
) -> list[dict[str, Any]]:
    """综合不确定性 + 多样性的主动学习推荐。

    策略：
    1. 计算不确定性分数（支持阈值感知）
    2. 取 top-(pool_factor*B) 个最不确定的候选（预筛选池）
    3. 在预筛选池中用 k-center 选择 B 个多样性样本
    4. 返回推荐列表

    Parameters
    ----------
    candidate_vectors : (N, D)
    candidate_shape_ids : (N,)
    confidences_per_label : label_id -> (N,) 置信度
    budget : 推荐数量上限
    thresholds_per_label : label_id -> 最优阈值 τ*，可选
    pool_factor : 预筛选池倍数，最小按 1 处理

    Returns
    -------
    list[{"shape_id": int, "uncertainty": float}]
    """
    n = len(candidate_vectors)
    if n == 0 or not confidences_per_label:
        return []

    budget = min(budget, n)
    if budget <= 0:
        return []

    # 1. 不确定性分数
    uncertainty = uncertainty_sampling(
        confidences_per_label,
        thresholds_per_label=thresholds_per_label,
    )

    # 2. 预筛选：top-2B 个最不确定的（用 argpartition 避免全量排序）
    pool_multiplier = max(pool_factor, 1)
    pool_size = min(pool_multiplier * budget, n)
    if pool_size < n:
        pool_indices = np.argpartition(uncertainty, -pool_size)[-pool_size:]
        pool_indices = pool_indices[np.argsort(uncertainty[pool_indices])[::-1]]
    else:
        pool_indices = np.argsort(uncertainty)[::-1]

    # 3. k-center 多样性选择
    pool_vectors = candidate_vectors[pool_indices]
    selected_local = k_center_greedy(pool_vectors, budget)
    selected_global = pool_indices[selected_local]

    # 4. 构建结果
    results: list[dict[str, Any]] = []
    for idx in selected_global:
        results.append({
            'shape_id': int(candidate_shape_ids[idx]),
            'uncertainty': float(uncertainty[idx]),
        })

    # 按不确定性降序排列
    results.sort(key=lambda x: x['uncertainty'], reverse=True)
    return results
