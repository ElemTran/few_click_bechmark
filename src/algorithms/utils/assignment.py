"""跨 label 归一化与分配工具。

将各 label 的置信度通过阈值归一化为可比的 strength，
再用 softmax + argmax 统一分配，消除跨 label 量纲差异和冲突。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


def compute_strengths(
    confidences_per_label: dict[int, NDArray[np.floating]],
    thresholds_per_label: dict[int, float],
) -> tuple[list[int], NDArray[np.floating]]:
    """计算每个候选对每个 label 的阈值归一化强度。

    strength 定义：
    - conf >= τ*: (conf - τ*) / (1 - τ*)   正例侧，范围 [0, 1]
    - conf <  τ*: -(τ* - conf) / τ*          负例侧，范围 [-1, 0)

    Parameters
    ----------
    confidences_per_label : label_id -> (N,) 置信度
    thresholds_per_label : label_id -> 最优阈值 τ*

    Returns
    -------
    (label_ids, strengths)
        label_ids: 长度 K 的 label 列表
        strengths: (K, N) 归一化强度矩阵
    """
    label_ids = list(confidences_per_label.keys())
    n = len(confidences_per_label[label_ids[0]])
    k = len(label_ids)

    strengths = np.zeros((k, n), dtype=np.float64)

    for i, lid in enumerate(label_ids):
        conf = confidences_per_label[lid]
        tau = thresholds_per_label.get(lid, 0.5)
        pos_scale = max(1.0 - tau, 1e-10)
        neg_scale = max(tau, 1e-10)

        pos_mask = conf >= tau
        strengths[i] = np.where(
            pos_mask,
            (conf - tau) / pos_scale,
            -(tau - conf) / neg_scale,
        )

    return label_ids, strengths


def assign_labels(
    strengths: NDArray[np.floating],
    label_ids: list[int],
    candidate_shape_ids: NDArray[np.integer],
) -> list[dict[str, Any]]:
    """基于 softmax 分配 label 并计算熵不确定性。

    K >= 2 时：
    - 对每个 shape 跨 label 做 softmax 得到概率分布
    - argmax 确定分配的 label
    - 只保留至少有一个 label strength > 0 的 shape
    - 用归一化熵作为不确定性

    K == 1 时：
    - strength > 0 的 shape 分配给唯一的 label
    - confidence = clamp(strength, 0, 1)
    - entropy = 1 - confidence

    Parameters
    ----------
    strengths : (K, N) 归一化强度矩阵
    label_ids : 长度 K 的 label 列表
    candidate_shape_ids : (N,) 候选 shape_id 数组

    Returns
    -------
    list[{"shape_id": int, "label_id": int, "confidence": float, "entropy": float}]
    按 confidence 降序排列。
    """
    k, n = strengths.shape

    if k == 0 or n == 0:
        return []

    if k == 1:
        # 单 label：strength > 0 即分配
        s = strengths[0]
        mask = s > 0
        indices = np.where(mask)[0]
        confidence = np.clip(s[indices], 0.0, 1.0)
        entropy = 1.0 - confidence
        ordered = np.argsort(confidence)[::-1]

        results: list[dict[str, Any]] = []
        for order_idx in ordered:
            idx = int(indices[order_idx])
            results.append({
                'shape_id': int(candidate_shape_ids[idx]),
                'label_id': label_ids[0],
                'confidence': float(confidence[order_idx]),
                'entropy': float(entropy[order_idx]),
            })
        return results

    # K >= 2：softmax → argmax + 熵
    # 数值稳定的 softmax
    max_s = np.max(strengths, axis=0, keepdims=True)  # (1, N)
    exp_s = np.exp(strengths - max_s)  # (K, N)
    sum_exp = np.sum(exp_s, axis=0, keepdims=True)  # (1, N)
    probs = exp_s / sum_exp  # (K, N)

    # argmax 分配
    assigned_label_idx = np.argmax(probs, axis=0)  # (N,)
    assigned_confidence = np.max(probs, axis=0)  # (N,)

    # 归一化熵
    log_probs = np.log(probs + 1e-15)
    entropy = -np.sum(probs * log_probs, axis=0)  # (N,)
    max_entropy = np.log(k)
    norm_entropy = entropy / max_entropy  # (N,) 范围 [0, 1]

    # 过滤：至少有一个 label 的 strength > 0
    has_positive = np.any(strengths > 0, axis=0)  # (N,)

    valid_indices = np.where(has_positive)[0]
    if len(valid_indices) == 0:
        return []

    ordered = valid_indices[np.argsort(assigned_confidence[valid_indices])[::-1]]

    results = []
    for idx in ordered:
        results.append({
            'shape_id': int(candidate_shape_ids[idx]),
            'label_id': label_ids[int(assigned_label_idx[idx])],
            'confidence': float(assigned_confidence[idx]),
            'entropy': float(norm_entropy[idx]),
        })
    return results
