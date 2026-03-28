"""F1-Score 阈值校准工具。

根据已标注样本的预测概率，基于 PR 曲线候选阈值选择使 F1-Score 最大化的最优阈值。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import precision_recall_curve

# 最小样本数：正负样本总和低于此值时不做校准
_MIN_CALIBRATION_SAMPLES = 10


def find_optimal_threshold(
    probabilities: NDArray[np.floating],
    labels: NDArray[np.integer],
    min_samples: int = _MIN_CALIBRATION_SAMPLES,
) -> float:
    """用 F1-Score 找最优分类阈值。

    Parameters
    ----------
    probabilities : (M,) 已标注样本的预测概率
    labels : (M,) 真实标签（1=正例, 0=负例）
    min_samples : 最小样本数，不足时返回默认阈值 0.5
    Returns
    -------
    最优阈值 τ*，范围 [0, 1]。
    """
    n = len(probabilities)
    if n < min_samples:
        return 0.5

    n_pos = int(np.sum(labels))
    n_neg = n - n_pos

    # 需要同时存在正例和负例
    if n_pos == 0 or n_neg == 0:
        return 0.5

    # 用 sklearn 一次性计算全部候选阈值的精确率/召回率，避免 Python 循环。
    precisions, recalls, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5

    denominator = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2.0 * precisions[:-1] * recalls[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )

    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])
