"""统计量工具：Fisher Score 维度权重。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def fisher_score(
    label_vectors: NDArray[np.floating],
    other_vectors: NDArray[np.floating] | None = None,
    eps: float = 1e-8,
) -> NDArray[np.floating]:
    """计算每个维度的 Fisher Score 权重。

    有负样本时：
        w_i = (μ_pos_i - μ_neg_i)² / (σ²_pos_i + σ²_neg_i + eps)
    无负样本时：
        w_i = 1 / (σ²_i + eps)  （方差倒数，方差小的维度更紧凑→权重更高）

    Parameters
    ----------
    label_vectors : (n_pos, D) 正样本向量
    other_vectors : (n_neg, D) 负样本向量，可选
    eps : 防除零

    Returns
    -------
    (D,) 权重向量，已归一化使 sum(w) = D。
    """
    d = label_vectors.shape[1]

    if other_vectors is not None and len(other_vectors) > 0:
        mu_pos = np.mean(label_vectors, axis=0)
        mu_neg = np.mean(other_vectors, axis=0)
        var_pos = np.var(label_vectors, axis=0, ddof=0)
        var_neg = np.var(other_vectors, axis=0, ddof=0)
        weights = (mu_pos - mu_neg) ** 2 / (var_pos + var_neg + eps)
    else:
        # 无负样本：方差倒数作为权重
        var_pos = np.var(label_vectors, axis=0, ddof=0)
        weights = 1.0 / (var_pos + eps)

    # 归一化使 sum(w) = D
    total = np.sum(weights)
    if total > eps:
        weights = weights * (d / total)
    else:
        weights = np.ones(d, dtype=label_vectors.dtype)

    return weights  # type: ignore[return-value]
