"""纯数学工具：归一化、质心、加权距离、距离转置信度。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def safe_normalize(
    vectors: NDArray[np.floating],
    axis: int = 1,
    eps: float = 1e-8,
) -> NDArray[np.floating]:
    """L2 归一化，零向量保持为零。

    Parameters
    ----------
    vectors : (N, D) 或 (D,)
    axis : 归一化维度
    eps : 防止除零的极小值

    Returns
    -------
    归一化后的向量，形状不变。
    """
    norms = np.linalg.norm(vectors, axis=axis, keepdims=True)
    return vectors / np.maximum(norms, eps)  # type: ignore[return-value]


def compute_centroid(vectors: NDArray[np.floating]) -> NDArray[np.floating]:
    """计算均值质心。

    Parameters
    ----------
    vectors : (n, D)

    Returns
    -------
    (D,) 质心向量。
    """
    return np.mean(vectors, axis=0)  # type: ignore[return-value]


def weighted_distances(
    candidates: NDArray[np.floating],
    center: NDArray[np.floating],
    weight_matrix: NDArray[np.floating],
) -> NDArray[np.floating]:
    """计算加权距离 d_W(x, μ)。

    支持两种 W 的形状：
    - (D,)   对角权重: d = sqrt(Σ w_i (x_i - μ_i)²)
    - (D, D) 完整矩阵: d = sqrt((x-μ)ᵀ W (x-μ))

    Parameters
    ----------
    candidates : (N, D)
    center : (D,)
    weight_matrix : (D,) 或 (D, D)

    Returns
    -------
    (N,) 距离数组。
    """
    diff = candidates - center  # (N, D)

    if weight_matrix.ndim == 1:
        # 对角权重：逐维加权平方和
        sq_dist = np.sum(diff ** 2 * weight_matrix, axis=1)
    else:
        # 完整矩阵：(x-μ)ᵀ W (x-μ)
        transformed = diff @ weight_matrix  # (N, D)
        sq_dist = np.sum(transformed * diff, axis=1)

    # 数值安全：裁剪负值（浮点误差可能产生极小负数）
    np.clip(sq_dist, 0.0, None, out=sq_dist)
    return np.sqrt(sq_dist)  # type: ignore[return-value]


def distances_to_scores(
    distances: NDArray[np.floating],
) -> NDArray[np.floating]:
    """将距离数组转换为 [0, 1] 范围的置信度。

    使用高斯核变换：score = exp(-d² / (2σ²))
    σ 自适应为距离的中位数（避免量纲敏感）。

    Parameters
    ----------
    distances : (N,) 非负距离

    Returns
    -------
    (N,) 置信度，范围 [0, 1]，距离越小分数越高。
    """
    if len(distances) == 0:
        return distances.copy()

    # 自适应尺度：中位数
    sigma = float(np.median(distances))
    if sigma < 1e-10:
        # 所有距离几乎为零 → 全部高置信
        return np.ones_like(distances)

    scores = np.exp(-(distances ** 2) / (2.0 * sigma ** 2))
    return scores  # type: ignore[return-value]
