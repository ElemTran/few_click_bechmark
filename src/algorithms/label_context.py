"""标签上下文：惰性提供 other_vectors。

LabelContext 封装单次 predict_label 调用所需的上下文数据，
按需惰性计算 other_vectors，避免对不需要负样本的度量做无效 concat。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class LabelContext:
    """单个 label 的预测上下文。

    持有对全量 label_matrices 的只读引用，
    按需惰性合并 other_vectors，结果缓存避免重复计算。

    Parameters
    ----------
    label_id : 当前 label 的 ID
    all_label_matrices : 全量 {label_id: (n, D)} 只读引用
    """

    __slots__ = (
        'label_id',
        'all_label_matrices',
        '_cache_other_labels',
        '_other_labels_computed',
        '_cache_other_with_excluded',
    )

    def __init__(
        self,
        label_id: int,
        all_label_matrices: dict[int, NDArray[np.floating]],
    ) -> None:
        self.label_id = label_id
        self.all_label_matrices = all_label_matrices
        # 惰性缓存：None 可能表示“未计算”或“计算后为空”，通过标志位区分
        self._cache_other_labels: NDArray[np.floating] | None = None
        self._other_labels_computed = False
        self._cache_other_with_excluded: dict[
            tuple[int, ...] | int, NDArray[np.floating] | None
        ] = {}

    def _get_base_other_labels(self) -> NDArray[np.floating] | None:
        """惰性合并其他标签的向量（内部方法，不可被子类覆盖）。

        首次调用时执行 concat，后续直接返回缓存。
        """
        if not self._other_labels_computed:
            others = [
                v for lid, v in self.all_label_matrices.items()
                if lid != self.label_id and len(v) > 0
            ]
            self._cache_other_labels = (
                np.concatenate(others, axis=0) if others else None
            )
            self._other_labels_computed = True

        return self._cache_other_labels

    def other_labels(self) -> NDArray[np.floating] | None:
        """获取其他标签的向量。

        Returns
        -------
        (n_other, D) 或 None（无其他标签）。
        """
        return self._get_base_other_labels()

    def other_labels_with_excluded_clusters(
        self,
        clusters: list[NDArray[np.floating]],
        excluded_indices: list[int],
    ) -> NDArray[np.floating] | None:
        """其他标签 + 指定排除簇，用于多原型场景的 Fisher Score。

        多原型时 WeightedEuclideanMetric 计算子簇 A_i 的 Fisher Score：
        负样本 = 其他标签 + 同 label 的其他子簇 A_j (j≠i)

        Parameters
        ----------
        clusters : 当前 label 的全部子簇
        excluded_indices : 需要追加为负样本的簇索引列表（通常是同 label 的其他子簇）

        Returns
        -------
        (n_other, D) 或 None（无任何负样本）。
        """
        cache_key = tuple(excluded_indices) if excluded_indices else -1
        if cache_key not in self._cache_other_with_excluded:
            # 调用私有方法避免子类覆盖 other_labels() 导致无限递归
            base = self._get_base_other_labels()
            parts: list[NDArray[np.floating]] = []
            if base is not None:
                parts.append(base)
            for idx in excluded_indices:
                cluster = clusters[idx]
                if len(cluster) > 0:
                    parts.append(cluster)

            self._cache_other_with_excluded[cache_key] = (
                np.concatenate(parts, axis=0) if parts else None
            )

        return self._cache_other_with_excluded[cache_key]
