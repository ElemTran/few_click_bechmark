"""召回引擎。

RecallEngine 协调预测模型和主动学习：
- 根据样本量和数据条件选择最优 PredictionModel
- 对所有 label 执行预测
- 生成主动学习推荐
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from algorithms.active_learning import select_recommendations
from algorithms.label_context import LabelContext
from algorithms.models.base import PredictionModel, PredictionResult
from algorithms.models.prototype import PrototypeModel
from algorithms.models.svm import SVMModel
from algorithms.utils.assignment import assign_labels, compute_strengths
from algorithms.utils.threshold import find_optimal_threshold


@dataclass(frozen=True)
class PredictedLabel:
    """单个 label 的预测输出。

    Attributes
    ----------
    probabilities : (N,) 完整概率数组，与 candidate 一一对齐
    sorted_indices : 按 confidence 降序的候选索引
    threshold : F1 最优阈值（样本不足时为 0.5）
    model_name : 使用的模型名称
    """

    probabilities: NDArray[np.floating]
    sorted_indices: NDArray[np.intp]
    threshold: float
    model_name: str


@dataclass
class RecallEngine:
    """召回引擎：选择模型、管理多 label 预测、驱动主动学习。

    构造时注入候选集，内部方法共享引用。

    Parameters
    ----------
    candidate_vectors : (N, D) 候选特征向量
    candidate_shape_ids : (N,) 候选 shape_id 数组
    """

    candidate_vectors: NDArray[np.floating]
    candidate_shape_ids: NDArray[np.integer]
    cluster_max_k: int = 3
    cluster_min_silhouette: float = 0.3
    cluster_min_size: int = 5
    threshold_min_calibration_samples: int = 10
    active_learning_pool_factor: int = 2
    model_override: PredictionModel | None = None

    def select_model(
        self,
        n: int,
        has_other: bool,
    ) -> PredictionModel | None:
        """根据样本数和数据条件选择模型。

        Parameters
        ----------
        n : 当前 label 的样本数
        has_other : 是否有其他 label 的负样本
        """
        if self.model_override is not None:
            return self.model_override

        # SVM 需要负样本
        if has_other and n >= SVMModel.min_samples():
            return SVMModel()
        # 原型网络兜底
        if n >= PrototypeModel.min_samples():
            return PrototypeModel(
                cluster_max_k=self.cluster_max_k,
                cluster_min_silhouette=self.cluster_min_silhouette,
                cluster_min_size=self.cluster_min_size,
            )
        return None

    def predict(
        self,
        label_matrices: dict[int, NDArray[np.floating]],
    ) -> dict[int, PredictedLabel]:
        """对所有 label 执行预测。

        Returns
        -------
        dict[label_id, PredictedLabel]
        """
        predictions: dict[int, PredictedLabel] = {}

        has_multiple_labels = len(label_matrices) > 1

        for lid, label_vecs in label_matrices.items():
            n = len(label_vecs)

            model = self.select_model(n, has_other=has_multiple_labels)
            if model is None:
                empty_probs = np.zeros(
                    len(self.candidate_vectors), dtype=np.float64,
                )
                predictions[lid] = PredictedLabel(
                    probabilities=empty_probs,
                    sorted_indices=np.array([], dtype=np.intp),
                    threshold=0.5,
                    model_name='none',
                )
                continue

            context = LabelContext(
                label_id=lid,
                all_label_matrices=label_matrices,
            )

            result: PredictionResult = model.predict_label(
                label_vectors=label_vecs,
                candidate_vectors=self.candidate_vectors,
                context=context,
            )

            # 排序索引（降序）
            sorted_idx = np.argsort(result.probabilities)[::-1]

            # F1 阈值校准：用已标注样本的预测概率
            threshold = self._calibrate_threshold(
                model=model,
                label_vecs=label_vecs,
                context=context,
            )

            predictions[lid] = PredictedLabel(
                probabilities=result.probabilities,
                sorted_indices=sorted_idx,
                threshold=threshold,
                model_name=model.name(),
            )

        return predictions

    def _calibrate_threshold(
        self,
        model: PredictionModel,
        label_vecs: NDArray[np.floating],
        context: LabelContext,
    ) -> float:
        """用已标注样本的预测概率做 F1 阈值校准。

        将正样本和负样本合并后送入模型预测，
        然后用 find_optimal_threshold 找最优 F1 阈值。
        """
        other_vecs = context.other_labels()

        # 负样本不足时无法校准
        if other_vecs is None or len(other_vecs) == 0:
            return 0.5

        # 合并正负样本作为 "候选"，让模型对它们预测
        calibration_vectors = np.concatenate(
            [label_vecs, other_vecs], axis=0,
        )
        calibration_labels = np.concatenate([
            np.ones(len(label_vecs), dtype=np.int32),
            np.zeros(len(other_vecs), dtype=np.int32),
        ])

        calibration_result = model.predict_for_calibration(
            label_vectors=label_vecs,
            calibration_vectors=calibration_vectors,
            context=context,
        )

        return find_optimal_threshold(
            probabilities=calibration_result.probabilities,
            labels=calibration_labels,
            min_samples=self.threshold_min_calibration_samples,
        )

    def assign(
        self,
        predictions: dict[int, PredictedLabel],
    ) -> list[dict[str, Any]]:
        """基于 softmax 统一分配 label，消除跨 label 冲突。

        流程：compute_strengths → assign_labels（softmax + argmax + 熵）

        Parameters
        ----------
        predictions : predict() 的输出

        Returns
        -------
        list[{"shape_id": int, "label_id": int, "confidence": float, "entropy": float}]
        按 confidence 降序排列。
        """
        if not predictions:
            return []

        confidences = {lid: pl.probabilities for lid, pl in predictions.items()}
        thresholds = {lid: pl.threshold for lid, pl in predictions.items()}

        label_ids, strengths = compute_strengths(confidences, thresholds)

        return assign_labels(
            strengths=strengths,
            label_ids=label_ids,
            candidate_shape_ids=self.candidate_shape_ids,
        )

    def recommend(
        self,
        probabilities: dict[int, NDArray[np.floating]],
        budget: int = 20,
        thresholds: dict[int, float] | None = None,
        pool_factor: int | None = None,
    ) -> list[dict[str, Any]]:
        """基于预测概率生成主动学习推荐。

        Parameters
        ----------
        probabilities : label_id -> (N,) 概率数组
        budget : 推荐数量上限
        thresholds : label_id -> 最优阈值 τ*，可选

        Returns
        -------
        list[{"shape_id": int, "uncertainty": float}]
        """
        if not probabilities:
            return []

        effective_pool_factor = (
            self.active_learning_pool_factor
            if pool_factor is None
            else pool_factor
        )

        return select_recommendations(
            candidate_vectors=self.candidate_vectors,
            candidate_shape_ids=self.candidate_shape_ids,
            confidences_per_label=probabilities,
            budget=budget,
            thresholds_per_label=thresholds,
            pool_factor=effective_pool_factor,
        )
