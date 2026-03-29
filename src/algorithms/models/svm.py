"""SVM 预测模型（框架）。

使用 sklearn.svm.SVC 训练二分类器，输出属于目标 label 的概率。
负样本通过 LabelContext 按需惰性获取。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from sklearn.svm import SVC

from algorithms.models.base import PredictionModel, PredictionResult

if TYPE_CHECKING:
    from algorithms.label_context import LabelContext


class SVMModel(PredictionModel):
    """SVM 预测模型。

    对单个 label 训练 Binary SVC：
      正样本 = 当前 label 的标注向量
      负样本 = context.other_labels()（其他 label 的标注向量）

    使用 RBF 核 + probability=True 输出概率。
    后续可扩展为马氏核（自定义 kernel='precomputed'）。
    """

    @staticmethod
    def min_samples() -> int:
        # 正样本 ≥ 5，且需要负样本
        return 5

    @staticmethod
    def name() -> str:
        return 'svm'

    def __init__(self, kernel: str = 'rbf', C: float = 1.0, gamma: str | float = 'scale') -> None:
        # 当前 label 生命周期内缓存训练模型，供校准阶段复用。
        self._clf: SVC | None = None
        self.kernel = kernel
        self.C = C
        self.gamma = gamma

    def predict_label(
        self,
        label_vectors: NDArray[np.floating],
        candidate_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> PredictionResult:
        """训练 SVM 并预测。

        Parameters
        ----------
        label_vectors : (n_pos, D) 正样本
        candidate_vectors : (N, D) 候选
        context : 标签上下文，通过 other_labels() 惰性获取负样本
        """
        other_vectors = context.other_labels() if context is not None else None
        # 每次新预测先清空，避免异常流程下复用旧模型。
        self._clf = None

        # 无负样本时回退：返回均匀概率
        if other_vectors is None or len(other_vectors) == 0:
            uniform = np.full(len(candidate_vectors), 0.5, dtype=np.float64)
            return PredictionResult(
                probabilities=uniform,
                metadata={'metric': 'svm', 'reason': '无负样本，回退为均匀概率'},
            )

        # 构建训练数据
        x_train = np.concatenate([label_vectors, other_vectors], axis=0)
        y_train = np.concatenate([
            np.ones(len(label_vectors), dtype=np.int32),
            np.zeros(len(other_vectors), dtype=np.int32),
        ])

        # TODO: 当单 label 样本规模增大到千级以上时，评估改为
        # decision_function + 轻量 sigmoid 映射，避免 probability=True 的额外开销。
        # 训练 SVM
        clf = SVC(
            kernel=self.kernel,
            C=self.C,
            gamma=self.gamma,
            probability=True,
            random_state=42,
        )
        clf.fit(x_train, y_train)
        self._clf = clf

        # 通过 clf.classes_ 定位正类索引，避免硬编码
        pos_idx = int(np.where(clf.classes_ == 1)[0][0])
        positive_proba = clf.predict_proba(candidate_vectors)[:, pos_idx].astype(
            np.float64,
        )

        return PredictionResult(
            probabilities=positive_proba,
            metadata={
                'metric': 'svm',
                'n_support': int(np.sum(clf.n_support_)),
                'n_positive': len(label_vectors),
                'n_negative': len(other_vectors),
            },
        )

    def predict_for_calibration(
        self,
        label_vectors: NDArray[np.floating],
        calibration_vectors: NDArray[np.floating],
        context: LabelContext | None = None,
    ) -> PredictionResult:
        """阈值校准预测：优先复用首次预测阶段的训练模型。"""
        if self._clf is not None:
            probabilities = self._clf.predict_proba(calibration_vectors)[:, 1]
            return PredictionResult(
                probabilities=probabilities.astype(np.float64),
                metadata={'metric': 'svm', 'reused_model': True},
            )

        return self.predict_label(
            label_vectors=label_vectors,
            candidate_vectors=calibration_vectors,
            context=context,
        )
