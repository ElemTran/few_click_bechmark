"""召回算法模块。

提供分层递进的召回引擎：
- scoring 层: 距离度量（cosine / weighted / mahalanobis）
- models 层: 预测模型（prototype / svm），统一输出概率
- engine: RecallEngine 协调模型选择和主动学习
"""

from algorithms.engine import PredictedLabel, RecallEngine

__all__ = ['PredictedLabel', 'RecallEngine']
