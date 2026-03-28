"""距离度量子包。"""

from algorithms.scoring.cosine import CosineMetric
from algorithms.scoring.mahalanobis import MahalanobisMetric
from algorithms.scoring.weighted import WeightedEuclideanMetric

__all__ = [
    'CosineMetric',
    'MahalanobisMetric',
    'WeightedEuclideanMetric',
]
