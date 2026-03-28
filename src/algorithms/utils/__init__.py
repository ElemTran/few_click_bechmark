"""算法工具子包：数学、统计、聚类、阈值校准、跨 label 分配。"""

from algorithms.utils.assignment import assign_labels, compute_strengths
from algorithms.utils.clustering import maybe_split_clusters
from algorithms.utils.math import (
    compute_centroid,
    distances_to_scores,
    safe_normalize,
    weighted_distances,
)
from algorithms.utils.statistics import fisher_score
from algorithms.utils.threshold import find_optimal_threshold

__all__ = [
    'assign_labels',
    'compute_centroid',
    'compute_strengths',
    'distances_to_scores',
    'find_optimal_threshold',
    'fisher_score',
    'maybe_split_clusters',
    'safe_normalize',
    'weighted_distances',
]
