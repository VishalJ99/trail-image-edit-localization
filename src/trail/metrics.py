"""Evaluation metrics and deterministic threshold selection for patch maps."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np


def rank_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        stop = start + 1
        while stop < len(scores) and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    numerator = ranks[labels].sum() - positives * (positives + 1) / 2
    return float(numerator / (positives * negatives))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    positives = int(labels.sum())
    if positives == 0:
        return math.nan
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]
    sorted_scores = scores[order]
    cumulative_true = np.cumsum(sorted_labels)
    cumulative_total = np.arange(1, len(labels) + 1)
    last_in_tie = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    recall = cumulative_true[last_in_tie] / positives
    precision = cumulative_true[last_in_tie] / cumulative_total[last_in_tie]
    previous = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - previous) * precision))


def dice(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    truth = np.asarray(labels, dtype=bool)
    prediction = np.asarray(scores) >= threshold
    denominator = int(truth.sum() + prediction.sum())
    return float(2 * np.count_nonzero(truth & prediction) / denominator) if denominator else 1.0


def iou(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    truth = np.asarray(labels, dtype=bool)
    prediction = np.asarray(scores) >= threshold
    union = int(np.count_nonzero(truth | prediction))
    return float(np.count_nonzero(truth & prediction) / union) if union else 1.0


def oracle_dice(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    values = np.asarray(scores, dtype=np.float64)
    thresholds = np.r_[
        np.nextafter(values.max(), math.inf),
        np.unique(values)[::-1],
        np.nextafter(values.min(), -math.inf),
    ]
    curve = np.asarray([dice(labels, values, threshold) for threshold in thresholds])
    index = int(np.flatnonzero(np.isclose(curve, curve.max(), atol=1e-12, rtol=0))[0])
    return float(curve[index]), float(thresholds[index])


@dataclass(frozen=True)
class ImageScores:
    sample_id: str
    source_id: str
    split: str
    labels: np.ndarray
    scores: np.ndarray


def threshold_candidates(images: Sequence[ImageScores], maximum: int = 257) -> np.ndarray:
    values = np.concatenate([image.scores for image in images])
    values = values[np.isfinite(values)]
    if not len(values):
        return np.asarray([], dtype=np.float64)
    unique = np.unique(values)
    if len(unique) > maximum - 2:
        unique = np.unique(np.quantile(values, np.linspace(0, 1, maximum - 2)))
    return np.r_[
        np.nextafter(values.max(), math.inf),
        unique[::-1],
        np.nextafter(values.min(), -math.inf),
    ]


def tune_threshold(images: Sequence[ImageScores]) -> tuple[float, float]:
    """Maximize macro image Dice; ties choose the most conservative threshold."""
    if not images:
        return math.nan, math.nan
    thresholds = threshold_candidates(images)
    curves = []
    for image in images:
        scores = np.asarray(image.scores, dtype=np.float64)
        labels = np.asarray(image.labels, dtype=bool)
        order = np.argsort(scores, kind="mergesort")
        sorted_scores = scores[order]
        cumulative_true = np.r_[0, np.cumsum(labels[order], dtype=np.int64)]
        first_predicted = np.searchsorted(sorted_scores, thresholds, side="left")
        predicted_count = len(scores) - first_predicted
        true_positive = int(labels.sum()) - cumulative_true[first_predicted]
        denominator = predicted_count + int(labels.sum())
        curves.append(
            np.divide(
                2.0 * true_positive,
                denominator,
                out=np.ones_like(thresholds),
                where=denominator != 0,
            )
        )
    mean_curve = np.mean(np.stack(curves), axis=0)
    best = float(mean_curve.max())
    index = int(np.flatnonzero(np.isclose(mean_curve, best, atol=1e-12, rtol=0))[0])
    return float(thresholds[index]), best


def safe_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if array.size else math.nan


def bootstrap_mean(
    values: np.ndarray,
    *,
    draws: int = 10_000,
    seed: int = 20260804,
) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = array[rng.integers(0, len(array), (draws, len(array)))].mean(axis=1)
    return float(array.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
