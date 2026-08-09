import numpy as np

from trail.metrics import ImageScores, average_precision, dice, rank_auc, tune_threshold


def test_rank_metrics_perfect_ordering():
    labels = np.asarray([False, False, True, True])
    scores = np.asarray([0.0, 0.1, 0.8, 0.9])
    assert rank_auc(labels, scores) == 1.0
    assert average_precision(labels, scores) == 1.0


def test_threshold_selection_is_macro_image_dice():
    labels = np.asarray([False, True])
    images = [
        ImageScores("a", "a", "train", labels, np.asarray([0.1, 0.9])),
        ImageScores("b", "b", "train", labels, np.asarray([0.2, 0.8])),
    ]
    threshold, score = tune_threshold(images)
    assert score == 1.0
    assert dice(labels, images[0].scores, threshold) == 1.0
    assert dice(labels, images[1].scores, threshold) == 1.0
