"""Metrics for Audio Deepfake Detection.
Includes Equal Error Rate (EER) and DET curve calculation.
"""

from typing import Tuple, Dict, Any
import numpy as np


def compute_det_curve(
    target_scores: np.ndarray, nontarget_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Detection Error Trade-off (DET) curve.

    Args:
        target_scores: Scores for bonafide / real audio samples (class 1).
        nontarget_scores: Scores for spoof / fake audio samples (class 0).

    Returns:
        frr: False rejection rates (missed bonafide).
        far: False acceptance rates (spoof misclassified as bonafide).
        thresholds: Candidate decision thresholds.
    """
    target_scores = np.asarray(target_scores, dtype=np.float64)
    nontarget_scores = np.asarray(nontarget_scores, dtype=np.float64)

    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate(
        (np.ones(target_scores.size), np.zeros(nontarget_scores.size))
    )

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (
        np.arange(1, n_scores + 1) - tar_trial_sums
    )

    frr = np.concatenate((np.atleast_1d(0.0), tar_trial_sums / target_scores.size))
    far = np.concatenate(
        (np.atleast_1d(1.0), nontarget_trial_sums / nontarget_scores.size)
    )
    thresholds = np.concatenate(
        (np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices])
    )

    return frr, far, thresholds


def compute_eer(
    target_scores: np.ndarray, nontarget_scores: np.ndarray
) -> Tuple[float, float]:
    """Calculate Equal Error Rate (EER) and operating threshold.

    Args:
        target_scores: Bonafide scores.
        nontarget_scores: Spoof scores.

    Returns:
        eer: Equal Error Rate in percentage (e.g. 1.23 means 1.23%).
        threshold: Score threshold corresponding to the EER point.
    """
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)
    eer = float(np.mean((frr[min_index], far[min_index]))) * 100.0
    threshold = float(thresholds[min_index])
    return eer, threshold


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray = None
) -> Dict[str, Any]:
    """Compute standard classification metrics.

    Args:
        y_true: Ground truth binary labels (1: bonafide, 0: spoof).
        y_pred: Predicted binary labels (1: bonafide, 0: spoof).
        scores: Optional continuous bonafide scores for EER computation.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))  # Spoof marked as real
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))  # Real marked as spoof

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Bona fide false positive rate (Real classified as fake - important for H1 diagnostic in your proposal!)
    bona_fide_frr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    # Spoof evasion rate (Fake classified as real - important for H2 diagnostic in your proposal!)
    spoof_far = fp / (tn + fp) if (tn + fp) > 0 else 0.0

    res = {
        "accuracy": accuracy * 100.0,
        "precision": precision * 100.0,
        "recall": recall * 100.0,
        "f1": f1 * 100.0,
        "bona_fide_false_alarm_rate": bona_fide_frr * 100.0,
        "spoof_evasion_rate": spoof_far * 100.0,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }

    if scores is not None and len(np.unique(y_true)) == 2:
        bonafide_scores = scores[y_true == 1]
        spoof_scores = scores[y_true == 0]
        eer, thresh = compute_eer(bonafide_scores, spoof_scores)
        res["eer"] = eer
        res["eer_threshold"] = thresh

    return res
