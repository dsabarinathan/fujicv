"""Multi-label classification metrics.

All metrics here take ``y_pred`` as per-label **probabilities** by default.
:class:`~fujicv.engine.trainer.Trainer` converts logits with a sigmoid before
calling them (they declare ``input_type = "probs"``), matching
:class:`~fujicv.inference.predictor.Predictor`, which thresholds sigmoid
probabilities. Pass ``from_logits=True`` when calling a thresholded metric
directly on raw logits.
"""

from __future__ import annotations

import numpy as np
from sklearn import metrics as sk

from fujicv.metrics.registry import register_metric


class _BaseMetric:
    input_type = "probs"

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise NotImplementedError


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


class _ThresholdedMetric(_BaseMetric):
    def __init__(self, threshold: float = 0.5, from_logits: bool = False) -> None:
        self.threshold = threshold
        self.from_logits = from_logits

    def _binarize(self, y_pred: np.ndarray) -> np.ndarray:
        y_pred = np.asarray(y_pred, dtype=np.float64)
        if self.from_logits:
            y_pred = _sigmoid(y_pred)
        return (y_pred >= self.threshold).astype(int)


@register_metric("SubsetAccuracy")
class SubsetAccuracy(_ThresholdedMetric):
    """Subset accuracy (exact match ratio).

    Args:
        threshold: Probability threshold for a positive label (default 0.5).
        from_logits: Apply a sigmoid to ``y_pred`` first (default ``False``).
    """

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(sk.accuracy_score(y_true, self._binarize(y_pred)))


@register_metric("HammingLoss")
class HammingLoss(_ThresholdedMetric):
    """Hamming loss — fraction of incorrectly predicted labels.

    Args:
        threshold: Probability threshold for a positive label (default 0.5).
        from_logits: Apply a sigmoid to ``y_pred`` first (default ``False``).
    """

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(sk.hamming_loss(y_true, self._binarize(y_pred)))


@register_metric("mAP")
class mAP(_BaseMetric):
    """Mean average precision across all labels (logits or probabilities)."""

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        try:
            return float(sk.average_precision_score(y_true, y_pred, average="macro"))
        except ValueError:
            return float("nan")


@register_metric("PerLabelAUROC")
class PerLabelAUROC(_BaseMetric):
    """Macro-averaged AUROC computed per label (logits or probabilities).

    Returns the mean AUROC across labels that have both positive and negative
    samples; labels with only one class present are skipped.
    """

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        n_labels = y_true.shape[1]
        aucs = []
        for i in range(n_labels):
            yt = y_true[:, i]
            yp = y_pred[:, i]
            if len(np.unique(yt)) < 2:
                continue
            try:
                aucs.append(sk.roc_auc_score(yt, yp))
            except ValueError:
                pass
        return float(np.mean(aucs)) if aucs else float("nan")
