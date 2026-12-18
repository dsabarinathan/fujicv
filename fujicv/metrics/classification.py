"""Classification metrics."""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn import metrics as sk

from fujicv.metrics.registry import register_metric


class _BaseMetric:
    """Callable base class for metrics.

    ``input_type`` tells :class:`~fujicv.engine.trainer.Trainer` what to pass as
    ``y_pred``: ``"logits"`` (raw model outputs) or ``"probs"`` (softmax /
    sigmoid probabilities, converted once by the trainer).
    """

    input_type = "logits"

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise NotImplementedError


@register_metric("Accuracy")
class Accuracy(_BaseMetric):
    """Top-1 accuracy."""

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.accuracy_score(y_true, y_pred))


@register_metric("BalancedAccuracy")
class BalancedAccuracy(_BaseMetric):
    """Balanced accuracy (macro-averaged recall)."""

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.balanced_accuracy_score(y_true, y_pred))


@register_metric("Precision")
class Precision(_BaseMetric):
    """Macro-averaged precision.

    Args:
        average: Averaging strategy (default ``'macro'``).
    """

    def __init__(self, average: str = "macro") -> None:
        self.average = average

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.precision_score(y_true, y_pred, average=self.average, zero_division=0))


@register_metric("Recall")
class Recall(_BaseMetric):
    """Macro-averaged recall.

    Args:
        average: Averaging strategy (default ``'macro'``).
    """

    def __init__(self, average: str = "macro") -> None:
        self.average = average

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.recall_score(y_true, y_pred, average=self.average, zero_division=0))


@register_metric("F1")
class F1(_BaseMetric):
    """Macro-averaged F1 score.

    Args:
        average: Averaging strategy (default ``'macro'``).
    """

    def __init__(self, average: str = "macro") -> None:
        self.average = average

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.f1_score(y_true, y_pred, average=self.average, zero_division=0))


@register_metric("TopKAccuracy")
class TopKAccuracy(_BaseMetric):
    """Top-K accuracy.

    Args:
        k: Number of top predictions to consider (default 5).
    """

    def __init__(self, k: int = 5) -> None:
        self.k = k

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim != 2:
            raise ValueError("TopKAccuracy requires probability/logit array of shape (N, C)")
        n = len(y_true)
        top_k_indices = np.argsort(y_pred, axis=1)[:, -self.k :]
        correct = sum(y_true[i] in top_k_indices[i] for i in range(n))
        return float(correct) / n


@register_metric("CohenKappa")
class CohenKappa(_BaseMetric):
    """Cohen's kappa coefficient.

    Args:
        weights: ``None``, ``'linear'``, or ``'quadratic'`` (default ``None``).
    """

    def __init__(self, weights: Optional[str] = None) -> None:
        self.weights = weights

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.cohen_kappa_score(y_true, y_pred, weights=self.weights))


@register_metric("MCC")
class MCC(_BaseMetric):
    """Matthews Correlation Coefficient."""

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if y_pred.ndim == 2:
            y_pred = y_pred.argmax(axis=1)
        return float(sk.matthews_corrcoef(y_true, y_pred))


def _looks_like_probabilities(y: np.ndarray, atol: float = 1e-3) -> bool:
    """True if every row of a 2-D array is a probability distribution."""
    if y.ndim != 2 or y.size == 0:
        return False
    if np.nanmin(y) < -atol or np.nanmax(y) > 1.0 + atol:
        return False
    return bool(np.allclose(y.sum(axis=1), 1.0, atol=atol))


def _softmax(y: np.ndarray) -> np.ndarray:
    shifted = y - y.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return np.asarray(e / e.sum(axis=1, keepdims=True))


@register_metric("AUROC")
class AUROC(_BaseMetric):
    """Area under the ROC curve.

    ``y_pred`` may be logits or probabilities of shape ``(N, C)``, or a 1-D
    array of positive-class scores for binary problems.

    * Two columns: the positive-class softmax probability is used, which ranks
      samples by the logit *difference* (using column 1 alone is wrong for
      logits).
    * More than two columns: logits are converted to softmax probabilities, as
      the one-vs-rest score must be comparable across samples.
    * Classes absent from ``y_true`` are skipped in one-vs-rest averaging (a
      one-vs-rest AUROC is undefined for them); ``NaN`` is returned only when
      no class has both positive and negative samples.

    Args:
        multi_class: Strategy for multi-class — ``'ovr'`` (default) or ``'ovo'``.
        average: Averaging strategy, ``'macro'`` (default) or ``'weighted'``.
        from_logits: ``True`` to always apply softmax, ``False`` if ``y_pred``
            already holds probabilities, ``None`` (default) to detect it: rows
            in ``[0, 1]`` that sum to 1 are treated as probabilities.
    """

    input_type = "probs"

    def __init__(
        self,
        multi_class: str = "ovr",
        average: str = "macro",
        from_logits: Optional[bool] = None,
    ) -> None:
        if multi_class not in ("ovr", "ovo"):
            raise ValueError(f"multi_class must be 'ovr' or 'ovo', got {multi_class!r}")
        self.multi_class = multi_class
        self.average = average
        self.from_logits = from_logits

    def _to_probs(self, y_pred: np.ndarray) -> np.ndarray:
        from_logits = self.from_logits
        if from_logits is None:
            from_logits = not _looks_like_probabilities(y_pred)
        return _softmax(y_pred) if from_logits else y_pred

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred, dtype=np.float64)

        if y_pred.ndim == 1 or (y_pred.ndim == 2 and y_pred.shape[1] == 1):
            scores = y_pred.ravel()  # any monotone transform gives the same AUROC
            return self._binary(y_true, scores)

        probs = self._to_probs(y_pred)
        n_classes = probs.shape[1]
        if n_classes == 2:
            return self._binary(y_true, probs[:, 1])

        if self.multi_class == "ovo":
            try:
                return float(
                    sk.roc_auc_score(
                        y_true, probs, multi_class="ovo", average=self.average,
                        labels=np.arange(n_classes),
                    )
                )
            except ValueError:
                return float("nan")

        aucs, weights = [], []
        for c in range(n_classes):
            positives = y_true == c
            n_pos = int(positives.sum())
            if n_pos == 0 or n_pos == len(y_true):
                continue
            aucs.append(sk.roc_auc_score(positives.astype(int), probs[:, c]))
            weights.append(n_pos)
        if not aucs:
            return float("nan")
        if self.average == "weighted":
            return float(np.average(aucs, weights=weights))
        return float(np.mean(aucs))

    @staticmethod
    def _binary(y_true: np.ndarray, scores: np.ndarray) -> float:
        if len(np.unique(y_true)) < 2:
            return float("nan")
        try:
            return float(sk.roc_auc_score(y_true, scores))
        except ValueError:
            return float("nan")
