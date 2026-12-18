"""Training callbacks."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Metric-name fragments whose values improve as they decrease. Matched against
# underscore/dash/space-separated tokens (``val_mae``) and, for the longer
# words, as substrings (``val_hammingloss``).
_LOWER_IS_BETTER_TOKENS = frozenset(
    {"loss", "mae", "mse", "rmse", "msle", "rmsle", "mape", "smape", "nll",
     "ece", "mce", "brier", "error", "err", "hamming", "perplexity", "distance",
     "wer", "cer", "eer", "fpr", "fnr"}
)
_LOWER_IS_BETTER_SUBSTRINGS = ("loss", "error", "hamming", "brier", "perplexity")


def infer_metric_mode(name: str) -> str:
    """Return ``'min'`` if *name* looks like an error metric, else ``'max'``.

    Losses and error metrics (MAE, MSE, RMSE, MAPE, Hamming loss, ECE, Brier
    score, ...) decrease as the model improves; accuracy, F1, AUROC, mAP and
    R² increase. Pass ``monitor_mode`` explicitly for custom metric names this
    heuristic cannot classify.

    Example::

        >>> infer_metric_mode("val_rmse")
        'min'
        >>> infer_metric_mode("val_r2")
        'max'
    """
    lowered = name.lower()
    tokens = set(re.split(r"[_\-\s./]+", lowered))
    if tokens & _LOWER_IS_BETTER_TOKENS:
        return "min"
    if any(s in lowered for s in _LOWER_IS_BETTER_SUBSTRINGS):
        return "min"
    return "max"


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _validate_mode(mode: str) -> None:
    if mode not in ("min", "max"):
        raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")


class EarlyStopping:
    """Stop training when a monitored metric has stopped improving.

    Non-finite values (``NaN`` / ``inf``) never count as an improvement and
    never become the reference score; they do count toward *patience*.

    Args:
        patience: Number of epochs with no improvement before stopping.
        monitor: Metric name to monitor (e.g. ``'val_loss'``).
        mode: ``'min'`` (lower is better) or ``'max'`` (higher is better).
        min_delta: Minimum change to qualify as improvement (default 0.0).
    """

    def __init__(
        self,
        patience: int = 10,
        monitor: str = "val_loss",
        mode: str = "min",
        min_delta: float = 0.0,
    ) -> None:
        _validate_mode(mode)
        self.patience = patience
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self._counter = 0
        self._best: Optional[float] = None

    def step(self, metrics: Dict[str, float]) -> bool:
        """Check whether to stop training.

        Args:
            metrics: Dict of current epoch metrics.

        Returns:
            ``True`` if training should stop, ``False`` otherwise.
        """
        if self.monitor not in metrics:
            logger.warning("EarlyStopping: monitor key '%s' not in metrics.", self.monitor)
            return False

        current = metrics[self.monitor]

        if not _is_finite(current):
            logger.warning(
                "EarlyStopping: %s=%s is not finite; treating as no improvement.",
                self.monitor,
                current,
            )
            improved = False
        elif self._best is None:
            improved = True
        elif self.mode == "min":
            improved = current < self._best - self.min_delta
        else:
            improved = current > self._best + self.min_delta

        if improved:
            self._best = float(current)
            self._counter = 0
        else:
            self._counter += 1
            logger.info(
                "EarlyStopping counter: %d / %d (best %s=%s)",
                self._counter,
                self.patience,
                self.monitor,
                "n/a" if self._best is None else f"{self._best:.6f}",
            )

        return self._counter >= self.patience

    def reset(self) -> None:
        self._counter = 0
        self._best = None

    def state_dict(self) -> Dict[str, Any]:
        return {"best": self._best, "counter": self._counter}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self._best = state.get("best")
        self._counter = int(state.get("counter", 0))


class CheckpointCallback:
    """Save model checkpoints when a monitored metric improves.

    Non-finite values (``NaN`` / ``inf``) are never saved as the best score,
    so a diverged first epoch cannot block later finite results.

    Args:
        output_dir: Directory to write checkpoint files.
        monitor: Metric name to monitor.
        mode: ``'min'`` or ``'max'``.
        filename: Checkpoint filename template (default ``'best.pt'``).
    """

    def __init__(
        self,
        output_dir: str | Path,
        monitor: str = "val_loss",
        mode: str = "min",
        filename: str = "best.pt",
    ) -> None:
        _validate_mode(mode)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = monitor
        self.mode = mode
        self.filename = filename
        self._best: Optional[float] = None

    @property
    def best(self) -> Optional[float]:
        """Best monitored value seen so far (``None`` before the first save)."""
        return self._best

    def is_improvement(self, current: Any) -> bool:
        """Return ``True`` if *current* would replace the best score."""
        if not _is_finite(current):
            return False
        if self._best is None:
            return True
        if self.mode == "min":
            return bool(current < self._best)
        return bool(current > self._best)

    def step(
        self,
        metrics: Dict[str, float],
        model: nn.Module,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Conditionally save a checkpoint.

        Args:
            metrics: Current epoch metrics.
            model: Model to checkpoint.
            extra: Additional data to include in the checkpoint. Keys in
                *extra* override the defaults (including ``model_state_dict``).

        Returns:
            ``True`` if a checkpoint was saved.
        """
        if self.monitor not in metrics:
            return False

        current = metrics[self.monitor]
        if not _is_finite(current):
            logger.warning(
                "CheckpointCallback: %s=%s is not finite; not saving a checkpoint.",
                self.monitor,
                current,
            )
            return False

        if not self.is_improvement(current):
            return False

        self._best = float(current)
        payload: Dict[str, Any] = {
            "model_state_dict": model.state_dict(),
            self.monitor: current,
            "monitor": self.monitor,
            "monitor_mode": self.mode,
        }
        if extra:
            payload.update(extra)
        path = self.output_dir / self.filename
        torch.save(payload, path)
        logger.info("Checkpoint saved to %s (%s=%.6f)", path, self.monitor, current)
        return True

    def state_dict(self) -> Dict[str, Any]:
        return {"best": self._best, "monitor": self.monitor, "mode": self.mode}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        best = state.get("best")
        self._best = float(best) if best is not None and _is_finite(best) else None


class LRSchedulerCallback:
    """Advance a learning-rate scheduler once per epoch or once per optimizer step.

    Args:
        scheduler: A ``torch.optim.lr_scheduler`` instance.
        monitor: Metric to pass to ``ReduceLROnPlateau`` schedulers (optional).
        interval: ``'epoch'`` (default) steps after validation each epoch;
            ``'step'`` steps after every successful optimizer update (use this
            for ``OneCycleLR`` and warmup schedules defined in optimizer steps).
            ``ReduceLROnPlateau`` only supports ``'epoch'``.
    """

    def __init__(
        self,
        scheduler: Any,
        monitor: str = "val_loss",
        interval: str = "epoch",
    ) -> None:
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        if interval not in ("epoch", "step"):
            raise ValueError(f"interval must be 'epoch' or 'step', got {interval!r}")
        if interval == "step" and isinstance(scheduler, ReduceLROnPlateau):
            raise ValueError(
                "ReduceLROnPlateau depends on validation metrics and must use interval='epoch'."
            )
        self.scheduler = scheduler
        self.monitor = monitor
        self.interval = interval

    def step(self, metrics: Optional[Dict[str, float]] = None) -> None:
        """Step the scheduler.

        Args:
            metrics: Current epoch metrics (required for ``ReduceLROnPlateau``).
        """
        from torch.optim.lr_scheduler import ReduceLROnPlateau

        if isinstance(self.scheduler, ReduceLROnPlateau):
            if metrics and self.monitor in metrics:
                self.scheduler.step(metrics[self.monitor])
            else:
                logger.warning(
                    "LRSchedulerCallback: ReduceLROnPlateau requires monitor '%s' in metrics.",
                    self.monitor,
                )
        else:
            self.scheduler.step()

    def state_dict(self) -> Dict[str, Any]:
        return {"scheduler": self.scheduler.state_dict(), "interval": self.interval}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.scheduler.load_state_dict(state["scheduler"])
