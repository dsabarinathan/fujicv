"""Core training loop."""

from __future__ import annotations

import csv
import json
import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple

if TYPE_CHECKING:
    from fujicv.engine.base_logger import BaseLogger
    from fujicv.engine.tensorboard_logger import TensorBoardLogger

import numpy as np
import torch
import torch.nn as nn

try:
    from torch.amp import GradScaler  # PyTorch >= 2.1
    from torch.amp import autocast as _amp_autocast

    def autocast(enabled: bool = True):  # type: ignore[misc]
        return _amp_autocast("cuda", enabled=enabled)
except ImportError:
    from torch.cuda.amp import GradScaler, autocast  # type: ignore[assignment]  # PyTorch 2.0.x
from torch.utils.data import DataLoader, Sampler

from fujicv.engine.callbacks import (
    CheckpointCallback,
    EarlyStopping,
    LRSchedulerCallback,
    infer_metric_mode,
)
from fujicv.engine.logger import WandbLogger
from fujicv.utils.seed import get_device

logger = logging.getLogger(__name__)

_CLASSIFICATION_TASKS = ("classification", "multiclass")


@dataclass
class History:
    """Container for per-epoch training history.

    Attributes:
        metrics: Dict mapping metric name → list of per-epoch values.
    """

    metrics: Dict[str, List[float]] = field(default_factory=dict)

    def update(self, epoch_metrics: Dict[str, float]) -> None:
        for k, v in epoch_metrics.items():
            self.metrics.setdefault(k, []).append(v)

    def to_csv(self, path: str | Path) -> None:
        path = Path(path)
        if not self.metrics:
            return
        keys = list(self.metrics.keys())
        rows = zip(*[self.metrics[k] for k in keys])
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["epoch"] + keys)
            writer.writeheader()
            for i, row in enumerate(rows):
                writer.writerow({"epoch": i, **dict(zip(keys, row))})

    def to_json(self, path: str | Path) -> None:
        """Write the full metric history as JSON (crash-resilient snapshot)."""
        path = Path(path)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.metrics, fh, indent=2)


class UnpaddedDistributedSampler(Sampler):
    """Shard a dataset across ranks *without* padding or duplicating samples.

    ``torch.utils.data.DistributedSampler`` pads the index list so every rank
    gets the same number of samples, which double-counts some samples when
    evaluation results are gathered. This sampler gives rank ``r`` the indices
    ``r, r + world_size, r + 2 * world_size, ...`` so the shards are disjoint
    and their union is exactly the dataset. Ranks may hold different sample
    counts; use it only for evaluation (no gradient synchronisation).

    Args:
        dataset: Dataset to shard (only ``len(dataset)`` is used).
        num_replicas: World size (default: from ``torch.distributed``).
        rank: This process's rank (default: from ``torch.distributed``).
    """

    def __init__(
        self,
        dataset: Any,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
    ) -> None:
        if num_replicas is None:
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            rank = torch.distributed.get_rank()
        if not 0 <= rank < num_replicas:
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank

    def __iter__(self) -> Iterator[int]:
        return iter(range(self.rank, len(self.dataset), self.num_replicas))

    def __len__(self) -> int:
        n = len(self.dataset)
        return max(0, (n - self.rank + self.num_replicas - 1) // self.num_replicas)

    def set_epoch(self, epoch: int) -> None:  # API parity with DistributedSampler
        pass


def _logits_to_probs(preds: np.ndarray, task: str) -> np.ndarray:
    """Convert model outputs to the probability space used by *task*."""
    if task == "multilabel":
        return np.asarray(1.0 / (1.0 + np.exp(-preds)))
    if task in _CLASSIFICATION_TASKS and preds.ndim == 2:
        shifted = preds - preds.max(axis=1, keepdims=True)
        e = np.exp(shifted)
        return np.asarray(e / e.sum(axis=1, keepdims=True))
    return preds


def _check_loader_not_empty(split: str, loader: Any) -> None:
    """Raise a descriptive error if *loader* yields no batches."""
    try:
        n_batches = len(loader)
    except TypeError:
        return  # iterable-style loader: length unknown until iterated
    if n_batches > 0:
        return
    dataset = getattr(loader, "dataset", None)
    try:
        n_samples: Any = len(dataset) if dataset is not None else "unknown"
    except TypeError:
        n_samples = "unknown"
    batch_size = getattr(loader, "batch_size", None)
    drop_last = getattr(loader, "drop_last", False)
    if n_samples == 0:
        cause = (
            "the dataset is empty (for CSVImageDataset, check that image_dir is "
            "correct; rows whose image file is missing are skipped)"
        )
    elif drop_last and isinstance(n_samples, int) and batch_size and n_samples < batch_size:
        cause = (
            f"drop_last=True discards the only, incomplete batch "
            f"({n_samples} samples < batch_size={batch_size})"
        )
    else:
        cause = "the sampler or batch sampler produced no batches"
    raise ValueError(
        f"The {split} DataLoader is empty: {cause}. "
        f"dataset size={n_samples}, batch_size={batch_size}, drop_last={drop_last}."
    )


def _resolve_scheduler_interval(scheduler: Any, explicit: Optional[str]) -> str:
    if explicit is not None:
        return explicit
    tagged = getattr(scheduler, "_fujicv_interval", None)
    if tagged in ("epoch", "step"):
        return str(tagged)
    from torch.optim.lr_scheduler import OneCycleLR

    if isinstance(scheduler, OneCycleLR):
        return "step"  # total_steps is defined in optimizer updates by design
    return "epoch"


class Trainer:
    """Full training loop with mixed precision, checkpointing, and callbacks.

    Args:
        model: The ``nn.Module`` to train.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        loss_fn: Loss ``nn.Module``. It is moved to the training device, so
            class-weight buffers created on the CPU work with CUDA targets.
        metrics: Dict of metric name → callable ``(y_true, y_pred) → float``.
            ``y_pred`` is the model's **logits** (numpy arrays), unless the
            metric declares ``input_type = "probs"`` (all built-in metrics that
            need probabilities do); those receive softmax probabilities for
            classification and sigmoid probabilities for multilabel tasks.
            For classification with soft targets (Mixup / CutMix), metrics
            receive ``argmax`` hard labels in place of the soft target matrix.
        optimizer: PyTorch optimiser.
        scheduler: (optional) LR scheduler or ``LRSchedulerCallback``.
        device: Target device (default ``'cuda'`` if available else ``'cpu'``).
        epochs: Number of training epochs.
        task: Task type — ``'classification'``, ``'regression'``, ``'multilabel'``,
            or ``'multiclass'``.
        output_dir: Directory for checkpoints and history CSV.
        wandb_logger: (optional) ``WandbLogger`` instance.
        mixed_precision: Enable automatic mixed precision (default ``True``).
        grad_clip: Gradient clipping max norm (default 1.0, ``None`` to disable).
        monitor_metric: Metric to monitor for checkpointing / early stopping
            (default ``'val_loss'``).
        resume_from: Path to a checkpoint to resume from. Optimizer, scheduler,
            gradient scaler, EMA, best score and early-stopping state are
            restored, so a resumed run continues like an uninterrupted one.
        early_stopping_patience: Epochs without improvement before stopping
            (default ``None`` = disabled).
        grad_accum_steps: Optimizer update every N batches. Each microbatch is
            weighted by its sample count, so an incomplete final group gives
            the same update as one large batch of those samples.
        monitor_mode: ``'min'`` or ``'max'`` for *monitor_metric*. Default
            ``None`` infers it from the name: losses and error metrics such as
            MAE, RMSE, MAPE and Hamming loss are minimised; everything else
            (accuracy, F1, AUROC, R², ...) is maximised.
        scheduler_interval: ``'epoch'`` or ``'step'``. Default ``None`` uses the
            interval recorded by :func:`fujicv.training.schedulers.get_scheduler`,
            ``'step'`` for ``OneCycleLR``, and ``'epoch'`` otherwise.
        preprocessing: Dict with ``image_size``, ``mean`` and ``std`` saved into
            checkpoints so :class:`~fujicv.inference.predictor.Predictor`
            reproduces validation preprocessing. Default ``None`` reads them
            from the validation dataset's albumentations transform.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: nn.Module,
        metrics: Dict[str, Callable],
        optimizer: torch.optim.Optimizer,
        scheduler: Any = None,
        device: Optional[str] = None,
        epochs: int = 10,
        task: str = "classification",
        output_dir: str | Path = "outputs",
        wandb_logger: Optional[WandbLogger] = None,
        mixed_precision: bool = True,
        grad_clip: Optional[float] = 1.0,
        monitor_metric: str = "val_loss",
        resume_from: Optional[str | Path] = None,
        early_stopping_patience: Optional[int] = None,
        class_to_idx: Optional[Dict[str, int]] = None,
        use_ema: bool = False,
        ema_decay: float = 0.9999,
        ema_warmup_steps: int = 2000,
        use_ddp: bool = False,
        grad_accum_steps: int = 1,
        tb_logger: Optional["TensorBoardLogger"] = None,
        loggers: Optional[List["BaseLogger"]] = None,
        compile_model: bool = False,
        compile_mode: str = "default",
        monitor_mode: Optional[str] = None,
        scheduler_interval: Optional[str] = None,
        preprocessing: Optional[Dict[str, Any]] = None,
    ) -> None:
        _check_loader_not_empty("training", train_loader)
        _check_loader_not_empty("validation", val_loader)

        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.metrics = metrics
        self.optimizer = optimizer
        self.epochs = epochs
        self.task = task
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.wandb_logger = wandb_logger
        self.mixed_precision = mixed_precision
        self.grad_clip = grad_clip
        self.monitor_metric = monitor_metric
        self.class_to_idx = class_to_idx or {}
        self.tb_logger = tb_logger
        self.loggers = list(loggers) if loggers else []
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
        self.grad_accum_steps = grad_accum_steps
        if monitor_mode is None:
            monitor_mode = infer_metric_mode(monitor_metric)
        elif monitor_mode not in ("min", "max"):
            raise ValueError(f"monitor_mode must be 'min' or 'max', got {monitor_mode!r}")
        self.monitor_mode = monitor_mode

        if preprocessing is None:
            from fujicv.data.transforms import describe_transform

            ds = getattr(val_loader, "dataset", None)
            tf = getattr(ds, "transform", None)
            if tf is None and ds is not None and hasattr(ds, "dataset"):  # Subset
                tf = getattr(ds.dataset, "transform", None)
            preprocessing = describe_transform(tf)
        self.preprocessing = preprocessing

        self._is_ddp = False
        self._train_sampler = None
        if use_ddp:
            # Must be launched via: torchrun --nproc_per_node=N script.py
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            # CRITICAL: pin this process to its GPU *before* any NCCL collective.
            # Object collectives (all_gather_object) allocate transport tensors on
            # torch.cuda.current_device(); without set_device every rank defaults
            # to cuda:0 and NCCL deadlocks during communicator setup.
            torch.cuda.set_device(local_rank)
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend="nccl")
            self.device = torch.device(f"cuda:{local_rank}")
            self.model.to(self.device)
            self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[local_rank])
            self._is_ddp = True
            # Shard the data across ranks so each GPU sees a disjoint subset.
            # Training uses the padded DistributedSampler (equal step counts keep
            # gradient all-reduce in lockstep); validation uses an unpadded
            # sampler so no sample is counted twice in the gathered metrics.
            self.train_loader, self._train_sampler = self._distribute_loader(
                self.train_loader, shuffle=True
            )
            self.val_loader, _ = self._distribute_loader(self.val_loader, shuffle=False, pad=False)
            logger.info("DDP enabled on cuda:%d (world_size=%d)", local_rank, torch.distributed.get_world_size())
        else:
            self.device = get_device(device)
            self.model.to(self.device)
            if self.device.type == "cuda" and torch.cuda.device_count() > 1:
                warnings.warn(
                    f"{torch.cuda.device_count()} GPUs detected but use_ddp=False. "
                    "For multi-GPU training launch with: torchrun --nproc_per_node=N script.py "
                    "and pass use_ddp=True to Trainer. Continuing on a single GPU.",
                    UserWarning,
                    stacklevel=2,
                )

        # Loss modules may hold buffers (class weights); keep them with the targets.
        if isinstance(self.loss_fn, nn.Module):
            self.loss_fn.to(self.device)

        # AMP scaler (only for CUDA)
        self._use_amp = mixed_precision and self.device.type == "cuda"
        self._scaler = GradScaler(enabled=self._use_amp)

        # Optional torch.compile (PyTorch 2.0+) for graph optimisation.
        self._compiled = False
        if compile_model:
            if not hasattr(torch, "compile"):
                warnings.warn(
                    "compile_model=True but torch.compile is unavailable "
                    "(requires PyTorch >= 2.0). Continuing without compilation.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                try:
                    self.model = torch.compile(self.model, mode=compile_mode)  # type: ignore[assignment]
                    self._compiled = True
                    logger.info("torch.compile enabled (mode=%s)", compile_mode)
                except Exception as exc:
                    # e.g. torch.compile is unsupported on Windows; fall back to eager.
                    warnings.warn(
                        f"torch.compile failed ({exc}); continuing without compilation.",
                        UserWarning,
                        stacklevel=2,
                    )

        # Checkpoint callback
        self._ckpt = CheckpointCallback(
            self.output_dir, monitor=monitor_metric, mode=self.monitor_mode, filename="best.pt"
        )

        # LR scheduler callback
        if scheduler is not None:
            if isinstance(scheduler, LRSchedulerCallback):
                self._lr_callback: Optional[LRSchedulerCallback] = scheduler
                if scheduler_interval is not None and scheduler_interval != scheduler.interval:
                    self._lr_callback = LRSchedulerCallback(
                        scheduler.scheduler, monitor=scheduler.monitor, interval=scheduler_interval
                    )
            else:
                self._lr_callback = LRSchedulerCallback(
                    scheduler,
                    monitor=monitor_metric,
                    interval=_resolve_scheduler_interval(scheduler, scheduler_interval),
                )
        else:
            self._lr_callback = None

        # Early stopping
        self._early_stop: Optional[EarlyStopping] = None
        if early_stopping_patience is not None:
            self._early_stop = EarlyStopping(
                patience=early_stopping_patience,
                monitor=monitor_metric,
                mode=self.monitor_mode,
            )

        # EMA
        self._ema = None
        if use_ema:
            from fujicv.training.ema import ModelEMA
            self._ema = ModelEMA(self._model_core, decay=ema_decay, warmup_steps=ema_warmup_steps)
            logger.info("EMA enabled (decay=%.4f, warmup=%d)", ema_decay, ema_warmup_steps)

        self._accum_samples = 0
        self._soft_target_notice_shown = False
        self._start_epoch = 0
        self.history = History()

        if resume_from is not None:
            self._load_checkpoint(Path(resume_from))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @property
    def _model_core(self) -> nn.Module:
        """Unwrap torch.compile and DDP/DataParallel to the underlying nn.Module.

        Handles any nesting order (compiled-over-DDP or DDP-over-compiled).
        """
        m = self.model
        for _ in range(4):
            if isinstance(m, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
                m = m.module
            elif hasattr(m, "_orig_mod"):  # torch.compile OptimizedModule
                m = m._orig_mod  # type: ignore[assignment]
            else:
                break
        return m

    @property
    def _is_main_process(self) -> bool:
        """Return ``True`` on the rank-0 process (always ``True`` when not DDP)."""
        return (not self._is_ddp) or torch.distributed.get_rank() == 0

    def _distribute_loader(self, loader: DataLoader, shuffle: bool, pad: bool = True):
        """Rebuild *loader* with a distributed sampler so each rank sees a shard.

        With ``pad=True`` a ``DistributedSampler`` is used (equal per-rank
        lengths, required for training). With ``pad=False`` an
        :class:`UnpaddedDistributedSampler` is used so every sample is
        evaluated exactly once across ranks.

        Returns ``(new_loader, sampler)``. Preserves batch size, workers, pinning,
        collate function, and drop_last from the original loader.
        """
        from torch.utils.data.distributed import DistributedSampler

        if pad:
            sampler: Sampler = DistributedSampler(loader.dataset, shuffle=shuffle)
        else:
            sampler = UnpaddedDistributedSampler(loader.dataset)
        kwargs: Dict[str, Any] = dict(
            batch_size=loader.batch_size,
            sampler=sampler,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            drop_last=loader.drop_last,
            collate_fn=loader.collate_fn,
        )
        # These are only valid when workers are used.
        if loader.num_workers > 0:
            kwargs["persistent_workers"] = loader.persistent_workers
            kwargs["prefetch_factor"] = loader.prefetch_factor
        return DataLoader(loader.dataset, **kwargs), sampler

    def _gather_concat(self, arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """All-gather a per-rank numpy array and concatenate along axis 0.

        No-op outside DDP. Uses ``all_gather_object`` so ranks may hold
        different numbers of samples (or none: pass ``None``).
        """
        if not self._is_ddp:
            return arr
        world_size = torch.distributed.get_world_size()
        gathered: List[Optional[np.ndarray]] = [None] * world_size
        torch.distributed.all_gather_object(gathered, arr)
        parts = [g for g in gathered if g is not None]
        return np.concatenate(parts, axis=0) if parts else None

    def _reduce_sum(self, *values: float) -> List[float]:
        """Sum scalar values across all DDP ranks (no-op outside DDP)."""
        if not self._is_ddp:
            return list(values)
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.SUM)
        return t.tolist()

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def _evaluated_module(self) -> nn.Module:
        """The weights validation ran with: the EMA shadow if EMA is on."""
        return self._ema.shadow if self._ema is not None else self._model_core

    def _checkpoint_payload(self, epoch: int) -> Dict[str, Any]:
        """Everything besides ``model_state_dict`` that a checkpoint stores.

        ``model_state_dict`` always holds the weights that produced the
        recorded validation metrics (EMA weights when EMA is enabled), which
        is what :class:`~fujicv.inference.predictor.Predictor` loads by
        default. With EMA, the raw training weights are kept in
        ``train_model_state_dict`` so training can resume from them.
        """
        payload: Dict[str, Any] = {
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self._scaler.state_dict(),
            "epoch": epoch,
            "history": self.history,
            "class_to_idx": self.class_to_idx,
            "task": self.task,
            "preprocessing": self.preprocessing,
            "inference_weights": "ema" if self._ema is not None else "model",
        }
        if self._ema is not None:
            payload["ema_state_dict"] = self._ema.state_dict()
            payload["train_model_state_dict"] = self._model_core.state_dict()
        return payload

    def _callback_states(self) -> Dict[str, Any]:
        states: Dict[str, Any] = {"checkpoint": self._ckpt.state_dict()}
        if self._early_stop is not None:
            states["early_stopping"] = self._early_stop.state_dict()
        if self._lr_callback is not None:
            states["lr_scheduler"] = self._lr_callback.state_dict()
        return states

    def _load_checkpoint(self, path: Path) -> None:
        # weights_only=False: FujiCV checkpoints embed a History object + dicts;
        # torch>=2.6 defaults weights_only=True and would refuse to unpickle them.
        # These are the user's own trusted checkpoints.
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        # Resume from the raw training weights; model_state_dict holds the EMA
        # (evaluated) weights when EMA was enabled.
        train_state = ckpt.get("train_model_state_dict", ckpt["model_state_dict"])
        self._model_core.load_state_dict(train_state)
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and self._use_amp:
            self._scaler.load_state_dict(ckpt["scaler_state_dict"])
        if self._ema is not None and "ema_state_dict" in ckpt:
            self._ema.load_state_dict(ckpt["ema_state_dict"])
        self._start_epoch = ckpt.get("epoch", 0) + 1
        if "history" in ckpt:
            raw = ckpt["history"]
            if isinstance(raw, History):
                self.history = raw
            elif isinstance(raw, dict):
                self.history = History(metrics=raw)
            else:
                logger.warning("Unrecognised history format in checkpoint; starting fresh.")

        states = ckpt.get("callback_states")
        if states is not None:
            self._ckpt.load_state_dict(states.get("checkpoint", {}))
            if self._early_stop is not None and "early_stopping" in states:
                self._early_stop.load_state_dict(states["early_stopping"])
            if self._lr_callback is not None and "lr_scheduler" in states:
                self._lr_callback.load_state_dict(states["lr_scheduler"])
        else:
            # Checkpoint from FujiCV <= 1.16.0: rebuild the best score and the
            # early-stopping counter from the recorded history.
            for value in self.history.metrics.get(self.monitor_metric, []):
                if self._ckpt.is_improvement(value):
                    self._ckpt.load_state_dict({"best": value})
                if self._early_stop is not None:
                    self._early_stop.step({self.monitor_metric: value})
            if self._lr_callback is not None:
                logger.warning(
                    "Checkpoint %s has no scheduler state (saved by an older FujiCV); "
                    "the learning-rate schedule restarts from its initial state.",
                    path,
                )
        logger.info("Resumed from checkpoint %s (epoch %d)", path, self._start_epoch)

    def _save_last_checkpoint(self, epoch: int) -> None:
        payload = {
            "model_state_dict": self._evaluated_module().state_dict(),
            **self._checkpoint_payload(epoch),
            "callback_states": self._callback_states(),
        }
        torch.save(payload, self.output_dir / "last.pt")

    # ------------------------------------------------------------------
    # Optimisation helpers
    # ------------------------------------------------------------------

    def _forward_loss(
        self, images: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits, loss)`` for one batch. Subclasses may override."""
        logits = self.model(images)
        return logits, self.loss_fn(logits, targets)

    def _backward(self, loss: torch.Tensor, batch_n: int, nominal: int) -> None:
        """Accumulate gradients for one microbatch.

        Mean-reduced losses are weighted by ``batch_n / nominal`` so that a
        full accumulation group reproduces one large batch; incomplete groups
        are corrected in :meth:`_optimizer_step`.
        """
        self._scaler.scale(loss * (batch_n / nominal)).backward()
        self._accum_samples += batch_n

    def _optimizer_step(self, nominal: int) -> None:
        """Apply accumulated gradients, normalised by the actual group size."""
        if self._accum_samples == 0:
            return
        correction = nominal / self._accum_samples
        needs_unscale = self.grad_clip is not None or abs(correction - 1.0) > 1e-12
        if needs_unscale:
            self._scaler.unscale_(self.optimizer)
        if abs(correction - 1.0) > 1e-12:
            for group in self.optimizer.param_groups:
                for p in group["params"]:
                    if p.grad is not None:
                        p.grad.mul_(correction)
        if self.grad_clip is not None:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

        scale_before = self._scaler.get_scale() if self._use_amp else None
        self._scaler.step(self.optimizer)
        self._scaler.update()
        # GradScaler skips the step (and lowers the scale) on inf/NaN gradients.
        stepped = scale_before is None or self._scaler.get_scale() >= scale_before
        self.optimizer.zero_grad(set_to_none=True)
        self._accum_samples = 0

        if stepped:
            if self._ema is not None:
                self._ema.update(self._model_core)
            if self._lr_callback is not None and self._lr_callback.interval == "step":
                self._lr_callback.step()

    def _compute_metrics(
        self, prefix: str, targets_arr: np.ndarray, preds_arr: np.ndarray
    ) -> Dict[str, float]:
        if (
            self.task in _CLASSIFICATION_TASKS
            and targets_arr.ndim == 2
            and preds_arr.ndim == 2
            and targets_arr.shape == preds_arr.shape
        ):
            # Soft / one-hot targets (Mixup, CutMix): score against the
            # dominant class so label-based metrics stay defined.
            if not self._soft_target_notice_shown:
                logger.info(
                    "Soft classification targets detected; metrics use their argmax as labels."
                )
                self._soft_target_notice_shown = True
            targets_arr = targets_arr.argmax(axis=1)

        probs: Optional[np.ndarray] = None
        result: Dict[str, float] = {}
        for name, fn in self.metrics.items():
            inputs = preds_arr
            if getattr(fn, "input_type", "logits") == "probs":
                if probs is None:
                    probs = _logits_to_probs(preds_arr.astype(np.float64), self.task)
                inputs = probs
            try:
                result[f"{prefix}_{name}"] = float(fn(targets_arr, inputs))
            except Exception as exc:
                logger.warning("Metric '%s' failed: %s", name, exc)
                result[f"{prefix}_{name}"] = float("nan")
        return result

    # ------------------------------------------------------------------
    # Single epoch helpers
    # ------------------------------------------------------------------

    def _run_epoch(self, loader: DataLoader, training: bool) -> Dict[str, float]:
        self.model.train(training)
        total_loss = 0.0
        n = 0
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []

        accum = self.grad_accum_steps
        num_batches = len(loader) if hasattr(loader, "__len__") else None
        nominal: Optional[int] = None
        if loader.batch_size:
            nominal = accum * int(loader.batch_size)

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            if training:
                self.optimizer.zero_grad(set_to_none=True)
                self._accum_samples = 0
            for batch_idx, batch in enumerate(loader):
                images, targets = batch
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)
                batch_n = images.size(0)

                with autocast(enabled=self._use_amp):
                    logits, loss = self._forward_loss(images, targets)

                if training:
                    if nominal is None:  # batch_sampler loaders: use the first batch
                        nominal = accum * batch_n
                    self._backward(loss, batch_n, nominal)
                    is_last_batch = num_batches is not None and batch_idx == num_batches - 1
                    if (batch_idx + 1) % accum == 0 or is_last_batch:
                        self._optimizer_step(nominal)

                total_loss += loss.item() * batch_n
                n += batch_n
                all_preds.append(logits.detach().float().cpu().numpy())
                all_targets.append(targets.detach().cpu().numpy())

            if training and nominal is not None:
                self._optimizer_step(nominal)  # flush a trailing group (no-op if empty)

        # Pool loss and predictions across all DDP ranks so every rank computes
        # identical, dataset-wide metrics (correct EarlyStopping / LR plateau).
        total_loss, n = self._reduce_sum(total_loss, float(n))
        avg_loss = total_loss / max(n, 1)

        local_preds = np.concatenate(all_preds, axis=0) if all_preds else None
        local_targets = np.concatenate(all_targets, axis=0) if all_targets else None
        preds_arr = self._gather_concat(local_preds)
        targets_arr = self._gather_concat(local_targets)

        prefix = "train" if training else "val"
        if preds_arr is None or targets_arr is None:
            split = "training" if training else "validation"
            raise RuntimeError(
                f"The {split} DataLoader produced no batches this epoch; "
                "cannot compute loss or metrics."
            )

        result = {f"{prefix}_loss": avg_loss}
        result.update(self._compute_metrics(prefix, targets_arr, preds_arr))
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> History:
        """Run the full training loop.

        Returns:
            A :class:`History` object containing per-epoch metric values.
        """
        logger.info(
            "Starting training: epochs=%d  device=%s  amp=%s",
            self.epochs,
            self.device,
            self._use_amp,
        )

        for epoch in range(self._start_epoch, self.epochs):
            t0 = time.time()
            # Reshuffle the DDP shards differently each epoch.
            if self._train_sampler is not None:
                self._train_sampler.set_epoch(epoch)
            train_metrics = self._run_epoch(self.train_loader, training=True)
            # Validate with EMA shadow weights when EMA is active
            if self._ema is not None:
                with self._ema.average_parameters(self._model_core):
                    val_metrics = self._run_epoch(self.val_loader, training=False)
            else:
                val_metrics = self._run_epoch(self.val_loader, training=False)
            epoch_metrics = {**train_metrics, **val_metrics}
            self.history.update(epoch_metrics)

            elapsed = time.time() - t0
            metric_str = "  ".join(f"{k}={v:.4f}" for k, v in epoch_metrics.items())
            logger.info("Epoch %d/%d  [%.1fs]  %s", epoch + 1, self.epochs, elapsed, metric_str)

            # Epoch-level LR scheduler (step-level schedulers advance per update).
            if self._lr_callback is not None and self._lr_callback.interval == "epoch":
                self._lr_callback.step(epoch_metrics)

            stop = self._early_stop is not None and self._early_stop.step(epoch_metrics)

            # Checkpoint + incremental history — rank-0 only under DDP to avoid
            # concurrent writes corrupting best.pt / last.pt / history files.
            # last.pt is written after every end-of-epoch state change, so
            # resuming from it continues exactly where this epoch ended.
            if self._is_main_process:
                self._ckpt.step(
                    epoch_metrics, self._evaluated_module(), extra=self._checkpoint_payload(epoch)
                )
                self._save_last_checkpoint(epoch)
                # Persist history every epoch so preemption/crash never loses it.
                self.history.to_csv(self.output_dir / "history.csv")
                self.history.to_json(self.output_dir / "history.json")

            # W&B logging
            if self.wandb_logger is not None:
                self.wandb_logger.log_epoch(epoch, epoch_metrics)

            # TensorBoard logging
            if self.tb_logger is not None:
                self.tb_logger.log_epoch(epoch, epoch_metrics)

            # Generic loggers (MLflow / Neptune / custom BaseLogger implementations)
            for lg in self.loggers:
                lg.log_epoch(epoch, epoch_metrics)

            # Early stopping
            if stop:
                logger.info("Early stopping triggered at epoch %d.", epoch + 1)
                break

        # Final history flush (rank-0 only). Written incrementally each epoch
        # above, so this is just a last consistent snapshot.
        if self._is_main_process:
            self.history.to_csv(self.output_dir / "history.csv")
            self.history.to_json(self.output_dir / "history.json")

        if self.wandb_logger is not None:
            self.wandb_logger.finish()

        if self.tb_logger is not None:
            self.tb_logger.finish()

        for lg in self.loggers:
            lg.finish()

        logger.info("Training complete. Outputs saved to %s", self.output_dir)
        return self.history

